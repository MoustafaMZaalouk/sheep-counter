"""Counting logic: identity bookkeeping, ID recovery and line-crossing events.

The counter owns the answer to "how many animals passed". Two things make that number
trustworthy on hard footage:

1. *One identity per animal.* A track id that disappears (an animal hidden behind
   another in a crowd) and comes back with a fresh id is re-attached to the old
   identity, keeping its counted/not-counted state.
2. *Hysteresis on the line.* A crossing only counts once the animal is clearly on the
   far side, so boxes wobbling on the line do not rattle out extra counts.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import LineConfig, RecoveryConfig
from .line import VirtualLine


@dataclass
class Event:
    clip: str
    frame: int
    time_s: float
    identity: int
    track_id: int
    direction: int
    x: float
    y: float
    count_after: int
    recovered: bool = False
    note: str = ""

    def as_row(self) -> Dict[str, object]:
        return {
            "clip": self.clip, "frame": self.frame, "time_s": round(self.time_s, 3),
            "identity": self.identity, "tracker_id": self.track_id,
            "direction": "A->B" if self.direction > 0 else "B->A",
            "x": round(self.x, 1), "y": round(self.y, 1),
            "count_after": self.count_after, "recovered": int(self.recovered), "note": self.note,
        }


@dataclass
class Identity:
    ident: int
    side: int = 0
    anchor: Optional[np.ndarray] = None
    box: Optional[np.ndarray] = None
    age: int = 0
    counted: bool = False
    last_frame: int = 0
    last_track_id: int = 0
    recovered: bool = False
    trail: List[Tuple[float, float]] = field(default_factory=list)


class Counter:
    def __init__(self, line: VirtualLine, line_cfg: LineConfig, rec_cfg: RecoveryConfig,
                 clip: str, count_once_per_identity: bool = True):
        self.line = line
        self.cfg = line_cfg
        self.rec = rec_cfg
        self.clip = clip
        self.count_once = count_once_per_identity
        self.identities: Dict[int, Identity] = {}
        self.by_track: Dict[int, int] = {}          # raw tracker id -> identity
        self.lost: Dict[int, Identity] = {}         # identities currently unmatched
        self.count = 0
        self.events: List[Event] = []
        self.recoveries = 0
        self.recross_events = 0
        self._next_ident = 1
        self._prev_anchor: Dict[int, np.ndarray] = {}
        self._last_cross_point: Dict[int, np.ndarray] = {}

    # ---------------------------------------------------------------- helpers
    def _anchor(self, box: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = box[:4]
        if self.cfg.anchor == "center":
            return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
        return np.array([(x1 + x2) / 2.0, y2])      # feet: stable when the box breathes

    def _box_size(self, box: np.ndarray) -> float:
        return float(np.hypot(box[2] - box[0], box[3] - box[1]))

    def _match_lost(self, candidates: List[Tuple[int, np.ndarray]]) -> Dict[int, int]:
        """Hungarian match of brand-new track ids to recently lost identities."""
        if not self.rec.enabled or not self.lost or not candidates:
            return {}
        from scipy.optimize import linear_sum_assignment

        lost_ids = list(self.lost.keys())
        cost = np.full((len(candidates), len(lost_ids)), 1e6, dtype=np.float64)
        for i, (_, box) in enumerate(candidates):
            anchor = self._anchor(box)
            size = self._box_size(box)
            for j, lid in enumerate(lost_ids):
                ident = self.lost[lid]
                if ident.anchor is None:
                    continue
                dist = float(np.linalg.norm(anchor - ident.anchor))
                ref = max(self._box_size(ident.box), 1.0)
                if dist > self.rec.max_distance * ref:
                    continue
                ratio = max(size / ref, ref / size)
                if ratio > self.rec.size_ratio:
                    continue
                cost[i, j] = dist / ref + 0.5 * (ratio - 1.0)
        if not np.isfinite(cost).any() or (cost > 1e5).all():
            return {}
        rows, cols = linear_sum_assignment(cost)
        return {candidates[r][0]: lost_ids[c] for r, c in zip(rows, cols) if cost[r, c] < 1e5}

    # ------------------------------------------------------------------ main
    def update(self, frame_idx: int, time_s: float, tracks: np.ndarray,
               frame_hw: Tuple[int, int]) -> List[Event]:
        H, W = frame_hw
        new_events: List[Event] = []
        seen = set()

        # 1) register any tracker id we have not seen before (with ID recovery)
        fresh = []
        for tr in tracks:
            tid = int(tr[4])
            if tid in self.by_track:
                continue
            box = tr[:4].astype(np.float64)
            if self.cfg.min_box_height > 0 and (box[3] - box[1]) < self.cfg.min_box_height * H:
                continue
            fresh.append((tid, box))
        matches = self._match_lost(fresh)
        for tid, box in fresh:
            if tid in matches:
                ident = self.lost.pop(matches[tid])
                ident.recovered = True
                ident.last_track_id = tid
                self.recoveries += 1
            else:
                ident = Identity(ident=self._next_ident)
                self._next_ident += 1
            self.by_track[tid] = ident.ident
            self.identities[ident.ident] = ident

        # 2) per-frame update of every visible track
        for tr in tracks:
            tid = int(tr[4])
            if tid not in self.by_track:
                continue
            ident = self.identities[self.by_track[tid]]
            box = tr[:4].astype(np.float64)
            anchor = self._anchor(box)
            prev = ident.anchor if ident.anchor is not None else anchor
            ident.age += 1
            ident.box = box
            ident.last_frame = frame_idx
            seen.add(ident.ident)

            if ident.age == 1:
                ident.side = self.line.side(anchor)
                ident.anchor = anchor
                continue

            cur = self.line.side(anchor)
            crossed = False
            if ident.side != 0 and cur != 0 and cur != ident.side:
                hit = self.line.segment_intersection(prev, anchor)
                if hit is not None:
                    self._last_cross_point[ident.ident] = hit[0]
                beyond = abs(self.line.distance(anchor))
                if beyond >= self.line.hysteresis_px:
                    crossed = True

            if crossed:
                direction = cur                      # +1 == moved to the positive side
                point = self._last_cross_point.get(ident.ident, anchor)
                allowed = self.line.allowed(direction) and ident.age >= self.cfg.min_track_age
                if allowed and (not self.count_once or not ident.counted):
                    ident.counted = True
                    self.count += 1
                    new_events.append(Event(self.clip, frame_idx, time_s, ident.ident, tid,
                                            direction, float(point[0]), float(point[1]),
                                            self.count, ident.recovered))
                elif allowed:
                    self.recross_events += 1
                    new_events.append(Event(self.clip, frame_idx, time_s, ident.ident, tid,
                                            direction, float(point[0]), float(point[1]),
                                            self.count, ident.recovered, note="recross"))
                ident.side = cur
            elif ident.side == 0 and cur != 0:
                ident.side = cur

            ident.anchor = anchor
            ident.trail.append((float(anchor[0]), float(anchor[1])))
            if len(ident.trail) > 40:
                ident.trail.pop(0)

        # 3) identities that vanished become recovery candidates
        for ident_id, ident in self.identities.items():
            if ident_id in seen:
                self.lost.pop(ident_id, None)
                continue
            if frame_idx - ident.last_frame > self.rec.max_gap_frames:
                self.lost.pop(ident_id, None)
            elif ident.anchor is not None:
                self.lost[ident_id] = ident
        return new_events

    def on_cut(self):
        """Hard cut or new clip: tracker ids restart, so drop every mapping. Identities
        are never reused, and the running count is kept."""
        self.by_track.clear()
        self.lost.clear()
        self._prev_anchor.clear()
        self._last_cross_point.clear()

    def active_identities(self) -> int:
        return len(self.identities)
