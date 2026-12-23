"""Annotated video rendering: boxes, ids, trails, the line and the count HUD."""
import colorsys
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .counter import Identity


def color_for(ident: int) -> Tuple[int, int, int]:
    h = (ident * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def _panel(frame, x, y, w, h, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_hud(frame, count: int, clip_idx: int, clip_total: int, clip_name: str,
             time_s: float, active: int, fps_processed: float):
    H, W = frame.shape[:2]
    scale = max(W / 1280.0, 0.6)
    w, h = int(330 * scale), int(112 * scale)
    _panel(frame, 14, 14, w, h)
    cv2.rectangle(frame, (14, 14), (14 + w, 14 + h), (0, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
    cv2.putText(frame, "SHEEP COUNT", (26, int(46 * scale)), cv2.FONT_HERSHEY_DUPLEX,
                0.62 * scale, (200, 255, 255), max(1, int(1.6 * scale)), cv2.LINE_AA)
    cv2.putText(frame, str(count), (int(26 * scale), int(104 * scale)), cv2.FONT_HERSHEY_DUPLEX,
                1.9 * scale, (0, 255, 255), max(2, int(3.2 * scale)), cv2.LINE_AA)
    info = "clip %d/%d  %s  %.1fs  %d tracked  %.0f fps" % (
        clip_idx + 1, clip_total, clip_name[:18], time_s, active, fps_processed)
    cv2.putText(frame, info, (int(150 * scale), int(96 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                0.42 * scale, (235, 235, 235), max(1, int(1.2 * scale)), cv2.LINE_AA)


def draw_tracks(frame, identities: List[Identity], active: set, current_count: int,
                scale: float = 1.0):
    for ident in identities:
        if ident.ident not in active or ident.box is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in ident.box[:4]]
        c = color_for(ident.ident)
        thick = max(2, int(2.4 * scale))
        cv2.rectangle(frame, (x1, y1), (x2, y2), c, thick, cv2.LINE_AA)
        if ident.trail and len(ident.trail) > 2:
            pts = ident.trail[-10:]
            jump = 0.12 * frame.shape[1]
            for a, b in zip(pts, pts[1:]):
                if abs(a[0] - b[0]) < jump and abs(a[1] - b[1]) < jump:
                    cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), c,
                             max(1, int(1.3 * scale)), cv2.LINE_AA)
        label = str(ident.ident)
        label_col = (20, 20, 20)
        if ident.counted:
            label = label + " ok"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5 * scale, 1)
        ly = max(y1 - 6, th + 4)
        cv2.rectangle(frame, (x1, ly - th - 4), (x1 + tw + 8, ly + 3), c, -1)
        cv2.putText(frame, label, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_DUPLEX, 0.5 * scale,
                    (15, 15, 15), max(1, int(1.2 * scale)), cv2.LINE_AA)


def draw_flashes(frame, flashes, scale: float = 1.0):
    """flashes: list of (point, age_seconds). Draws an expanding ring and a +1."""
    keep = []
    for point, age in flashes:
        if age > 0.7:
            continue
        keep.append((point, age))
        r = int((14 + 70 * age) * scale)
        alpha = max(0.0, 1.0 - age / 0.7)
        c = (0, 255, 120)
        cv2.circle(frame, (int(point[0]), int(point[1])), r, c, max(1, int(3 * scale)), cv2.LINE_AA)
        cv2.putText(frame, "+1", (int(point[0]) + 12, int(point[1]) - 12 - int(30 * age)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9 * scale, (0, 0, 0), max(2, int(4 * scale)), cv2.LINE_AA)
        cv2.putText(frame, "+1", (int(point[0]) + 12, int(point[1]) - 12 - int(30 * age)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9 * scale, c, max(1, int(2 * scale)), cv2.LINE_AA)
    return keep
