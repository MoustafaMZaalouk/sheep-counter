"""End-to-end pipeline: clips in, annotated video + event log + summary out."""
import csv
import json
import os
import subprocess
import time
from typing import Dict, List, Optional

import cv2
import numpy as np

from .camera import CameraMotion
from .config import RunConfig
from .counter import Counter
from .cuts import CutDetector
from .detector import Detector
from .line import VirtualLine
from .render import draw_flashes, draw_hud, draw_tracks
from .tracker import Tracker


class VideoWriter:
    """H.264 writer through ffmpeg (browser- and phone-playable, unlike mp4v)."""

    def __init__(self, path: str, fps: float, size):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        w, h = size
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "%dx%d" % (w, h), "-r", "%.4f" % fps, "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        self.proc.stdin.write(frame.tobytes())

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait()


def letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(width / w, height / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x0, y0 = (width - nw) // 2, (height - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def run(cfg: RunConfig, log=print) -> Dict:
    W, H = cfg.width, cfg.height

    detector = Detector(cfg.detector)
    tracker = Tracker(cfg.tracker)
    cuts = CutDetector(cfg.cuts)
    cam = CameraMotion()

    writer: Optional[VideoWriter] = None
    all_events = []
    clip_reports = []
    total = 0
    t_start = time.time()

    for ci, clip in enumerate(cfg.clips):
        name = os.path.splitext(os.path.basename(clip))[0]
        cap = cv2.VideoCapture(clip)
        if not cap.isOpened():
            raise RuntimeError("cannot open clip: %s" % clip)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(src_fps / cfg.fps)))
        out_fps = src_fps / step
        if writer is None and cfg.draw and cfg.out_video:
            writer = VideoWriter(cfg.out_video, out_fps, (W, H))

        line = VirtualLine(cfg.line, W, H)
        counter = Counter(line, cfg.line, cfg.recovery, clip=name)
        tracker.reset()
        cuts.reset()
        cam.reset()

        frame_idx = 0
        processed = 0
        n_cuts = 0
        clip_t0 = time.time()
        last_t = 0.0
        flashes: List = []

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % step:
                continue
            t = (frame_idx - 1) / src_fps
            if cfg.max_seconds and t > cfg.max_seconds:
                break

            frame = letterbox(frame, W, H)
            if cuts.update(frame):
                n_cuts += 1
                tracker.reset()
                counter.on_cut()
                cam.reset()

            if cfg.line_follow_camera:
                d = cam.estimate(frame)
                if d is not None:
                    line.translate(d[0], d[1])
            else:
                cam.estimate(frame)

            dets = detector.detect(frame)
            tracks = tracker.update(dets, frame)
            events = counter.update(frame_idx, t, tracks, (H, W))
            total += len([e for e in events if e.note != "recross"])
            all_events.extend(events)

            if cfg.draw and writer is not None:
                scale = W / 1280.0
                active = set()
                for tr in tracks:
                    tid = int(tr[4])
                    if tid in counter.by_track:
                        active.add(counter.by_track[tid])
                draw_tracks(frame, list(counter.identities.values()), active, counter.count, scale)
                line.draw(frame, counted_flash=0.0)
                for e in events:
                    if e.note != "recross":
                        flashes.append(((e.x, e.y), 0.0))
                flashes = [((p), age + (1.0 / out_fps)) for p, age in flashes]
                flashes = draw_flashes(frame, flashes, scale)
                draw_hud(frame, counter.count, ci, len(cfg.clips), name, t,
                         len(active), out_fps)
                writer.write(frame)

            processed += 1
            last_t = t
            if processed % 50 == 0:
                log("  %s: %.1fs  count=%d  %.1f fps processing" %
                    (name, t, counter.count, processed / max(time.time() - clip_t0, 1e-6)))

        cap.release()
        clip_reports.append({
            "clip": clip,
            "name": name,
            "source_fps": round(src_fps, 3),
            "processed_fps": round(out_fps, 3),
            "frames_processed": processed,
            "seconds_covered": round(last_t, 2),
            "count": counter.count,
            "unique_identities": counter.active_identities(),
            "recoveries": counter.recoveries,
            "recross_ignored": counter.recross_events,
            "cuts_detected": n_cuts,
            "proc_seconds": round(time.time() - clip_t0, 1),
        })
        log("clip %d/%d %s: count=%d over %.1fs (%d frames)" %
            (ci + 1, len(cfg.clips), name, counter.count, last_t, processed))

    if writer is not None:
        writer.close()

    import ultralytics
    import torch
    summary = {
        "total_count": total,
        "clips": clip_reports,
        "runtime_seconds": round(time.time() - t_start, 1),
        "device": "cpu",
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                     "opencv": cv2.__version__},
        "config": cfg.to_dict(),
    }

    if cfg.out_events:
        os.makedirs(os.path.dirname(os.path.abspath(cfg.out_events)) or ".", exist_ok=True)
        with open(cfg.out_events, "w", newline="") as fh:
            fields = ["clip", "frame", "time_s", "identity", "tracker_id", "direction",
                      "x", "y", "count_after", "recovered", "note"]
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for e in all_events:
                w.writerow(e.as_row())

    if cfg.out_summary:
        os.makedirs(os.path.dirname(os.path.abspath(cfg.out_summary)) or ".", exist_ok=True)
        with open(cfg.out_summary, "w") as fh:
            json.dump(summary, fh, indent=2)
    return summary
