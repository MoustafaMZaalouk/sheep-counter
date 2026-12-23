"""The virtual counting line: geometry, side test, crossing point."""
from typing import Optional, Tuple

import numpy as np

from .config import LineConfig


class VirtualLine:
    """A line segment in the image. An animal is counted when its anchor point crosses
    from one side to the other while inside the segment's span."""

    def __init__(self, cfg: LineConfig, width: int, height: int):
        self.cfg = cfg
        self.w, self.h = width, height
        self.p1 = np.array([cfg.p1[0] * width, cfg.p1[1] * height], dtype=np.float64)
        self.p2 = np.array([cfg.p2[0] * width, cfg.p2[1] * height], dtype=np.float64)
        self.d = self.p2 - self.p1
        self.length = float(np.linalg.norm(self.d))
        self.diag = float(np.hypot(width, height))
        self.hysteresis_px = cfg.hysteresis * self.diag

    def side(self, point: np.ndarray) -> int:
        """+1 / -1 for the two half-planes, 0 when exactly on the line."""
        cross = self.d[0] * (point[1] - self.p1[1]) - self.d[1] * (point[0] - self.p1[0])
        if abs(cross) < 1e-9:
            return 0
        return 1 if cross > 0 else -1

    def distance(self, point: np.ndarray) -> float:
        cross = self.d[0] * (point[1] - self.p1[1]) - self.d[1] * (point[0] - self.p1[0])
        return cross / (self.length + 1e-9)

    def segment_intersection(self, a: np.ndarray, b: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        """Where does the movement a->b cross the line? Returns (point, t) or None."""
        r = b - a
        denom = self.d[0] * r[1] - self.d[1] * r[0]
        if abs(denom) < 1e-9:
            return None
        ap = self.p1 - a
        t = (ap[0] * r[1] - ap[1] * r[0]) / denom
        u = (ap[0] * self.d[1] - ap[1] * self.d[0]) / denom
        if -0.001 <= t <= 1.001 and -0.02 <= u <= 1.02:
            return a + t * r, float(np.clip(t, 0.0, 1.0))
        return None

    def transform(self, M: np.ndarray, frame_shape):
        """Move the line with the camera: M maps previous-frame coords to this frame."""
        pts = np.hstack([np.vstack([self.p1, self.p2]), np.ones((2, 1))])
        moved = (M @ pts.T).T
        h, w = frame_shape[:2]
        if not (-0.15 * w < moved[:, 0].mean() < 1.15 * w) or not (-0.15 * h < moved[:, 1].mean() < 1.15 * h):
            return
        self.p1, self.p2 = moved[0], moved[1]
        self.d = self.p2 - self.p1
        self.length = float(np.linalg.norm(self.d))

    def translate(self, dx: float, dy: float):
        """Move the line with the ground when the camera moves."""
        moved1 = self.p1 + np.array([dx, dy])
        moved2 = self.p2 + np.array([dx, dy])
        mx = (moved1[0] + moved2[0]) / 2.0
        if not (-0.10 * self.w < mx < 1.10 * self.w):
            return
        self.p1, self.p2 = moved1, moved2
        self.d = self.p2 - self.p1
        self.length = float(np.linalg.norm(self.d))

    def allowed(self, direction: int) -> bool:
        if self.cfg.direction == "both":
            return True
        if self.cfg.direction == "ltr":
            return direction > 0
        if self.cfg.direction == "rtl":
            return direction < 0
        return True

    def draw(self, frame, counted_flash: float = 0.0, color=(0, 255, 255)):
        import cv2

        p1 = tuple(np.round(self.p1).astype(int))
        p2 = tuple(np.round(self.p2).astype(int))
        thickness = 3 + int(3 * counted_flash)
        cv2.line(frame, p1, p2, (0, 0, 0), thickness + 4, cv2.LINE_AA)
        cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
        for p in (p1, p2):
            cv2.circle(frame, p, 7, color, -1, cv2.LINE_AA)
            cv2.circle(frame, p, 7, (0, 0, 0), 2, cv2.LINE_AA)
        label = "COUNT LINE"
        mid = ((p1[0] + p2[0]) // 2, int(p2[1]) - 14)
        cv2.putText(frame, label, (mid[0] + 12, mid[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, label, (mid[0] + 12, mid[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
