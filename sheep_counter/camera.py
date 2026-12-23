"""Camera motion estimation, so the counting line can stay anchored to the ground.

With a panning or handheld camera a line fixed in image space sweeps across the scene
by itself: animals that never moved past the gate get counted, and animals that did
cross can be missed. We estimate the dominant inter-frame translation and move the
line with it, so the gate stays attached to the ground it was drawn on.

Translation only, on purpose: pans and handheld sway are translations, a zoom would
need scale too, and a translation estimate is far more stable than a full homography
on low-texture footage full of moving animals.
"""
from typing import Optional, Tuple

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, work_width: int = 480, smoothing: float = 0.6,
                 max_shift_frac: float = 0.08):
        self.work_width = work_width
        self.smoothing = smoothing          # EMA weight on the new estimate
        self.max_shift_frac = max_shift_frac  # reject estimates larger than this
        self._prev: Optional[np.ndarray] = None
        self._velocity = np.zeros(2, dtype=np.float64)

    def reset(self):
        self._prev = None
        self._velocity[:] = 0

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        s = self.work_width / float(w)
        small = cv2.resize(frame, (self.work_width, max(1, int(round(h * s)))))
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(grey, (5, 5), 0).astype(np.float32)

    def estimate(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        """Return the frame-to-frame image shift in the frame's own pixels, or None."""
        cur = self._prep(frame)
        out = None
        if self._prev is not None and self._prev.shape == cur.shape:
            (dx, dy), response = cv2.phaseCorrelate(self._prev, cur)
            h, w = frame.shape[:2]
            if abs(dx) < self.max_shift_frac * w and abs(dy) < self.max_shift_frac * h:
                self._velocity = self.smoothing * np.array([dx, dy]) + (1 - self.smoothing) * self._velocity
                scale = w / float(self.work_width)
                out = (float(self._velocity[0] * scale), float(self._velocity[1] * scale))
        self._prev = cur
        return out
