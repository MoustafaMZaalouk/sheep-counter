"""Scene-cut detection.

Two cheap signals, either of which fires on a hard cut:
  * HSV histogram correlation between consecutive sampled frames drops sharply;
  * mean absolute grey difference jumps.
A cut means: reset the tracker, forget lost identities, start a new id namespace.
"""
from typing import Optional

import cv2
import numpy as np

from .config import CutConfig


class CutDetector:
    def __init__(self, cfg: CutConfig):
        self.cfg = cfg
        self._prev_hist: Optional[np.ndarray] = None
        self._prev_grey: Optional[np.ndarray] = None

    def reset(self):
        self._prev_hist = None
        self._prev_grey = None

    def update(self, frame: np.ndarray) -> bool:
        """Feed the next frame; True if a hard cut was detected before it."""
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

        cut = False
        if self.cfg.enabled and self._prev_hist is not None:
            corr = cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_CORREL)
            diff = float(np.abs(grey - self._prev_grey).mean())
            cut = (corr < self.cfg.hist_threshold) or (diff > self.cfg.diff_threshold)

        self._prev_hist = hist
        self._prev_grey = grey
        return cut
