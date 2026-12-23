"""BoT-SORT tracking wrapper with global motion compensation."""
import os
from typing import Optional

import numpy as np

from .config import TrackerConfig


class Tracker:
    """Wraps Ultralytics' BoT-SORT. Handles camera motion (GMC) internally and can be
    reset at a clip boundary or a hard cut so track ids are never carried across it."""

    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self._tracker = None

    def _build(self):
        from ultralytics.cfg import get_cfg
        from ultralytics.trackers.bot_sort import BOTSORT

        path = self.cfg.config
        if not os.path.exists(path):
            # fall back to the packaged default so the tool still runs
            import ultralytics
            path = os.path.join(os.path.dirname(ultralytics.__file__), "cfg", "trackers", "botsort.yaml")
        args = get_cfg(cfg=path)
        args.gmc_method = self.cfg.gmc_method
        args.track_buffer = self.cfg.track_buffer
        self._tracker = BOTSORT(args)

    def reset(self):
        self._tracker = None

    def update(self, dets: np.ndarray, frame: np.ndarray) -> np.ndarray:
        """dets: (N,6) x1,y1,x2,y2,conf,cls -> (M,8) x1,y1,x2,y2,track_id,conf,cls,idx"""
        if self._tracker is None:
            self._build()
        if dets.shape[0] == 0:
            return np.zeros((0, 8), dtype=np.float32)
        import torch
        from ultralytics.engine.results import Boxes

        # Ultralytics trackers consume a numpy-backed Boxes object, not a raw array.
        boxes = Boxes(torch.from_numpy(dets), frame.shape[:2]).cpu().numpy()
        out = self._tracker.update(boxes, frame)
        return np.asarray(out, dtype=np.float32)
