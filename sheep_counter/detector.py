"""Thin wrapper around an Ultralytics detector (YOLO11 / YOLO26)."""
from typing import Optional

import numpy as np

from .config import DetectorConfig


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        self.model = YOLO(cfg.weights)

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an (N, 6) array of x1, y1, x2, y2, confidence, class_id."""
        classes = list(self.cfg.classes) if self.cfg.classes else None
        res = self.model.predict(
            frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            classes=classes,
            max_det=self.cfg.max_det,
            half=self.cfg.half,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy().reshape(-1, 1)
        cls = res.boxes.cls.cpu().numpy().reshape(-1, 1)
        return np.hstack([xyxy, conf, cls]).astype(np.float32)
