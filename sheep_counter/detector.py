"""Thin wrapper around an Ultralytics detector (YOLO11 / YOLO26).

Optional sliced inference (SAHI-style): the frame is cut into overlapping tiles, each tile
is run through the detector on its own, and the boxes are mapped back to frame coordinates
and merged. The point is small objects: a 15-25 px animal on a 640x480 frame becomes a
40-60 px animal in a 320 px tile at a 640 px model input, which the detector can see.
"""
from typing import List, Tuple

import numpy as np

from .config import DetectorConfig


def _tile_starts(total: int, size: int, stride: int) -> List[int]:
    """Tile origins along one axis, clamped so the last tile ends flush with the edge."""
    if total <= size:
        return [0]
    starts = list(range(0, total - size + 1, max(1, stride)))
    if starts[-1] != total - size:
        starts.append(total - size)
    return starts


def nms(boxes: np.ndarray, iou_thresh: float, contain_thresh: float = 0.0) -> np.ndarray:
    """Class-aware greedy NMS. boxes: (N,6) x1,y1,x2,y2,conf,cls -> kept indices.

    contain_thresh > 0 also suppresses a box that sits mostly *inside* a higher-scoring one
    (intersection over the smaller box's area). Tiling needs that: an animal cut by a tile
    edge produces a partial box whose IoU with the whole-animal box from the neighbouring
    tile or the full-frame pass is well under the IoU threshold, but which is clearly the
    same animal, and two boxes on one animal split its identity in the tracker.
    """
    if boxes.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64)
    keep = []
    for c in np.unique(boxes[:, 5]):
        idx = np.where(boxes[:, 5] == c)[0]
        order = idx[np.argsort(-boxes[idx, 4])]
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        while order.size:
            i = order[0]
            keep.append(int(i))
            rest = order[1:]
            if rest.size == 0:
                break
            xx1 = np.maximum(x1[i], x1[rest])
            yy1 = np.maximum(y1[i], y1[rest])
            xx2 = np.minimum(x2[i], x2[rest])
            yy2 = np.minimum(y2[i], y2[rest])
            inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
            drop = iou > iou_thresh
            if contain_thresh > 0:
                smaller = np.minimum(areas[i], areas[rest])
                ios = np.where(smaller > 0, inter / np.maximum(smaller, 1e-9), 0.0)
                drop = drop | (ios > contain_thresh)
            order = rest[~drop]
    return np.asarray(sorted(keep), dtype=np.int64)


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO

        self.cfg = cfg
        self.model = YOLO(cfg.weights)

    def _predict(self, images, imgsz: int) -> List[np.ndarray]:
        classes = list(self.cfg.classes) if self.cfg.classes else None
        results = self.model.predict(
            images,
            imgsz=imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            classes=classes,
            max_det=self.cfg.max_det,
            half=self.cfg.half,
            verbose=False,
        )
        out = []
        for res in results:
            if res.boxes is None or len(res.boxes) == 0:
                out.append(np.zeros((0, 6), dtype=np.float32))
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            conf = res.boxes.conf.cpu().numpy().reshape(-1, 1)
            cls = res.boxes.cls.cpu().numpy().reshape(-1, 1)
            out.append(np.hstack([xyxy, conf, cls]).astype(np.float32))
        return out

    def tiles(self, h: int, w: int) -> List[Tuple[int, int, int, int]]:
        size = min(self.cfg.slice_size, w, h)
        stride = max(1, int(round(size * (1.0 - self.cfg.slice_overlap))))
        return [(x, y, x + size, y + size)
                for y in _tile_starts(h, size, stride)
                for x in _tile_starts(w, size, stride)]

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an (N, 6) array of x1, y1, x2, y2, confidence, class_id."""
        if self.cfg.slice_size <= 0:
            return self._predict([frame], self.cfg.imgsz)[0]

        h, w = frame.shape[:2]
        boxes = self.tiles(h, w)
        crops = [frame[y1:y2, x1:x2] for (x1, y1, x2, y2) in boxes]
        tile_imgsz = self.cfg.slice_imgsz or self.cfg.imgsz
        dets = self._predict(crops, tile_imgsz)

        margin = self.cfg.slice_border
        parts = []
        for (x1, y1, x2, y2), d in zip(boxes, dets):
            if d.shape[0] == 0:
                continue
            d = d.copy()
            if margin > 0:
                # An animal cut by a tile edge comes back as a partial box. Left in, it
                # competes with the whole-animal box from the neighbouring tile or the
                # full-frame pass and splits that animal's identity in the tracker.
                # Drop it unless the edge it touches is the edge of the frame itself.
                keep = np.ones(d.shape[0], dtype=bool)
                if x1 > 0:
                    keep &= d[:, 0] > margin
                if x2 < w:
                    keep &= d[:, 2] < (x2 - x1) - margin
                if y1 > 0:
                    keep &= d[:, 1] > margin
                if y2 < h:
                    keep &= d[:, 3] < (y2 - y1) - margin
                d = d[keep]
                if d.shape[0] == 0:
                    continue
            d[:, 0] += x1
            d[:, 2] += x1
            d[:, 1] += y1
            d[:, 3] += y1
            parts.append(d)

        if self.cfg.slice_full_frame:
            # A full-frame pass keeps animals bigger than a tile from being lost to tiling.
            parts.append(self._predict([frame], self.cfg.imgsz)[0])

        if not parts:
            return np.zeros((0, 6), dtype=np.float32)
        merged = np.vstack(parts)
        return merged[nms(merged, self.cfg.iou, self.cfg.slice_contain)].astype(np.float32)
