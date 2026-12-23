"""Configuration objects for the sheep counting pipeline."""
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


@dataclass
class DetectorConfig:
    weights: str = "yolo26n.pt"      # any ultralytics detector; COCO class 18 == sheep
    imgsz: int = 1280                # inference size; 1280 catches distant animals
    conf: float = 0.25               # detection confidence threshold
    iou: float = 0.5                 # NMS IoU threshold
    classes: Tuple[int, ...] = (18,)  # COCO: 18 = sheep. Empty tuple = all classes
    max_det: int = 300               # cap per frame (dense flocks)
    half: bool = False               # FP16 on GPU
    # Sliced inference (SAHI-style) for animals that are only a few pixels tall.
    # 0 disables it. Each tile is run at slice_imgsz (0 = imgsz), which upscales it.
    slice_size: int = 0              # tile edge in working-canvas pixels
    slice_overlap: float = 0.2       # fraction of the tile shared with its neighbour
    slice_imgsz: int = 0             # model input size per tile; 0 -> imgsz
    slice_full_frame: bool = True    # also run the whole frame, for animals bigger than a tile
    slice_border: int = 3            # drop tile detections this close to an interior tile edge
    slice_contain: float = 0.75      # suppress a box this contained in a better one (same animal,
                                     # cut by a tile edge); 0 = plain IoU NMS


@dataclass
class TrackerConfig:
    config: str = "configs/botsort_sheep.yaml"
    # BoT-SORT global motion compensation; "none" disables it.
    gmc_method: str = "sparseOptFlow"
    track_buffer: int = 45           # frames a lost track is kept for re-matching


@dataclass
class LineConfig:
    # Normalised (0..1) endpoints of the counting line, as x1,y1,x2,y2.
    # The line is vertical by default (a "gate" across the chute).
    p1: Tuple[float, float] = (0.42, 0.05)
    p2: Tuple[float, float] = (0.42, 0.98)
    # Which crossings count: "both", "ltr" (left-to-right of the line normal) or "rtl".
    direction: str = "both"
    # An animal must be this far past the line (fraction of frame diagonal) before the
    # crossing is committed. Suppresses counts from jittery boxes sitting on the line.
    hysteresis: float = 0.012
    # A track must have been seen this many frames before it may count.
    min_track_age: int = 3
    # Ignore detections whose box height is below this fraction of the frame height.
    # Far-away animals in a queue are smaller than this and are unreliable.
    min_box_height: float = 0.0
    anchor: str = "bottom"           # "bottom" (feet) or "center"


@dataclass
class RecoveryConfig:
    """Re-attach a new track id to a recently lost one, so an occlusion in a crowd
    does not produce a second id (and a second count) for the same animal."""
    enabled: bool = True
    max_gap_frames: int = 40         # how long a lost identity stays a candidate
    max_distance: float = 2.0        # in units of the lost box's diagonal
    size_ratio: float = 2.5          # reject matches whose box size changed too much


@dataclass
class CutConfig:
    """Scene-cut detection: on a hard cut the tracker and the id space must reset."""
    enabled: bool = True
    hist_threshold: float = 0.55     # HSV histogram correlation below this == cut
    diff_threshold: float = 45.0     # mean abs grey difference above this == cut


@dataclass
class RunConfig:
    clips: List[str] = field(default_factory=list)
    fps: float = 10.0                # process this many frames per second of video
    width: int = 1280                # working canvas (all coordinates live here)
    height: int = 720
    max_seconds: float = 0.0         # 0 = whole clip
    line_follow_camera: bool = False  # move the line with the camera (panning shots)
    out_video: Optional[str] = None
    out_events: Optional[str] = None
    out_summary: Optional[str] = None
    draw: bool = True
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    line: LineConfig = field(default_factory=LineConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)
    cuts: CutConfig = field(default_factory=CutConfig)

    def to_dict(self):
        d = asdict(self)
        d["detector"]["classes"] = list(d["detector"]["classes"])
        return d
