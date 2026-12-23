"""Command line entry point: `python -m sheep_counter run ...` / `... eval ...`."""
import argparse
import json
import sys

from .config import (CutConfig, DetectorConfig, LineConfig, RecoveryConfig, RunConfig,
                     TrackerConfig)


def _build_run_args(ap: argparse.ArgumentParser):
    ap.add_argument("clips", nargs="+", help="video files, processed in order")
    ap.add_argument("--fps", type=float, default=10.0, help="frames per second to process")
    ap.add_argument("--model", default="yolo26n.pt", help="ultralytics weights")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--slice", type=int, default=0,
                    help="sliced inference: tile edge in canvas pixels (0 = off, e.g. 320)")
    ap.add_argument("--slice-overlap", type=float, default=0.2,
                    help="fraction of a tile shared with its neighbour")
    ap.add_argument("--slice-imgsz", type=int, default=0,
                    help="model input size per tile (0 = same as --imgsz)")
    ap.add_argument("--slice-border", type=int, default=3,
                    help="with --slice, drop tile detections this close to an interior tile edge")
    ap.add_argument("--slice-contain", type=float, default=0.75,
                    help="with --slice, suppress a box this fraction contained in a better one")
    ap.add_argument("--no-full-frame", action="store_true",
                    help="with --slice, skip the whole-frame pass")
    ap.add_argument("--classes", default="18", help="COCO class ids, comma separated (18=sheep). 'all' disables the filter")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--line", default="0.42,0.05,0.42,0.98", help="x1,y1,x2,y2 normalised")
    ap.add_argument("--direction", default="both", choices=["both", "ltr", "rtl"])
    ap.add_argument("--anchor", default="bottom", choices=["bottom", "center"])
    ap.add_argument("--hysteresis", type=float, default=0.012)
    ap.add_argument("--min-track-age", type=int, default=3)
    ap.add_argument("--min-box-height", type=float, default=0.0,
                    help="ignore boxes shorter than this fraction of frame height")
    ap.add_argument("--gmc", default="sparseOptFlow", help="camera-motion compensation: sparseOptFlow|orb|ecc|none")
    ap.add_argument("--track-buffer", type=int, default=45)
    ap.add_argument("--no-recovery", action="store_true", help="disable ID recovery")
    ap.add_argument("--no-cuts", action="store_true", help="disable scene-cut handling")
    ap.add_argument("--no-draw", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--line-follow-camera", action="store_true",
                    help="move the line with the camera (use on panning/handheld shots)")
    ap.add_argument("--out-video", default="out/demo.mp4")
    ap.add_argument("--out-events", default="out/events.csv")
    ap.add_argument("--out-summary", default="out/summary.json")


def run_cli(argv=None):
    p = argparse.ArgumentParser(prog="sheep_counter",
                                description="Detect, track and count animals crossing a virtual line.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process clips")
    _build_run_args(r)

    e = sub.add_parser("eval", help="compare a summary against ground truth")
    e.add_argument("--summary", default="out/summary.json")
    e.add_argument("--truth", default="data/ground_truth.json")

    args = p.parse_args(argv)

    if args.cmd == "run":
        classes = () if args.classes == "all" else tuple(int(c) for c in args.classes.split(","))
        line = [float(v) for v in args.line.split(",")]
        cfg = RunConfig(
            clips=args.clips,
            fps=args.fps,
            out_video=None if args.no_draw else args.out_video,
            out_events=args.out_events,
            out_summary=args.out_summary,
            draw=not args.no_draw,
            detector=DetectorConfig(weights=args.model, imgsz=args.imgsz, conf=args.conf,
                                    iou=args.iou, classes=classes,
                                    slice_size=args.slice, slice_overlap=args.slice_overlap,
                                    slice_imgsz=args.slice_imgsz,
                                    slice_full_frame=not args.no_full_frame,
                                    slice_contain=args.slice_contain,
                                    slice_border=args.slice_border),
            tracker=TrackerConfig(gmc_method=args.gmc, track_buffer=args.track_buffer),
            line=LineConfig(p1=(line[0], line[1]), p2=(line[2], line[3]),
                            direction=args.direction, hysteresis=args.hysteresis,
                            min_track_age=args.min_track_age,
                            min_box_height=args.min_box_height, anchor=args.anchor),
            recovery=RecoveryConfig(enabled=not args.no_recovery),
            cuts=CutConfig(enabled=not args.no_cuts),
        )
        cfg.width, cfg.height = args.width, args.height
        cfg.max_seconds = args.max_seconds
        cfg.line_follow_camera = args.line_follow_camera
        from .pipeline import run
        summary = run(cfg, log=lambda m: print(m, flush=True))
        print("\nTOTAL COUNT: %d" % summary["total_count"])
        for c in summary["clips"]:
            print("  %-28s %4d  (%.1fs, %d ids, %d recoveries)" %
                  (c["name"], c["count"], c["seconds_covered"], c["unique_identities"], c["recoveries"]))
        print("\nsummary -> %s" % args.out_summary)
        return 0

    if args.cmd == "eval":
        from .evaluate import evaluate
        evaluate(args.summary, args.truth)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(run_cli())
