"""Make a filmstrip of a window of a clip with the counting line drawn, for manual counting."""
import argparse
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=12.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--line-x", type=float, default=0.42)
    ap.add_argument("--line-y", type=float, default=None,
                    help="if set, draw a horizontal line at this normalised y instead")
    ap.add_argument("--crop", default="0,0,1,1", help="x1,y1,x2,y2 normalised crop")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--tile-w", type=int, default=320)
    ap.add_argument("--out", default="preview/strip.jpg")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cx1, cy1, cx2, cy2 = [float(v) for v in a.crop.split(",")]

    tiles = []
    t = a.start
    while t < a.end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        x1, y1 = int(cx1 * w), int(cy1 * h)
        x2, y2 = int(cx2 * w), int(cy2 * h)
        f = frame[y1:y2, x1:x2].copy()
        lx = int(a.line_x * w) - x1
        if a.line_y is not None:
            ly = int(a.line_y * h) - y1
            cv2.line(f, (0, ly), (f.shape[1], ly), (0, 0, 255), 3)
        else:
            cv2.line(f, (lx, 0), (lx, f.shape[0]), (0, 0, 255), 3)
        cv2.putText(f, "%.1fs" % t, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(f, "%.1fs" % t, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        scale = a.tile_w / f.shape[1]
        f = cv2.resize(f, (a.tile_w, int(f.shape[0] * scale)))
        tiles.append(f)
        t += a.step
    cap.release()

    th = tiles[0].shape[0]
    rows = int(np.ceil(len(tiles) / a.cols))
    sheet = np.zeros((rows * th, a.cols * a.tile_w, 3), dtype=np.uint8)
    for i, tl in enumerate(tiles):
        r, c = divmod(i, a.cols)
        sheet[r * th:(r + 1) * th, c * a.tile_w:(c + 1) * a.tile_w] = tl
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("wrote", a.out, sheet.shape)


if __name__ == "__main__":
    main()
