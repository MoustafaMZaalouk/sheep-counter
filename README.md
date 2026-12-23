# sheep-counter

Detect, track and count animals crossing a virtual line, from real footage, on a normal
laptop CPU. Built as a working version of the pipeline described in the Ultralytics
sheep-counting post: YOLO detection, BoT-SORT tracking, a virtual counting line, camera
motion compensation, clip-cut handling and ID recovery so each animal is counted once.

![demo](docs/still_2.png)

`docs/demo.mp4` is the annotated run: 40 s of a flock walking a track, 52 animals counted.

## What it does

* **Detect** — any Ultralytics detector. Default `yolo26n.pt`, COCO class `sheep`.
* **Track** — BoT-SORT with `sparseOptFlow` global motion compensation, tuned for dense
  livestock (longer track buffer, higher new-track threshold).
* **Count** — a virtual line. An animal is counted when its anchor point (its feet, by
  default) crosses the line and is clearly past it; hysteresis stops boxes that wobble on
  the line from rattling out extra counts. Each identity counts once.
* **ID recovery** — when an animal is lost in a crowd and the tracker gives it a fresh id,
  the new id is matched back to the old identity by position and size, keeping its
  counted/not-counted state. This is the piece that stops occlusions turning into
  double counts.
* **Clip cuts** — hard cuts are detected from the frame histogram, and separate input
  files are handled the same way: tracker reset, recovery memory cleared, new id
  namespace. Ids are never reused across a cut, and the running total carries over.
* **Camera motion** — `--line-follow-camera` moves the line with the estimated inter-frame
  translation so the gate stays attached to the ground it was drawn on.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_clips.py        # downloads the demo footage (~70 MB)
```

## Run

```bash
python -m sheep_counter run data/raw/SchafeImSchwarzwald.webm \
    --fps 8 --imgsz 1280 \
    --out-video out/demo.mp4 --out-events out/events.csv --out-summary out/summary.json
```

Several clips in one run (cut handling, cumulative count):

```bash
python -m sheep_counter run data/raw/SchafeImSchwarzwald.webm data/raw/Fårflock.webm \
    data/raw/DreibornerHochflächeSchafherde.webm --max-seconds 30 --fps 5 --imgsz 960
```

Panning camera — anchor the line to the ground:

```bash
python -m sheep_counter run data/raw/DreibornerHochflächeSchafherde.webm \
    --line 0.50,0.10,0.50,0.95 --line-follow-camera --fps 5 --imgsz 960
```

Useful flags: `--line x1,y1,x2,y2` (normalised), `--direction both|ltr|rtl`,
`--anchor bottom|center`, `--hysteresis`, `--min-track-age`, `--min-box-height`,
`--gmc sparseOptFlow|orb|ecc|none`, `--no-recovery`, `--no-cuts`, `--classes`.

Outputs: an H.264 video with boxes, ids, trails, the line and a running count; a CSV with
one row per crossing event; a JSON summary with per-clip counts, identities, recoveries
and runtime.

## Footage and licence

The ICAERUS sheep-counting dataset (`https://zenodo.org/records/18889878`, CC BY 4.0,
12 drone videos, 23 GB) is the dataset this was aimed at. Its file CDN refused every
download from this machine with a bot challenge, so it is not used here.

The clips used instead are real footage from Wikimedia Commons, each with its own licence:

| clip | what it shows | licence | author |
|---|---|---|---|
| `SchafeImSchwarzwald.webm` | dense flock walking a track, static camera (main demo) | CC BY-SA 4.0 | see `data/raw/SOURCES.json` |
| `DreibornerHochflächeSchafherde.webm` | flock walking past, panning camera | CC BY 3.0 | see `data/raw/SOURCES.json` |
| `Fårflock.webm` | sparse grazing flock | CC BY 3.0 | see `data/raw/SOURCES.json` |
| `Herding Trial Penning.webm` | sheepdog trial penning, exactly 3 sheep (ground-truth clip) | CC BY-SA 3.0 | Kreuzschnabel (2015), see `data/raw/SOURCES.json` |

`scripts/fetch_clips.py` writes `data/raw/SOURCES.json` with the exact source page,
author and licence URL for each file. The videos are not committed; the script fetches
them. If you redistribute the annotated demo, keep the attribution — the footage is
share-alike, not public domain.

## Measurements

All runs: `yolo26n.pt`, BoT-SORT (`configs/botsort_sheep.yaml`), 1 CPU core, 1280x720
working canvas.

| clip | window | fps | imgsz | count | identities | recoveries | wall |
|---|---|---|---|---|---|---|---|
| Schafe (dense) | 40.3 s (full) | 8 | 1280 | **52** | 94 | 72 | 101 s |
| Schafe | first 30 s | 8 | 1280 | 40 | – | – | – |
| Schafe | first 30 s | 5 | 960 | 27 | 44 | 25 | – |
| Schafe | first 20 s | 8 | 960 | 25 | 40 | 27 | 31 s |
| Schafe, recovery off | first 20 s | 8 | 960 | 26 | 67 | 0 | 31 s |
| Fårflock (sparse, grazing) | 14.2 s | 5 | 960 | 2 | 14 | 7 | – |
| Dreiborner (panning) | 30 s | 5 | 960 | 16 | 28 | 19 | – |
| Dreiborner, fixed line | 40 s | 5 | 960 | 20 | – | – | – |
| Dreiborner, camera-anchored line | 40 s | 5 | 960 | 19 | – | – | – |

Per-frame detections on one hand-picked frame of the dense clip (t = 12 s, 1920x1080
source):

| model | imgsz 960 | imgsz 1280 |
|---|---|---|
| yolo26n | 12 | 20 |
| yolo11n | 13 | 23 |

What these numbers do and do not say:

* **Settings matter more than anything else here.** The same 30 s of the dense clip gives
  40 animals at 8 fps / imgsz 1280 and 27 at 5 fps / imgsz 960. Lower resolution loses the
  distant animals; lower frame rate loses fast ones between samples. Use 1280.
* **ID recovery cuts identity churn, not the count.** On a 20 s window it collapsed 67
  tracker identities to 40 but moved the count by one (26 -> 25). It stops the identity
  explosion; on this clip it did not measurably improve the count itself. Both numbers are
  above rather than a claim that it fixes dense scenes.
* **The camera-anchored line changed the panning clip's count by one** (20 -> 19). The pan
  in this clip is gentle relative to the frame, so this is a small effect, not a
  demonstration that fixed lines fail in general.
* **The dense-flock numbers have no ground truth, and I did not invent one.** That flock is
  70+ animals ranging from ~15 px to ~300 px tall; I could not establish a reliable headcount
  by eye, so the counts above are pipeline output, not verified headcounts. Expect an
  undercount: the far tail of the queue is below reliable detection size at any imgsz that
  still runs on a CPU. The one clip where a headcount *was* establishable is measured in the
  next section.
* Detection counts of 12-23 on a single frame are also not a recall measurement — they
  only show how sharply the result depends on input resolution.

The honest summary: the pipeline runs end to end on real footage and produces a clean
annotated video. On the one clip where I could establish the headcount by hand it counted
2 of 3. On the dense footage its counts are unverified and probably low. Treat it as a
working system, not a production counter.

## Ground truth: a clip where the headcount is known

`data/gt` footage: `Herding Trial Penning.webm` (Wikimedia Commons, CC BY-SA 3.0, author
Kreuzschnabel, 2015; 1280x720, 53.7 s). A sheepdog trial penning run uses a small fixed
group, and in this clip that group is **3 sheep**.

**How the ground truth was established.** I stepped the clip at 0.25 s and counted the
animals by eye. At t = 26 s the three are clearly separated (white-faced, grey-faced and
black-faced, three bodies). The field is empty apart from them for the whole run, so there
is no hidden tail of a flock off frame, and all three walk into the pen by t = 44 s. The
headcount is 3, counted by eye, not inferred from the pipeline.

**The measurement.** Window 24-48 s: the part where the three walk past a fixed vertical
line at x = 0.20 and on into the pen. Three animals cross that line by eye.

| clip | window | fps | imgsz | true crossings | pipeline | error | identities | recoveries |
|---|---|---|---|---|---|---|---|---|
| Herding Trial Penning | 24-48 s | 6 | 960 | **3** | **2** | **-1 (-33%)** | 4 | 1 |
| Herding Trial Penning | 24-48 s | 8 | 1280 | **3** | **2** | **-1 (-33%)** | 4 | 1 |

Same result at both settings. Reproduce:

```bash
ffmpeg -ss 24 -t 24 -i data/gt/penning1.webm -an -c:v libx264 -crf 20 data/gt/p1_24_48.mp4
python -m sheep_counter run data/gt/p1_24_48.mp4 --fps 8 --imgsz 1280 \
    --line 0.20,0.10,0.20,0.70 --direction rtl --out-video out/p1_gt.mp4
```

**Where the miss happens.** `docs/gt_miss.jpg` is the frame (`docs/gt_demo.mp4` is the whole
annotated run). At 9.5 s all three sheep are visible next
to the line: two carry tracked ids, the third is boxed but never registers a crossing. The
three walk shoulder to shoulder into the pen, so the missed animal's box overlaps the other
two for most of the crossing. The two that count do so at 7.8 s and 12.2 s.

**Caveat on this number.** The clip is handheld and the camera pans while the sheep cross,
so a line fixed in the frame is only stable for the few seconds that matter. Running the
same window with `--line-follow-camera` and the line placed on the pen gate returned 0
crossings: the camera-anchored path is the weaker half of the pipeline on this footage, not
the detector. Read the -1 as "one of three animals was missed at the line", not as a
general accuracy figure.

**Why the dense clip has no hand count.** I tried to hand-count the dense flock in short
windows so the same clip could carry a real error figure. It does not work, and I would
rather say so than publish a number I cannot defend:

* The animals walk two and three abreast with bodies overlapping, so in a 0.1 s filmstrip a
  single crossing often cannot be assigned to one animal.
* They move toward the camera as well as across the line, so an animal can leave the frame
  without ever crossing it, which makes edge accounting unreliable.
* Counting the same 2 s window twice gave totals that differed by one or two animals. At
  1-2 animals per second that is a 30-50% error bar, wider than the error the measurement
  is supposed to detect, so a table built on it would look precise and mean nothing.

The windows I tried: 2-4, 8-10, 14-16, 20-22, 26-28, 32-34 s at a line at x = 0.42
(narrow band, 0.1 s steps) and 4-9, 12-17, 20-25, 28-33 s at x = 0.85 (0.25 s steps). All
of them were too dense to count with confidence, so none are reported. What the dense clip
has instead is the settings comparison above and the note that its counts are unverified.

**What I could not get.** The ICAERUS/INRAE dataset on Zenodo ships per-video animal counts
and is the right basis for a real accuracy figure, but its CDN refused every download from
this machine (HTTP 403, bot challenge), so no annotated-count dataset was usable here.
The dense-flock counts stay unverified for that reason.

## Limits

* COCO has `sheep` but no `goat` or `cattle`; other species need a fine-tuned detector.
  `--classes all` exists but counts everything the model knows.
* No appearance re-ID model. Recovery is geometric (distance + box size), so in a tight
  crowd it can still merge two animals or split one.
* The line is placed by hand. There is no auto-calibration to a gate or chute.
* Camera following is translation only: a zooming camera would need scale in the estimate.
* Everything runs on CPU. A 40 s clip takes about 100 s at 8 fps / imgsz 1280.

## Layout

```
sheep_counter/
  detector.py   YOLO wrapper
  tracker.py    BoT-SORT + GMC wrapper, resettable at cuts
  counter.py    identities, ID recovery, line-crossing events
  line.py       line geometry, side test, hysteresis, camera-following
  camera.py     inter-frame translation estimate
  cuts.py       scene-cut detection
  render.py     boxes, ids, trails, HUD, crossing flashes
  pipeline.py   the loop: clips -> video + CSV + summary
  cli.py        command line
scripts/
  fetch_clips.py  download the demo footage and licences
  strip.py        filmstrip of a window, for counting by hand
```

Code: MIT (see `LICENSE`). Footage: the CC licences above.
