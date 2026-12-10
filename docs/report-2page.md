# Online multi-object tracking on MOT20: detection, ReID and TrackTrack

Short report (main text, target at most 2 A4 pages). Every experiment: [full report](mot20-detection-and-reid-report.md). Commands: [README](../README.md).

## 1. Task and data

**Task**: multi-object tracking on MOT20, **online** (each frame uses only earlier frames, no offline post-processing). Main metric HOTA; also IDF1, MOTA and ID switches (IDSW).

**Data** ([MOT20](https://motchallenge.net/data/MOT20/), [Kaggle copy](https://www.kaggle.com/datasets/ismailelbouknify/mot-20)): only 4 train sequences have labels. The 4 test sequences (04, 06, 07, 08) have no public labels, so every score here is on train.

| Seq | Scene | Frames | People/frame | Median visibility | Brightness |
|---|---|---|---|---|---|
| 01 | indoor hall | 429 | 46 | 0.44 | 115 |
| 02 | indoor hall | 2782 | 56 | 0.35 | 115 |
| 03 | night plaza | 2405 | 130 | 0.69 | 75 |
| 05 | night plaza | 3315 | 195 | 0.52 | 58 |

Findings that shaped the design: (a) only **2 scenes**, so no split measures performance on a new scene; (b) very unbalanced: sequence 05 holds 57% of the labelled boxes; (c) adjacent frames are near-duplicates, so a random frame split would leak: **split by sequence**; (d) crowding and occlusion dominate: 66% of missed people are under 30% visible.

## 2. Models chosen and why

| Part | Choice | Why (measured) |
|---|---|---|
| Detector | YOLO26x fine-tuned on MOT20 | COCO weights: AP50 62.86 (misses most people in crowds); fine-tuned: 90.26 |
| Tracker | TrackTrack (Ultralytics) | Same fine-tuned detector and ReID: HOTA +4.2, IDF1 +5.8 over Deep OC-SORT, ID switches 4801 down to 2477 |
| ReID | YOLO26m-reid fine-tuned, 448 input, occlusion crops | Pretrained ReID beats last position only after gaps of 30+ frames (66.8% vs 54.5% correct) and is still wrong about a third of the time; fine-tuning on MOT20 adds +0.8 HOTA |
| Extras | ReID features for low-score boxes (matching only); `track_buffer` 60; `reid_weight` 0.6 | Each change measured alone; kept only if HOTA/IDF1 rose without a large rise in IDSW |

The starting point was BoT-SORT + YOLO11x COCO. `reid_weight` 0.6 was chosen over 0.7 on purpose: 0.7 gives higher HOTA (63.95) but 112 more ID switches (2193 vs 2089); see step 27 of the full report.

## 3. Measurement

- **Leave-one-sequence-out**: 4 folds; each trains detector and ReID on 3 sequences and predicts only the 4th. COMBINED pools the 4 outputs, so every frame is scored by a model that never saw its sequence.
- Scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval) (HOTA, CLEAR, Identity), pedestrian class, train labels.
- Table values are **live runs** (detector + tracker frame by frame) on 4 folds. Setting searches replayed cached boxes, but each adopted setting was re-run live and matched to the second decimal.
- Independent re-run with the PoC notebook (`notebooks/poc-mot20-tracking.ipynb`, MOT20-01, 2026-12-10): HOTA 70.88, IDF1 84.17, 54 ID switches, identical to the recorded run.
- Hardware: Intel Xeon Silver 4310 (48 threads), 188 GB RAM, NVIDIA RTX A5000 24 GB, shared host under heavy load.

## 4. Results

| Setup (4 folds, live) | HOTA | IDF1 | MOTA | IDSW |
|---|---|---|---|---|
| BoT-SORT + ReID + GMC, YOLO11x COCO | 29.09 | 38.92 | - | 2153 |
| TrackTrack, fine-tuned YOLO26x, no ReID | 62.18 | 77.19 | - | 2524 |
| + fine-tuned ReID | 62.95 | 78.68 | - | 2302 |
| + ReID for low-score boxes + occlusion ReID | 63.59 | 79.68 | - | 2081 |
| **+ buffer 60, ReID weight 0.6 (final)** | **63.58** | **80.01** | **81.99** | **2089** |

Per sequence (final): 01 HOTA 70.88; 02 57.24; 03 66.21; 05 63.29. Sequence 02 is weakest (heavy occlusion, median visibility 0.35, 494 ID switches).

Speed: 0.55 to 0.58 s per frame on MOT20-01 (about 1.7 to 1.8 frames/s, two runs) on a heavily loaded shared host, including detector, ReID and tracker. **Not real-time**; no number is claimed for other hardware.

## 5. Failure analysis (figures in [images](images/))

Two kinds of picture per sequence: (a) the **20 lowest-F1 detector frames** (green found, red missed, yellow false positive): `images/worst-frames-detector-MOT20-0x.jpg`; (b) the **person whose ID changes most** with the final tracker: frames around each change `images/failure-MOT20-0x-frames.jpg` and ID timeline `images/failure-MOT20-0x-timeline.png`. On sequence 05 the four worst cases are people only 17-37% visible with boxes overlapping a neighbour.

- **Score is lost to identity, not detection**: fixing every ID switch with ground truth would give HOTA 69.70 (+6.1); fixing only hidden people: 67.96.
- 13.7% of ground-truth boxes are missed; the miss rate is 65% below 0.1 visibility. 30% of misses have no detector box at all.
- Where ReID must choose between boxes it picks the right one only 47% of the time (hidden people carry almost no identity signal).
- Box placement is not the cause (mean matched IoU 0.81).

## 6. Limits

1. **Only 2 scenes**: each fold trains on the other sequence of the same scene, so results are optimistic for a new scene. The one out-of-domain check is a detector trained on CrowdHuman only (AP50 88.84 on MOT20); it does not cover ReID or the tracker.
2. **Settings chosen on the same 4 sequences**: choosing on 3 and scoring the 4th gave only +0.14 HOTA on average, so the tuning gain is small and may not hold.
3. No score on the test set (no public labels); the folds are 4 separate models, with no final model trained on all 4 sequences.
4. Not real-time, and ID switches stay high (2089 for 2215 true people).
5. CrowdHuman is non-commercial (CC BY-NC 4.0).

## 7. Improvements

- **A detector for hidden people in crowds**: the largest remaining lever by the analysis (30% of missed boxes have no detector box). Costs a 4-fold retrain; gain unknown.
- Tried and **not** helpful: ReID trained for hidden people (HOTA 64.00 vs 63.95, not significant), motion prediction (crowd flow, damping, lost-track velocity), lower track-start thresholds, brightening night frames.
- Measure on a truly new scene (for example the test sequences through the MOTChallenge server) before trusting these numbers.

## 8. Where to read more about the experiments

This report gives only the outcome of each choice. For why an experiment was run, why it fell short and what came next:

| Document | Read it for |
|---|---|
| [Full detection and ReID report](mot20-detection-and-reid-report.md) | Experiment trail (steps 1 to 28), dataset study, detector and ReID tables, tracker comparison, setting searches, occlusion study |
| [ReID at ID switches](mot20-reid-at-switches.md) | Why ReID did not keep the ID at each switch; ReID on low-score and recovered boxes |
| [Current failures](mot20-current-failures.md) | Where the final score is lost, probe tables, leave-one-sequence-out check, hidden-person ReID, motion |
| [Experiment commands](mot20-experiment-commands.md) | The command for every experiment (also in the README) |
