# ReID at ID switches, and ReID on low-score / recovered boxes

2026-12-08. Best tracker: TrackTrack defaults + fine-tuned detector and ReID, MOT20 train, held-out folds. Online only.
Companion to [the main report](mot20-detection-and-reid-report.md).

## Why ReID did not keep the ID

`scripts/analyze-reid-at-switches.py`, output `eval/failures/reid-at-switches.txt`. For the old ID at the switch
frame, first matching cause; control = sampled frames where the ID was kept.

| Cause | All switches (2302) | Trading (512) | Control (19332) |
|---|---|---|---|
| ReID prefers the right box, old ID still did not get it | 25.9% | 27.1% | (77.1%, kept) |
| old track already dropped | 23.1% | 6.6% | 0.1% |
| ReID prefers a wrong box | 21.9% | 27.0% | 1.1% |
| person's box has no ReID feature: score under 0.6 | 17.1% | 30.7% | 4.5% |
| pair blocked (IoU <= 0.1) | 6.4% | 1.0% | 0% |
| no competing box, or no box on the person | 4.8% | 6.6% | 16.6% |
| person's box has no ReID feature: only a recovered box | 0.8% | 1.0% | 0.6% |

- Where ReID had to choose (1101 switches) the right box was closest in 54%; in control frames 99%. Switches are by
  selection the failed cases.
- With a clean memory (mean of the person's earlier boxes at least half visible; needs ground truth) 72% instead of
  57% on the same cases: part of the failure is a polluted track memory.
- Of 596 "right but not matched": 493 lost to another pairing, 103 had total cost over `match_thresh`.

**Correction:** a first version said 23% of switches had only a recovered box without a feature (40% with no
feature at all). It picked whichever box overlapped the person most, often a recovered near-copy of a normal box.
Recovered boxes have median IoU 0.94 with a normal box.

## Test: give those boxes a ReID feature

`scripts/reid_extra_boxes.py`, `scripts/search-reid-extra.py` (56 replays; output
`eval/tuning/reid-extra-report.txt`). Recovered-box features were computed on GPU; re-embedded normal boxes match the
cache (cosine 1.000000).

| Change (default settings) | HOTA | AssA | IDF1 | ID sw |
|---|---|---|---|---|
| none | 62.95 | 59.97 | 78.68 | 2302 |
| low-score boxes, matching only | **63.24** | 60.54 | 79.10 | 2118 |
| low-score boxes, also update memory | 63.15 | 60.33 | 79.03 | 2090 |
| recovered boxes, matching only | 62.22 | 59.10 | 77.63 | 2398 |
| both, matching only | 62.43 | 59.54 | 78.05 | 2240 |

| Leave-one-sequence-out over penalties and ReID weight | HOTA | IDF1 | ID sw |
|---|---|---|---|
| no extra features | 62.80 | 78.49 | 2241 |
| low-score boxes | 63.09 | 78.92 | 2173 |
| recovered boxes | 62.12 | 77.54 | 2476 |
| both | 62.12 | 77.54 | 2282 |

Low-score features, per sequence, HOTA / IDF1 / switches, default -> with:

| 01 | 02 | 03 | 05 |
|---|---|---|---|
| 69.89/82.97/50 -> 69.10/81.60/51 | 57.19/67.46/504 -> 57.69/67.82/497 | 66.28/87.09/496 -> 66.24/87.14/466 | 62.18/76.97/1252 -> 62.62/77.64/1104 |

- Low-score boxes (12% of boxes): small gain, 184 fewer switches; helps 02 and 05, hurts 01.
- Recovered boxes: worse. Likely: as near-copies with appearance they now compete with the real box; not tested.

## Live run

2026-12-09, `ft-tracktrack-reid-ft-lowfeat`, configs `configs/reid-folds/tracktrack-reid-low-MOT20-0x.yaml`:
HOTA 63.24, DetA 66.23, AssA 60.54, MOTA 82.11, IDF1 79.10, 2118 switches, 3170 IDs. Track files are identical to
the replay, line for line. Run time not compared: the shared host's load differed between runs.
Recovered-box features remain replay only.

## ReID retrained for occlusion

2026-12-09. `train-reid.py --occluded`: crops 10-40% visible added (up to 20 per person), another person pasted over
half of the visible crops. Same folds, schedule and last-epoch checkpoint.

Matching test, right person picked among confusable candidates (`eval/reid-discrimination-occ/summary.txt`):

| Case | before | occlusion-trained |
|---|---|---|
| lower visibility of the two views < 0.3 | 82.6 | 86.2 |
| 0.3-0.7 | 96.8 | 96.9 |
| > 0.7 | 98.2 | 98.0 |
| 15 / 30 / 60 frames apart | 92.4 / 87.7 / 82.7 | 94.0 / 89.8 / 84.8 |

Full tracking, `ft-tracktrack-reid-occ-lowfeat` (configs `configs/reid-folds/tracktrack-reid-occ-b30w5-MOT20-0x.yaml`),
against `ft-tracktrack-reid-ft-lowfeat`:

| Seq | HOTA | IDF1 | ID sw |
|---|---|---|---|
| 01 | 69.10 -> 69.53 | 81.60 -> 82.32 | 51 -> 54 |
| 02 | 57.69 -> 57.71 | 67.82 -> 67.68 | 497 -> 479 |
| 03 | 66.24 -> 66.17 | 87.14 -> 86.96 | 466 -> 463 |
| 05 | 62.62 -> 63.27 | 77.64 -> 78.76 | 1104 -> 1085 |
| all | 63.24 -> 63.59 | 79.10 -> 79.68 | 2118 -> 2081 |

- Most of the combined gain is 05, which has 57% of the ground-truth boxes. 02 and 03 are flat.
- Not measured: seed-to-seed variation, each change on its own, the switch-cause table with the new model.

## What next

- Adopted: ReID for low-score boxes (matching only) and the occlusion-trained model, default settings. Online.
