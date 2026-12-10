# MOT20: worst frames and weak points of the fine-tuned detector

2026-12-07. Fine-tuned yolo26x, each seq predicted by its held-out fold. Conf 0.25, IoU 0.5, distractors ignored.

## Summary

1. **NMS IoU 0.5 merges overlapping people.** Free fix: 0.7 gives AP50 90.3 -> 93.5 (sampled frames).
2. **Occlusion is the main limit.** Visibility < 0.3 = 25% of people, 72% of misses. Recall at visibility >= 0.3 is ~95%.
3. **MOT20-03 has a precision problem**, others a recall problem.
4. Weakness is systematic: worst frames score only ~5 F1 points below average, with the same cause mix.

## Outputs

`eval/detector/worst-frames/`: `worst-frames.csv` (80 frames), `<seq>/rankNN-frameXXXXXX.jpg`, `<seq>-sheet.jpg`,
`breakdown.json`. Green = found, red = missed, yellow = false positive.

Worst = lowest per-frame F1; picks at least 50 frames apart (5 for MOT20-01, which is short).

## Per sequence (all frames)

| Seq | P | R | F1 all / worst 20 | Top miss cause | Top false-positive cause | Miss rate, overlap >= 0.5 | Mean IoU of found |
|---|---|---|---|---|---|---|---|
| 01 | 93.7 | 84.7 | 89.0 / 84.5 | one box for two 35% | badly placed 61% | 37.0 | 0.854 |
| 02 | 91.5 | 79.8 | 85.3 / 77.7 | one box for two 42% | no annotation 65% | 47.4 | 0.834 |
| 03 | 87.5 | 90.7 | 89.1 / 84.0 | below threshold 36% | no annotation 59% | 38.5 | 0.792 |
| 05 | 92.3 | 88.1 | 90.1 / 86.1 | below threshold 44% | badly placed 66% | 34.9 | 0.810 |

Combined misses (140,266): below threshold 38%, one box for two 32%, box too loose (IoU 0.3-0.5) 21%,
nothing detected 10%.

Combined false positives (101,000): badly placed on a person 51%, no annotation 41%, duplicate 8%, non-person 1%.

## Miss rate by attribute (combined)

| Attribute | Bin | Share of people | Miss rate | Share of misses |
|---|---|---|---|---|
| visibility | < 0.1 | 7.8 | 60.6 | 38.1 |
| | 0.1-0.3 | 17.0 | 24.3 | 33.5 |
| | 0.3-0.6 | 30.3 | 7.0 | 17.1 |
| | >= 0.6 | 44.9 | 3.1 | 11.3 |
| overlap with neighbour (IoU) | < 0.3 | 54.5 | 5.3 | 23.3 |
| | 0.3-0.5 | 32.1 | 13.4 | 34.8 |
| | >= 0.5 | 13.5 | 38.5 | 41.9 |
| height at network input | < 40 px | 2.1 | 49.8 | 8.6 |
| | 40-80 | 9.0 | 26.8 | 19.4 |
| | >= 80 | 88.9 | 10.0 | 72.0 |
| cut by image edge | yes | 3.5 | 9.5 | 2.7 |

Not weak points: image edges, large people.

## What the images show

- **02 (and 01):** misses pile up in the mid-distance crowd and around the information kiosk, where ground truth
  marks people who are almost entirely hidden.
- **02:** some false positives sit on the kiosk sign and café umbrella. 76% of its "no annotation" false positives
  fall in 20 small image cells (01: 98%) = specific spots in the scene.
- **03:** false positives cluster in the far top-right: on the pillar, in foliage, but also on visible people with no
  annotation. Share of each not measured.
- **05:** dark, densest; misses concentrate in the packed upper right.
- Hypothesis (untested): boxes on blank occluders come from training on boxes drawn for fully hidden people.

## Inference-setting test (every 25th frame, 360 frames, no retraining)

| Setting | AP50 | AP50-95 | P / R / F1 @0.25 | F1@0.4 | Miss rate, overlap >= 0.5 |
|---|---|---|---|---|---|
| current: NMS 0.5, 1280 | 90.30 | 54.08 | 90.85 / 87.77 / 89.28 | 89.60 | 38.4 |
| NMS 0.6 | 92.87 | 55.71 | 89.84 / 90.30 / 90.07 | 90.59 | 27.0 |
| **NMS 0.7** | **93.49** | **56.21** | 88.92 / 90.96 / 89.93 | **90.69** | 23.5 |
| NMS-free head (`nms=False`) | 92.75 | 55.45 | 88.22 / 89.74 / 88.97 | 89.54 | 24.9 |
| NMS 0.5, 1600 | 89.40 | 52.88 | 90.15 / 87.28 / 88.69 | 89.23 | 39.5 |

Note: Ultralytics 8.4.229 default `nms=None` uses the NMS head (`engine/predictor.py:581`), not YOLO26's NMS-free
head, with IoU 0.5. The tracking baseline also ran with this default.

## Recommendations, in order

| Priority | Action | Cost | Evidence |
|---|---|---|---|
| 1 | NMS IoU 0.6-0.7; check effect on HOTA / ID switches, more boxes can mean more duplicate tracks | none | measured on detection only |
| 2 | Tracker: keep a low second-stage threshold (0.1) to use below-threshold boxes; re-tune high / new thresholds | tracking runs | 38% of misses |
| 3 | Tracker: offline gap interpolation for hidden people (not usable if tracking must be online) | small script | 72% of misses are occluded |
| 4 | Add CrowdHuman to training (ByteTrack does for MOT20) | 4 retrains, download | not tested here |
| 5 | MOT20-03 false positives: label audit, then try dropping visibility < 0.1 boxes from training | audit, then retrain | hypothesis; may cost recall |

Skip: larger inference size (tested, no gain at this training size); switching to the NMS-free head.

## Limits

- NMS value was compared on the reported sequences, so choosing 0.7 from this table is tuning on them.
- AP50-95 / loose boxes partly reflect annotation style, especially MOT20-03.
- Each fold trained on the sister scene; new scenes may fail differently.

## Reproduce

```bash
python scripts/analyze-worst-frames.py            # --conf, --top, --dets
python scripts/probe-inference-settings.py        # --every
```

## Sources

- [ByteTrack repo](https://github.com/foundationvision/bytetrack): MOT20 detector trained with CrowdHuman.
- [CrowdHuman paper](https://arxiv.org/pdf/1805.00123): crowd detection is sensitive to the NMS threshold.
- [NMS by Representative Region](https://arxiv.org/pdf/2003.12729): visible-region NMS, needs a model change.
- Search summaries only; pages not read in full.

## Unresolved questions

- Does tracking need to be online? Decides recommendation 3.
- What share of MOT20-03 "no annotation" boxes are real people?
