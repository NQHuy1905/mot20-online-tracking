# Night / low-light handling for MOT20 person detection

2026-12-07. Own measurements on MOT20 train + 3 web searches (summaries only, pages not read).

## Verdict

1. **Do not brighten frames before detection.** Tested, no AP gain.
2. **Put night-like images into training.** The gap is a training-data gap: CrowdHuman has almost none.
3. **Expect a small gain.** Occlusion, not darkness, causes most misses.

## Is darkness a problem?

Mean frame brightness: 01 115, 02 117, 03 75 (41-121), 05 58 (42-77). CrowdHuman train (3000 sampled): median 113;
8.3% darker than 75, 2.8% darker than 58.

Miss rate at conf 0.1, clearly visible people (visibility >= 0.6), 03+05, every 10th frame:

| Box mean grey | Share | CrowdHuman-only (20 ep) | MOT20 held-out fold |
|---|---|---|---|
| < 40 | 21.9% | 8.65 | 3.37 |
| 40-60 | 44.5% | 3.54 | 2.24 |
| 60-90 | 25.6% | 3.49 | 2.05 |

| Box contrast (std) | n | CrowdHuman-only | MOT20 fold |
|---|---|---|---|
| < 15 | 3,807 | 17.73 | 7.25 |
| 15-25 | 17,891 | 4.38 | 2.40 |
| 25-40 | 17,219 | 2.86 | 1.74 |

- Darkness / low contrast raises misses ~2.5-6x for the model that never saw night scenes.
- Training on the sister night sequence removes most of it.
- Size of the prize: bringing very dark people to the medium-dark miss rate adds ~1 point of recall on visible
  night people. Occlusion (visibility < 0.3) is 72% of all misses (earlier analysis).
- Correlational: dark boxes may also differ in position and background.

## Test: enhance the frame before detection (every 20th frame of 03+05)

| Model | Input | AP50 | AP50-95 | P@0.1 | R@0.1 | Recall, dark visible |
|---|---|---|---|---|---|---|
| CrowdHuman | original | 89.70 | 51.98 | 94.63 | 84.47 | 91.54 |
| | gamma 0.67 | 89.69 | 51.54 | 94.85 | 84.20 | 91.92 |
| | gamma 0.5 | 88.78 | 50.91 | 94.97 | 83.36 | 91.50 |
| | CLAHE | 89.65 | 52.06 | 93.68 | 85.34 | 92.36 |
| MOT20 fold | original | 91.37 | 53.29 | 84.99 | 90.71 | 96.82 |
| | gamma 0.67 | 90.62 | 53.17 | 88.67 | 89.38 | 96.12 |
| | gamma 0.5 | 88.76 | 51.94 | 90.83 | 87.16 | 94.56 |
| | CLAHE | 91.63 | 52.74 | 77.83 | 91.70 | 96.70 |

Precision/recall moves at conf 0.1 are mostly score shifts; AP shows no real gain.
Learned enhancers (Zero-DCE etc.) not tested; [one study](https://peerj.com/articles/cs-2799) uses them before
YOLOv7, others argue [separate enhancement mismatches the detector](https://arxiv.org/html/2503.13883v2).

## Options

| Option | Evidence | Cost | Call |
|---|---|---|---|
| A. Train on CrowdHuman + MOT20 folds | Measured: dark miss 8.65 -> 3.37 with night footage | 4 trainings | **do** if deployment looks like MOT20 |
| B. Low-light augmentation on CrowdHuman (random gamma darkening, noise, blur, JPEG), short fine-tune from current best | Untested here. Current training only has `hsv_v=0.4`; albumentations not installed | ~1-3 h | **do** for unseen night scenes; clean test on 03/05 |
| C. Night datasets ([NightOwls](https://intelligent-earth.ox.ac.uk/node/3987701), [EuroCity Persons](https://arxiv.org/pdf/1805.07193)) | Night pedestrians, but street/driving viewpoint, not elevated crowd; access terms to check | high | later |
| D. Generative day-to-night ([Contrastive-SDXL](https://arxiv.org/abs/2605.16406), authors claim 6-7% lower miss rate) | Preprint, not verified | high | skip |
| E. Low-light detector architectures | Benchmarks differ from this task | high | skip |

## Limits

- Brightening test: 2 classical methods, one input size, sampled frames.
- Option A is optimistic: each fold trains on the same plaza.
- ReID appearance quality at night not measured; may matter more for ID switches than detection does.

## Reproduce

`python scripts/probe-night-enhancement.py` (`--every`, `--crowdhuman`).

## Unresolved questions

- Will deployment scenes be this lit plaza or darker?
