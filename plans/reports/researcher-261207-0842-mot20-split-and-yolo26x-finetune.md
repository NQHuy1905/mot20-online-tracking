# MOT20: data split + yolo26x fine-tune + detector-only comparison

Date: 2026-12-07. Sources: own data stats (gt.txt, first frames), local ultralytics clone v8.4.229. No web search (all answers derivable locally).

## TL;DR
- Split by **sequence**, never by frame (25 fps -> adjacent frames near-identical).
- 4 train seqs = only **2 scenes** (01+02 indoor hall, 03+05 night plaza). Any seq split is "same scene, other camera/time" -> eval is optimistic vs real test (04/06/07/08). Say so in every result.
- Recommended: **train {02, 05}, held-out {01, 03}**, + small temporal val block from train seqs for monitoring only.
- Compare base vs fine-tuned **detector-only on {01, 03}** using TrackEval with fake unique IDs (DetA/DetRe/DetPr/MODA). Then, same split, add ReID.

## Data facts (train, pedestrian class 1, flag=1)

| Seq | Scene | Frames | Boxes (share) | GT IDs | Boxes/frame mean (max) | Box h median / p10 |
|---|---|---|---|---|---|---|
| 01 | indoor hall | 429 | 19,870 (2%) | 74 | 46 (55) | 175 / 112 px |
| 02 | indoor hall (zoomed view) | 2782 | 154,742 (14%) | 270 | 56 (97) | 175 / 127 px |
| 03 | night plaza, sparse-mid | 2405 | 313,658 (28%) | 702 | 130 (199) | 97 / 61 px |
| 05 | night plaza, very dense | 3315 | 646,344 (57%) | 1169 | 195 (220) | 149 / 106 px |

- 05 alone = 57% of boxes; 01 = 2% (too small to be a reliable eval alone).
- Other gt classes: 7 static person (flag=0, 90k boxes in 05), 6, 11, 13. TrackEval ignores detections matched to distractors; unlabeled static persons would teach "person = background" -> label class 7 as person too (eval-neutral, cleaner supervision). Skip 6/11/13.
- test/ has no gt -> unusable for scoring.

## Split options

| Option | Train | Held-out eval | Verdict |
|---|---|---|---|
| **A (recommended)** | 02, 05 | 01, 03 | One held-out per scene; train keeps densest seq + biggest indoor; eval = 2834 frames / 30% boxes. Within-scene generalisation only. |
| B scene-out | 01, 02 | 03, 05 | Honest domain-shift test but trains with zero outdoor data -> useless detector; use only as a stress test. |
| C leave-one-seq-out | 3 of 4 (x4 folds) | 1 each | Best statistics, 4 trainings of yolo26x. Do only if time allows. |
| D random frames | - | - | Reject: leakage, inflated numbers. |

Why not hold out 02 instead of 01: leaves 429 indoor frames for training. Why 01 is weak: 74 IDs, 2% boxes -> report 01 and 03 separately and pooled, don't trust 01 alone.

### Monitoring val (not for selection or reporting)
Last 10% of each train seq (02: frames 2505-2782, 05: 2984-3315), purge 50 frames before the block from train. Use for loss curves only. Use **fixed epoch count + last.pt**; picking best.pt on held-out = test leakage.

### Train subsampling
Stride 3 (25 -> ~8 fps): ~1.8k train imgs / ~0.25M boxes. Redundant frames add epoch time, little info. Eval always uses all frames.

## YOLO dataset build
- `datasets/mot20_yolo/{images,labels}/{train,val}`; symlink jpgs as `<seq>_<frame>.jpg`.
- Label: class 0 `person` for gt class in {1, 7} (+ class 2 if present); xywh normalised by seqinfo imWidth/imHeight (sizes differ per seq: 1920x1080, 1173x880, 1654x1080).
- Clip boxes to image; drop w/h < 2 px.

## Fine-tune recipe (yolo26x, starting point, unverified timings)
- `yolo26x.pt` is a listed asset (downloads.py:26). x = 59M params, 209 GFLOPs.
- imgsz 1280 (p10 box h in 03 = 61 px -> ~41 px at 1280; 960 would hurt small people). single_cls, epochs ~30, close_mosaic 5, max_det 500 (train/val default 300), fliplr 0.5, flipud 0, lr via `optimizer=auto`.
- GPU: all 8 A5000 are shared (~9-10 GB used by others) -> ~14 GB free each. x@1280 needs small per-GPU batch (4) with DDP over 2-4 low-load GPUs; check `nvidia-smi` first. Time unknown; run 1 epoch to time before committing.
- Overfit risk: ~1.8k highly redundant imgs from 2 cameras. Watch val loss; consider `freeze=10` if it overfits.

## Detector-only comparison protocol
Same held-out {01, 03}, same imgsz 1280, same conf, max_det 1000, class person only, both models.
1. Dump detections per frame in MOT format with **unique id per detection** -> no tracker involved; IDSW/AssA meaningless, ignore them.
2. Score with existing TrackEval pipeline (same distractor handling as final tracking numbers): **DetA, DetRe, DetPr, MODA, CLR_Re, CLR_Pr, MODP**, per seq + pooled.
3. Sweep conf {0.05, 0.1, 0.25, 0.4}: fine-tuned model is calibrated differently; tracker thresholds (`track_high/new_track`) must be re-tuned after, not copied from the base run.
4. Optional: COCO-style AP via pycocotools for threshold-free comparison.
5. Only then re-run BoT-SORT (ReID + GMC) with both detectors on {01, 03}. Existing base-model train results (01: HOTA 45.07, 03: 34.87) are directly reusable for the base column.

Expected: DetA up mostly on 03 (small, dense people). Not a guarantee; same-scene eval flatters fine-tuning.

## Pitfalls
- Never report HOTA on 02/05 for the fine-tuned model (seen in training).
- Don't select epochs/thresholds on held-out and then report on it; thresholds sweep is fine for comparison, but state it.
- Pooled HOTA is not the mean of per-seq HOTA.
- Frame index in labels must stay aligned with 1-based MOT frames when dumping detections.

## Next steps
1. Confirm split A (or choose B/C).
2. Build YOLO dataset + sanity-view a few label overlays.
3. Time 1 epoch of yolo26x@1280, pick GPUs/batch, launch fine-tune in background.
4. Write detector-only dump + eval script; run base now (cheap, ~5 min) while fine-tune trains.
5. Compare; then ReID run.

## Update 2026-12-07: user chose leave-one-sequence-out (supersedes split A)

- 4 folds, each trains on 3 seqs, predicts only the held-out one. Pooling the 4 held-out outputs gives one COMBINED score over all of train, every frame predicted by a model that never saw that seq.
- Every fold has the held-out seq's sister (same scene) in training -> uniform condition, still within-scene.
- Stride: 01 every 2nd frame, others every 5th. Train imgs per fold (holdout 01/02/03/05): 1501 / 1179 / 1247 / 1083. Val = last 10% of train seqs, 50-frame gap, loss curves only.
- Build: `scripts/build-yolo-dataset.py`; train: `scripts/train-fold.py`; detector metrics: `scripts/eval-detector.py` (AP50, AP50-95, P/R/F1 at conf 0.05-0.4, distractor-matched dets ignored). Replaces the fake-ID TrackEval idea above (unique IDs per detection would blow up TrackEval's ID matrices).
- Correction: the earlier tracking baseline used **yolo11x**, so it is NOT the base column for a yolo26x fine-tune. Base yolo26x must be re-run, detector first, tracking later.
- MOT20-03 gt boxes are visibly loose; part of any fine-tune gain there is box-style adaptation (watch AP50 vs AP50-95).

### Augmentation

| Aug | Decision | Reason |
|---|---|---|
| mosaic 1.0, off for last 25% epochs | keep | YOLO26 recipe uses heavy mosaic; CrowdHuman copy-paste paper reports mosaic can hurt crowds via seam-truncated boxes -> close it early |
| scale 0.5, translate 0.1, fliplr 0.5, HSV default | keep | covers person size spread (61-175 px) and day/night |
| mixup | 0 first; one-fold ablation at 0.15 | used by ByteTrack's YOLOX recipe and YOLO26 large-model pretraining; unproven on ~1.2k redundant imgs |
| copy_paste | no | needs polygon labels (default.yaml:131); MOT20 has boxes only |
| flipud, rotation, shear, perspective | no | fixed elevated cameras, upright people |
| occlusion/erasing (PedHunter-style) | not now | needs custom code; scenes already heavily occluded (median visibility 0.35-0.69) |
| visibility filtering of gt | no | eval counts all pedestrians; dropping occluded boxes would cost recall |

Biggest likely lever is not augmentation but more data (ByteTrack adds CrowdHuman for MOT20). Not in scope unless requested.

Sources: [ByteTrack repo](https://github.com/foundationvision/bytetrack), [ByteTrackV2](https://arxiv.org/pdf/2303.15334), [Crowded detection via copy-paste](https://arxiv.org/pdf/2211.12110), [PedHunter](https://arxiv.org/pdf/1909.06826), [YOLO26 training recipe](https://docs.ultralytics.com/guides/yolo26-training-recipe). Search summaries only, pages not read in full.

## Unresolved questions
- Accept within-scene optimism, or want scene-out (B) stress test too?
- Compute budget: OK to use 2-4 shared GPUs for several hours?
- Class 2 (person on vehicle) presence/handling: unverified in this data (not seen in train gt class counts, so likely moot).
- Should class-7 static persons be labeled? Recommended yes; not validated empirically.
