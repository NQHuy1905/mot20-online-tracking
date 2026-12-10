# MOT20 report: detection and ReID/tracking

Living document: add a row to a results table or the change log after each experiment.
Last update: 2026-12-08.

- [Summary](#summary)
- [Experiment trail](#experiment-trail-why-each-one-what-fell-short-what-came-next)
- [Setup](#setup)
- [Dataset](#dataset)
- [Fine-tuning](#fine-tuning)
- [Detection](#detection)
- [ReID and tracking](#reid-and-tracking)
- [Occlusion: research and failure analysis](#occlusion-research-and-failure-analysis)
- [How to reproduce](#how-to-reproduce)
- [Change log](#change-log)

## Summary

| Step | Result |
|---|---|
| Tracking baseline (yolo11x COCO + BoT-SORT + ReID + GMC) | HOTA 29.09, IDF1 38.92, 2153 ID switches |
| Data study and split | 4 labelled sequences from 2 scenes; leave-one-sequence-out |
| Detector baseline (yolo26x COCO) | AP50 62.86: misses most people in crowds |
| Fine-tune on MOT20 (4 folds) | AP50 90.26 on held-out sequences |
| Train on CrowdHuman only | AP50 88.84 (20 epochs); 30 more epochs: 87.74 |
| Error, night and occlusion studies | Occlusion and crowding dominate misses; brightening frames does not help |
| Tracker comparison with the fine-tuned detector | TrackTrack without ReID: HOTA 62.18, IDF1 77.19, 2524 ID switches |
| Fine-tune ReID on MOT20 (4 folds) | TrackTrack + fine-tuned ReID, HOTA 62.95, IDF1 78.68, 2302 ID switches |
| Tune TrackTrack settings (3 tests, then 245 trials) | 3 tests: ReID weight 0.7, HOTA 63.37, IDF1 79.61, gain mostly on 05; 245 trials: best on all four HOTA 63.53, leave-one-sequence-out HOTA 63.00 (2454 switches): no real gain over defaults; rematch of lost IDs without box overlap (72 trials): leave-one-sequence-out HOTA 62.98, no gain |
| Occlusion cost and gap filling | 66% of misses and of ID switches involve visibility < 0.3; offline gap filling: HOTA 63.82, 1680 switches |
| ReID for low-score boxes, then retrained for occlusion (live, 4 folds) | HOTA 63.24 -> 63.59, IDF1 79.10 -> 79.68, 2118 -> 2081 switches; held-out 63.09 for the first; gain on 01 and 05, flat on 02 and 03; both adopted |
| Buffer 60 + ReID weight 0.7 (live) | HOTA 63.95, IDF1 80.71, 2193 switches (+5%), MOTA -0.38; weight 0.6 adopted instead (live HOTA 63.58, IDF1 80.01, 2089 switches), reasons in step 27 |
| ReID trained for hidden people; motion for hidden people | ReID: HOTA 64.00, IDF1 80.78, 2205 switches; motion (crowd flow, damping, lost-track velocity, ReID weight by time lost): none beats the adopted pipeline; nothing adopted (step 28) |

## Experiment trail: why each one, what fell short, what came next

In the order of the reasoning. **Measured** = shown by a result here. **Likely** = explanation not tested.

### Detection

**1. Baseline tracker (yolo11x COCO + BoT-SORT + ReID + GMC)**
- Why: the method set in the task brief; the reference point.
- Result: HOTA 29.09, DetA 26.43, AssA 32.40.
- Fell short: detection and association both low. Measured on a related COCO model (yolo26x): recall 48% at
  conf 0.1, so many people never reach the tracker.
- Next: fix the detector before touching ReID. Test has no ground truth, so split train by sequence
  (leave-one-sequence-out).

**2. yolo26x COCO, detector only**
- Why: a "before" number for fine-tuning, without tracker effects.
- Result: AP50 62.86; precision 90%, recall 48% at conf 0.1.
- Fell short: recall. Measured: on 05 recall drops 50.7 -> 18.6 between conf 0.05 and 0.25. Likely: COCO has
  little that looks like these dense, elevated views.
- Next: fine-tune on MOT20.

**3. Fine-tune yolo26x on MOT20 (4 folds)**
- Why: the model had never seen this kind of scene.
- Result: AP50 90.26 on held-out sequences.
- Left over: misses and some false positives; cause unknown.
- Next: look at the worst frames.

**4. Worst-frame and error analysis**
- Why: find what to improve instead of guessing.
- Result (measured): visibility < 0.3 is 25% of people but 72% of misses; overlapped people are missed far
  more; NMS IoU 0.5 merges neighbours; 03 has false positives.
- Next: try NMS 0.7; test input size; study night and occlusion.

**5. Input size 1600**
- Why: small people on 03 (p10 height 61 px).
- Result: no gain (AP50 89.40 against 90.30).
- Why it failed: measured: people 80 px or taller at network input are 89% of all people and hold 72% of
  misses, so size is not the main limit.

**6. CrowdHuman only, 20 epochs**
- Why: more scenes and heavy occlusion; MOT20 train has only two scenes.
- Result: AP50 88.84 without any MOT20 data. Beats the MOT20 fine-tune on 01 and 02, loses on 03 and 05.
- Fell short: night sequences. Likely: only 2.8% of CrowdHuman is as dark as MOT20-05.
- Not yet tried: CrowdHuman and MOT20 together (D3).

**7. CrowdHuman +30 epochs**
- Why: losses were still falling at epoch 20.
- Result: CrowdHuman val 0.6618 -> 0.6639; MOT20 AP50 88.84 -> 87.74.
- Why it failed: measured: validation had plateaued. Likely: the extra training fitted CrowdHuman more closely
  and did not transfer. Keep the 20-epoch model.

**8. Night: brighten frames (gamma, CLAHE)**
- Why: dark, low-contrast people were missed more.
- Result: no AP gain.
- Why it failed: measured: training on the other night sequence already removes most of the dark-person misses.
  Likely: brightening adds no information and moves images away from what the model trained on.
- Next: occlusion is the larger problem.

**9. Occlusion study**
- Why: the largest share of misses.
- Result (measured): most missed frames sit in gaps with a detection before and after; 31% of hidden stretches
  last longer than the 30-frame buffer.
- Next: handle it in the tracker: association, buffer, other trackers.

### Tracking and ReID

**10. BoT-SORT with the fine-tuned detector**
- Why: same tracker as the baseline, better boxes.
- Result: HOTA 56.25, DetA 63.72, AssA 49.86. The detector model also changed (yolo11x -> yolo26x), so the gain
  is not from fine-tuning alone.
- Fell short: identity. 5395 switches and 6950 IDs for 2215 people.
- Next: association is now the weaker side.

**11. `track_buffer` 60**
- Why: many hidden stretches outlast 30 frames (step 9).
- Result: no gain (HOTA 55.91).
- Why it failed: likely: keeping a track longer does not help if the returning person no longer overlaps the
  predicted box. At a 30-frame gap the last seen box still overlaps by IoU >= 0.5 only 26.7% of the time.

**12. NMS IoU 0.7**
- Why: NMS 0.5 merged overlapped people (step 4).
- Result: HOTA +0.9 but 973 more switches and 1454 more IDs.
- Fell short: likely: the recovered boxes include duplicates and unstable boxes that start new tracks.

**13. Deep OC-SORT and FastTracker**
- Why: both handle occlusion differently and were already in the clone.
- Result: HOTA 57.57 and 56.75. Small gain; 4801 and 5126 switches.
- Next: check whether ReID contributes at all.

**14. Deep OC-SORT without ReID**
- Why: isolate ReID's contribution.
- Result: almost identical (HOTA 57.43 against 57.57).
- Why ReID did nothing: see step 17.

**15. TrackTrack, default and low thresholds**
- Why: a newer tracker in the clone, requested for comparison.
- Result: HOTA 61.78, 2477 switches: far the best. With our low thresholds it stays ahead (60.98), so the
  thresholds are not the main reason.
- Why it is better: likely: its assignment and track start-up logic. Not isolated.

**16. TrackTrack without ReID**
- Why: same question as step 14, on the best tracker.
- Result: HOTA 62.18, slightly better than with ReID.
- Next: find out why appearance does not help before changing anything else.

**17. ReID matching study**
- Why: separate "the model cannot tell people apart" from "the tracker does not use it".
- Result (measured): at a 30-frame gap, pretrained appearance is right only 62.8% of the time among look-alike
  neighbours; at short gaps position is already near 100%.
- Why it failed: the model is weak exactly where appearance would be needed, and the trackers only compare
  boxes that already overlap.
- Next: train the ReID model on MOT20; test the larger input separately.

**18. Pretrained ReID at 448**
- Why: control, so training and input size are not mixed up.
- Result: HOTA 61.91. Input size is not the problem.

**19. Fine-tuned ReID**
- Why: step 17 pointed at the model itself.
- Result: matching at 30 frames 62.8 -> 87.7%; HOTA 62.95, IDF1 78.68, 2302 switches. Best so far.
- Left over: tracking gains much less than matching. Likely: short gaps were already solved by position, and
  TrackTrack still blocks any match without box overlap.

**20. TrackTrack settings with the fine-tuned ReID**
- Why: the settings were defaults, not chosen for the new ReID model. One change per test.

| Run | Change | HOTA | AssA | IDF1 | ID sw | IDs |
|---|---|---|---|---|---|---|
| step 19 | defaults | 62.95 | 59.97 | 78.68 | 2302 | 3161 |
| T1 | `reid_weight` 0.7, `iou_weight` 0.3 | 63.37 | 60.95 | 79.61 | 2448 | 3180 |
| T2 | `lost_match_thr` 0.9 | 62.36 | 59.09 | 78.24 | 2388 | 2855 |
| T3 | `track_buffer` 60 | 63.04 | 60.15 | 79.05 | 2378 | 3059 |

Per sequence, HOTA / IDF1:

| Seq | defaults | T1 | T2 | T3 |
|---|---|---|---|---|
| 01 | 69.89 / 82.97 | 69.82 / 82.73 | 69.18 / 82.20 | 70.22 / 83.51 |
| 02 | 57.19 / 67.46 | 57.16 / 67.72 | 55.98 / 65.84 | 57.57 / 68.04 |
| 03 | 66.28 / 87.09 | 66.00 / 86.66 | 65.79 / 86.69 | 66.20 / 87.17 |
| 05 | 62.18 / 76.97 | 63.09 / 78.78 | 61.66 / 76.78 | 62.28 / 77.43 |

- T1: best combined score, but the gain comes from 05; HOTA on the other three is flat or slightly lower, and
  switches rise by 146. 05 holds most boxes, so it dominates the combined score.
- T2: worse. Fewer new IDs but lower IDF1. Likely: lost tracks were re-attached to the wrong person.
- T3: small gain. IDF1 rises on all four sequences, HOTA on three; 76 more switches. Unlike BoT-SORT with
  pretrained ReID (step 11), a longer buffer did not hurt here.
- Not tested: T1 and T3 together.
- All were chosen and scored on the same sequences, so the gains are optimistic; they are small.
- Limit read from the code (`track_tracker.py`, `_cost_matrix`): any pair with box IoU <= 0.1 gets cost 1.0
  and can never match. No setting changes this, so someone who reappears elsewhere cannot be re-found without
  a code change.

**21. Settings search (245 trials)**
- Why: step 20 tried three single changes; settings may interact.
- How: detections, ReID features and camera motion cached once, then only the tracker is replayed and scored
  (`scripts/tune-tracktrack.py`). Replay with defaults matched the live run on all 1,122,772 rows. 45 trials
  change one setting at a time (including the defaults), 200 are random combinations (seed 0).

| Settings | HOTA | AssA | IDF1 | ID sw | IDs |
|---|---|---|---|---|---|
| defaults | 62.95 | 59.97 | 78.68 | 2302 | 3161 |
| best single change: `reid_weight` 0.7 | 63.37 | 60.95 | 79.61 | 2449 | 3181 |
| best combination, chosen and scored on all four | 63.53 | 61.16 | 79.93 | 2230 | 3076 |
| leave-one-sequence-out (pooled) | 63.00 | 60.46 | 79.17 | 2454 | 3332 |

- Best combination: `track_high_thresh` 0.5, `track_buffer` 60, `conf_weight` 0.0, `penalty_p` 0.4,
  `reduce_step` 0.1, `tai_thr` 0.85, `gmc_method` none. Scored by replay only, not rerun live.
- Per sequence, HOTA defaults -> best: 01 69.89 -> 69.19, 02 57.19 -> 58.14, 03 66.28 -> 66.13,
  05 62.18 -> 63.11.
- Leave-one-sequence-out (pick on three, score the fourth): 01 69.19, 02 58.14, 03 65.76, 05 62.35. Against
  defaults the pooled change is HOTA +0.05, IDF1 +0.49, switches +152. The +0.58 HOTA above is mostly
  selection on the scored data.
- Clearly harmful alone: `match_thresh` moved either way (down to -2.24 HOTA), `new_track_thresh` 0.8
  (-1.69), `penalty_q` moved either way (-1.0 to -1.5), `track_buffer` 15 (-0.56).
- Next: keep the defaults. Settings are not where a large gain is left on this data.

**22. Rematch lost IDs without box overlap**
- Why: TrackTrack never matches a pair with box IoU <= 0.1.
- How: a newly confirmed track takes a lost track's ID if ReID distance and centre distance are small enough
  (`scripts/lost_track_rematch.py`). 72 combinations of threshold, radius and buffer, plus 3 without rematch.
- Result: best on all four HOTA 63.17, IDF1 79.38, 2325 switches (threshold 0.5, radius 0.5 box heights,
  buffer 60); buffer 60 alone gives 63.04. Leave-one-sequence-out 62.98, IDF1 79.02, 2341 switches: no gain.
- Measured why: only 199 of 2173 new tracks are a lost person returning; their median ReID distance to their own
  old track (0.64) is not below that to the closest wrong one (0.61). Among checkable rematches 14 were right and
  29 wrong. Ignoring appearance is much worse (HOTA down to 38 without a distance limit).
- Next: not adopted. The limit is appearance after occlusion, not only the overlap rule.

**23. What occlusion costs, and gap filling**
- Why: decide whether occlusion is the thing to work on (`scripts/analyze-occlusion-cost.py`).
- Measured: boxes with visibility < 0.3 are 25% of ground truth but 66% of misses; 66% of ID switches have such
  a frame between the last good match and the switch (counted with simpler matching than TrackEval).
- Ceiling with ground truth: repairing only occlusion-related switches adds HOTA 3.6 and IDF1 7.8; the others add
  1.4 and 2.5.

| Real method (offline) | HOTA | IDF1 | MOTA | ID sw |
|---|---|---|---|---|
| none | 62.95 | 78.68 | 82.14 | 2302 |
| fill gaps <= 10 frames | 63.54 | 79.03 | 83.29 | 1780 |
| fill gaps <= 30 frames | 63.82 | 79.16 | 83.85 | 1680 |
| buffer 60, then fill | 63.91 | 79.50 | 83.75 | 1667 |

- Gap filling uses future frames, so it is not valid for online tracking.
- Next: ReID trained for occlusion (it saw only crops with visibility > 0.4). Not started.

**24. Worst failure per sequence**
- Why: see what the failures look like before choosing a fix
  (`plans/reports/research-261208-1935-top-failure-cases.md`, pictures in `eval/failures/`).
- Seen: two tracks on overlapping people trading IDs (01, 03, 05); very long hiding (02, 05); in the dark scenes an
  oversized neighbour box taking the match.
- Measured on all 2302 switches: 22% return to an ID the person already had, 51% follow a 1-30 frame gap, 24% a
  longer gap, 16% happen with the person at least half visible throughout.

**25. ReID for low-score boxes**
- Why: 18% of switches had no ReID feature on the person's box (score under 0.6).
- How: compute it and use it for matching only (`scripts/reid_extra_boxes.py`), default settings.
- Result: live run HOTA 63.24, IDF1 79.10, 2118 switches (from 62.95, 78.68, 2302), identical to the replay line
  for line. Gain on 02 and 05, flat on 03, loss on 01. Details: [mot20-reid-at-switches.md](mot20-reid-at-switches.md).
- Next: ReID trained for occlusion (step 26).

**26. ReID retrained for occlusion**
- Why: ReID picked a wrong box in 22% of switches; training had used only crops over 40% visible.
- How: add crops 10-40% visible and paste other people over half of the visible ones; same folds and schedule.
- Result: HOTA 63.24 -> 63.59, IDF1 79.10 -> 79.68, switches 2118 -> 2081. One training run per fold; seed-to-seed
  variation not measured, and the two changes were not tested apart.

**27. Longer track memory and more weight on ReID (buffer 60, ReID weight 0.6)**
- Why and how: 66% of switches follow a hiding gap. Replay of 16 settings (buffer 30-90, weight 0.5-0.8); live equals replay. Leave-one-out choice of setting: mean +0.14 only (03 picked weight 0.8 and lost 0.83).
- Weight 0.7, live: HOTA 63.59 -> 63.95, IDF1 79.68 -> 80.71, AssA +0.86, IDs 3126 -> 2996; but DetA -0.19, MOTA 82.18 -> 81.80, switches 2081 -> 2193 (+5%), 03 flat. Likely cause (not tested): lost tracks stay twice as long and ReID counts more, so some boxes join a wrong old ID while fewer IDs fragment.
- Weight 0.6, live (equals replay): HOTA 63.58, DetA 66.09, AssA 61.31, MOTA 81.99, IDF1 80.01, switches 2089, IDs 2992. Against before, HOTA by sequence: 01 +1.35, 02 -0.47, 03 +0.04, 05 +0.02; switches 02 +15, 03 +17, 05 -24.
- **Decision (user): weight 0.6 adopted.** ID switches matter more than HOTA here: 0.7 added 112 switches for HOTA +0.36, IDF1 +1.03; 0.6 keeps switches at the old level (+8), still cuts IDs (3126 -> 2992) and lifts IDF1 +0.33, and gives up the HOTA gain (MOTA -0.19, DetA -0.12 remain). Weight-0.7 configs: `tracktrack-reid-occ-b60w7-*`.

**28. ReID and motion for hidden people (not adopted)**
- Change: 40 hidden crops per person, people pasted over 70% of crops, half of each batch from overlapping neighbours. Details: [mot20-current-failures.md](mot20-current-failures.md).
- Result: HOTA 63.95 -> 64.00, IDF1 80.71 -> 80.78, switches 2193 -> 2205: no real change (matching test on hidden pairs 86.2 -> 86.5%).
- Motion (ground truth, then replay): crowd-flow velocity predicts worse than the person's own (72% vs 88% right at 30 frames); damping and short velocity windows hurt; lost-track velocity from recent boxes HOTA 62.8-63.6; more ReID weight for tracks lost 5+ frames HOTA 63.93-63.99 (+0.04 at best, more switches).

## Setup

| Item | Value |
|---|---|
| Data | MOT20 train: 01, 02 (indoor hall), 03, 05 (night plaza). Test (04, 06, 07, 08) has no ground truth |
| Env | conda `mot-ultra`: Python 3.12, torch 2.11.0+cu128, onnxruntime-gpu 1.26, `source ~/switch-cuda.sh 12.8` |
| Code | `ultralytics/` (editable clone, 8.4.229), `TrackEval/` (patched `np.float/int/bool` for NumPy 2) |
| Hardware | RTX A5000 24 GB, shared host |

## Dataset

### Why these two datasets

All scores are measured on MOT20. CrowdHuman is used only to train a detector, never to score one.

**MOT20: the benchmark**
- Set by the task brief (the Kaggle copy linked below).
- Very dense crowds (46 to 195 people per frame), so detection and identity keeping are both stressed.
- Ground truth carries person IDs and visibility: needed for HOTA, CLEAR, Identity and ID switches, and for
  the occlusion analysis.
- A standard MOTChallenge benchmark that TrackEval reads directly.
- Weak point: only two scenes in train, and no public labels for test.

**CrowdHuman: extra training data**
- Added on request, after the error analysis showed occlusion and crowding dominate the misses.
- Built for crowded, partly hidden people; its full-body boxes follow the same convention as MOT20.
- 15,000 training images from many places, against two scenes in MOT20 train.
- Shares nothing with MOT20, so all four MOT20 sequences stay unseen: a check on new scenes that the MOT20 folds
  cannot give.
- Used by ByteTrack's MOT20 detector.
- Weak points: few dark images, and a non-commercial licence.

### MOT20

Links: [Kaggle copy used here](https://www.kaggle.com/datasets/ismailelbouknify/mot-20),
[official MOTChallenge page](https://motchallenge.net/data/MOT20/). Local: `datasets/mot20_raw/MOT20/`.

Pedestrian boxes = class 1 with flag 1. GT columns: `frame,id,x,y,w,h,flag,class,visibility`.

| Seq | Split | Scene | Frames | Size | Boxes (share) | IDs | People/frame | Median visibility | Median box height | Mean brightness |
|---|---|---|---|---|---|---|---|---|---|---|
| 01 | train | indoor hall | 429 | 1920x1080 | 19,870 (2%) | 74 | 46 | 0.44 | 175 px | ~115 |
| 02 | train | indoor hall | 2782 | 1920x1080 | 154,742 (14%) | 270 | 56 | 0.35 | 175 px | ~115 |
| 03 | train | night plaza | 2405 | 1173x880 | 313,658 (28%) | 702 | 130 | 0.69 | 97 px | 75 |
| 05 | train | night plaza | 3315 | 1654x1080 | 646,344 (57%) | 1169 | 195 | 0.52 | 149 px | 58 |
| 04, 06, 07, 08 | test | - | 2080, 1008, 585, 806 | various | no ground truth | - | - | - | - | - |

All sequences are 25 fps.

Findings that shaped the work:
- Test has images and detections only, so every score here is on train.
- Only two scenes: no split of train can measure performance on a new scene.
- Very unbalanced: 05 holds 57% of the boxes, 01 holds 2%. Pooled scores are dominated by 05 and 03.
- Adjacent frames are near-duplicates, so a random frame split would leak. Split by sequence.
- Static persons (class 7) are real people outside the scored class (90,843 boxes on 05). Left unlabeled
  they would teach "person = background"; evaluation ignores detections matched to them.
- MOT20-03 ground-truth boxes are visibly loose, which holds AP50-95 down.

### Split: leave-one-sequence-out

Four folds; each trains on three sequences and predicts only the fourth. The four held-out outputs are
pooled into one COMBINED score, so every frame is scored by a model that never saw its sequence.

| Held out | Train images | Val images |
|---|---|---|
| 01 | 1501 | 86 |
| 02 | 1179 | 69 |
| 03 | 1247 | 73 |
| 05 | 1083 | 63 |

- Frame stride: every 2nd frame for 01, every 5th for the others.
- Val = last 10% of each training sequence after a 50-frame gap. Loss curves only; nothing is selected on it.
- Labels: pedestrians + static persons, one class, clipped to the image (`scripts/build-yolo-dataset.py`).

### CrowdHuman (extra data)

Links: [Hugging Face repository downloaded from](https://huggingface.co/datasets/sshao0516/CrowdHuman),
[official site](https://www.crowdhuman.org/). Local: `datasets/crowdhuman/`.

| Split | Images | Boxes |
|---|---|---|
| train | 15,000 | 339,565 |
| val | 4,370 | 99,481 |

- Full-body boxes (`fbox`), which like MOT20 cover hidden body parts; mask/ignore regions get no label.
- Only 2.8% of its images are as dark as MOT20-05.
- Licence CC BY-NC 4.0: non-commercial use only.

## Fine-tuning

Common: yolo26x, imgsz 1280, nbs 16, max_det 500, 20 epochs, mosaic off for the last quarter
(`close_mosaic = epochs // 4`), script `scripts/train-fold.py`.

| Run | Start | GPUs, batch | Optimizer, lr0 | Epochs | Time | Weights to use |
|---|---|---|---|---|---|---|
| 4 MOT20 folds | COCO | 1 each, 2 | AdamW 0.002 (auto) | 20 | 0.8-1.1 h each | `yolo26x-holdout-<seq>/weights/last.pt` |
| CrowdHuman | COCO | 2, 8 | MuSGD 0.01 (auto) | 20 | 5.3 h | `yolo26x-crowdhuman/weights/best.pt` |
| CrowdHuman +30 | above, best | 2, 8 | MuSGD 0.002 | 30 | 7.2 h | not used (worse on MOT20) |

All under `runs/detect-finetune/`.

Augmentation:

| Setting | Choice | Reason |
|---|---|---|
| mosaic 1.0, closed early | on | variety; crowd boxes cut at mosaic seams, so finish on whole frames |
| scale 0.5, translate 0.1, fliplr 0.5, HSV default | on | person size spread, day/night |
| mixup | 0 | unproven here (see D4) |
| copy_paste | no | needs polygon labels |
| flipud, rotation, shear, perspective | no | fixed cameras, upright people |

Notes:
- Do not use `single_cls=True` (see gotchas).
- With `optimizer=auto`, `lr0` is ignored; set the optimizer explicitly to continue a trained checkpoint.
- The white column in `train_batch*.jpg` is an empty cell of the preview grid at batch 2; the model never sees it.
- CrowdHuman curve: val losses fell smoothly from epoch 5 to 20 (mAP50-95 0.6618). The +30 run dipped after
  the restart, peaked at 0.6639 around epoch 20 and then stayed flat.
- Fold val scores (mAP50 0.955-0.969) come from sequences seen in training and are far above the held-out
  results below. Do not quote them as accuracy.

## Detection

Detector-only metrics (no tracker). Person class, imgsz 1280, max_det 1000. Detections matched to
distractor annotations are ignored. P/R at IoU 0.5.

### Baseline: yolo26x, COCO weights

| Seq | AP50 | AP50-95 | P@0.1 | R@0.1 | F1@0.1 | R@0.05 | R@0.25 |
|---|---|---|---|---|---|---|---|
| 01 | 67.54 | 32.95 | 80.01 | 66.13 | 72.41 | 68.56 | 59.49 |
| 02 | 62.10 | 30.48 | 84.91 | 58.52 | 69.29 | 62.55 | 49.28 |
| 03 | 70.67 | 25.23 | 90.31 | 59.86 | 72.00 | 68.19 | 38.27 |
| 05 | 60.61 | 25.60 | 92.18 | 39.64 | 55.44 | 50.72 | 18.58 |
| **COMBINED** | **62.86** | **25.66** | **89.94** | **48.27** | **62.82** | **57.47** | **28.92** |

Full table (conf 0.05 / 0.1 / 0.25 / 0.4): `eval/detector/base-yolo26x.csv`.

What it shows:
- Recall is the problem, not precision. Precision stays 75-98%; recall falls sharply as conf rises.
- Scores are low in crowds: on 05, recall drops 50.7 -> 18.6 between conf 0.05 and 0.25.
  Tracker thresholds of 0.25 would discard most of this detector's true boxes.
- AP50-95 far below AP50 on 03/05: boxes are poorly aligned. 03 ground-truth boxes are visibly loose.

### Fine-tuned: yolo26x, leave-one-sequence-out

Each seq is predicted by the fold model that never saw it; COMBINED pools the four held-out outputs.

| Seq | AP50 | AP50-95 | P@0.1 | R@0.1 | F1@0.1 | R@0.05 | R@0.25 | vs base AP50 | vs base AP50-95 |
|---|---|---|---|---|---|---|---|---|---|
| 01 | 86.70 | 61.31 | 91.89 | 85.66 | 88.67 | 86.73 | 84.73 | +19.16 | +28.36 |
| 02 | 82.70 | 54.90 | 86.86 | 81.62 | 84.16 | 82.87 | 79.83 | +20.60 | +24.42 |
| 03 | 92.42 | 52.33 | 80.16 | 92.19 | 85.76 | 92.96 | 90.74 | +21.75 | +27.10 |
| 05 | 91.31 | 55.25 | 87.52 | 90.17 | 88.82 | 91.32 | 88.09 | +30.70 | +29.65 |
| **COMBINED** | **90.26** | **54.04** | **85.28** | **89.48** | **87.33** | **90.54** | **87.64** | **+27.40** | **+28.38** |

COMBINED by confidence threshold (full table: `eval/detector/base-vs-finetuned.csv`):

| conf | base P / R / F1 | fine-tuned P / R / F1 |
|---|---|---|
| 0.05 | 85.45 / 57.47 / 68.73 | 79.81 / 90.54 / 84.84 |
| 0.1 | 89.94 / 48.27 / 62.82 | 85.28 / 89.48 / 87.33 |
| 0.25 | 95.03 / 28.92 / 44.35 | 90.78 / 87.64 / 89.18 |
| 0.4 | 96.53 / 16.73 / 28.52 | 93.49 / 85.89 / 89.53 |

What it shows:
- Recall rises on every sequence; the biggest gain is on the densest one (05).
- Fine-tuned recall barely moves between conf 0.05 and 0.4, so higher tracker thresholds cost little.
  Best F1 among the tested thresholds is at 0.4 (base: 0.05).
- At equal conf the fine-tuned model is less precise but far higher in recall. 03 at conf 0.1: P 80.16.
- The conf values compared here were read on the reported sequences, so a threshold picked from this
  table is tuned on them.

Training recipe: [Fine-tuning](#fine-tuning).

Caveat: every fold trains on the other sequence of the same scene, so results are optimistic for new scenes.

### CrowdHuman only: yolo26x, no MOT20 training data

Trained on CrowdHuman full-body boxes (15,000 images), then evaluated on all four MOT20 train sequences.
`e20` = 20 epochs. `e50` = 30 more epochs restarted from the `e20` best checkpoint (MuSGD, lr0 0.002),
`best.pt` of that run. CrowdHuman licence is non-commercial (CC BY-NC 4.0).

AP50 / AP50-95:

| Seq | base COCO | MOT20 fine-tuned | CrowdHuman e20 | CrowdHuman e50 |
|---|---|---|---|---|
| 01 | 67.54 / 32.95 | 86.70 / 61.31 | 87.45 / 58.17 | 86.45 / 58.13 |
| 02 | 62.10 / 30.48 | 82.70 / 54.90 | 86.18 / 57.49 | 85.12 / 57.14 |
| 03 | 70.67 / 25.23 | 92.42 / 52.33 | 91.80 / 48.19 | 91.69 / 48.05 |
| 05 | 60.61 / 25.60 | 91.31 / 55.25 | 88.76 / 54.83 | 86.80 / 53.93 |
| **COMBINED** | 62.86 / 25.66 | **90.26 / 54.04** | 88.84 / 52.88 | 87.74 / 52.47 |

COMBINED P / R / F1 by confidence:

| conf | MOT20 fine-tuned | CrowdHuman e20 | CrowdHuman e50 |
|---|---|---|---|
| 0.05 | 79.81 / 90.54 / 84.84 | 92.00 / 86.91 / 89.38 | 91.95 / 85.44 / 88.58 |
| 0.1 | 85.28 / 89.48 / 87.33 | 94.65 / 84.50 / 89.29 | 94.47 / 83.11 / 88.43 |
| 0.25 | 90.78 / 87.64 / 89.18 | 97.07 / 79.51 / 87.42 | 96.92 / 78.32 / 86.63 |
| 0.4 | 93.49 / 85.89 / 89.53 | 98.12 / 74.50 / 84.70 | 97.99 / 73.81 / 84.20 |

What it shows:
- CrowdHuman alone beats the MOT20 fine-tune on 01 and 02 in AP50, loses on 03 and 05.
- It is more precise and lower in recall at the same confidence.
- The extra 30 epochs did not help: CrowdHuman val mAP50-95 0.6618 -> 0.6639, MOT20 AP50 88.84 -> 87.74.
  Use the `e20` checkpoint (`runs/detect-finetune/yolo26x-crowdhuman/weights/best.pt`).
- Choosing between `e20` and `e50` by MOT20 scores uses the reported sequences.

Full tables: `eval/detector/crowdhuman-e20.csv`, `eval/detector/crowdhuman-e50.csv`.

### Error analysis (fine-tuned, conf 0.25)

- Occlusion: visibility < 0.3 is 25% of people but 72% of misses.
- Crowding: miss rate 38.5% when overlapping a neighbour by IoU >= 0.5, against 5.3% below 0.3.
- 03 is limited by false positives (far top-right area); 01, 02, 05 by misses.
- NMS IoU 0.5 (the default here) merges neighbours. On every 25th frame, 0.7 gives AP50 90.30 -> 93.49,
  AP50-95 54.08 -> 56.21. The tables above and the tracking baseline use 0.5.

Details and the 20 worst frames per sequence: `plans/reports/research-261207-1237-mot20-detector-worst-frames.md`,
`eval/detector/worst-frames/`.

### Detection improvements

| # | Idea | Why | Status |
|---|---|---|---|
| D1 | Fine-tune yolo26x on MOT20 (4 folds) | Base recall 48% at conf 0.1 | done: AP50 62.9 -> 90.3 |
| D2 | Re-tune tracker conf thresholds per detector | Score calibration differs; see recall-vs-conf above | partly: matters for TrackTrack; BoT-SORT and Deep OC-SORT still at 0.25 |
| D3 | Add CrowdHuman to training | ByteTrack's MOT20 detector does this; more scene variety | CrowdHuman-only tested (AP50 88.84); combined CrowdHuman + MOT20 not tried |
| D4 | MixUp 0.15 ablation on one fold | Used by ByteTrack / YOLO26 large-model recipes; unproven here | idea |
| D5 | Larger imgsz (1600) at inference | p10 person height on 03 is 61 px | tested: no gain (AP50 89.40 vs 90.30) |
| D6 | Occlusion-style augmentation | Median visibility 0.35-0.69; needs custom code | idea |
| D7 | NMS IoU 0.7 instead of 0.5 | Overlapping people merged into one box | tested in tracking: HOTA +0.9, ID switches +973 |
| D8 | Audit 03 false positives, then try dropping visibility < 0.1 training boxes | Boxes on pillar, foliage, kiosk | idea |
| D9 | Brighten night frames (gamma, CLAHE) | Dark people missed more often | tested: no AP gain, dropped |
| D10 | Low-light augmentation on CrowdHuman | Only 2.8% of its images are as dark as MOT20-05 | idea, see `plans/reports/research-261207-1919-night-low-light-detection.md` |

Not usable: `copy_paste` (needs polygon labels, MOT20 has boxes only).

## ReID and tracking

### Baseline: BoT-SORT + ReID + camera motion compensation

Detector **yolo11x** (COCO), ReID `yolo26m-reid.onnx` (pretrained, not fine-tuned), GMC `sparseOptFlow`,
config `configs/botsort-reid-gmc.yaml` (high/new 0.25, low 0.1, buffer 30, match 0.8, proximity 0.5,
appearance 0.8), predictor conf 0.1, imgsz 1280.

| Seq | HOTA | DetA | AssA | MOTA | MOTP | IDF1 | ID switches | IDs created | GT IDs |
|---|---|---|---|---|---|---|---|---|---|
| 01 | 45.07 | 46.14 | 45.19 | 51.91 | 75.31 | 55.50 | 171 | 205 | 74 |
| 02 | 38.66 | 40.85 | 37.16 | 47.21 | 76.53 | 48.69 | 734 | 883 | 270 |
| 03 | 34.87 | 32.38 | 37.73 | 42.56 | 70.75 | 52.89 | 362 | 921 | 702 |
| 05 | 21.00 | 19.28 | 23.04 | 23.91 | 76.45 | 27.22 | 886 | 1487 | 1169 |
| **COMBINED** | **29.09** | **26.43** | **32.40** | **32.73** | **74.39** | **38.92** | **2153** | **3496** | 2215 |

Raw unique IDs in output files: 3583 (TrackEval drops IDs that only match distractors).

**This baseline uses yolo11x, the detection baseline uses yolo26x.** Do not compare it directly with a
fine-tuned yolo26x tracking run; run R0 first.

Not yet known: how much ReID or GMC contribute (no ablation run).

Behaviour read from the code (`trackers/bot_sort.py`, `get_dists`):
- Appearance is only used for track/detection pairs with IoU >= `proximity_thresh`. ReID cannot recover a
  person who reappears away from the predicted box.
- With `appearance_thresh` 0.8, an appearance match needs cosine distance <= 0.4.
- `track_buffer` 30 = 1.2 s at 25 fps; longer occlusions always create a new ID.

### Experiments

| Run | Detector | ReID | GMC | HOTA | DetA | AssA | MOTA | IDF1 | ID sw | IDs |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | yolo11x COCO | yolo26m | on | 29.09 | 26.43 | 32.40 | 32.73 | 38.92 | 2153 | 3496 |
| R0 | yolo26x COCO | yolo26m | on | not run | | | | | | |
| R1 `ft-botsort` | yolo26x fine-tuned | yolo26m | on | 56.25 | 63.72 | 49.86 | 77.96 | 67.81 | 5395 | 6950 |
| `ft-botsort-nms07` | same, NMS IoU 0.7 | yolo26m | on | 57.15 | 64.32 | 50.98 | 78.21 | 68.33 | 6368 | 8404 |
| `ft-botsort-buffer60` | same, `track_buffer` 60 | yolo26m | on | 55.91 | 63.66 | 49.31 | 77.92 | 67.38 | 5446 | 6514 |
| `ft-deepocsort` | yolo26x fine-tuned | yolo26m | on | 57.57 | 63.14 | 52.67 | 77.73 | 71.08 | 4801 | 5755 |
| `ft-fasttrack` | yolo26x fine-tuned | none | off | 56.75 | 62.94 | 51.36 | 77.09 | 69.59 | 5126 | 6015 |
| `ft-deepocsort-noreid` | yolo26x fine-tuned | none | on | 57.43 | 63.16 | 52.39 | 77.86 | 70.70 | 4717 | 5630 |
| `ft-deepocsort-nms07` | same, NMS IoU 0.7 | yolo26m | on | 58.18 | 64.01 | 53.08 | 78.58 | 71.01 | 5199 | 6688 |
| `ft-tracktrack` | yolo26x fine-tuned | yolo26m | on | 61.78 | 66.00 | 58.00 | 82.04 | 76.89 | 2477 | 3194 |
| `ft-tracktrack-low-thresholds` | same, thresholds 0.25 / 0.1 / 0.25 | yolo26m | on | 60.98 | 65.02 | 57.39 | 79.61 | 74.95 | 3580 | 5106 |
| `ft-tracktrack-noreid` | yolo26x fine-tuned | none | on | 62.18 | 66.26 | 58.53 | 82.15 | 77.19 | 2524 | 3385 |
| `ft-tracktrack-reid448` | yolo26x fine-tuned | yolo26m, 448 input | on | 61.91 | 65.99 | 58.26 | 81.99 | 77.09 | 2460 | 3152 |
| `ft-tracktrack-reid-ft` | yolo26x fine-tuned | yolo26m fine-tuned, 448 | on | 62.95 | 66.26 | 59.97 | 82.14 | 78.68 | 2302 | 3161 |
| `ft-tracktrack-reid-ft-lowfeat` | same, ReID also on low-score boxes | fine-tuned, 448 | on | 63.24 | 66.23 | 60.54 | 82.11 | 79.10 | 2118 | 3170 |
| `ft-tracktrack-reid-occ-lowfeat` | same | occlusion-trained, 448 | on | **63.59** | 66.21 | **61.23** | 82.18 | **79.68** | **2081** | 3126 |
| `ft-tracktrack-reid-occ-b60w7` | same, buffer 60, ReID weight 0.7 | occlusion-trained, 448 | on | **63.95** | 66.02 | **62.09** | 81.80 | **80.71** | 2193 | **2996** |
| `ft-tracktrack-reid-hidden` | same, hidden-person ReID | hidden-person, 448 | on | 64.00 | 66.03 | 62.18 | 81.84 | 80.78 | 2205 | 3035 |
| `ft-tracktrack-reid-occ-b60w6` | same, buffer 60, ReID weight 0.6 (**adopted**) | occlusion-trained, 448 | on | 63.58 | 66.09 | 61.31 | 81.99 | 80.01 | 2089 | 2992 |
| `...-reid-ft-t1-reid-weight` | ReID weight 0.7, no low-score ReID | fine-tuned, 448 | on | 63.37 | 66.06 | 60.95 | 81.99 | 79.61 | 2448 | 3180 |
| `...-reid-ft-t2-lost-match` | same, `lost_match_thr` 0.9 | fine-tuned, 448 | on | 62.36 | 65.98 | 59.09 | 82.17 | 78.24 | 2388 | 2855 |
| `...-reid-ft-t3-buffer60` | same, `track_buffer` 60 | fine-tuned, 448 | on | 63.04 | 66.25 | 60.15 | 82.14 | 79.05 | 2378 | 3059 |

GT identities: 2215. Per sequence, HOTA / IDF1 / ID switches:

| Seq | botsort | botsort-nms07 | botsort-buffer60 | deepocsort | fasttrack |
|---|---|---|---|---|---|
| 01 | 64.34 / 75.28 / 107 | 63.18 / 72.15 / 128 | 64.47 / 75.55 / 110 | 65.41 / 77.38 / 76 | 61.98 / 72.70 / 127 |
| 02 | 47.81 / 53.95 / 1117 | 49.56 / 55.24 / 1374 | 48.04 / 54.31 / 1127 | 52.30 / 61.14 / 847 | 51.28 / 59.49 / 956 |
| 03 | 60.91 / 78.26 / 1039 | 61.41 / 78.65 / 1211 | 60.77 / 78.20 / 1046 | 61.15 / 80.29 / 939 | 60.51 / 79.05 / 1022 |
| 05 | 55.18 / 65.45 / 3132 | 56.23 / 66.11 / 3655 | 54.58 / 64.64 / 3163 | 56.42 / 68.51 / 2939 | 55.63 / 67.01 / 3021 |

| Seq | deepocsort-noreid | deepocsort-nms07 | tracktrack | tracktrack-low-thresholds |
|---|---|---|---|---|
| 01 | 64.25 / 75.78 / 78 | 67.77 / 79.40 / 70 | 68.52 / 81.43 / 62 | 69.06 / 81.24 / 68 |
| 02 | 52.25 / 61.16 / 840 | 53.64 / 61.21 / 881 | 56.62 / 66.45 / 531 | 54.88 / 63.06 / 723 |
| 03 | 61.23 / 80.52 / 912 | 60.94 / 79.88 / 1004 | 65.20 / 85.59 / 528 | 63.45 / 82.47 / 731 |
| 05 | 56.17 / 67.77 / 2887 | 57.29 / 68.62 / 3244 | 60.82 / 74.85 / 1356 | 60.65 / 73.73 / 2058 |

| Seq | tracktrack-noreid | reid448 | reid-ft | reid-ft-lowfeat | reid-occ-lowfeat |
|---|---|---|---|---|---|
| 01 | 68.91 / 81.49 / 60 | 68.60 / 80.78 / 60 | 69.89 / 82.97 / 50 | 69.10 / 81.60 / 51 | 69.53 / 82.32 / 54 |
| 02 | 57.19 / 67.20 / 533 | 56.00 / 66.05 / 553 | 57.19 / 67.46 / 504 | 57.69 / 67.82 / 497 | 57.71 / 67.68 / 479 |
| 03 | 65.69 / 86.09 / 540 | 65.58 / 86.17 / 499 | 66.28 / 87.09 / 496 | 66.24 / 87.14 / 466 | 66.17 / 86.96 / 463 |
| 05 | 61.14 / 74.95 / 1391 | 61.00 / 75.02 / 1348 | 62.18 / 76.97 / 1252 | 62.62 / 77.64 / 1104 | 63.27 / 78.76 / 1085 |

Comparison setup: each sequence uses the fold detector that never trained on it. Configs in `configs/`.
Deep OC-SORT keeps its default thresholds (high/new 0.3, appearance 0.9) with ReID, GMC and the low-score
pass switched on.
TrackTrack keeps its defaults (high 0.6, low 0.25, new 0.7) with ReID switched on; the second run uses our
thresholds.

What it shows:
- TrackTrack with default thresholds is the best tracker: against Deep OC-SORT, HOTA +4.2, IDF1 +5.8, ID
  switches 4801 -> 2477 (ReID on in both).
- Turning ReID off in TrackTrack changes little: HOTA 61.78 -> 62.18, IDF1 76.89 -> 77.19, ID switches +47,
  IDs +191. It was 3-5 times faster per frame (0.08-0.12 s against 0.25-0.55 s), but the ReID run shared the
  machine with other jobs, so the exact ratio is not reliable.
- It stays ahead with our low thresholds (HOTA 60.98, 3580 switches), so most of the HOTA gain is not from the
  thresholds. Its default thresholds still add HOTA +0.8, IDF1 +1.9 and remove 1103 switches.
- ReID adds almost nothing to Deep OC-SORT either (HOTA +0.14, IDF1 +0.38, slightly more switches). This is
  for the pretrained `yolo26m-reid` model; the fine-tuned model was tested with TrackTrack only.
- NMS 0.7 adds a little HOTA (+0.9 BoT-SORT, +0.6 Deep OC-SORT) at the cost of more switches and IDs.
- A 60-frame buffer did not help BoT-SORT.
- Identity is still the weaker side (`ft-tracktrack`: AssA 58.00, DetA 66.00, 1.4 times as many IDs as real people).
- Trackers differ in several settings at once, so single causes are mostly not isolated. All runs were compared
  on the reported sequences, one run each.

### Why pretrained ReID does not help

`scripts/analyze-reid-discrimination.py` (output: `eval/reid-discrimination/summary.txt`): ground-truth boxes
and identities, 61,618 pairs, 85% with a confusable neighbour (IoU > 0.1). Share of cases where the right
person is picked among those candidates:

| Frame gap (25 fps) | 1 | 5 | 15 | 30 | 60 |
|---|---|---|---|---|---|
| Last seen position | 100.0 | 96.8 | 77.4 | 54.5 | 40.4 |
| Appearance, 224x224 (as tracked) | 99.2 | 90.4 | 74.3 | 62.8 | 53.6 |
| Appearance, 448x448 | 99.4 | 91.5 | 77.3 | 66.8 | 56.5 |

- Appearance beats position only after long gaps, and is still wrong in about a third of cases at 30 frames.
- Deep OC-SORT's gate (cosine distance <= 0.2) passes the same person 75.8% of the time at gap 1 and 1.3% at
  gap 30. BoT-SORT's (<= 0.4) passes 23.4% at gap 30, and the nearest wrong neighbour 7.9%.
- BoT-SORT and Deep OC-SORT use appearance only for pairs with IoU >= 0.5, where position already decides.
  TrackTrack averages appearance and position 50/50, for pairs with IoU > 0.1 (`track_tracker.py`,
  `_cost_matrix`).
- The ONNX metadata says 448x448; the tracker feeds 224x224 because the model accepts any size.
- Limits: single-frame features (trackers smooth them), clean ground-truth boxes, and the position baseline has
  no motion model.

### ReID fine-tuning

`scripts/train-reid.py`, method notes: `plans/reports/research-261208-0545-reid-training-methods.md`.

| Item | Value |
|---|---|
| Start | `weights/yolo26m-reid.pt` (same network as the tracker's ONNX; embeddings identical) |
| Data | GT pedestrians with visibility > 0.4, at most 40 crops per identity |
| Split | Leave-one-sequence-out; identities per fold (holdout 01 / 02 / 03 / 05): 2042 / 1852 / 1435 / 1001 |
| Input | 448x448 |
| Loss | Identity cross-entropy (smoothing 0.1) + batch-hard triplet (margin 0.3, normalized features) |
| Schedule | 120 epochs, 24 identities x 4 crops, Adam 1e-4 backbone / 1e-3 classifier, warmup + cosine |
| Augmentation | Flip, small shift/scale, color jitter, random erasing |
| Checkpoint | Last epoch; nothing selected on the held-out sequence |

Matching test (same setup as above; each sequence scored with the model that never trained on it):

| Frame gap (25 fps) | 1 | 5 | 15 | 30 | 60 |
|---|---|---|---|---|---|
| Pretrained, 224x224 | 99.2 | 90.4 | 74.3 | 62.8 | 53.6 |
| Pretrained, 448x448 | 99.4 | 91.5 | 77.3 | 66.8 | 56.5 |
| Fine-tuned, 448x448 | 99.9 | 97.8 | 92.4 | 87.7 | 82.7 |

Tracking with TrackTrack (default settings, `configs/reid-folds/`):

- Against no ReID: HOTA +0.77, AssA +1.44, IDF1 +1.49, ID switches 2524 -> 2302. HOTA on 02 is unchanged;
  the other three sequences gain 0.6-1.0.
- Against pretrained ReID at 448: HOTA +1.04, IDF1 +1.59. The larger input alone gives almost nothing
  (HOTA +0.13 over 224).
- The matching gain is much larger than the tracking gain. Likely reason, not isolated: most decisions are
  between nearby frames, where position was already enough.
- Limits: one run each; every fold trained on the other sequence from the same location, so gains in a new
  scene are likely smaller; tracker settings were not retuned for the new features.
- 448 input is slower than 224; speeds were measured on a loaded shared machine, so no ratio is given.

### ReID and association improvements

| # | Idea | Why | Status |
|---|---|---|---|
| R2 | Ablate ReID on/off and GMC on/off | Contribution unknown; cameras look fixed, so GMC may add little | ReID tested on Deep OC-SORT and TrackTrack: almost no effect; GMC untested |
| R3 | Sweep `appearance_thresh`, `proximity_thresh`, `match_thresh` | Defaults are not tuned for dense crowds | TrackTrack settings searched (step 21): no real held-out gain; BoT-SORT not swept |
| R4 | Longer `track_buffer` (60-90) | Heavy occlusion; watch for more wrong re-links | BoT-SORT 60: no gain; TrackTrack 60 or 90: HOTA +0.1, IDF1 +0.4, more switches; with ReID weight 0.7 and the occlusion ReID: buffer 60 adopted, with weight 0.6 (step 27) |
| R5 | Larger ReID model (`yolo26x-reid`) | Cheap to try; slower | idea |
| R6 | Fine-tune ReID on MOT20 identity crops (same folds) | Current model has never seen these scenes | done: HOTA +0.8, IDF1 +1.5 over no ReID |
| R8 | Offline gap interpolation | Best case recall 87.6 -> 94.8 for gaps <= 30 frames; offline only | measured (step 23): HOTA +0.9, 622 fewer switches; excluded, pipeline must be online |
| R9 | Compare `deepocsort` and `fasttrack` with BoT-SORT | Occlusion handling already in the clone | done: TrackTrack best, then Deep OC-SORT |
| R10 | Do not update appearance memory from low-score boxes | BoT-SORT blends hidden crops at fixed 0.9 | idea |
| R7 | Resize ReID crops on the GPU | CPU per-crop resize cost ~0.67 s/frame on MOT20-05 (~207 people) | done: 603 -> 46 ms for 212 crops, same HOTA/IDF1/IDSW |

Select thresholds on folds you do not report on, or state that they were tuned on the reported data.

## Occlusion: research and failure analysis

2026-12-08, current best tracker (TrackTrack, fine-tuned detector and ReID). Numbers for what occlusion costs, the
ground-truth ceilings, lost-ID rematch and gap filling: trail steps 22-23. Full notes:
[occlusion focus](../plans/reports/research-261208-1928-occlusion-focus.md),
[failure cases](../plans/reports/research-261208-1935-top-failure-cases.md),
[earlier detector-level study](../plans/reports/research-261207-1930-occlusion-handling.md).

**Verdict:** work on occlusion, mainly to keep identities. Not by chasing fully hidden boxes with the detector.
(Miss share here is 66% for tracker output; the detector-only error analysis above found 72%.)

### Worst identity failure per sequence

Person with the most ID switches, switches counted as TrackEval does (total 2302, tracker before step 25). Frames:
white = the true person, orange = old ID, magenta = new ID. Timeline: visibility, and which ID covered them.

#### MOT20-01: 6 switches, 7 IDs, missed 79 of 332 frames

Walks in a tight group: two tracks sit on one spot and trade. After 36 frames fully hidden the track has
stayed put while the person walked on, so they get a new ID.

![Frames around the switches, MOT20-01](images/failure-MOT20-01-frames.jpg)
![Timeline of that person, MOT20-01](images/failure-MOT20-01-timeline.png)

#### MOT20-02: 12 switches, 13 IDs, missed 1543 of 2596 frames

Staff member in an orange vest standing behind the crowd, hidden about 1100 frames in one stretch. A new ID at
most reappearances; no online setting tested here bridges gaps that long.

![Frames around the switches, MOT20-02](images/failure-MOT20-02-frames.jpg)
![Timeline of that person, MOT20-02](images/failure-MOT20-02-timeline.png)

#### MOT20-03: 21 switches, 5 IDs, missed 178 of 643 frames

Mostly one episode: two IDs alternate while the person is labelled 100% visible. One of them is a larger box
reaching over the person behind.

![Frames around the switches, MOT20-03](images/failure-MOT20-03-frames.jpg)
![Timeline of that person, MOT20-03](images/failure-MOT20-03-timeline.png)

#### MOT20-05: 18 switches, 9 IDs, missed 1737 of 3315 frames

Man standing still in a night crowd: two IDs alternate, then long misses and new IDs at the same spot.

![Frames around the switches, MOT20-05](images/failure-MOT20-05-frames.jpg)
![Timeline of that person, MOT20-05](images/failure-MOT20-05-timeline.png)

Over all 2302 switches (groups overlap):

| Share | Pattern |
|---|---|
| 22% | back to an ID the person already had |
| 23% | old ID's box still overlaps the person at the switch |
| 25% | no missed frame |
| 51% | gap of 1-30 frames (old track still kept, matching failed) |
| 24% | gap over 30 frames |
| 16% | person at least 50% visible throughout |

Case descriptions are read from pictures and box positions; ReID distances are checked over all switches
below. Choosing by most switches favours the trading pattern, so use the shares for how common things are.
What this points to: ReID that separates overlapping people (trading, short gaps), and better boxes in dark
crowds (03, 05; not tested). Notes: [failure cases](../plans/reports/research-261208-1935-top-failure-cases.md).

### Options

Web sources were read as search summaries only; their scores use other setups and are not comparable with ours.

| Option | Online | Effort | Evidence | Helps with |
|---|---|---|---|---|
| Linear gap filling, then Gaussian smoothing ([StrongSORT](https://arxiv.org/pdf/2202.13514)) | no | small | linear measured: HOTA +0.9; smoothing untested | short gaps, not trading |
| Retrain ReID with people pasted over crops and lower-visibility crops | yes | GPU training, 4 folds | measured (step 26): HOTA +0.35 | trading, short gaps |
| Trust appearance less for covered boxes ([ROA-SORT](https://link.springer.com/article/10.1007/s13042-025-02909-1), [DOA-SORT](https://arxiv.org/pdf/2609.22706), preprint) | yes | porting | papers only | trading |
| Part-based ReID ([BPBreID](https://arxiv.org/abs/2211.03679), [KPR](https://arxiv.org/html/2407.18112v1)) | yes | large | no MOT20 tracking result found | partly hidden people |
| Offline split and rejoin of tracks ([GTA](https://arxiv.org/abs/2411.08216v1)) | no | medium | sports data only; depends on ReID | trading, long gaps |

Very long hiding (02, 05): longer buffer is the only online gain (step 27); rematch, crowd motion and ReID weighting by time lost gave none.

### ReID at the switches

Details and tables: [mot20-reid-at-switches.md](mot20-reid-at-switches.md). Current failure analysis and ranked next steps: [mot20-current-failures.md](mot20-current-failures.md).

- ReID picked a wrong box in 22% of switches, the right one (but lost) in 26%; 18% had no feature (score under 0.6).
- Adding features to low-score boxes: HOTA 62.95 -> 63.24, switches 2302 -> 2118; held-out 63.09. Confirmed live; adopted.
- Adding them to loose-NMS recovered boxes makes it worse (HOTA 62.22).

**Decision (2026-12-08): the pipeline must be online.** Gap filling and split-and-rejoin are excluded.

### How ReID processes a box

1. Take boxes by detector score: 0.6 and up, and since step 25 also 0.25-0.6 (matching only).
2. Cut each box from the frame, stretch to 448x448, get a 512-number unit vector (fine-tuned yolo26m-reid; occlusion-trained since step 26).
3. Distance = 1 - cosine between that vector and the track's appearance memory (running average of its boxes).
4. Mix with box overlap, score and motion direction; only pairs with IoU > 0.1 are allowed.

Two real decisions on MOT20-01, with the model before step 26 (`scripts/plot-reid-processing.py`). Red = smallest ReID distance. In the switch, the
track's box and the wrong candidates all show the same orange vest.

![ReID decisions: one kept ID and one switch](images/reid-matching.jpg)

Training inputs. The two "new" rows belong to the occlusion variant (`train-reid.py --occluded`): up to 20 hidden
crops per person, and half of the visible crops with another person pasted in front. Result: step 26.

![ReID training inputs](images/reid-training-inputs.jpg)

## How to reproduce

Commands and known pitfalls: [mot20-experiment-commands.md](mot20-experiment-commands.md).

Background: `plans/reports/researcher-261207-0842-mot20-split-and-yolo26x-finetune.md`.

## Change log

| Date | Change |
|---|---|
| 2026-12-07 | Tracking baseline (yolo11x + BoT-SORT + ReID + GMC) on all train sequences; Detection baseline (yolo26x COCO); 4-fold dataset built; training script verified; 4-fold yolo26x fine-tune finished; held-out detector comparison; worst-frame and error analysis; NMS IoU and input-size test; night/low-light study; occlusion study: `plans/reports/research-261207-1930-occlusion-handling.md` |
| 2026-12-08 | CrowdHuman-only detector (20 and 20+30 epochs): no gain from extra epochs; summary, dataset and fine-tuning sections; tracker comparison finished; fixed ReID GPU memory growth in `run-tracking.py`; Deep OC-SORT without ReID and with NMS 0.7; TrackTrack with default and low thresholds; TrackTrack without ReID: same accuracy, faster; ReID discrimination study: why ReID adds little, effect of input size; ReID fine-tuned on MOT20 (4 folds): best tracking result so far; Added experiment trail; TrackTrack settings tests with the fine-tuned ReID: small gains, one worse; ReID crop resize moved to the GPU; settings-search tool added (replay verified identical to live); Dataset choice reasons; per-experiment commands in a companion file; TrackTrack settings search finished (245 trials): no real gain on held-out sequences; Lost-ID rematch (no gain); occlusion cost; offline gap filling helps; worst identity failure per sequence; occlusion research section; ReID checked at every ID switch; pipeline set to online only; ReID on low-score boxes helps slightly, on recovered boxes hurts |
| 2026-12-09 | ReID on low-score boxes added to the live pipeline and confirmed on all four sequences; Failure pictures and ReID processing figures added; occlusion-trained ReID evaluated and adopted; buffer 60 + ReID weight 0.7 confirmed live and adopted; current failures analysed: [mot20-current-failures.md](mot20-current-failures.md); hidden-person ReID and motion for hidden people tested: no gain, not adopted |
