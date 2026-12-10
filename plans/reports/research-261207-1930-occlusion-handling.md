# Occlusion handling for MOT20 detection and tracking

2026-12-07. Own measurements (MOT20 train, MOT20 held-out fold detections, conf 0.25) + 3 web searches
(summaries only, pages not read).

## Verdict

1. Most missed frames are **short gaps with a detection before and after**. This is mainly a tracking problem.
2. Cheapest big lever (offline only): interpolation. Best case recall 87.6 -> 94.8.
3. Online: change association, not the detector. Several occlusion-oriented trackers are already in the clone.

## Evidence

Hidden stretches (visibility < 0.3): 7,362; median 14 frames, 75th 40, 90th 95. 31% last longer than
`track_buffer` = 30 and hold 82% of hidden frames.

Missed person-frames (140,266) by length of the miss gap:

| Gap | Between two detections | Start/end of track |
|---|---|---|
| 1-5 | 22.4% | 1.8% |
| 6-30 | 35.5% | 8.2% |
| 31-60 | 11.3% | 3.9% |
| 61-90 | 4.8% | 1.2% |
| > 90 | 9.1% | 1.8% |

Linear interpolation with **perfect identity linking** (upper bound, from ground-truth IDs):

| Fill gaps up to | P | R | F1 | Wrong boxes added |
|---|---|---|---|---|
| none | 90.78 | 87.64 | 89.18 | - |
| 5 | 91.03 | 90.40 | 90.71 | 83 |
| 10 | 91.17 | 91.99 | 91.58 | 140 |
| 30 | 91.38 | 94.75 | 93.03 | 468 |
| 60 | 91.43 | 96.09 | 93.71 | 1,167 |
| 90 | 91.39 | 96.59 | 93.92 | 2,233 |

A real tracker gets less: it must keep the same ID across the gap.

## What our tracker does under occlusion (code)

- ReID only for pairs with IoU >= `proximity_thresh` (`trackers/bot_sort.py:200,208`): appearance cannot re-find
  someone who reappears away from the predicted box.
- Appearance memory updates at fixed alpha 0.9 (`bot_sort.py:67-75`), also from mostly hidden crops.
- Lost tracks dropped after 30 frames.

## Options

| # | Option | Effort | Notes |
|---|---|---|---|
| 1 | Linear / [Gaussian-smoothed interpolation](https://arxiv.org/pdf/2202.13514) after tracking | small script | offline only |
| 2 | Compare `botsort`, `deepocsort`, `fasttrack` (in `cfg/trackers/`) | config only | for fair test set `use_byte`, `with_reid`, same ReID model on Deep OC-SORT |
| 3 | `track_buffer` 60-90 | config | more chance of wrong re-links |
| 4 | Lower `proximity_thresh` | config | lets ReID act farther away; more swap risk |
| 5 | Skip appearance update for low-score boxes in BoT-SORT | few lines | [Deep OC-SORT](https://arxiv.org/abs/2302.11813) already does it |
| 6 | NMS IoU 0.7 | flag | measured: miss rate of heavily overlapped people 38.4 -> 23.5 |
| 7 | Pseudo-depth association ([SparseTrack](https://arxiv.org/pdf/2306.05238), [PD-SORT](https://arxiv.org/html/2501.11288v1)) | porting | plausible for elevated fixed cameras; not tested |
| 8 | Head / visible-part joint detector ([head-based tracking](https://arxiv.org/pdf/2304.07705)) | new model, retrain | reported detection gain on CrowdHuman small (body AP +0.1); skip |

AFLink (global linking): sources disagree on MOT20 benefit; not a priority.

## Suggested ablation order

Same detector, one change at a time: baseline BoT-SORT -> NMS 0.7 -> buffer 60 -> deepocsort / fasttrack ->
best of these + interpolation. Report HOTA, AssA, IDF1, ID switches, IDs created.

## Limits

- Interpolation numbers are detection-level upper bounds, not tracking results.
- Option effects on ID switches are untested here.

## Reproduce

`python scripts/analyze-occlusion-gaps.py` (`--dets`, `--conf`).

## Unresolved questions

- Must tracking be online? Decides option 1.
