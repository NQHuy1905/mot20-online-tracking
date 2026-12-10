# MOT20 current failures and what to try next

Tracker analysed: fine-tuned detector + occlusion ReID + ReID on low-score boxes (`ft-tracktrack-reid-occ-lowfeat`, configs `tracktrack-reid-occ-b30w5-*`; before buffer 60 and ReID weight 0.7 were adopted),
leave-one-sequence-out, all four sequences. HOTA 63.59, DetA 66.21, AssA 61.23, IDF1 79.68, 2081 switches, 3126 IDs.
Pipeline stays online. Raw outputs: `eval/failures-occ/` (`missed.txt`, `ceilings.txt`, `switches.txt`,
`probes.txt`, `probes2.txt`, per-sequence `*-frames.jpg` / `*-timeline.png`).

## Where the score is lost

| Question | Answer |
|---|---|
| Association or detection? | Association. Fixing every switch with ground truth gives HOTA 69.70 (+6.1). Perfect IDs for hidden people alone: 67.96. For visible people alone: 65.54. |
| Who switches? | 45% hidden after a gap, 19% hidden frame to frame, 22% visible frame to frame, 14% visible after a gap (hidden = under 30% visible). |
| Missed ground truth | 13.7% of boxes. Miss rate 65% at visibility < 0.1, 23% at 0.1-0.3, 4.5-9% above 0.3. 66% of all misses are under 30% visible. |
| Box placement | Not a lever: matched IoU 0.81 mean, no bias. Mixing in the raw detector box: HOTA 63.54-63.57 (no change). |

### Why the misses happen

| Cause | Boxes | Share |
|---|---|---|
| Detector produced no box | 46214 | 29.6% |
| Its only box went to a track now on someone else, or drifted | 40416 | 25.9% |
| Box score 0.25-0.6, no track took it | 23137 | 14.8% |
| Box score <= 0.25, below the tracker floor | 21341 | 13.7% |
| Only a box that NMS removed | 13188 | 8.5% |
| Score 0.6-0.7, too weak to start a track | 6891 | 4.4% |
| Score >= 0.7, track not confirmed yet | 4686 | 3.0% |

False positives: 44182. 58% sit where nothing is annotated (many are real people outside the annotation, so this
is not all error), 36% are on a person but too loose (IoU 0.2-0.5), 6% are a second box on one person.

### Why the switches happen (2081 switches)

| Cause | Share |
|---|---|
| ReID prefers a wrong box | 33.6% |
| ReID prefers the right box, but another pairing won (493) or cost was over the match threshold (136) | 30.2% |
| Old track already dropped | 25.0% |
| Pair blocked: box overlap 0.1 or less | 7.4% |
| No competing box | 3.0% |
| No feature / no candidate | 0.8% |

Where ReID had to choose (1328 cases) the right box was closest in only 47% (kept IDs: 98%). Median distance right
0.48 vs wrong 0.47: for hidden people the features carry almost no signal. With a clean track memory the right box
is closest in 63%, but the memory is clean in only half the cases.

## What was tried since (all on cached boxes, same four folds, not tuned on a held-out split)

| Change | HOTA | IDF1 | IDSW | Verdict |
|---|---|---|---|---|
| current | 63.59 | 79.68 | 2081 | baseline |
| detector box mix 0.5 / 1.0 | 63.57 / 63.54 | 79.67 / 79.66 | 2115 / 2176 | no gain |
| memory gate, skip update when covered > 0.2 / 0.4 / 0.6 | 62.92 / 63.31 / 63.45 | 78.46 / 79.16 / 79.42 | 2349 / 2197 / 2071 | worse |
| memory alpha 0.9 / 0.98 | 63.31 / 63.60 | 79.23 / 79.69 | 2052 / 2165 | no gain |
| gallery of 8 features, best / half and half | 62.71 / 63.26 | 78.16 / 79.05 | 2206 / 2107 | worse |
| gallery, only uncovered samples, best / half | 62.96 / 63.33 | 78.56 / 79.16 | 2212 / 2121 | worse |
| penalty_p 0.0 / 0.1 | 63.34 / 63.40 | 79.45 / 79.44 | 2328 / 2213 | worse |
| match_thresh 0.8 | 63.13 | 79.27 | 2240 | worse |
| lost_match_thr 0.9 | 62.85 | 78.97 | 2222 | worse |
| reid_weight 0.7 / 0.8 | 63.77 / 63.67 | 80.19 / 79.94 | 2198 / 2497 | small gain at 0.7, inconsistent per sequence |
| track_buffer 60 / 90 | 63.76 / 63.80 | 80.17 / 80.17 | 2105 / 2110 | small gain (+0.2 HOTA, +0.5 IDF1) |
| buffer 60 + reid_weight 0.7 | 63.95 | 80.71 | 2193 | best so far: +0.36 HOTA, +1.03 IDF1 |
| buffer 90 + reid_weight 0.7 | 63.98 | 80.83 | 2212 | best of the 16-setting grid |
| start tracks lower: track_high 0.5 / new_track 0.7 | 63.72 | 79.91 | 2123 | +0.13, DetA +0.12 |
| start tracks lower: high 0.5 new 0.6 / 0.5 / high 0.4 new 0.5 | 63.57 / 63.51 / 63.31 | 79.47 / 79.25 / 78.91 | 2391 / 2510 / 2650 | worse, IDs 3589-4005 (from 3126) |

Buffer 60 with weight 0.7 was confirmed by a live run on four folds (HOTA 63.95, IDF1 80.71, 2193 switches, same as replay); weight 0.6 was adopted instead because it keeps ID switches at 2089 (confirmed live: HOTA 63.58, IDF1 80.01, 2992 IDs; report step 27). Leave-one-sequence-out check of the 16-setting grid (buffer 30/45/60/90 x reid_weight 0.5-0.8; setting
chosen on three sequences, scored on the fourth), `probes3.txt`:

| Held out | Chosen on the other three | HOTA | vs current |
|---|---|---|---|
| 01 | buffer 90, weight 0.7 | 70.42 | +0.89 |
| 02 | buffer 90, weight 0.7 | 57.91 | +0.20 |
| 03 | buffer 90, weight 0.8 | 65.34 | -0.83 |
| 05 | buffer 90, weight 0.5 | 63.57 | +0.30 |

Mean +0.14. The loss on 03 comes from picking weight 0.8, which gains on 02 only. Buffer 60-90 with weight 0.7 is
better than current on 01 (+0.9), 02 (+0.2) and 05 (+0.6) and flat on 03 (-0.04 to -0.11). The gain is real but small
(about +0.3 HOTA, +1 IDF1), and ID switches rise about 5% (2081 to ~2200) while IDs fall (3126 to ~3000).
Letting weaker boxes start tracks does not help: only DetA moves, and the extra tracks cost more in AssA.

## Hidden-person ReID retrain (option 3): no gain

`train-reid.py --hidden`, four folds, 120 epochs each, same detector and tracker settings as the buffer 60, weight 0.7 pipeline (before weight 0.6 was chosen).
Three changes at once (not tested apart): 40 crops per person at 10-40% visible (62.7k crops against 18k), another
person pasted over 70% of visible crops (was 50%), and half of every batch made of people who overlap one person in
the video (neighbour sampler, mean 14-21 overlapping people each), so the triplet loss trains against the people the
tracker confuses.

| | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | IDs |
|---|---|---|---|---|---|---|---|
| occlusion ReID, weight 0.7 | 63.95 | 66.02 | 62.09 | 81.80 | 80.71 | 2193 | 2996 |
| hidden-person ReID | 64.00 | 66.03 | 62.18 | 81.84 | 80.78 | 2205 | 3035 |

By sequence HOTA: 01 +0.13, 02 -0.07, 03 -0.21, 05 +0.21. Matching test (`eval/reid-discrimination-hidden/`): right
person among confusable candidates +0.2 to +0.4 points at gaps 5-60 frames; for pairs where either view is under 30%
visible 86.5% against 86.2%; nearest wrong neighbour passes the BoT-SORT gate (cos <= 0.4) 17.2% against 19.3%.
That is a small better separation of wrong neighbours that did not carry into tracking. Single training run per fold,
no seed variation measured, so differences this size are noise. Not adopted.

Reading: more hidden crops and harder negatives did not make hidden people recognisable, which fits the earlier
finding that the box of a hidden person mostly shows the people in front of them. ReID is near its ceiling for
this case; what is left is motion and detection (options 4 and 5 below).

## Motion for hidden people (option 5): no gain

Hypothesis: a hidden person's own motion is a poor guide, so borrow the motion of the people around them.
Ground truth only (`scripts/analyze-motion-prediction.py`, 145k person pairs with a confusable neighbour, output
`eval/failures-occ/motion.txt`, `motion-grid.txt`): predict the box at t+gap, then pick, among everyone whose true box
overlaps the person's, the one nearest the prediction; share picked right (%):

| Gap (frames) | stand still | own velocity | crowd flow | half and half |
|---|---|---|---|---|
| 5 | 97.9 | 99.9 | 98.5 | 99.7 |
| 15 | 79.6 | 97.7 | 88.0 | 95.2 |
| 30 | 56.6 | 87.7 | 72.4 | 83.6 |
| 60 | 42.5 | 63.4 | 54.3 | 63.3 |

Crowd flow (median velocity of people within 2 box heights) is worse than own velocity at every gap: people in MOT20
crowds do not move together. Damping the speed while hidden hurts (30 frames: 87.7 -> 86.8 at 0.98 per frame, 78.6 at
0.95). Velocity window 5 / 10 / 25 frames: 88.4 / 87.7 / 86.8, so the window barely matters.

The tracker already extrapolates lost tracks with the Kalman velocity (only width and height speeds are zeroed). Replay
(`probes4.txt`, base settings of before step 27): velocity from the last 5 / 10 / 25 boxes HOTA 62.76 / 62.97 / 63.61
(current 63.59); standing still 62.89. The Kalman velocity is as good as any.

Last motion variant: weight appearance more for tracks lost for some time, since position is weakest after a long gap
(`probes5.txt`, adopted settings, HOTA 63.95 / IDF1 80.71 / 2193 switches):

| ReID weight for tracks lost at least | 0.8 | 0.9 |
|---|---|---|
| 5 frames | 63.95, 80.71, 2236 | 63.97, 80.80, 2326 |
| 15 frames | 63.95, 80.74, 2209 | 63.99, 80.83, 2272 |
| 30 frames | 63.95, 80.71, 2226 | 63.93, 80.74, 2265 |

(HOTA, IDF1, switches.) At best +0.04 HOTA with more switches: noise. Not adopted.

## Ranked options

| # | Option | Evidence | Expected gain | Online | Cost |
|---|---|---|---|---|---|
| 1 | buffer 60 + reid_weight 0.7 (live HOTA 63.95, IDF1 80.71, 2193 switches; weight 0.6 adopted instead to keep switches low, report step 27) | +0.36 HOTA, +1.03 IDF1 on replay; leave-one-out mean +0.14 (+0.3 with fixed setting, 3 of 4 sequences up) | small | yes | one live run to confirm |
| 2 | ~~Let weaker boxes start tracks~~ | tested: best +0.13 HOTA (high 0.5), others worse, IDs up to 4005 | none | yes | done |
| 3 | ~~Train ReID for the hidden case~~ (tested, no gain, see above): harder occlusion, more crops under 30% visible, triplet loss across overlapping neighbours | ReID right-box rate 47% at switches, hidden people are 64% of switches | AssA; the largest ceiling (+4.4 HOTA for hidden, +6.1 all) but ReID alone will not reach it | yes | full retrain on four folds |
| 4 | Detector trained for crowded hidden people (more epochs, higher resolution, hard-example weighting) | 30% of misses have no box; miss rate 65% at < 0.1 visible | DetA | yes | full retrain |
| 5 | ~~Better motion for hidden people~~ | tested: crowd flow worse than own velocity, damping and recent velocity worse, ReID weight by time lost +0.04 | none | yes | done |

Ruled out by measurement: crowd-flow motion, lost-track velocity and damping, ReID weight by time lost, hidden-person ReID, lower start thresholds, detector box output, memory gating, memory alpha, gallery matching, lower penalty_p,
higher match_thresh, higher lost_match_thr. Offline gap filling would add about +0.9 HOTA (`ceilings.txt`) but it is
not online and is excluded.

Unresolved: how much of the 58% "false positives on unannotated areas" is real people left out of the ground
truth (this would cap DetA no matter what is done); whether buffer 60 + reid_weight 0.7 holds in a live run (replay equals live, so likely).
