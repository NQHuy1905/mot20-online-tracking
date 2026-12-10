# AI retrospective

> Draft written from the session transcript and run results. Edit it to match your own experience before submitting, especially the statements about what you did yourself.

## Where AI helped most

AI sped up iteration: setting up CUDA 12.8, writing the four-fold training and TrackEval scoring scripts, and reading the Ultralytics source to find where to intervene, then patching from outside with monkeypatches instead of editing the library. It worked best when it **measured before explaining**. "Why is ReID worse?" was answered with a ground-truth script: ReID beats last position only after about 30 lost frames. "Why does one frame take 2 seconds?" was answered by timing each stage: resizing person crops on the CPU was the bottleneck, and moving it to the GPU cut 603 ms to 46 ms with identical results. Analysing 2302 ID switches showed 40% happened because the box had no ReID feature, which moved the work from "retrain ReID" to "compute ReID for low-score boxes".

## What I had to verify myself

- **Numbers**: parameter searches replayed cached boxes, so each chosen setting was re-run live on four folds; results matched the replay to the second decimal.
- **Optimism of tuning**: I had to ask for a held-out check (choose on 3 sequences, score the 4th); the gain shrank to +0.14 HOTA.
- **Online constraint**: offline gap filling (HOTA 63.82) was excluded from the pipeline.
- **Trade-off**: AI produced the HOTA versus ID-switch table; keeping `reid_weight` 0.6 was my decision.
- **Sources**: URLs and paper titles were re-checked with `curl`.

## Where AI was wrong or incomplete

1. A probe filter, "lost frames", matched no experiment, so only the baselines ran and about 15 minutes were lost.
2. A waiting script used `pgrep -f`, matched its own command line and never finished.
3. A zsh loop did not split words, merged "01 0" into one argument and broke the training command.
4. One answer table had a misaligned row and had to be resent.
5. While writing these submission documents, the first draft called the tracker failure pictures "20 worst frames per sequence" (they are the worst ID-switch cases) and included a tracker comparison not in the data; both were corrected against the full report.
6. The reason for keeping `reid_weight` 0.6 ("ID switches matter more than HOTA") was inferred by AI from my question; I need to confirm it is my reason.

Lesson: AI finds the right cause when forced to measure, but is confident about small details (filter names, figure labels, comparisons). Every number and label in the final documents needs checking against the result files.
