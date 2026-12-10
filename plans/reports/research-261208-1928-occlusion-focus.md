# Should we focus on occlusion, and how

2026-12-08. Current best tracker (TrackTrack defaults + fine-tuned detector and ReID), MOT20 train, held-out folds.
Updates `research-261207-1930-occlusion-handling.md`. 4 web searches (summaries only, pages not read).

## Verdict

Yes, for identity. Occlusion is the largest single factor in both misses and ID switches. Do not chase fully hidden
boxes with the detector. Order: gap filling (if offline is allowed), then ReID trained for occlusion, then
occlusion-aware association.

## Evidence

Source: `eval/tuning/occlusion-cost.txt` (`scripts/analyze-occlusion-cost.py`).

- Boxes with visibility < 0.3: 25% of ground truth, 66% of misses. Miss rate 64.8% below 0.1, 5% above 0.5.
- ID switches with visibility < 0.3 between last good match and switch: 66% (45% after a gap, 21% frame to frame).
  - Counted with plain per-frame IoU matching: 3968, more than TrackEval's 2302 (it favours keeping a match), so use
    the shares, not the count. Longer gaps are also more likely to contain a hidden frame by chance.

Ceilings (switches repaired with ground truth, against the same relabeling with nothing repaired):

| Repaired | HOTA | IDF1 |
|---|---|---|
| nothing (reference) | 63.97 | 78.58 |
| switches involving occlusion | 67.61 (+3.6) | 86.37 (+7.8) |
| other switches | 65.32 (+1.4) | 81.11 (+2.5) |
| all | 69.73 (+5.8) | 90.76 (+12.2) |

No real method reaches these.

## What was tried today

| Method | HOTA | IDF1 | ID sw | Verdict |
|---|---|---|---|---|
| actual | 62.95 | 78.68 | 2302 | |
| fill gaps <= 30 frames (offline) | 63.82 | 79.16 | 1680 | works |
| buffer 60 + fill (offline) | 63.91 | 79.50 | 1667 | best seen with default matching |
| rematch lost IDs by ReID + distance, best of 72 | 63.17 | 79.38 | 2325 | held-out 62.98: no gain |

Why rematch fails (`eval/tuning/rematch-candidates.txt`, `rematch-report.txt`):
- 199 of 2173 new tracks are a lost person returning.
- Median ReID distance to own lost track 0.64, to closest wrong one 0.61. Right one ranks first in 86 of 199.
- Best setting: 14 right, 29 wrong among checkable rematches.

ReID ranks first 87.7% at 30 frames in the earlier study but 43% here: these are the cases the tracker already failed.
ReID training used only crops with visibility > 0.4, with random erasing as the only occlusion stand-in
(`scripts/train-reid.py`).

## Options

| # | Option | Online | Effort | Evidence |
|---|---|---|---|---|
| 1 | Linear gap filling; then Gaussian smoothing ([StrongSORT](https://arxiv.org/pdf/2202.13514)) | no | small | measured +0.9 HOTA (linear) |
| 2 | Retrain ReID with person-over-person pasting and crops down to lower visibility | yes | GPU training x4 folds | untested; targets the measured failure |
| 3 | Occlusion-aware association: trust appearance less for covered boxes ([ROA-SORT](https://link.springer.com/article/10.1007/s13042-025-02909-1), [DOA-SORT](https://arxiv.org/pdf/2609.22706)) | yes | porting | papers only; DOA-SORT is a preprint, no-ReID protocol |
| 4 | Part-based ReID ([BPBreID](https://arxiv.org/abs/2211.03679), [KPR](https://arxiv.org/html/2407.18112v1)) | yes | large | no MOT20 tracking result found |
| 5 | Offline split-and-rejoin of tracks ([GTA](https://arxiv.org/abs/2411.08216v1)) | no | medium | sports data only; relies on the weak ReID |

## Unresolved questions

- Answered 2026-12-08: online only, so options 1 and 5 are excluded. ReID check at the switches (main report):
  corrected figures and the follow-up test are in `docs/mot20-reid-at-switches.md`.
