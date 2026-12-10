# Worst identity failure per sequence

2026-12-08. Best tracker (TrackTrack defaults + fine-tuned detector and ReID). Worst = ground-truth person with the
most ID switches, counted as TrackEval does (total reproduces 2302). Pictures, timelines and full event list:
`eval/failures/`. Made by `scripts/plot-top-failures.py`.

## Cases

| Seq | Person | Switches / IDs | Missed frames | Visible < 30% | What happens |
|---|---|---|---|---|---|
| 01 | 29 | 6 / 7 | 79 of 332 | 165 | Walks in a tight group; two tracks sit on the same spot and trade. One full hiding of 36 frames: track stays put, person walks on, new ID |
| 02 | 177 | 12 / 13 | 1543 of 2596 | 2237 | Staff in orange vest, standing behind the crowd; hidden about 1100 frames in one stretch. New ID at most reappearances |
| 03 | 628 | 21 / 5 | 178 of 643 | 153 | Mostly one episode: IDs 768 and 722 alternate while the person is labelled 100% visible. 722 is a larger box reaching over the person behind |
| 05 | 834 | 18 / 9 | 1737 of 3315 | 2320 | Man standing still in the night crowd. IDs 127 and 203 alternate; later long misses, new ID at the same spot |

## Patterns, measured on all 2302 switches (groups overlap)

| Share | Pattern |
|---|---|
| 22% | back to an ID this person already had (trading between two tracks) |
| 23% | old ID's box still overlaps the person at the switch |
| 25% | no missed frame |
| 51% | gap of 1-30 frames (within the track buffer, still lost) |
| 24% | gap over 30 frames |
| 16% | person at least 50% visible throughout |

## What it means

- Two overlapping tracks trading: gap filling cannot help. Appearance must tell two overlapping people apart, and
  the crops hold both. Occlusion-augmented ReID targets this; untested.
- Long hiding (02, 05): no online setting recovers it; longer buffer and rematch gave no held-out gain.
- Dark crowds (03, 05): an oversized neighbour box can take the match when the person's own box drops. Likely a
  detection box quality problem; not tested.

## Limits

- Picking by most switches favours the trading pattern; use the all-switch table for how common things are.
- Causes are read from pictures and box positions; ReID distances were not inspected per case.
- Middle picture repeats a neighbour when the most hidden frame is the first or last of the switch.
