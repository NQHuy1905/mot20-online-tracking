# Training a ReID model on MOT20: methods and choice

Date: 2026-12-08. 4 web searches plus source files read from GitHub.

## Recommendation

Fine-tune the official `yolo26m-reid.pt` seed (same network the tracker uses now) with the standard strong
baseline: identity cross-entropy + batch-hard triplet, BNNeck, P x K sampling, square 448 input,
leave-one-sequence-out. Only the training data changes, so any difference is attributable.

## Methods found

| Method | Recipe | For us |
|---|---|---|
| Bag of Tricks strong baseline ([Luo et al.](https://arxiv.org/pdf/1903.07071)) | ID loss with label smoothing + triplet, BNNeck, P x K, warmup, random erasing | Core recipe; the YOLO26 ReID head is a BNNeck head |
| [BoT-SORT](https://github.com/NirAharon/BoT-SORT) MOT20 ReID (FastReID SBS-S50) | crops with visibility > 0.4; first half of each seq train, second half test; Adam 3.5e-4, 60 epochs, CircleSoftmax + hard triplet, GeM pooling, 384x128, backbone frozen at start | Reference recipe. Not used directly: FastReID is old, ResNeSt weights are another network, half split puts every scene and many identities in training |
| Ultralytics YOLO26 ReID ([PR 24906](https://github.com/ultralytics/ultralytics/pull/24906), closed unmerged) | `-reid.pt` seeds pretrained on LUPerson-NL + MSMT17; CE 0.1 smoothing + triplet 0.3; P=16 K=4; imgsz 448 square recommended; rectangular input warned against | Seed weights are released; training code is not in our clone |
| Occlusion-aware ReID (e.g. [OccluTrack](https://arxiv.org/html/2309.10360v2)) | pose or part guidance | More machinery; reported tracking gains are small and not isolated |

## Expected gain

Weak evidence. The one isolated figure found is from American football tracking
([arXiv 2511.09455](https://arxiv.org/pdf/2511.09455)): ReID fine-tuning +0.3 HOTA, +0.2 IDF1, far less than
detector fine-tuning. No clean MOT20 ablation found. Our own study: position beats appearance up to 15 frame
gaps, so gains can only come from long gaps and ambiguous crowds.

## Chosen setup

| Item | Value |
|---|---|
| Start | `yolo26m-reid.pt`, loaded with two small stand-in classes (head and model) outside the clone |
| Folds | 4, leave-one-sequence-out, same as the detector |
| Crops | GT pedestrians, visibility > 0.4, cropped as the tracker crops; up to 40 per identity spread over time |
| Input | 448x448, pixels / 255 |
| Loss | CE (smoothing 0.1) + batch-hard triplet (margin 0.3) on unit-length features, as upstream |
| Batch | P=24 identities x K=4 |
| Optimizer | Adam, 1e-4 backbone, 1e-3 new classifier, weight decay 5e-4, warmup + cosine, 120 epochs |
| Augmentation | flip, small shift/scale (detector box noise), color jitter, random erasing 0.5 |
| Selection | none: last epoch; held-out sequence only for evaluation |

Evaluation: (1) the ground-truth matching test on each held-out sequence; (2) tracking with the fold's ReID.
Controls needed: pretrained at 224 (current) and pretrained at 448, to separate input size from training.

## Limits

- Each fold still trains on the other sequence of the same scene: optimistic for new scenes.
- Search summaries only for papers; BoT-SORT configs and the Ultralytics PR files were read directly.

## Open questions

- Is a larger seed (`l`/`x`) worth its inference cost? Not tested.
- Would including low-visibility crops help or add label noise? Following BoT-SORT's 0.4 for now.
