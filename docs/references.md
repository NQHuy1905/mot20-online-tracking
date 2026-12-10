# References

Access date: 2026-12-10. Each URL returned HTTP 200 to `curl` on this day; for the arXiv papers the page title matches the name below. This confirms the page exists and the title is right, not that the full text was re-read.

## Data

| Source | URL | Used for | Licence / note |
|---|---|---|---|
| MOT20 (MOTChallenge) | https://motchallenge.net/data/MOT20/ | Benchmark, labels of the 4 train sequences | MOTChallenge terms; test set has no public labels |
| MOT20 Kaggle copy | https://www.kaggle.com/datasets/ismailelbouknify/mot-20 | Copy actually downloaded (`datasets/mot20_raw`) | Specified by the task |
| MOT20 leaderboard | https://motchallenge.net/results/MOT20/MOT20_results.csv | Rough sanity check only; not used for training or tuning | Test scores come from the server without public labels, so they are not comparable with the train scores here |
| CrowdHuman | https://www.crowdhuman.org/ | Extra detector training data (one experiment) | CC BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/ |
| CrowdHuman (download) | https://huggingface.co/datasets/sshao0516/CrowdHuman | Where it was actually downloaded | As above |

## Models and libraries

| Source | URL | Used for |
|---|---|---|
| Ultralytics (commit `a8aeae8b`, version 8.4.229) | https://github.com/ultralytics/ultralytics | YOLO26x, TrackTrack, BoT-SORT, detector training; AGPL-3.0 licence: https://github.com/ultralytics/ultralytics/blob/main/LICENSE |
| Track mode docs | https://docs.ultralytics.com/modes/track/ | Tracker parameters |
| YOLO26 docs | https://docs.ultralytics.com/models/yolo26/ | Detector model |
| Weights (`yolo11x.pt`, `yolo26x.pt`, `yolo26m-reid.onnx`, `yolo26m-reid.pt`) | https://github.com/ultralytics/assets/releases/tag/v8.4.0 | Initial detector and ReID weights |
| TrackEval (commit `12c8791b`) | https://github.com/JonathonLuiten/TrackEval | HOTA, CLEAR, Identity |
| PyTorch 2.11.0 | https://pytorch.org | Training and inference |
| ONNX Runtime 1.26.0 | https://onnxruntime.ai | ReID model inference |

## Papers

| Paper | URL | Used for |
|---|---|---|
| Dendorfer et al., "MOT20: A benchmark for multi object tracking in crowded scenes", 2020 | https://arxiv.org/abs/2003.09003 | Dataset description |
| Shim et al., "Focusing on Tracks for Online Multi-Object Tracking", CVPR 2025 | https://openaccess.thecvf.com/content/CVPR2025/papers/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.pdf | TrackTrack method (implemented in Ultralytics) |
| Aharon et al., "BoT-SORT: Robust Associations Multi-Pedestrian Tracking", 2022 | https://arxiv.org/abs/2206.14651 | Baseline tracker |
| Luiten et al., "HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking", 2020 | https://arxiv.org/abs/2009.07736 | Main metric |
| Ristani et al., "Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking", 2016 | https://arxiv.org/abs/1609.01775 | IDF1 |
| Bernardin & Stiefelhagen, "Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics", 2008 | https://jivp-eurasipjournals.springeropen.com/articles/10.1155/2008/246309 | MOTA, ID switches |
| Shao et al., "CrowdHuman: A Benchmark for Detecting Human in a Crowd", 2018 | https://arxiv.org/abs/1805.00123 | CrowdHuman data |
| Luo et al., "Bag of Tricks and A Strong Baseline for Deep Person Re-identification", 2019 | https://arxiv.org/abs/1903.07071 | ReID training recipe (BNNeck, label smoothing, triplet) |

Note: first author and year of 7 of the 8 papers were checked against the arXiv or CVF page on 2026-12-10. The CLEAR MOT page (Springer) returned 200 but its author metadata could not be read with `curl`; the names Bernardin & Stiefelhagen and the year 2008 are from the writer's knowledge. **[confirm]** this row before submitting.
