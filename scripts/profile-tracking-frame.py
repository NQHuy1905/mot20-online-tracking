"""Time each stage of one tracked MOT20-05 frame (ms per frame, averaged after warmup).

Does not import reid_tracking_patches, so it times the stock CPU crop resize.
"""
import sys
import time
from collections import defaultdict
from itertools import islice
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.trackers.utils.gmc import GMC
from ultralytics.trackers.utils.reid import ReID
from ultralytics.trackers.track_tracker import TRACKTRACK

root = Path(__file__).resolve().parents[1]
T, N = defaultdict(float), defaultdict(int)

def timed(name, fn):
    def wrapper(*a, **k):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        T[name] += time.perf_counter() - t
        return out
    return wrapper

GMC.apply = timed("camera motion compensation", GMC.apply)
ReID._crop_detections = staticmethod(timed("reid: cut crops", ReID._crop_detections))
ReID._crops_to_tensor = timed("reid: resize crops (CPU) and copy to GPU", ReID._crops_to_tensor)
ReID.__call__ = timed("reid: total", ReID.__call__)
TRACKTRACK.update = timed("tracker update: total", TRACKTRACK.update)

def setup(predictor):
    enc = predictor.trackers[0].encoder
    enc.batch_size = 64
    if not hasattr(enc, "_timed"):
        enc._timed = True
        enc.model.forward = timed("reid: network", enc.model.forward)

model = YOLO(str(root / "runs/detect-finetune/yolo26x-holdout-MOT20-05/weights/last.pt"))
model.add_callback("on_predict_batch_start", setup)
results = model.track(source=str(root / "datasets/mot20_raw/MOT20/train/MOT20-05/img1"), stream=True, persist=True,
                      tracker=str(root / "configs/reid-folds/tracktrack-reid-ft-MOT20-05.yaml"), classes=[0], conf=0.1,
                      imgsz=1280, max_det=1000, device="0", verbose=False)
WARM, FRAMES = 10, 60
speed, boxes, t0 = defaultdict(float), 0, None
for i, r in enumerate(islice(results, WARM + FRAMES)):
    if i + 1 == WARM:
        T.clear()
        t0 = time.perf_counter()
    elif i >= WARM:
        for k, v in r.speed.items():
            speed[k] += v
        boxes += len(r.boxes)
total = (time.perf_counter() - t0) / FRAMES * 1000
print(f"tracked boxes per frame: {boxes / FRAMES:.0f}")
print(f"TOTAL per frame: {total:.0f} ms")
for k, v in speed.items():
    print(f"detector {k}: {v / FRAMES:.0f} ms")
for k, v in T.items():
    print(f"{k}: {v / FRAMES * 1000:.0f} ms")
