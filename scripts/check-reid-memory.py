"""onnxruntime GPU memory while the crowd keeps growing: whole-frame ReID batch against a fixed batch of 64.

    python scripts/check-reid-memory.py whole|fixed OUT.npy    (OUT.npy: features of one frame, to compare modes)
"""

import os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
from ultralytics.trackers.utils.reid import ReID

def used():
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True)
    return sum(int(m) for p, m in (l.split(", ") for l in out.split("\n") if l) if int(p) == os.getpid())

mode = sys.argv[1]
enc = ReID(str(Path(__file__).resolve().parents[1] / "weights/yolo26m-reid.onnx"), device="cuda:0")
print("model input shape", enc.model.session.get_inputs()[0].shape, "batch_size from code", enc.batch_size)
enc.batch_size = None if mode == "whole" else 64
rng = np.random.default_rng(0)
img = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
def dets(n):
    return np.c_[rng.uniform(100, 1800, n), rng.uniform(150, 900, n), rng.uniform(30, 90, n), rng.uniform(80, 250, n)].astype(np.float32)
t = time.time(); peak = 0
for i, n in enumerate(np.linspace(60, 260, 300).astype(int)):  # crowd that keeps growing
    enc(img, dets(int(n)))
    if i % 50 == 49:
        m = used(); peak = max(peak, m); print(f"{mode}: call {i+1}: {m} MiB", flush=True)
rng = np.random.default_rng(1); fixed = dets(150)
np.save(sys.argv[2], np.stack(enc(img, fixed)))
print(f"{mode}: peak {peak} MiB, {time.time()-t:.0f}s")
