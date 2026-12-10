"""CPU resize (stock) vs GPU resize (patched) on the same crops: pixel and embedding differences, and time."""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics.trackers.utils.reid import ReID
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
stock = ReID._crops_to_tensor
from reid_tracking_patches import crops_to_tensor_on_gpu
seq = root / "datasets/mot20_raw/MOT20/train/MOT20-05"
gt = np.loadtxt(seq / "gt/gt.txt", delimiter=",")
g = gt[(gt[:, 0] == 1000) & (gt[:, 7] == 1)]
dets = np.c_[g[:, 2] + g[:, 4] / 2, g[:, 3] + g[:, 5] / 2, g[:, 4], g[:, 5]].astype(np.float32)
enc = ReID(str(root / "runs/reid-finetune/holdout-MOT20-05/yolo26m-reid-448.onnx"))
enc.batch_size = 64
crops = [c for c in enc._crop_detections(cv2.imread(str(seq / "img1/001000.jpg")), dets) if c.size]
out = {}
for name, fn in (("cpu", stock), ("gpu", crops_to_tensor_on_gpu)):
    fn(enc, crops)
    t = time.perf_counter()
    for _ in range(5):
        x = fn(enc, crops); torch.cuda.synchronize()
    print(f"{name} resize: {(time.perf_counter() - t) / 5 * 1000:.0f} ms for {len(crops)} crops")
    out[name] = x
print(f"max pixel difference (0-1 scale): {(out['cpu'] - out['gpu']).abs().max().item():.2e}")
feats = {}
for name, fn in (("cpu", stock), ("gpu", crops_to_tensor_on_gpu)):
    ReID._crops_to_tensor = fn
    feats[name] = np.stack(enc(cv2.imread(str(seq / "img1/001000.jpg")), dets))
print(f"min embedding cosine: {(feats['cpu'] * feats['gpu']).sum(1).min():.7f}")
