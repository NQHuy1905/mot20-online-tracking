"""Miss rate against brightness of each ground-truth box, for clearly visible people only."""
import importlib.util, sys
from pathlib import Path
import cv2, numpy as np
root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("a", root / "scripts/analyze-worst-frames.py")
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an); ev = an.ev
runs = {"mot20_ft": "finetuned-yolo26x", "crowdhuman_e20": "crowdhuman-yolo26x-e20"}
rows = []  # seq, luma, contrast, visibility, height, found per run
for seq in ev.SEQS:
    gt = np.loadtxt(ev.SRC / seq / "gt/gt.txt", delimiter=",")
    dets = {k: np.load(root / f"eval/detector/{v}/{seq}.npz")["dets"] for k, v in runs.items()}
    n = int(np.load(root / f"eval/detector/finetuned-yolo26x/{seq}.npz")["frames"])
    frame_luma = []
    for f in range(1, n + 1, 10):
        g = cv2.imread(str(ev.SRC / seq / f"img1/{f:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
        frame_luma.append(g.mean()); H, W = g.shape
        here = gt[gt[:, 0] == f]
        res = {k: an.analyze_frame(here, d[d[:, 0] == f], 0.1, (W, H)) for k, d in dets.items()}
        ped = here[(here[:, 7] == 1) & (here[:, 6] == 1)]
        for i, p in enumerate(ped):
            x1, y1 = max(int(p[2]), 0), max(int(p[3]), 0); x2, y2 = min(int(p[2] + p[4]), W), min(int(p[3] + p[5]), H)
            if x2 - x1 < 2 or y2 - y1 < 2: continue
            c = g[y1:y2, x1:x2]
            rows.append((int(seq[-2:]), c.mean(), c.std(), p[8], p[5] * 1280 / max(W, H), *(res[k]["found"][i] for k in runs)))
    print(f"{seq}: mean frame brightness {np.mean(frame_luma):.1f} / 255 (range {min(frame_luma):.0f}-{max(frame_luma):.0f})", flush=True)
r = np.array(rows, float)
vis = r[:, 3] >= 0.6
print("\nClearly visible people (visibility >= 0.6), recall measured at conf 0.1")
for name, mask in (("night 03+05", np.isin(r[:, 0], (3, 5))), ("indoor 01+02", np.isin(r[:, 0], (1, 2)))):
    m = r[mask & vis]
    for lo, hi in ((0, 40), (40, 60), (60, 90), (90, 130), (130, 256)):
        b = m[(m[:, 1] >= lo) & (m[:, 1] < hi)]
        if len(b) > 100:
            print(f"{name:13s} box brightness {lo:3d}-{hi:3d}: n={len(b):6d} share={100*len(b)/len(m):5.1f}%  miss mot20_ft={100*(1-b[:,5].mean()):5.2f}  crowdhuman={100*(1-b[:,6].mean()):5.2f}  contrast={b[:,2].mean():.0f} height={b[:,4].mean():.0f}")
print("\nSame, by contrast (std of box pixels), night only")
m = r[np.isin(r[:, 0], (3, 5)) & vis]
for lo, hi in ((0, 15), (15, 25), (25, 40), (40, 256)):
    b = m[(m[:, 2] >= lo) & (m[:, 2] < hi)]
    if len(b) > 100:
        print(f"contrast {lo:3d}-{hi:3d}: n={len(b):6d} miss mot20_ft={100*(1-b[:,5].mean()):5.2f} crowdhuman={100*(1-b[:,6].mean()):5.2f} height={b[:,4].mean():.0f}")

files = sorted((root / "datasets/crowdhuman/yolo/images/train").glob("*.jpg"))[::5]
v = np.array([cv2.imread(str(f), cv2.IMREAD_REDUCED_GRAYSCALE_4).mean() for f in files])
print(f"\nCrowdHuman train sample n={len(v)}: median brightness {np.median(v):.0f}; "
      f"below 75 (MOT20-03 mean): {100*(v<75).mean():.1f}%; below 58 (MOT20-05 mean): {100*(v<58).mean():.1f}%")
