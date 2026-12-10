"""How well does the ReID model tell MOT20 people apart, compared with box position alone?

Uses ground-truth boxes and identities. For a person seen in frame t, the candidates in frame t+gap are all
pedestrians overlapping that person's true box there (IoU > 0.1), i.e. the ones a tracker could confuse.
Appearance picks the candidate with the smallest cosine distance; position picks the largest IoU with the box
at frame t (no motion model, so a weaker baseline than a tracker's Kalman filter).

    run --seq MOT20-01 --out DIR     embed and record pairs for one sequence, at several ReID input sizes
    run ... --weights M --label L    the same for one 448x448 model, e.g. a fine-tuned fold model
    report --out DIR [DIR ...]       pooled tables
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/mot20_raw/MOT20/train"
SIZES = {"224x224 (tracker now)": (224, 224), "448x448": (448, 448), "448x224": (448, 224)}  # height, width
GAPS = [1, 5, 15, 30, 60]
ANCHORS = 30  # frames t per sequence


def iou(a, boxes):
    """IoU of one xyxy box against many."""
    lt, rb = np.maximum(a[:2], boxes[:, :2]), np.minimum(a[2:], boxes[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
    return inter / (area(a) + area(boxes) - inter + 1e-9)


def run(args):
    from ultralytics.trackers.utils.reid import ReID

    gt = np.loadtxt(SRC / args.seq / "gt/gt.txt", delimiter=",")  # frame,id,x,y,w,h,flag,class,visibility
    gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
    last = int(gt[:, 0].max())
    anchors = np.linspace(1, last - max(GAPS), ANCHORS).astype(int)
    frames = sorted({int(t + g) for t in anchors for g in [0, *GAPS]})

    enc = ReID(str(args.weights or ROOT / "weights/yolo26m-reid.onnx"), device="cuda:0")
    enc.batch_size = 64
    rows = {f: gt[gt[:, 0] == f] for f in frames}
    boxes = {f: np.c_[r[:, 2:4], r[:, 2:4] + r[:, 4:6]] for f, r in rows.items()}

    records = []
    for name, size in ({args.label: (448, 448)} if args.weights else SIZES).items():
        enc.imgsz = size
        feats = {}
        for f in frames:
            img = cv2.imread(str(SRC / args.seq / "img1" / f"{f:06d}.jpg"))
            xywh = np.c_[rows[f][:, 2:4] + rows[f][:, 4:6] / 2, rows[f][:, 4:6]].astype(np.float32)
            e = np.stack([v if v is not None else np.full(512, np.nan) for v in enc(img, xywh)])
            feats[f] = e / np.linalg.norm(e, axis=1, keepdims=True)
        for t in anchors:
            for g in GAPS:
                a, b = rows[t], rows[t + g]
                index = {int(i): k for k, i in enumerate(b[:, 1])}
                for k, pid in enumerate(a[:, 1].astype(int)):
                    if pid not in index:
                        continue
                    true = index[pid]
                    cand = np.flatnonzero(iou(boxes[t + g][true], boxes[t + g]) > 0.1)
                    dist = 1 - feats[t + g] @ feats[t][k]
                    if np.isnan(dist[true]):
                        continue
                    others = cand[cand != true]
                    everyone = np.delete(np.arange(len(b)), true)
                    records.append({
                        "seq": args.seq, "size": name, "gap": g, "visibility": min(a[k, 8], b[true, 8]),
                        "neighbours": len(others), "same": dist[true],
                        "nearest_other": np.nanmin(dist[others]) if len(others) else np.nan,
                        "appearance_right": bool(dist[true] <= np.nanmin(dist[cand])),
                        "position_right": bool(cand[np.argmax(iou(boxes[t][k], boxes[t + g][cand]))] == true),
                        "right_among_all": bool(dist[true] <= np.nanmin(dist[everyone])) if len(everyone) else True,
                        "true_iou": float(iou(boxes[t][k], boxes[t + g][[true]])[0]),
                    })
        print(f"{args.seq} {name}: done", flush=True)
    Path(args.out[0]).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(Path(args.out[0]) / f"{args.seq}.csv", index=False)


def report(args):
    d = pd.concat(pd.read_csv(p) for out in args.out for p in sorted(Path(out).glob("MOT20-*.csv")))
    pct = lambda s: round(100 * s.mean(), 1)
    crowded = d[d.neighbours > 0]
    print(f"pairs per size: {len(d) // d['size'].nunique()}, with a confusable neighbour: "
          f"{pct(d.neighbours > 0)}%")
    print("\nRight person picked among confusable candidates (%), by frame gap")
    t = crowded.groupby(["size", "gap"])[["appearance_right", "position_right"]].agg(pct)
    print(t.unstack(0).to_string())
    crowded = crowded.assign(vis=pd.cut(crowded.visibility, [-1, 0.3, 0.7, 1.01], labels=["<0.3", "0.3-0.7", ">0.7"]))
    print("\nSame, by lower visibility of the two views")
    print(crowded.groupby(["vis", "size"], observed=True)["appearance_right"].agg(pct).unstack().to_string())
    print(crowded[crowded["size"] == d["size"].iloc[0]].groupby("vis", observed=True)["position_right"].agg(pct))
    print("\nRight person among everyone in the frame (%), by frame gap")
    print(d.groupby(["size", "gap"])["right_among_all"].agg(pct).unstack().to_string())
    print("\nPairs passing the trackers' appearance gates (%): same person / nearest different neighbour")
    for limit, who in [(0.2, "Deep OC-SORT"), (0.4, "BoT-SORT")]:
        for size, s in d.groupby("size"):
            for g in (1, 30):
                x = s[s.gap == g]
                print(f"  cos dist <= {limit} ({who:12s}) {size:22s} gap {g:2d}: "
                      f"{pct(x.same <= limit):5.1f} / {pct(x.nearest_other.dropna() <= limit):5.1f}")
    one = d[d["size"] == d["size"].iloc[0]]
    print("\nShare of true pairs where the box at t already overlaps the new box by IoU >= 0.5 (%)")
    print(one.assign(ok=one.true_iou >= 0.5).groupby("gap")["ok"].agg(pct).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "report"])
    ap.add_argument("--seq")
    ap.add_argument("--out", nargs="+", default=[str(ROOT / "eval/reid-discrimination")])
    ap.add_argument("--weights", help="static 448x448 ONNX model to test instead of the pretrained sizes")
    ap.add_argument("--label", default="fine-tuned 448x448")
    args = ap.parse_args()
    run(args) if args.mode == "run" else report(args)


if __name__ == "__main__":
    main()
