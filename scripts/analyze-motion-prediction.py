"""Would crowd motion predict where a hidden person comes back better than the person's own motion?

Ground truth only (no detector, no tracker). For a person seen at frame t, predict the box at t+gap three ways:
  stay   the box at t
  own    the box at t moved by the person's own velocity over the last WINDOW frames
  flow   the same, with the median velocity of the people around them (those with a velocity, within RADIUS box heights)
  blend  half own, half flow
Then, as a tracker would: among all pedestrians whose true box at t+gap overlaps the person's true box (IoU > 0.1),
pick the one with the largest IoU with the prediction, and count how often it is the right person.
Tables: by gap, and by how hidden the person is at t+gap.

    python scripts/analyze-motion-prediction.py [--window 10] [--radius 2.0] [--damp 1.0]
"""

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/mot20_raw/MOT20/train"
SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
GAPS = [5, 15, 30, 60]


def iou(a, b):
    """IoU of one xyxy box `a` against many `b`."""
    lt, rb = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    return inter / ((a[2:] - a[:2]).prod() + (b[:, 2:] - b[:, :2]).prod(1) - inter)


def move(box, v, steps, damp=1.0):
    """Box (x, y, w, h by top-left) with its center moved by v per frame, the speed shrinking by `damp` every frame."""
    x, y, w, h = box
    dist = steps if damp == 1.0 else (1 - damp**steps) / (1 - damp)
    return np.array([x + v[0] * dist, y + v[1] * dist, x + v[0] * dist + w, y + v[1] * dist + h])


def run(seq, window, radius, every, damp):
    gt = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")
    gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
    frames = {int(f): gt[gt[:, 0] == f] for f in np.unique(gt[:, 0])}
    rows = []
    for t in sorted(frames)[window::every]:
        now, before = frames[t], frames.get(t - window)
        if before is None:
            continue
        ids_before = {int(r[1]): r for r in before}
        known = [r for r in now if int(r[1]) in ids_before]
        if len(known) < 4:
            continue
        pos = np.array([[r[2] + r[4] / 2, r[3] + r[5] / 2] for r in known])
        vel = np.array([[(r[2] + r[4] / 2) - (ids_before[int(r[1])][2] + ids_before[int(r[1])][4] / 2),
                         (r[3] + r[5] / 2) - (ids_before[int(r[1])][3] + ids_before[int(r[1])][5] / 2)] for r in known]) / window
        for g in GAPS:
            later = frames.get(t + g)
            if later is None:
                continue
            by_id = {int(r[1]): r for r in later}
            boxes = np.c_[later[:, 2:4], later[:, 2:4] + later[:, 4:6]]
            for k, r in enumerate(known):
                if int(r[1]) not in by_id:
                    continue
                true = by_id[int(r[1])]
                tb = np.array([true[2], true[3], true[2] + true[4], true[3] + true[5]])
                near = np.nonzero((np.hypot(*(pos - pos[k]).T) < radius * r[5]) & (np.arange(len(known)) != k))[0]
                own = vel[k]
                flow = np.median(vel[near], axis=0) if len(near) >= 3 else own
                cand = iou(tb, boxes) > 0.1
                if cand.sum() < 2:
                    continue  # nothing to confuse it with
                out = {"seq": seq, "gap": g, "vis": true[8]}
                for name, v in [("stay", np.zeros(2)), ("own", own), ("flow", flow), ("blend", (own + flow) / 2)]:
                    pred = move(r[2:6], v, g, damp)
                    score = np.where(cand, iou(pred, boxes), -1)
                    out[name] = later[score.argmax(), 1] == r[1]
                    out[name + "_iou"] = iou(pred, tb[None])[0]
                rows.append(out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=10, help="frames the velocity is measured over")
    ap.add_argument("--radius", type=float, default=2.0, help="neighbour distance, in box heights")
    ap.add_argument("--damp", type=float, default=1.0, help="speed kept each frame while hidden (1 = constant velocity)")
    ap.add_argument("--every", type=int, default=25, help="anchor frames")
    args = ap.parse_args()
    import pandas as pd

    df = pd.DataFrame([r for s in SEQS for r in run(s, args.window, args.radius, args.every, args.damp)])
    names = ["stay", "own", "flow", "blend"]
    print(f"pairs with a confusable neighbour: {len(df)}, window {args.window}, radius {args.radius}, damp {args.damp}\n")
    print("right person picked by position alone (%), by frame gap")
    print((df.groupby("gap")[names].mean() * 100).round(1).to_string(), "\n")
    df["hidden"] = pd.cut(df.vis, [-1, 0.3, 0.7, 1.01], labels=["<0.3", "0.3-0.7", ">0.7"])
    print("same, by visibility of the person at t+gap, gaps 15 and 30")
    print((df[df.gap.isin([15, 30])].groupby("hidden", observed=True)[names].mean() * 100).round(1).to_string(), "\n")
    print("mean IoU of the prediction with the true box, by gap")
    print(df.groupby("gap")[[n + "_iou" for n in names]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
