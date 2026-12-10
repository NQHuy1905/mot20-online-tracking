"""How long people stay hidden on MOT20 train, and how much gap interpolation could recover at best.

Uses ground-truth identities to link detections, so the interpolation numbers are an upper bound: a real tracker
also has to give the person the same ID before and after the gap.
"""

import argparse
import importlib.util
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).with_name("analyze-worst-frames.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
ev = an.ev

LIMITS = (5, 10, 30, 60, 90)
BINS = (("1-5", 1, 5), ("6-30", 6, 30), ("31-60", 31, 60), ("61-90", 61, 90), (">90", 91, 10**9))


def runs(flags):
    """(start, length) of every run of True in a boolean array."""
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)))
    return list(zip(edges[::2], edges[1::2] - edges[::2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default=str(ev.ROOT / "eval/detector/finetuned-yolo26x"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    hidden, gaps = [], defaultdict(int)  # hidden-run lengths; missed frames by (bin, kind)
    n_gt = n_found = n_fp = 0
    gain = {k: [0, 0] for k in LIMITS}  # recovered, new false positives
    for seq in ev.SEQS:
        gt = np.loadtxt(ev.SRC / seq / "gt/gt.txt", delimiter=",")
        data = np.load(Path(args.dets) / f"{seq}.npz")
        dets, n_frames = data["dets"], int(data["frames"])
        size = cv2.imread(str(ev.SRC / seq / "img1/000001.jpg")).shape[1::-1]
        tracks = defaultdict(list)  # id -> [frame, visibility, gt box, matched det box or None]
        for f in range(1, n_frames + 1):
            here = gt[gt[:, 0] == f]
            r = an.analyze_frame(here, dets[dets[:, 0] == f], args.conf, size)
            n_fp += r["fp"]
            peds = here[(here[:, 7] == 1) & (here[:, 6] == 1)]
            matched = iter(r["matched_boxes"])
            for p, found in zip(peds, r["found"]):
                box = np.r_[p[2:4], p[2:4] + p[4:6]]
                tracks[int(p[1])].append((f, p[8], box, next(matched) if found else None))
        for rows in tracks.values():
            vis = np.array([v for _, v, _, _ in rows])
            hidden += [length for _, length in runs(vis < 0.3)]
            missed = np.array([d is None for *_, d in rows])
            n_gt += len(rows)
            n_found += int((~missed).sum())
            for start, length in runs(missed):
                end = start + length  # index of the first detected row after the gap
                inside = start > 0 and end < len(rows)
                label = next(name for name, lo, hi in BINS if lo <= length <= hi)
                gaps[(label, "between detections" if inside else "start or end of track")] += int(length)
                if not inside:
                    continue
                f0, a = rows[start - 1][0], rows[start - 1][3]
                f1, b = rows[end][0], rows[end][3]
                for k in LIMITS:
                    if length > k:
                        continue
                    for f, _, g, _ in rows[start:end]:
                        box = a + (b - a) * (f - f0) / (f1 - f0)
                        ok = ev.iou_matrix(box[None], g[None])[0, 0] >= 0.5
                        gain[k][0 if ok else 1] += 1
        print(f"{seq}: done", flush=True)

    hidden = np.array(hidden)
    print(f"\nHidden stretches (visibility < 0.3): {len(hidden)}, median {np.median(hidden):.0f} frames, "
          f"75th {np.percentile(hidden, 75):.0f}, 90th {np.percentile(hidden, 90):.0f}")
    print(f"share longer than 30 frames: {100 * (hidden > 30).mean():.1f}% of stretches, "
          f"holding {100 * hidden[hidden > 30].sum() / hidden.sum():.1f}% of hidden frames")
    total = n_gt - n_found
    print(f"\nMissed person-frames at conf {args.conf}: {total} (recall {100 * n_found / n_gt:.2f})")
    for name, *_ in BINS:
        a, b = gaps[(name, "between detections")], gaps[(name, "start or end of track")]
        print(f"  gap {name:>6s} frames: between detections {100 * a / total:5.1f}%   start/end of track {100 * b / total:5.1f}%")
    print(f"\nLinear interpolation with perfect identity linking (base P {100 * n_found / (n_found + n_fp):.2f}, R {100 * n_found / n_gt:.2f})")
    for k in LIMITS:
        good, bad = gain[k]
        p, r = (n_found + good) / (n_found + good + n_fp + bad), (n_found + good) / n_gt
        print(f"  fill gaps <= {k:2d}: P {100 * p:.2f}  R {100 * r:.2f}  F1 {200 * p * r / (p + r):.2f}   "
              f"({good} correct, {bad} wrong boxes added)")


if __name__ == "__main__":
    main()
