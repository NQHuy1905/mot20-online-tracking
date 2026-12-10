"""What occlusion costs the current best tracker on MOT20 train, and what gap filling gets back.

Replays the tuning cache (default TrackTrack + fine-tuned ReID), then reports
  1. missed ground-truth boxes by visibility,
  2. ID switches split by whether the person was hidden (visibility < 0.3) around the switch,
  3. TrackEval ceilings when one kind of switch is repaired using ground truth,
  4. real (no ground truth) linear gap filling of the tracker output, offline.
"""

import importlib.util
import sys
from collections import Counter
from itertools import count
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tune_tracktrack", ROOT / "scripts/tune-tracktrack.py")
tune = importlib.util.module_from_spec(spec)
sys.modules["tune_tracktrack"] = tune
spec.loader.exec_module(tune)

HIDDEN = 0.3
BINS = [0, 0.1, 0.3, 0.5, 0.8, 1.01]
DISTRACTORS = (2, 6, 7, 8, 12)  # predictions on these are not scored by MOTChallenge
GAPS = (10, 20, 30)
LONG_BUFFERS = (60, 120)


def iou_matrix(a, b):
    """IoU of two (x, y, w, h) arrays."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    return inter / (np.prod(a[:, 2:], axis=1)[:, None] + np.prod(b[:, 2:], axis=1)[None] - inter + 1e-9)


def match(gt, pred):
    """For every scored pedestrian box, the matched prediction row index or -1 (TrackEval-like preprocessing)."""
    found = np.full(len(gt), -1)
    for f in np.unique(gt[:, 0]):
        g, p = np.flatnonzero(gt[:, 0] == f), np.flatnonzero(pred[:, 0] == f)
        if not len(p):
            continue
        iou = iou_matrix(gt[g, 2:6], pred[p, 2:6])
        iou[iou < 0.5] = 0
        for i, j in zip(*linear_sum_assignment(-iou)):
            if iou[i, j] and gt[g[i], 7] not in DISTRACTORS:
                found[g[i]] = p[j]
    return found


def mot_text(pred):
    return "\n".join(f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{r[6]:.4f},-1,-1,-1"
                     for r in pred) + "\n"


def score(name, seq, pred):
    path = tune.TRIALS / name / "data" / f"{seq}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mot_text(pred))
    res = tune.score(name, seq)
    path.unlink()
    return res


def interpolate(pred, max_gap):
    """Fill holes of up to `max_gap` frames inside each track with linearly moving boxes."""
    added = []
    for tid in np.unique(pred[:, 1]):
        t = pred[pred[:, 1] == tid]
        t = t[t[:, 0].argsort()]
        for a, b in zip(t[:-1], t[1:]):
            d = int(b[0] - a[0])
            if 1 < d <= max_gap + 1:
                added += [a + (b - a) * k / d for k in range(1, d)]
    return np.vstack([pred, *added]) if added else pred


def run(seq):
    tune.DATA[seq] = tune.load_cache(seq)
    replay = lambda params: np.array([r.split(",")[:7] for r in tune.replay(seq, params)], float)
    pred = replay({})
    gt = np.loadtxt(tune.TRAIN / seq / "gt/gt.txt", delimiter=",")
    found = match(gt, pred)
    ped = (gt[:, 6] == 1) & (gt[:, 7] == 1)

    vis_total = np.histogram(gt[ped, 8], BINS)[0]
    vis_missed = np.histogram(gt[ped & (found < 0), 8], BINS)[0]

    switches = Counter()
    labels = {k: pred[:, 1].copy() for k in ("none", "hidden", "visible", "all")}
    fresh_label = count(10**6)  # never collides with the raw IDs kept on unmatched boxes
    for person in np.unique(gt[ped, 1]):
        rows = np.flatnonzero(ped & (gt[:, 1] == person))
        rows = rows[gt[rows, 0].argsort()]
        alias = {k: {} for k in labels}  # tracker ID -> label used for this person
        last = None
        for i, r in enumerate(rows):
            if found[r] < 0:
                continue
            tid = pred[found[r], 1]
            kind = None
            if last is not None and pred[found[rows[last]], 1] != tid:
                kind = "hidden" if gt[rows[last : i + 1], 8].min() < HIDDEN else "visible"
                gap = "after a gap" if i - last > 1 else "frame to frame"
                switches[(kind, gap)] += 1
            for k in labels:
                if kind and k in (kind, "all"):  # repaired: keep the label from before the switch
                    alias[k][tid] = alias[k][pred[found[rows[last]], 1]]
                elif tid not in alias[k]:
                    alias[k][tid] = next(fresh_label)
                labels[k][found[r]] = alias[k][tid]
            last = i

    scores = {"actual": score(f"occ-actual-{seq}", seq, pred)}
    for k, ids in labels.items():
        fixed = pred.copy()
        fixed[:, 1] = ids
        scores[f"fix {k}"] = score(f"occ-fix-{k}-{seq}", seq, fixed)
    for gap in GAPS:
        scores[f"fill <= {gap}"] = score(f"occ-fill{gap}-{seq}", seq, interpolate(pred, gap))
    for buffer in LONG_BUFFERS:
        longer = replay({"track_buffer": buffer})
        scores[f"buffer {buffer}"] = score(f"occ-buf{buffer}-{seq}", seq, longer)
        scores[f"buffer {buffer} + fill"] = score(f"occ-buf{buffer}f-{seq}", seq, interpolate(longer, buffer))
    return vis_total, vis_missed, switches, scores


def main():
    with Pool(len(tune.SEQS)) as pool:
        results = dict(zip(tune.SEQS, pool.map(run, tune.SEQS)))

    total = sum(r[0] for r in results.values())
    missed = sum(r[1] for r in results.values())
    print("missed ground-truth boxes by visibility (all four sequences)")
    print("  visibility      boxes   missed   miss rate   share of all misses")
    for lo, hi, n, m in zip(BINS[:-1], BINS[1:], total, missed):
        print(f"  {lo:.1f} - {min(hi, 1):.1f}   {n:9d} {m:8d} {100 * m / max(n, 1):9.1f}% {100 * m / missed.sum():14.1f}%")
    print(f"  all         {total.sum():9d} {missed.sum():8d} {100 * missed.sum() / total.sum():9.1f}%")

    switches = sum((r[2] for r in results.values()), Counter())
    n = sum(switches.values())
    print(f"\nID switches: {n} (hidden = visibility < {HIDDEN} somewhere between the last good match and the switch)")
    for key, v in sorted(switches.items(), key=lambda kv: -kv[1]):
        print(f"  {key[0]:8s} {key[1]:15s} {v:6d} {100 * v / n:5.1f}%")

    print("\nTrackEval, all four sequences ('fix' uses ground truth = ceiling; 'fill' and 'buffer' are real)")
    for name in results[tune.SEQS[0]][3]:
        c = tune.combine({s: results[s][3][name] for s in tune.SEQS})
        print(f"  {name:20s} HOTA {c['HOTA']:.2f}  DetA {c['DetA']:.2f}  AssA {c['AssA']:.2f}  MOTA {c['MOTA']:.2f}  "
              f"IDF1 {c['IDF1']:.2f}  IDSW {c['IDSW']}  IDs {c['IDs']}")


if __name__ == "__main__":
    main()
