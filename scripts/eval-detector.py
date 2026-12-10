"""Detector-only evaluation on MOT20 train sequences (no tracker, no ReID).

  dump:  run a YOLO model on every frame of a sequence, save person detections (conf >= 0.01) to .npz
  score: AP@0.5, AP@0.5:0.95 and precision/recall/F1 at fixed confidences, per sequence and pooled

Matching follows the MOT convention used by TrackEval: only pedestrians (class 1, flag 1) count; a detection
that matches a distractor (person on vehicle, static person, distractor, reflection) is ignored, not penalised.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/mot20_raw/MOT20/train"
SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
DISTRACTORS = (2, 7, 8, 12)
IOUS = np.arange(0.5, 0.96, 0.05)
CONFS = (0.05, 0.1, 0.25, 0.4)


def dump(args):
    from ultralytics import YOLO

    model = YOLO(args.weights)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seq in args.seqs:
        rows = []
        frames = sorted((SRC / seq / "img1").glob("*.jpg"))
        results = model.predict(
            source=str(SRC / seq / "img1"), stream=True, classes=[0], conf=0.01, imgsz=args.imgsz,
            max_det=1000, device=args.device, verbose=False,
        )
        for frame, r in enumerate(results, start=1):
            if len(r.boxes):
                d = np.c_[np.full(len(r.boxes), frame), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]
                rows.append(d)
        np.savez_compressed(out / f"{seq}.npz", dets=np.concatenate(rows), frames=len(frames))
        print(f"{seq}: {len(frames)} frames, {sum(map(len, rows))} detections", flush=True)


def iou_matrix(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match_sequence(seq, dets):
    """Return (scores, tp[n, len(IOUS)], ignored[n, len(IOUS)], number of pedestrian boxes)."""
    gt = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")
    boxes = np.c_[gt[:, 2], gt[:, 3], gt[:, 2] + gt[:, 4], gt[:, 3] + gt[:, 5]]
    is_ped = (gt[:, 7] == 1) & (gt[:, 6] == 1)
    is_dis = np.isin(gt[:, 7], DISTRACTORS)
    tp = np.zeros((len(dets), len(IOUS)), bool)
    ignored = np.zeros_like(tp)
    for frame in np.unique(dets[:, 0]).astype(int):
        idx = np.flatnonzero(dets[:, 0] == frame)
        idx = idx[np.argsort(-dets[idx, 5], kind="stable")]  # highest score claims its gt first
        here = gt[:, 0] == frame
        ped, dis = boxes[here & is_ped], boxes[here & is_dis]
        iou_p = iou_matrix(dets[idx, 1:5], ped)
        iou_d = iou_matrix(dets[idx, 1:5], dis)
        for t, thr in enumerate(IOUS):
            free = np.ones(len(ped), bool)
            for k, i in enumerate(idx):
                cand = np.where(free, iou_p[k], -1.0) if len(ped) else np.empty(0)
                if cand.size and cand.max() >= thr:
                    free[cand.argmax()] = False
                    tp[i, t] = True
                elif iou_d.shape[1] and iou_d[k].max() >= thr:
                    ignored[i, t] = True
    return dets[:, 5], tp, ignored, int(is_ped.sum())


def metrics(scores, tp, ignored, n_gt):
    order = np.argsort(-scores, kind="stable")
    scores, tp, ignored = scores[order], tp[order], ignored[order]
    ap = []
    for t in range(len(IOUS)):
        keep = ~ignored[:, t]
        hits = tp[keep, t]
        ctp = np.cumsum(hits)
        recall = ctp / n_gt
        precision = ctp / np.arange(1, len(hits) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        grid = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")  # COCO 101-point AP
        ap.append(np.where(grid < len(envelope), envelope[np.minimum(grid, len(envelope) - 1)], 0).mean())
    out = {"AP50": 100 * ap[0], "AP50-95": 100 * float(np.mean(ap))}
    for c in CONFS:
        sel = (scores >= c) & ~ignored[:, 0]
        n_tp = tp[sel, 0].sum()
        p, r = n_tp / max(sel.sum(), 1), n_tp / n_gt
        out.update({f"P@{c}": 100 * p, f"R@{c}": 100 * r, f"F1@{c}": 200 * p * r / max(p + r, 1e-9)})
    return out


def score(args):
    """--runs name=dir [name=dir ...]; each dir holds <seq>.npz from `dump` (held-out preds for fine-tuned folds)."""
    import pandas as pd

    table = {}
    for run in args.runs:
        name, folder = run.split("=", 1)
        parts = []
        for seq in args.seqs:
            m = match_sequence(seq, np.load(Path(folder) / f"{seq}.npz")["dets"])
            parts.append(m)
            table[(seq, name)] = metrics(*m)
        pooled = [np.concatenate([p[i] for p in parts]) for i in range(3)] + [sum(p[3] for p in parts)]
        table[("COMBINED", name)] = metrics(*pooled)
    df = pd.DataFrame(table).T.sort_index().round(2)
    print(df.to_string())
    if args.out:
        df.to_csv(args.out)
        Path(args.out).with_suffix(".json").write_text(json.dumps({"runs": args.runs, "seqs": args.seqs}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--weights", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--seqs", nargs="+", default=SEQS)
    d.add_argument("--device", default="0")
    d.add_argument("--imgsz", type=int, default=1280)
    s = sub.add_parser("score")
    s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--seqs", nargs="+", default=SEQS)
    s.add_argument("--out")
    args = ap.parse_args()
    dump(args) if args.cmd == "dump" else score(args)


if __name__ == "__main__":
    main()
