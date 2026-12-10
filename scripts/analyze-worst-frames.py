"""Find the worst frames of a detector per sequence and break its errors down by cause.

Reads the .npz detections written by `eval-detector.py dump`. Matching is the same as in that script (greedy by
score, IoU 0.5, detections on distractors ignored). Writes to --out:
  worst-frames.csv        the N lowest-F1 frames per sequence, spaced apart so they are not near-copies
  <seq>/rankNN-*.jpg      overlays: green = found, red = missed, yellow = false positive
  <seq>-sheet.jpg         all N overlays of a sequence on one page
  breakdown.json          error causes over all frames, and over the worst frames only
"""

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location("eval_detector", Path(__file__).with_name("eval-detector.py"))
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

IMGSZ = 1280
LOW = 0.01  # lowest score kept by `dump`
GROUPS = {
    "visibility": (["<0.1", "0.1-0.3", "0.3-0.6", ">=0.6"], [0.1, 0.3, 0.6]),
    "height_px_at_input": (["<40", "40-80", "80-160", ">=160"], [40, 80, 160]),
    "overlap_with_neighbour": (["<0.3", "0.3-0.5", ">=0.5"], [0.3, 0.5]),
    "cut_by_image_edge": (["no", "yes"], [0.5]),
}


def analyze_frame(gt, dets, conf, size):
    """gt: rows of gt.txt for one frame; dets: [frame, x1, y1, x2, y2, score] for the same frame."""
    boxes = np.c_[gt[:, 2], gt[:, 3], gt[:, 2] + gt[:, 4], gt[:, 3] + gt[:, 5]]
    is_ped = (gt[:, 7] == 1) & (gt[:, 6] == 1)
    ped, dis = boxes[is_ped], boxes[np.isin(gt[:, 7], ev.DISTRACTORS)]
    other = boxes[~is_ped & ~np.isin(gt[:, 7], ev.DISTRACTORS)]
    dets = dets[np.argsort(-dets[:, 5], kind="stable")]
    d, score = dets[:, 1:5], dets[:, 5]
    iou = ev.iou_matrix(d, ped)
    iou_dis = ev.iou_matrix(d, dis).max(1, initial=0)

    owner = np.full(len(ped), -1)  # detection matched to each pedestrian, at any score
    status = np.full(len(d), "fp", dtype=object)
    for i in range(len(d)):
        cand = np.where(owner < 0, iou[i], -1.0)
        if cand.size and cand.max() >= 0.5:
            owner[cand.argmax()] = i
            status[i] = "tp"
        elif iou_dis[i] >= 0.5:
            status[i] = "ignored"
    kept = score >= conf
    found = (owner >= 0) & kept[np.maximum(owner, 0)] if len(d) else np.zeros(len(ped), bool)

    # why each pedestrian was missed
    miss = np.full(len(ped), "", dtype=object)
    best_kept = iou[kept].max(0, initial=0) if kept.any() else np.zeros(len(ped))
    for g in np.flatnonzero(~found):
        if owner[g] >= 0:
            miss[g] = "scored below threshold"
        elif best_kept[g] >= 0.5:
            miss[g] = "one box for two people"
        elif best_kept[g] >= 0.3:
            miss[g] = "box too loose (IoU 0.3-0.5)"
        else:
            miss[g] = "nothing detected"

    # why each false positive happened
    fp = np.flatnonzero(kept & (status == "fp"))
    iou_other = ev.iou_matrix(d, other).max(1, initial=0)
    causes = []
    for i in fp:
        best = iou[i].max(initial=0)
        if best >= 0.5:
            causes.append("second box on a found person")
        elif best >= 0.1:
            causes.append("badly placed on a person")
        elif iou_other[i] >= 0.5:
            causes.append("on an annotated non-person")
        else:
            causes.append("no annotation there")

    pp = ev.iou_matrix(ped, ped)
    np.fill_diagonal(pp, 0)
    width, height = size
    h_in = (ped[:, 3] - ped[:, 1]) * IMGSZ / max(size)
    cut = (ped[:, 0] < 0) | (ped[:, 1] < 0) | (ped[:, 2] > width) | (ped[:, 3] > height)
    attrs = {
        "visibility": gt[is_ped, 8],
        "height_px_at_input": h_in,
        "overlap_with_neighbour": pp.max(1, initial=0),
        "cut_by_image_edge": cut.astype(float),
    }
    tp_iou = iou[owner[found], np.flatnonzero(found)] if found.any() else np.empty(0)
    return {
        "tp": int(found.sum()), "fn": int((~found).sum()), "fp": len(fp), "found": found, "attrs": attrs,
        "miss": miss[~found].tolist(), "fp_cause": causes, "tp_iou": tp_iou,
        "matched_boxes": d[owner[found]] if found.any() else np.empty((0, 4)),  # same order as ped[found]
        "draw": (ped[found], ped[~found], d[fp]),
    }


def summarise(frames):
    tp, fn, fp = (sum(f[k] for f in frames) for k in ("tp", "fn", "fp"))
    found = np.concatenate([f["found"] for f in frames])
    ious = np.concatenate([f["tp_iou"] for f in frames])
    out = {
        "frames": len(frames), "pedestrians_per_frame": round((tp + fn) / len(frames), 1),
        "precision": round(100 * tp / max(tp + fp, 1), 2), "recall": round(100 * tp / max(tp + fn, 1), 2),
        "f1": round(200 * tp / max(2 * tp + fp + fn, 1), 2), "missed": fn, "false_positives": fp,
        "mean_iou_of_found": round(float(ious.mean()), 3), "found_with_iou_over_0.75": round(100 * float((ious >= 0.75).mean()), 1),
        "miss_causes_pct": {k: round(100 * v / max(fn, 1), 1) for k, v in Counter(m for f in frames for m in f["miss"]).most_common()},
        "fp_causes_pct": {k: round(100 * v / max(fp, 1), 1) for k, v in Counter(c for f in frames for c in f["fp_cause"]).most_common()},
    }
    for name, (labels, edges) in GROUPS.items():
        bins = np.digitize(np.concatenate([f["attrs"][name] for f in frames]), edges)
        out[name] = {
            label: {
                "share_of_people": round(100 * float((bins == i).mean()), 1),
                "miss_rate": round(100 * float((~found[bins == i]).mean()), 1) if (bins == i).any() else None,
                "share_of_misses": round(100 * float(((bins == i) & ~found).sum() / max(fn, 1)), 1),
            }
            for i, label in enumerate(labels)
        }
    return out


def pick_worst(f1, n, gap):
    """Lowest-F1 frames, at least `gap` frames apart."""
    chosen = []
    for frame in sorted(f1, key=lambda k: (f1[k], k)):
        if all(abs(frame - c) >= gap for c in chosen):
            chosen.append(frame)
        if len(chosen) == n:
            break
    return chosen


def draw(image, result, title):
    found, missed, false = result["draw"]
    for boxes, colour, thick in ((found, (0, 200, 0), 1), (false, (0, 255, 255), 2), (missed, (0, 0, 255), 2)):
        for x1, y1, x2, y2 in boxes.astype(int).tolist():
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, thick)
    cv2.rectangle(image, (0, 0), (image.shape[1], 40), (0, 0, 0), -1)
    cv2.putText(image, title, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    return image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", default=str(ev.ROOT / "eval/detector/finetuned-yolo26x"))
    ap.add_argument("--out", default=str(ev.ROOT / "eval/detector/worst-frames"))
    ap.add_argument("--seqs", nargs="+", default=ev.SEQS)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out)
    rows, report, every, every_worst = [], {}, [], []

    for seq in args.seqs:
        gt = np.loadtxt(ev.SRC / seq / "gt/gt.txt", delimiter=",")
        data = np.load(Path(args.dets) / f"{seq}.npz")
        dets, n_frames = data["dets"], int(data["frames"])
        size = cv2.imread(str(ev.SRC / seq / "img1/000001.jpg")).shape[1::-1]
        gt_by, det_by = ({f: a[a[:, 0] == f] for f in range(1, n_frames + 1)} for a in (gt, dets))
        results = {f: analyze_frame(gt_by[f], det_by[f], args.conf, size) for f in range(1, n_frames + 1)}
        f1 = {f: 2 * r["tp"] / max(2 * r["tp"] + r["fp"] + r["fn"], 1) for f, r in results.items()}
        gap = max(1, min(50, n_frames // (2 * args.top)))
        worst = pick_worst(f1, args.top, gap)

        (out / seq).mkdir(parents=True, exist_ok=True)
        thumbs = []
        for rank, frame in enumerate(worst, start=1):
            r = results[frame]
            title = f"{seq} #{rank} frame {frame}  F1 {100 * f1[frame]:.1f}  missed {r['fn']}  false {r['fp']}"
            image = draw(cv2.imread(str(ev.SRC / seq / "img1" / f"{frame:06d}.jpg")), r, title)
            cv2.imwrite(str(out / seq / f"rank{rank:02d}-frame{frame:06d}.jpg"), image)
            thumbs.append(cv2.resize(image, (640, round(640 * size[1] / size[0]))))
            rows.append({
                "seq": seq, "rank": rank, "frame": frame, "f1": round(100 * f1[frame], 2),
                "pedestrians": r["tp"] + r["fn"], "found": r["tp"], "missed": r["fn"], "false_positives": r["fp"],
                "mean_visibility": round(float(r["attrs"]["visibility"].mean()), 3),
            })
        thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % 4)
        cv2.imwrite(str(out / f"{seq}-sheet.jpg"), np.vstack([np.hstack(thumbs[i:i + 4]) for i in range(0, len(thumbs), 4)]))

        report[seq] = {"all": summarise(list(results.values())), "worst": summarise([results[f] for f in worst]), "frame_gap": gap}
        every += results.values()
        every_worst += [results[f] for f in worst]
        print(f"{seq}: done", flush=True)

    report["COMBINED"] = {"all": summarise(every), "worst": summarise(every_worst)}
    with open(out / "worst-frames.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "breakdown.json").write_text(json.dumps({"conf": args.conf, "dets": args.dets, **report}, indent=1))


if __name__ == "__main__":
    main()
