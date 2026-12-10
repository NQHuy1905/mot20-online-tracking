"""Compare inference settings of the fine-tuned fold models on every Nth held-out frame.

No training: only NMS IoU, the output head (nms=False selects the NMS-free head) and input size change.
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).with_name("analyze-worst-frames.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
ev = an.ev

VARIANTS = {
    "current (NMS 0.5, 1280)": {},
    "NMS 0.6": {"iou": 0.6},
    "NMS 0.7": {"iou": 0.7},
    "NMS-free head": {"nms": False},
    "NMS 0.5, 1600": {"imgsz": 1600},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--out", default=str(ev.ROOT / "eval/detector/inference-settings.csv"))
    args = ap.parse_args()

    models = {s: str(ev.ROOT / f"runs/detect-finetune/yolo26x-holdout-{s}/weights/last.pt") for s in ev.SEQS}
    table = {}
    for name, extra in VARIANTS.items():
        parts, frames = [], []
        for seq in ev.SEQS:
            model = YOLO(models[seq])  # reload: the head choice is fixed when the predictor is built
            gt = np.loadtxt(ev.SRC / seq / "gt/gt.txt", delimiter=",")
            paths = sorted((ev.SRC / seq / "img1").glob("*.jpg"))[:: args.every]
            kwargs = {"classes": [0], "conf": 0.01, "imgsz": 1280, "max_det": 1000, "verbose": False, **extra}
            rows, n_gt = [], 0
            for path in paths:
                r = model.predict(str(path), **kwargs)[0]
                frame = int(path.stem)
                dets = np.c_[np.full(len(r.boxes), frame), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]
                here = gt[gt[:, 0] == frame]
                n_gt += int(((here[:, 7] == 1) & (here[:, 6] == 1)).sum())
                rows.append(dets)
                frames.append(an.analyze_frame(here, dets, 0.25, r.orig_shape[::-1]))
            scores, tp, ignored, _ = ev.match_sequence(seq, np.concatenate(rows))
            parts.append((scores, tp, ignored, n_gt))
        pooled = [np.concatenate([p[i] for p in parts]) for i in range(3)] + [sum(p[3] for p in parts)]
        m = ev.metrics(*pooled)
        s = an.summarise(frames)
        table[name] = {
            **{k: m[k] for k in ("AP50", "AP50-95", "P@0.25", "R@0.25", "F1@0.25", "P@0.4", "R@0.4", "F1@0.4")},
            "miss_rate_overlap>=0.5": s["overlap_with_neighbour"][">=0.5"]["miss_rate"],
            "missed": s["missed"],
            "false_pos": s["false_positives"],
        }
        print(f"{name}: done ({len(frames)} frames)", flush=True)
    df = pd.DataFrame(table).T.round(2)
    print(df.to_string())
    df.to_csv(args.out)


if __name__ == "__main__":
    main()
