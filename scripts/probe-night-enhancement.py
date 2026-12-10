"""Does brightening night frames before detection help? Inference only, every Nth frame of MOT20-03 and 05.

Two models: CrowdHuman-only (never saw these scenes) and the MOT20 held-out fold models.
Besides AP, reports recall on clearly visible people whose box is very dark (mean grey level < 40).
"""

import argparse
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

spec = importlib.util.spec_from_file_location("analyze", Path(__file__).with_name("analyze-worst-frames.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
ev = an.ev

SEQS = ["MOT20-03", "MOT20-05"]


def gamma(g):
    table = ((np.arange(256) / 255.0) ** g * 255).astype(np.uint8)
    return lambda im: cv2.LUT(im, table)


def clahe(im):
    """Local contrast equalisation on the lightness channel only."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


VARIANTS = {"original": lambda im: im, "gamma 0.67": gamma(0.67), "gamma 0.5": gamma(0.5), "CLAHE": clahe}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--crowdhuman", default=str(ev.ROOT / "runs/detect-finetune/yolo26x-crowdhuman/weights/best.pt"))
    ap.add_argument("--out", default=str(ev.ROOT / "eval/detector/night-enhancement.csv"))
    args = ap.parse_args()

    models = {
        "crowdhuman": {s: args.crowdhuman for s in SEQS},
        "mot20_ft": {s: str(ev.ROOT / f"runs/detect-finetune/yolo26x-holdout-{s}/weights/last.pt") for s in SEQS},
    }
    table = {}
    for model_name, weights in models.items():
        for variant, enhance in VARIANTS.items():
            parts, dark_found = [], []
            for seq in SEQS:
                model = YOLO(weights[seq])
                gt = np.loadtxt(ev.SRC / seq / "gt/gt.txt", delimiter=",")
                rows, n_gt = [], 0
                for path in sorted((ev.SRC / seq / "img1").glob("*.jpg"))[:: args.every]:
                    image = cv2.imread(str(path))
                    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # darkness is judged on the original frame
                    height, width = grey.shape
                    r = model.predict(enhance(image), classes=[0], conf=0.01, imgsz=1280, max_det=1000, verbose=False)[0]
                    frame = int(path.stem)
                    dets = np.c_[np.full(len(r.boxes), frame), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]
                    here = gt[gt[:, 0] == frame]
                    peds = here[(here[:, 7] == 1) & (here[:, 6] == 1)]
                    n_gt += len(peds)
                    rows.append(dets)
                    found = an.analyze_frame(here, dets, 0.1, (width, height))["found"]
                    for p, hit in zip(peds, found):
                        x1, y1 = max(int(p[2]), 0), max(int(p[3]), 0)
                        x2, y2 = min(int(p[2] + p[4]), width), min(int(p[3] + p[5]), height)
                        if p[8] >= 0.6 and x2 > x1 and y2 > y1 and grey[y1:y2, x1:x2].mean() < 40:
                            dark_found.append(hit)
                scores, tp, ignored, _ = ev.match_sequence(seq, np.concatenate(rows))
                parts.append((scores, tp, ignored, n_gt))
            pooled = [np.concatenate([p[i] for p in parts]) for i in range(3)] + [sum(p[3] for p in parts)]
            m = ev.metrics(*pooled)
            table[(model_name, variant)] = {
                **{k: m[k] for k in ("AP50", "AP50-95", "P@0.1", "R@0.1", "F1@0.1")},
                "dark_visible_recall@0.1": 100 * float(np.mean(dark_found)),
                "dark_visible_people": len(dark_found),
            }
            print(f"{model_name} {variant}: done", flush=True)
    df = pd.DataFrame(table).T.round(2)
    print(df.to_string())
    df.to_csv(args.out)


if __name__ == "__main__":
    main()
