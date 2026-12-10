"""Track MOT20 sequences with Ultralytics BoT-SORT (ReID + GMC), then score with TrackEval.

Steps
 1. Build the TrackEval layout (symlinks to the dataset, seqmap file).
 2. Run scripts/run-tracking.py once per sequence, one GPU per process, in parallel.
 3. Run TrackEval run_mot_challenge.py with HOTA, CLEAR, Identity (Count is always added by TrackEval).
 4. Print per-sequence + COMBINED table: HOTA/DetA/AssA, MOTA/MOTP, IDF1/IDP/IDR,
    IDSW (ID switches), IDs created by the tracker vs GT identities.

Only train has ground truth in MOT20 (test ships detections only), so --split defaults to train.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/mot20_raw/MOT20"
TRACKEVAL = ROOT / "TrackEval"


def build_layout(split, seqs, eval_dir, name):
    """Symlink GT + seqinfo into TrackEval's expected folders and write the seqmap."""
    gt_root = eval_dir / "gt/mot_challenge"
    for s in seqs:
        link = gt_root / f"MOT20-{split}" / s
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(DATA / split / s)
    seqmap = gt_root / "seqmaps" / f"MOT20-{split}.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n")
    out = eval_dir / "trackers/mot_challenge" / f"MOT20-{split}" / name / "data"
    out.mkdir(parents=True, exist_ok=True)
    return gt_root, eval_dir / "trackers/mot_challenge", out


def run_tracking(seqs, split, out, args, gpus):
    """One subprocess per sequence, pinned to a GPU via CUDA_VISIBLE_DEVICES (round-robin if seqs > gpus)."""
    procs = []
    for i, s in enumerate(seqs):
        # Cap CPU threads: on a shared many-core host the default thread count makes the per-crop
        # ReID resize ~40x slower (oversubscription).
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[i % len(gpus)]),
               "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        cmd = [
            sys.executable, str(ROOT / "scripts/run-tracking.py"),
            "--seq-dir", str(DATA / split / s), "--out", str(out), "--tracker", str(args.tracker).format(seq=s),
            "--weights", args.weights.format(seq=s), "--device", "0", "--imgsz", str(args.imgsz), "--conf", str(args.conf),
        ]
        if args.iou is not None:
            cmd += ["--iou", str(args.iou)]
        log = open(out.parent / f"{s}.log", "w")
        procs.append((s, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
        print(f"started {s} on GPU {env['CUDA_VISIBLE_DEVICES']} (pid {procs[-1][1].pid})", flush=True)
    failed = []
    for s, p, log in procs:
        if p.wait() != 0:
            failed.append(s)
        log.close()
    if failed:
        sys.exit(f"tracking failed for {failed}; see {out.parent}/<seq>.log")


def run_trackeval(gt_root, trackers_root, split, name):
    cmd = [
        sys.executable, str(TRACKEVAL / "scripts/run_mot_challenge.py"),
        "--BENCHMARK", "MOT20", "--SPLIT_TO_EVAL", split,
        "--GT_FOLDER", str(gt_root), "--TRACKERS_FOLDER", str(trackers_root),
        "--TRACKERS_TO_EVAL", name, "--METRICS", "HOTA", "CLEAR", "Identity",
        "--USE_PARALLEL", "False", "--PRINT_CONFIG", "False",
    ]
    subprocess.run(cmd, check=True, cwd=TRACKEVAL)


def summarize(trackers_root, split, name, out):
    csv = trackers_root / f"MOT20-{split}" / name / "pedestrian_detailed.csv"
    df = pd.read_csv(csv, index_col=0)
    cols = ["HOTA___AUC", "DetA___AUC", "AssA___AUC", "MOTA", "MOTP", "IDF1", "IDP", "IDR", "IDSW", "IDs", "GT_IDs"]
    cols = [c for c in cols if c in df.columns]
    t = df[cols].rename(columns={"HOTA___AUC": "HOTA", "DetA___AUC": "DetA", "AssA___AUC": "AssA",
                                 "IDSW": "ID_switches", "IDs": "IDs_created", "GT_IDs": "GT_IDs"})
    # The csv stores these as fractions (and HOTA family as AUC over alpha); TrackEval prints them as percentages.
    for c in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDP", "IDR"):
        if c in t:
            t[c] = (t[c] * 100).round(2)
    ids = {j.stem: json.loads(j.read_text())["unique_ids_created"] for j in out.glob("*.json")}
    print("\n" + t.to_string())
    print("\nunique IDs written by tracker (run-tracking.py count):", ids)
    (trackers_root / f"MOT20-{split}" / name / "summary-table.csv").write_text(t.to_csv())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train"])
    ap.add_argument("--seqs", nargs="*", help="default: all sequences in the split")
    ap.add_argument("--name", default="botsort-reid-gmc")
    ap.add_argument("--tracker", default=ROOT / "configs/botsort-reid-gmc.yaml")
    ap.add_argument("--weights", default=str(ROOT / "weights/yolo11x.pt"),
                    help="may contain {seq}, e.g. a leave-one-sequence-out fold model per sequence")
    ap.add_argument("--iou", type=float, help="detector NMS IoU threshold")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--gpus", nargs="*", default=["0", "1", "2", "3"])
    ap.add_argument("--eval-dir", default=ROOT / "eval")
    ap.add_argument("--skip-tracking", action="store_true", help="only (re)score existing tracker output")
    args = ap.parse_args()

    seqs = args.seqs or sorted(p.name for p in (DATA / args.split).iterdir() if p.is_dir())
    print(f"{args.split}: {len(seqs)} sequences -> {seqs}")
    gt_root, trackers_root, out = build_layout(args.split, seqs, Path(args.eval_dir), args.name)
    if not args.skip_tracking:
        run_tracking(seqs, args.split, out, args, args.gpus)
    run_trackeval(gt_root, trackers_root, args.split, args.name)
    summarize(trackers_root, args.split, args.name, out)


if __name__ == "__main__":
    main()
