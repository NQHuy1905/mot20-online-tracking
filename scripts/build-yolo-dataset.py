"""Build a YOLO person dataset from MOT20 train with leave-one-sequence-out folds.

Layout: datasets/mot20_yolo/{images,labels}/<seq>/<frame>.{jpg,txt}  (images are symlinks, shared by all folds)
        datasets/mot20_yolo/folds/holdout-<seq>.{yaml,-train.txt,-val.txt}

Labels: gt pedestrians (class 1, flag 1) plus static persons (class 7). TrackEval ignores detections matched
to static persons, and leaving them unlabeled would teach the detector that real people are background.

Val is the last 10% of each *training* sequence, separated from train by a frame gap. It is for loss curves
only: use a fixed epoch count and last.pt, never select anything on the held-out sequence.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/mot20_raw/MOT20/train"
DST = ROOT / "datasets/mot20_yolo"
SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
# 25 fps frames are near-duplicates. 01 is short (429 frames), so it keeps more of them.
STRIDE = {"MOT20-01": 2, "MOT20-02": 5, "MOT20-03": 5, "MOT20-05": 5}
VAL_FRACTION, GAP = 0.10, 50


def seq_info(seq):
    kv = dict(l.split("=", 1) for l in (SRC / seq / "seqinfo.ini").read_text().split() if "=" in l)
    return int(kv["seqLength"]), int(kv["imWidth"]), int(kv["imHeight"])


def write_labels(seq):
    """Write one label file and image symlink per frame; return the number of boxes written."""
    n_frames, width, height = seq_info(seq)
    gt = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")  # frame,id,x,y,w,h,flag,class,visibility
    gt = gt[((gt[:, 7] == 1) & (gt[:, 6] == 1)) | (gt[:, 7] == 7)]
    xyxy = np.stack([gt[:, 2], gt[:, 3], gt[:, 2] + gt[:, 4], gt[:, 3] + gt[:, 5]], 1)
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, width)  # MOT boxes extend past the image
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, height)
    keep = (xyxy[:, 2] - xyxy[:, 0] >= 2) & (xyxy[:, 3] - xyxy[:, 1] >= 2)
    frames, xyxy = gt[keep, 0].astype(int), xyxy[keep]

    for sub in ("images", "labels"):
        (DST / sub / seq).mkdir(parents=True, exist_ok=True)
    for f in range(1, n_frames + 1):
        b = xyxy[frames == f]
        cx, cy = (b[:, 0] + b[:, 2]) / 2 / width, (b[:, 1] + b[:, 3]) / 2 / height
        w, h = (b[:, 2] - b[:, 0]) / width, (b[:, 3] - b[:, 1]) / height
        (DST / "labels" / seq / f"{f:06d}.txt").write_text(
            "".join(f"0 {a:.6f} {c:.6f} {d:.6f} {e:.6f}\n" for a, c, d, e in zip(cx, cy, w, h))
        )
        link = DST / "images" / seq / f"{f:06d}.jpg"
        if not link.is_symlink():
            link.symlink_to(SRC / seq / "img1" / f"{f:06d}.jpg")
    return len(xyxy)


def split_frames(seq):
    """Return (train, val) image paths for a sequence used in training."""
    n_frames = seq_info(seq)[0]
    val_start = n_frames - int(n_frames * VAL_FRACTION) + 1
    path = lambda f: str(DST / "images" / seq / f"{f:06d}.jpg")
    train = [path(f) for f in range(1, val_start - GAP, STRIDE[seq])]
    val = [path(f) for f in range(val_start, n_frames + 1, STRIDE[seq] * 2)]
    return train, val


def main():
    for seq in SEQS:
        print(f"{seq}: {write_labels(seq)} boxes")
    folds = DST / "folds"
    folds.mkdir(exist_ok=True)
    for held in SEQS:
        train, val = [], []
        for seq in SEQS:
            if seq != held:
                t, v = split_frames(seq)
                train += t
                val += v
        stem = f"holdout-{held}"
        (folds / f"{stem}-train.txt").write_text("\n".join(train) + "\n")
        (folds / f"{stem}-val.txt").write_text("\n".join(val) + "\n")
        (folds / f"{stem}.yaml").write_text(
            f"path: {DST}\ntrain: folds/{stem}-train.txt\nval: folds/{stem}-val.txt\nnames:\n  0: person\n"
        )
        print(f"fold {stem}: train {len(train)} imgs, val {len(val)} imgs")


if __name__ == "__main__":
    main()
