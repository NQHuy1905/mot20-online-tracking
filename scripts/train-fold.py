"""Fine-tune yolo26x on one MOT20 leave-one-sequence-out fold (--holdout) or another dataset (--data).

Augmentation stays close to ultralytics defaults (mosaic, scale 0.5, translate, HSV, horizontal flip).
copy_paste is not usable: it needs polygon labels and MOT20 only has boxes. Use runs/<name>/weights/last.pt.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--holdout", help="held-out MOT20 sequence, e.g. MOT20-03")
    source.add_argument("--data", help="dataset yaml, instead of a MOT20 fold; needs --name")
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--name", help="run name (default: yolo26x-holdout-<seq>)")
    ap.add_argument("--weights", default=str(ROOT / "weights/yolo26x.pt"), help="starting checkpoint")
    ap.add_argument("--lr0", type=float, help="continue a trained checkpoint: MuSGD at this lr, 1 warmup epoch")
    args = ap.parse_args()
    if args.data and not args.name:
        ap.error("--data needs --name")

    # optimizer=auto ignores lr0 and restarts at 0.01, too high for an already trained checkpoint
    restart = {}
    if args.lr0:
        restart = dict(optimizer="MuSGD", lr0=args.lr0, momentum=0.9, warmup_epochs=1.0, warmup_bias_lr=args.lr0)

    YOLO(args.weights).train(
        **restart,
        data=args.data or str(ROOT / f"datasets/mot20_yolo/folds/holdout-{args.holdout}.yaml"),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=4,
        # No single_cls: it renames the class to "item", which stops the COCO "person" head weights being
        # carried over (matched by name). The data yaml already has exactly one class.
        nbs=16,  # default 64 would mean only ~20 optimizer steps per epoch at this batch size
        max_det=500,  # MOT20-05 peaks at 220 people; the val default of 300 is too close
        close_mosaic=max(args.epochs // 4, 1),  # finish on un-mosaiced frames
        mosaic=1.0,
        mixup=args.mixup,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,
        project=str(ROOT / "runs/detect-finetune"),
        name=args.name or f"yolo26x-holdout-{args.holdout}",
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
