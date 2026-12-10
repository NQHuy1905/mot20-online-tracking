"""Run Ultralytics BoT-SORT (ReID + GMC) on one MOT20 sequence and write MOT-format results.

Output (under --out): <seq>.txt  -> frame,id,x,y,w,h,conf,-1,-1,-1  (1-based frames, top-left xywh)
                      <seq>.json -> frames, detections, unique track IDs created, wall time
Run from any cwd; ultralytics is the editable clone installed in the env.
"""

import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

import reid_extra_boxes  # noqa: F401  TrackTrack: ReID on low-score boxes when the yaml sets `reid_extra`
from reid_tracking_patches import fix_reid_batch  # also moves ReID crop resizing to the GPU


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True, help="e.g. datasets/mot20_raw/MOT20/train/MOT20-01")
    ap.add_argument("--out", required=True, help="tracker output dir (data/ folder)")
    ap.add_argument("--tracker", required=True, help="tracker yaml")
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1, help="must be <= track_low_thresh so BoT-SORT sees low-score boxes")
    ap.add_argument("--max-det", type=int, default=1000, help="MOT20 has >200 people/frame; default 300 would truncate")
    ap.add_argument("--iou", type=float, help="NMS IoU threshold; default is Ultralytics' predict default")
    args = ap.parse_args()

    seq_dir = Path(args.seq_dir)
    seq = seq_dir.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    model.add_callback("on_predict_batch_start", fix_reid_batch)
    rows, ids, frames, t0 = [], set(), 0, time.time()

    # persist=True is required: for an image folder every frame has a new path, and persist=False would
    # reset the tracker on each frame.
    for frame_idx, r in enumerate(
        model.track(
            source=str(seq_dir / "img1"),
            stream=True,
            tracker=args.tracker,
            persist=True,
            classes=[0],  # person
            conf=args.conf,
            imgsz=args.imgsz,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
            **({} if args.iou is None else {"iou": args.iou}),
        ),
        start=1,
    ):
        frames = frame_idx
        if r.boxes is None or r.boxes.id is None:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        tid = r.boxes.id.int().cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), i, c in zip(xyxy, tid, conf):
            rows.append(f"{frame_idx},{i},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f},-1,-1,-1")
            ids.add(int(i))
        if frame_idx % 200 == 0:
            print(f"[{seq}] frame {frame_idx}  ids so far {len(ids)}  {(time.time() - t0) / frame_idx:.3f}s/frame", flush=True)

    (out / f"{seq}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    stats = {
        "seq": seq,
        "frames": frames,
        "track_rows": len(rows),
        "unique_ids_created": len(ids),
        "seconds": round(time.time() - t0, 1),
    }
    (out / f"{seq}.json").write_text(json.dumps(stats, indent=2))
    print(f"[{seq}] done {stats}", flush=True)


if __name__ == "__main__":
    main()
