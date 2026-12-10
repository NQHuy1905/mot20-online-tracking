"""Tune TrackTrack settings by replaying cached detections, ReID features and camera motion.

Detector, ReID model and camera motion do not depend on tracker settings, so they are computed once per sequence
(`cache`, needs a GPU). Every trial then runs only the tracker and TrackEval on CPU.

  cache  --seq MOT20-XX   run the normal pipeline once with default settings, save per-frame inputs + live output
  check                   replay default settings and require output identical to the live run
  search --workers N      one-setting-at-a-time sweep, then random combinations of the promising values
  report                  sensitivity, best trials, and a leave-one-sequence-out estimate of the tuned score

Sequences use their own fold detector and fold ReID model (never trained on that sequence).
"""

import argparse
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "TrackEval"))

SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
TRAIN = ROOT / "datasets/mot20_raw/MOT20/train"
OUT = ROOT / "eval/tuning"
CACHE = OUT / "cache"
TRIALS = OUT / "trials"
RESULTS = OUT / "results.pkl"
BASE_CFG = str(ROOT / "configs/reid-folds/tracktrack-reid-ft-{seq}.yaml")
FEAT_DIM = 512

# One-at-a-time values around the defaults. `reid_weight` also sets iou_weight = 1 - reid_weight.
SWEEP = {
    "track_high_thresh": [0.25, 0.4, 0.5, 0.7],
    "track_low_thresh": [0.1, 0.4],
    "new_track_thresh": [0.4, 0.5, 0.6, 0.8],
    "match_thresh": [0.5, 0.6, 0.8, 0.9],
    "track_buffer": [15, 60, 90, 120],
    "reid_weight": [0.3, 0.6, 0.7, 0.8, 0.9],
    "conf_weight": [0.0, 0.05, 0.2],
    "angle_weight": [0.0, 0.15],
    "penalty_p": [0.0, 0.1, 0.4],
    "penalty_q": [0.2, 0.7, 1.0],
    "reduce_step": [0.02, 0.1],
    "tai_thr": [0.4, 0.7, 0.85],
    "min_track_len": [1, 2, 5],
    "lost_match_thr": [0.8],
    "gmc_method": ["none"],
}


def num_frames(seq):
    return len(list((TRAIN / seq / "img1").glob("*.jpg")))


def mot_rows(frame, tracks, shape):
    """Tracker output -> MOT lines, clipped to the image exactly as Ultralytics' Results.update does."""
    h, w = shape
    rows = []
    for x1, y1, x2, y2, tid, conf in tracks[:, :6]:
        x1, x2 = np.clip([x1, x2], 0, w).astype(np.float32)
        y1, y2 = np.clip([y1, y2], 0, h).astype(np.float32)
        rows.append(f"{frame},{int(tid)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{conf:.4f},-1,-1,-1")
    return rows


class CachedEncoder:
    """Stands in for the ReID model: boxes carry their detection index in the last column."""

    def __init__(self, feats):
        self.feats = feats

    def __call__(self, img, dets):
        return [None if np.isnan(f[0]) else f for f in (self.feats[int(d[-1])] for d in dets)]


class CachedGMC:
    def __init__(self, method):
        self.method, self.warp = method, np.eye(2, 3)

    def apply(self, img, dets=None):
        return self.warp

    def reset_params(self):
        pass


# ---------------------------------------------------------------- cache

def cache(seq):
    from ultralytics import YOLO
    from ultralytics.trackers.track_tracker import TRACKTRACK
    from ultralytics.trackers.utils.stracks import parse_bboxes

    from reid_tracking_patches import REID_BATCH  # GPU crop resize

    rec = defaultdict(list)
    orig_update = TRACKTRACK.update

    def recording_update(self, results, img=None, dets_del=None, **kwargs):
        if not hasattr(self, "real_encoder"):
            self.real_encoder = self.encoder
            self.real_encoder.batch_size = REID_BATCH
            real_apply = self.gmc.apply

            def apply(frame, dets=None):
                rec["warp"][-1] = real_apply(frame, dets)
                return rec["warp"][-1]

            self.gmc.apply = apply
        # Embed every detection, not only those above today's threshold, so any threshold can be replayed.
        boxes = parse_bboxes(results)
        feats = np.full((len(boxes), FEAT_DIM), np.nan, np.float32)
        if len(boxes):
            for i, f in enumerate(self.real_encoder(img, boxes)):
                if f is not None:
                    feats[i] = f
        rec["boxes"].append(np.asarray(results.data, np.float32))
        rec["feats"].append(feats)
        deleted = np.zeros((0, 6), np.float32)
        if dets_del is not None:
            deleted = np.column_stack(dets_del).astype(np.float32)  # xywh, conf, cls
        rec["deleted"].append(deleted)
        rec["warp"].append(np.eye(2, 3))
        rec["shape"] = img.shape[:2]
        self.encoder = CachedEncoder(feats)
        return orig_update(self, results, img, dets_del=dets_del, **kwargs)

    TRACKTRACK.update = recording_update
    model = YOLO(str(ROOT / f"runs/detect-finetune/yolo26x-holdout-{seq}/weights/last.pt"))
    rows = []
    stream = model.track(source=str(TRAIN / seq / "img1"), stream=True, persist=True,
                         tracker=BASE_CFG.format(seq=seq), classes=[0], conf=0.1, imgsz=1280, max_det=1000,
                         device="0", verbose=False)
    for frame, r in enumerate(stream, 1):
        if r.boxes is not None and r.boxes.id is not None:
            b = r.boxes
            tracks = np.column_stack([b.xyxy.cpu().numpy(), b.id.cpu().numpy(), b.conf.cpu().numpy()])
            rows += mot_rows(frame, tracks, r.orig_shape)
        if frame % 200 == 0:
            print(f"[{seq}] frame {frame}", flush=True)

    live = TRIALS / "live/data"
    live.mkdir(parents=True, exist_ok=True)
    (live / f"{seq}.txt").write_text("\n".join(rows) + "\n")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"{seq}.npz",
             boxes=np.concatenate(rec["boxes"]), feats=np.concatenate(rec["feats"]),
             box_counts=[len(x) for x in rec["boxes"]], deleted=np.concatenate(rec["deleted"]),
             deleted_counts=[len(x) for x in rec["deleted"]], warp=np.stack(rec["warp"]), shape=rec["shape"])
    print(f"[{seq}] cached {len(rec['boxes'])} frames, {sum(map(len, rec['boxes']))} boxes", flush=True)


def load_cache(seq):
    z = np.load(CACHE / f"{seq}.npz")
    split = lambda a, n: np.split(a, np.cumsum(n)[:-1])
    return {"boxes": split(z["boxes"], z["box_counts"]), "feats": split(z["feats"], z["box_counts"]),
            "deleted": split(z["deleted"], z["deleted_counts"]), "warp": z["warp"], "shape": tuple(z["shape"])}


# ---------------------------------------------------------------- replay + score

DATA = {}  # per-sequence caches, loaded once in the parent and shared with forked workers


def replay(seq, params):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.track_tracker import TRACKTRACK
    from ultralytics.utils import YAML, IterableSimpleNamespace

    cfg = {**YAML.load(BASE_CFG.format(seq=seq)), **params}
    if "reid_weight" in params:
        cfg["iou_weight"] = round(1 - params["reid_weight"], 3)
    with_reid, cfg["with_reid"] = cfg["with_reid"], False  # do not load the ONNX model
    tracker = TRACKTRACK(IterableSimpleNamespace(**cfg))
    d = DATA[seq]
    tracker.gmc = CachedGMC(None if cfg["gmc_method"] == "none" else cfg["gmc_method"])
    img = np.empty(0)  # only has to be non-None
    rows = []
    for f, (boxes, feats, deleted) in enumerate(zip(d["boxes"], d["feats"], d["deleted"])):
        tracker.encoder = CachedEncoder(feats) if with_reid else None
        tracker.gmc.warp = d["warp"][f]
        dets_del = (deleted[:, :4].copy(), deleted[:, 4].copy(), deleted[:, 5].copy()) if len(deleted) else None
        tracks = tracker.update(Boxes(boxes.copy(), d["shape"]), img, dets_del=dets_del)
        if len(tracks):
            rows += mot_rows(f + 1, tracks, d["shape"])
    return rows


def score(name, seq):
    """TrackEval on one sequence of TRIALS/<name>/data."""
    import trackeval

    cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    cfg.update(GT_FOLDER=str(TRAIN), SKIP_SPLIT_FOL=True, BENCHMARK="MOT20", TRACKERS_FOLDER=str(TRIALS),
               TRACKERS_TO_EVAL=[name], SEQ_INFO={seq: num_frames(seq)}, PRINT_CONFIG=False)
    dataset = trackeval.datasets.MotChallenge2DBox(cfg)
    data = dataset.get_preprocessed_seq_data(dataset.get_raw_seq_data(name, seq), "pedestrian")
    return {m.get_name(): m.eval_sequence(data) for m in metrics()}


def metrics():
    import trackeval

    cfg = {"PRINT_CONFIG": False}
    return [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(cfg), trackeval.metrics.Identity(cfg),
            trackeval.metrics.Count()]


def combine(per_seq, seqs=SEQS):
    """TrackEval's own pooling over a subset of sequences -> the headline numbers."""
    res = {m.get_name(): m.combine_sequences({s: per_seq[s][m.get_name()] for s in seqs}) for m in metrics()}
    return {"HOTA": 100 * float(np.mean(res["HOTA"]["HOTA"])), "DetA": 100 * float(np.mean(res["HOTA"]["DetA"])),
            "AssA": 100 * float(np.mean(res["HOTA"]["AssA"])), "MOTA": 100 * float(res["CLEAR"]["MOTA"]),
            "IDF1": 100 * float(res["Identity"]["IDF1"]), "IDSW": int(res["CLEAR"]["IDSW"]),
            "IDs": int(res["Count"]["IDs"])}


def run_job(job):
    name, params, seq = job
    out = TRIALS / name / "data"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{seq}.txt"
    path.write_text("\n".join(replay(seq, params)) + "\n")
    res = score(name, seq)
    path.unlink()  # outputs are large and can be regenerated from the cache
    return name, seq, res


def run_trials(trials, workers):
    """trials: {name: params}. Results are saved after every finished trial, so a rerun resumes."""
    done = pickle.loads(RESULTS.read_bytes()) if RESULTS.exists() else {}
    jobs = [(n, p, s) for n, p in trials.items() if n not in done for s in SEQS[::-1]]
    partial = defaultdict(dict)
    with Pool(workers) as pool:
        for name, seq, res in pool.imap_unordered(run_job, jobs):
            partial[name][seq] = res
            if len(partial[name]) == len(SEQS):
                done[name] = {"params": trials[name], "per_seq": partial.pop(name)}
                RESULTS.write_bytes(pickle.dumps(done))
                c = combine(done[name]["per_seq"])
                print(f"{len(done)} {name}: HOTA {c['HOTA']:.2f} IDF1 {c['IDF1']:.2f} IDSW {c['IDSW']}", flush=True)
    return done


def trial_name(params):
    return "default" if not params else "_".join(f"{k}-{v}" for k, v in sorted(params.items()))


def search(workers, n_random, seed):
    sweep = {trial_name({k: v}): {k: v} for k, values in SWEEP.items() for v in values}
    done = run_trials({"default": {}, **sweep}, workers)
    base = combine(done["default"]["per_seq"])["HOTA"]
    # Keep, per setting, the values that did not clearly lose against the default; settings with none stay fixed.
    space = {}
    for key, values in SWEEP.items():
        good = [v for v in values if combine(done[trial_name({key: v})]["per_seq"])["HOTA"] >= base - 0.1]
        if good:
            space[key] = good + [None]  # None = default
    print("random search space:", json.dumps(space), flush=True)
    rng, combos = random.Random(seed), {}
    while len(combos) < n_random:
        p = {k: v for k, values in space.items() if (v := rng.choice(values)) is not None}
        if len(p) > 1:
            combos[trial_name(p)] = p
    run_trials(combos, workers)


def report():
    done = pickle.loads(RESULTS.read_bytes())
    table = {n: combine(t["per_seq"]) for n, t in done.items()}
    fmt = lambda c: f"HOTA {c['HOTA']:.2f}  AssA {c['AssA']:.2f}  IDF1 {c['IDF1']:.2f}  IDSW {c['IDSW']}  IDs {c['IDs']}"
    base = table["default"]
    print(f"trials: {len(done)}\ndefault: {fmt(base)}\n\none setting at a time (change in HOTA / IDF1 / IDSW):")
    for key, values in SWEEP.items():
        cells = []
        for v in values:
            c = table.get(trial_name({key: v}))
            if c:
                cells.append(f"{v}: {c['HOTA'] - base['HOTA']:+.2f}/{c['IDF1'] - base['IDF1']:+.2f}/{c['IDSW'] - base['IDSW']:+d}")
        print(f"  {key:18s} " + " | ".join(cells))
    ranked = sorted(table, key=lambda n: -table[n]["HOTA"])
    print("\nbest 10 by HOTA on all four sequences:")
    for n in ranked[:10]:
        print(f"  {fmt(table[n])}  {done[n]['params']}")
    best = ranked[0]
    print("\nbest vs default per sequence (HOTA / IDF1):")
    for s in SEQS:
        a, b = combine(done["default"]["per_seq"], [s]), combine(done[best]["per_seq"], [s])
        print(f"  {s}: {a['HOTA']:.2f}/{a['IDF1']:.2f} -> {b['HOTA']:.2f}/{b['IDF1']:.2f}")

    # Choose settings on three sequences, score them on the fourth: no sequence picks its own settings.
    held = {}
    print("\nleave-one-sequence-out selection:")
    for s in SEQS:
        others = [x for x in SEQS if x != s]
        pick = max(done, key=lambda n: combine(done[n]["per_seq"], others)["HOTA"])
        held[s] = done[pick]["per_seq"][s]
        print(f"  held out {s}: HOTA {combine(done['default']['per_seq'], [s])['HOTA']:.2f} -> "
              f"{combine(done[pick]['per_seq'], [s])['HOTA']:.2f}  chosen {done[pick]['params']}")
    print(f"  pooled held-out: {fmt(combine(held))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["cache", "check", "search", "report"])
    ap.add_argument("--seq")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.command == "cache":
        return cache(args.seq)
    if args.command == "report":
        return report()
    for s in SEQS:
        DATA[s] = load_cache(s)
    if args.command == "check":
        for s in SEQS:
            live = (TRIALS / f"live/data/{s}.txt").read_text().split()
            again = replay(s, {})
            same = len(set(live) & set(again))
            print(f"{s}: live {len(live)} rows, replay {len(again)} rows, identical {same}")
    else:
        search(args.workers, args.random, args.seed)


if __name__ == "__main__":
    main()
