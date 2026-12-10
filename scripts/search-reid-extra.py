"""Does ReID on low-score and recovered boxes help TrackTrack? Replays the cache of `tune-tracktrack.py`.

  embed --seq MOT20-XX   (GPU) features for the recovered boxes already in the cache; also re-embeds a few frames of
                         normal boxes to confirm the features equal the cached ones
  search --workers N     with and without the extra features, over penalties and ReID weight
  report                 best of each group, leave-one-sequence-out estimates, per sequence
"""

import argparse
import importlib.util
import itertools
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tune_tracktrack", ROOT / "scripts/tune-tracktrack.py")
tune = importlib.util.module_from_spec(spec)
sys.modules["tune_tracktrack"] = tune
spec.loader.exec_module(tune)
tune.RESULTS = tune.OUT / "reid-extra-results.pkl"

MIN_SCORE = 0.5  # recovered boxes are used only above track_high_thresh (0.6); keep a margin


def embed(seq):
    import cv2
    from ultralytics.trackers.utils.reid import ReID
    from ultralytics.utils import YAML, ops

    from reid_tracking_patches import REID_BATCH  # same GPU crop resize as the tracking runs

    encoder = ReID(YAML.load(tune.BASE_CFG.format(seq=seq))["model"], device="cuda:0")
    encoder.batch_size = REID_BATCH
    cache = tune.load_cache(seq)
    images = sorted((tune.TRAIN / seq / "img1").glob("*.jpg"))
    boxes_out, feats_out, counts, cosines = [], [], [], []
    for f, (path, deleted) in enumerate(zip(images, cache["deleted"])):
        boxes = deleted[deleted[:, 4] > MIN_SCORE, :4]
        feats = np.full((len(boxes), tune.FEAT_DIM), np.nan, np.float32)
        check = f % 200 == 0 and len(cache["boxes"][f])
        if len(boxes) or check:
            img = cv2.imread(str(path))
        if len(boxes):
            for i, v in enumerate(encoder(img, boxes.copy())):
                if v is not None:
                    feats[i] = v
        if check:
            normal = ops.xyxy2xywh(cache["boxes"][f][:, :4].copy())
            for a, b in zip(encoder(img, normal), cache["feats"][f]):
                if a is not None and not np.isnan(b[0]):
                    cosines.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        boxes_out.append(boxes)
        feats_out.append(feats)
        counts.append(len(boxes))
        if (f + 1) % 500 == 0:
            print(f"[{seq}] frame {f + 1}", flush=True)
    np.savez(tune.CACHE / f"{seq}-recovered.npz", boxes=np.concatenate(boxes_out), feats=np.concatenate(feats_out),
             counts=counts)
    print(f"[{seq}] {sum(counts)} recovered boxes embedded; re-embedded normal boxes vs cache: "
          f"{len(cosines)} compared, min cosine {min(cosines):.6f}", flush=True)


def load_recovered(seq):
    z = np.load(tune.CACHE / f"{seq}-recovered.npz")
    cut = np.cumsum(z["counts"])[:-1]
    return list(zip(np.split(z["boxes"], cut), np.split(z["feats"], cut)))


def install():
    """Patch the tracker and make replay hand it the right sequence's recovered features."""
    import reid_extra_boxes

    recovered = {s: load_recovered(s) for s in tune.SEQS}
    replay = tune.replay

    def with_recovered(seq, params):
        reid_extra_boxes.RECOVERED = recovered[seq]
        return replay(seq, params)

    tune.replay = with_recovered


def grid():
    trials = {}
    for extra, memory, weight, p, q in itertools.product(
            [None, "low", "recovered", "both"], [0, 1], [0.5, 0.7], [0.2, 0.4], [0.4, 0.7, 1.0]):
        # a penalty only matters for the box group it belongs to; without extra features both are plain settings
        if (extra == "low" and q != 0.4) or (extra == "recovered" and p != 0.2) or (extra is None and memory):
            continue
        params = {"reid_weight": weight, "penalty_p": p, "penalty_q": q}
        if extra:
            params.update(reid_extra=extra, reid_extra_memory=memory)
        if params == {"reid_weight": 0.5, "penalty_p": 0.2, "penalty_q": 0.4}:
            trials["default"] = {}
        else:
            trials[tune.trial_name(params)] = params
    return trials


def report():
    done = pickle.loads(tune.RESULTS.read_bytes())
    table = {n: tune.combine(t["per_seq"]) for n, t in done.items()}
    fmt = lambda c: f"HOTA {c['HOTA']:.2f}  AssA {c['AssA']:.2f}  IDF1 {c['IDF1']:.2f}  IDSW {c['IDSW']}  IDs {c['IDs']}"
    groups = {"no extra features": None, "low-score boxes": "low", "recovered boxes": "recovered", "both": "both"}
    print(f"trials: {len(done)}\ndefault: {fmt(table['default'])}")
    print("\nonly adding the features (default penalties and weight)")
    for extra in ["low", "recovered", "both"]:
        for memory in [0, 1]:
            n = tune.trial_name({"reid_weight": 0.5, "penalty_p": 0.2, "penalty_q": 0.4,
                                 "reid_extra": extra, "reid_extra_memory": memory})
            print(f"  {extra:10s} memory {memory}: {fmt(table[n])}")
    for title, extra in groups.items():
        names = [n for n in done if done[n]["params"].get("reid_extra") == extra]
        best = max(names, key=lambda n: table[n]["HOTA"])
        held = {}
        for s in tune.SEQS:
            others = [x for x in tune.SEQS if x != s]
            pick = max(names, key=lambda n: tune.combine(done[n]["per_seq"], others)["HOTA"])
            held[s] = done[pick]["per_seq"][s]
        per_seq = "  ".join(f"{s[-2:]} {tune.combine(held, [s])['HOTA']:.2f}/{tune.combine(held, [s])['IDF1']:.2f}"
                            for s in tune.SEQS)
        print(f"\n{title} ({len(names)} trials)\n  best on all four: {fmt(table[best])}  {done[best]['params']}"
              f"\n  leave-one-sequence-out: {fmt(tune.combine(held))}\n    held-out HOTA/IDF1 by sequence: {per_seq}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["embed", "search", "report"])
    ap.add_argument("--seq")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.command == "embed":
        return embed(args.seq)
    if args.command == "report":
        return report()
    install()  # before the workers fork
    for s in tune.SEQS:
        tune.DATA[s] = tune.load_cache(s)
    tune.run_trials(grid(), args.workers)


if __name__ == "__main__":
    main()
