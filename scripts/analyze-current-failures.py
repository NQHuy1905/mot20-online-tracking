"""Where the current tracker (occlusion-trained ReID, ReID on low-score boxes) still fails on MOT20 train.

  embed --seq S --part I --parts N  (GPU) new ReID features for the cached boxes the tracker can use
  merge                             join the parts into eval/tuning/cache-occ/
  check                             replay must equal the live run line for line
  missed                            why ground-truth people are not in the output, and what the false positives are
  ceilings / switches / pictures    the older analyses (occlusion cost, ReID at switches, worst cases) on this tracker

Everything except `embed` runs on CPU from the cache of `tune-tracktrack.py`.
"""

import argparse
import importlib.util
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
OLD_CACHE = ROOT / "eval/tuning/cache"
NEW_CACHE = ROOT / "eval/tuning/cache-occ"
CONFIG = str(ROOT / "configs/reid-folds/tracktrack-reid-occ-b30w5-{seq}.yaml")
LIVE = ROOT / "eval/trackers/mot_challenge/MOT20-train/ft-tracktrack-reid-occ-lowfeat/data"
HIDDEN = 0.3


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def use_current(tune):
    """Point a loaded `tune-tracktrack` module at the current tracker, low-score features included.

    The feature patch is put around whatever `_cost_matrix` is installed at replay time, so an analysis that records
    inside the cost matrix still sees the low-score features before they are cleared again.
    """
    import reid_extra_boxes
    from ultralytics.trackers.track_tracker import TRACKTRACK

    TRACKTRACK._cost_matrix = reid_extra_boxes._original_cost_matrix
    tune.CACHE, tune.BASE_CFG = NEW_CACHE, CONFIG
    replay = tune.replay

    def current(seq, params):
        inner = TRACKTRACK._cost_matrix
        reid_extra_boxes._original_cost_matrix = inner
        TRACKTRACK._cost_matrix = reid_extra_boxes._cost_matrix
        try:
            return replay(seq, params)
        finally:
            TRACKTRACK._cost_matrix = inner

    tune.replay = current
    return tune


# ---------------------------------------------------------------- features

def embed(seq, part, parts):
    import cv2
    from ultralytics.trackers.utils.reid import ReID
    from ultralytics.utils import YAML, ops

    from reid_tracking_patches import REID_BATCH

    tune = load("tune_tracktrack", "tune-tracktrack.py")
    cfg = YAML.load(CONFIG.format(seq=seq))
    encoder = ReID(cfg["model"], device="cuda:0")
    encoder.batch_size = REID_BATCH
    cache = tune.load_cache(seq)
    images = sorted((tune.TRAIN / seq / "img1").glob("*.jpg"))
    frames = np.array_split(np.arange(len(images)), parts)[part]
    out = []
    for n, f in enumerate(frames, 1):
        boxes = cache["boxes"][f]  # x1, y1, x2, y2, conf, cls
        feats = np.full((len(boxes), tune.FEAT_DIM), np.nan, np.float32)
        used = np.flatnonzero(boxes[:, 4] > cfg["track_low_thresh"])
        if len(used):
            img = cv2.imread(str(images[f]))
            for i, v in zip(used, encoder(img, ops.xyxy2xywh(boxes[used, :4].copy()))):
                if v is not None:
                    feats[i] = v
        out.append(feats)
        if n % 200 == 0:
            print(f"[{seq} {part}] {n}/{len(frames)}", flush=True)
    NEW_CACHE.mkdir(parents=True, exist_ok=True)
    np.save(NEW_CACHE / f"{seq}-part{part}of{parts}.npy", np.concatenate(out))
    print(f"[{seq} {part}] done", flush=True)


def merge():
    for old in sorted(OLD_CACHE.glob("MOT20-0?.npz")):
        seq = old.stem
        parts = sorted(NEW_CACHE.glob(f"{seq}-part*.npy"), key=lambda p: int(p.stem.split("part")[1].split("of")[0]))
        assert parts and len(parts) == int(parts[0].stem.split("of")[1]), f"{seq}: missing parts"
        data = dict(np.load(old))
        feats = np.concatenate([np.load(p) for p in parts])
        assert feats.shape == data["feats"].shape, (seq, feats.shape, data["feats"].shape)
        data["feats"] = feats
        np.savez(NEW_CACHE / f"{seq}.npz", **data)
        for p in parts:
            p.unlink()
        print(f"{seq}: {len(feats)} boxes")


def check(tune):
    for seq in tune.SEQS:
        tune.DATA[seq] = tune.load_cache(seq)
        again = tune.replay(seq, {})
        live = (LIVE / f"{seq}.txt").read_text().split()
        print(f"{seq}: live {len(live)} rows, replay {len(again)} rows, identical {len(set(live) & set(again))}")


# ---------------------------------------------------------------- missed people and false positives

def run_missed(seq):
    from ultralytics.trackers.track_tracker import TRACKTRACK

    plots = sys.modules["plots"]
    occ, tune = plots.occ, plots.tune
    tune.DATA[seq] = tune.load_cache(seq)
    used = {}  # (frame, tracker ID) -> detection index the output row came from
    update = TRACKTRACK.update

    def recording(self, *args, **kwargs):
        out = update(self, *args, **kwargs)
        for row in out:
            used[(self.frame_id, int(row[4]))] = int(row[7])
        return out

    TRACKTRACK.update = recording
    pred = np.array([r.split(",")[:7] for r in tune.replay(seq, {})], float)
    TRACKTRACK.update = update
    gt = np.loadtxt(tune.TRAIN / seq / "gt/gt.txt", delimiter=",")
    found = plots.clear_match(gt, pred)
    ped = (gt[:, 6] == 1) & (gt[:, 7] == 1)

    missed, false = Counter(), Counter()
    for f in np.unique(gt[:, 0]):
        g = np.flatnonzero(gt[:, 0] == f)
        p = np.flatnonzero(pred[:, 0] == f)
        dets = tune.DATA[seq]["boxes"][int(f) - 1]
        xywh = np.c_[dets[:, :2], dets[:, 2:4] - dets[:, :2]]
        recovered = tune.DATA[seq]["deleted"][int(f) - 1]
        taken = {used.get((int(f), int(pred[j, 1]))) for j in p}
        for r in g[ped[g] & (found[g] < 0)]:
            group = "hidden" if gt[r, 8] < HIDDEN else "visible"
            iou = occ.iou_matrix(gt[r : r + 1, 2:6], xywh)[0] if len(dets) else np.zeros(0)
            fit = np.flatnonzero(iou >= 0.5)
            free = [i for i in fit if i not in taken]
            if free:
                score = dets[free, 4].max()
                why = ("box unused: score <= 0.25, below the tracker's floor" if score <= 0.25 else
                       "box unused: score 0.25-0.6, no track took it" if score < 0.6 else
                       "box unused: score 0.6-0.7, no track took it, too weak to start one" if score < 0.7 else
                       "box unused: score >= 0.7, new track not confirmed yet or suppressed")
            elif len(fit):
                why = "its only box went to a track now on someone else (or drifted off)"
            else:
                loose = len(recovered) and occ.iou_matrix(
                    gt[r : r + 1, 2:6], np.c_[recovered[:, :2] - recovered[:, 2:4] / 2, recovered[:, 2:4]]
                ).max() >= 0.5
                why = "only a box that NMS had removed" if loose else "detector produced no box on them"
            missed[(why, group)] += 1

        matched = set(found[g][found[g] >= 0])
        extra = [j for j in p if j not in matched]
        if not extra:
            continue
        iou = occ.iou_matrix(pred[extra, 2:6], gt[g, 2:6])
        for k, j in enumerate(extra):
            people, others = iou[k][ped[g]], iou[k][~ped[g]]
            if others.size and others.max() >= 0.5:
                if gt[g[~ped[g]][others.argmax()], 7] in occ.DISTRACTORS:
                    continue  # not counted by the benchmark
                false["on an annotated non-pedestrian (vehicle, occluder, ...)"] += 1
            elif people.size and people.max() >= 0.5:
                false["second box on a person who already has one"] += 1
            elif people.size and people.max() >= 0.2:
                false["on a person but too loose (IoU 0.2-0.5)"] += 1
            else:
                false["no annotated person there (IoU < 0.2)"] += 1
    return missed, false, int(ped.sum())


def missed():
    plots = load("plots", "plot-top-failures.py")
    use_current(plots.tune)
    with Pool(len(plots.tune.SEQS)) as pool:
        results = pool.map(run_missed, plots.tune.SEQS)
    total_missed = sum((r[0] for r in results), Counter())
    false = sum((r[1] for r in results), Counter())
    boxes, n = sum(r[2] for r in results), sum(total_missed.values())
    print(f"missed ground-truth boxes: {n} of {boxes} ({100 * n / boxes:.1f}%)")
    print(f"  {'cause':68s} {'all':>7s} {'share':>6s} {'hidden':>7s} {'visible':>8s}")
    for why in sorted({k[0] for k in total_missed}, key=lambda w: -(total_missed[(w, 'hidden')] + total_missed[(w, 'visible')])):
        h, v = total_missed[(why, "hidden")], total_missed[(why, "visible")]
        print(f"  {why:68s} {h + v:7d} {100 * (h + v) / n:5.1f}% {h:7d} {v:8d}")
    print(f"\nfalse positives: {sum(false.values())}")
    for why, v in false.most_common():
        print(f"  {why:68s} {v:7d} {100 * v / sum(false.values()):5.1f}%")


# ---------------------------------------------------------------- older analyses on the current tracker

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["embed", "merge", "check", "missed", "ceilings", "switches", "pictures"])
    ap.add_argument("--seq")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    args = ap.parse_args()
    if args.command == "embed":
        return embed(args.seq, args.part, args.parts)
    if args.command == "merge":
        return merge()
    if args.command == "check":
        return check(use_current(load("tune_tracktrack", "tune-tracktrack.py")))
    if args.command == "missed":
        return missed()
    if args.command == "ceilings":
        occ = load("occ", "analyze-occlusion-cost.py")
        occ.tune.TRIALS = ROOT / "eval/tuning/trials-occ"
        use_current(occ.tune)
        return occ.main()
    if args.command == "switches":
        module = load("switches", "analyze-reid-at-switches.py")
        use_current(module.tune)
        return module.main()
    plots = load("plots", "plot-top-failures.py")
    use_current(plots.tune)
    plots.OUT = ROOT / "eval/failures-occ"
    plots.main()


if __name__ == "__main__":
    main()
