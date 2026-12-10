"""Measure the lost-track rematch (`lost_track_rematch.py`) by replaying the cache of `tune-tracktrack.py`.

  search --workers N   every combination of rematch threshold, radius and track buffer, scored with TrackEval
  report               best settings, leave-one-sequence-out estimate, and how often a rematch is the right person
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
sys.modules["tune_tracktrack"] = tune  # so worker processes can unpickle its functions
spec.loader.exec_module(tune)
tune.RESULTS = tune.OUT / "rematch-results.pkl"

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 1.0]  # 1.0 = position only, appearance ignored
RADII = [0.5, 1.0, 2.0, 0]  # lost-box heights; 0 = no limit
BUFFERS = [30, 60, 120]  # 30 is the default


def grid():
    trials = {"default": {}}
    for buffer in BUFFERS[1:]:
        trials[f"buffer-{buffer}"] = {"track_buffer": buffer}
    for thr, radius, buffer in itertools.product(THRESHOLDS, RADII, BUFFERS):
        params = {"rematch_thr": thr, "rematch_radius": radius, "track_buffer": buffer}
        trials[tune.trial_name(params)] = params
    return trials


def gt_boxes(seq):
    """{frame: (ids, xyxy)} for the pedestrians that are scored."""
    gt = np.loadtxt(tune.TRAIN / seq / "gt/gt.txt", delimiter=",")
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    boxes = gt[:, 2:6].copy()
    boxes[:, 2:] += boxes[:, :2]
    return {int(f): (gt[gt[:, 0] == f, 1], boxes[gt[:, 0] == f]) for f in np.unique(gt[:, 0])}


def person_at(gt, frame, box):
    """GT identity under `box` (IoU >= 0.5), else None."""
    if frame not in gt:
        return None
    ids, boxes = gt[frame]
    lt, rb = np.maximum(box[:2], boxes[:, :2]), np.minimum(box[2:], boxes[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    iou = inter / (np.prod(box[2:] - box[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - inter + 1e-9)
    return ids[iou.argmax()] if iou.max() >= 0.5 else None


def rematch_precision(params):
    """Replay with logging and count rematches that join the same GT person."""
    from ultralytics.trackers.track_tracker import TRACKTRACK

    init = TRACKTRACK.__init__
    for seq in tune.SEQS:
        log = []

        def logged(self, args, _log=log):
            init(self, args)
            self.rematches = _log

        TRACKTRACK.__init__ = logged
        tune.DATA[seq] = tune.load_cache(seq)
        tune.replay(seq, params)
        TRACKTRACK.__init__ = init
        gt = gt_boxes(seq)
        pairs = [(person_at(gt, a, x), person_at(gt, b, y)) for a, x, b, y in log]
        known = [(p, q) for p, q in pairs if p is not None and q is not None]
        right = sum(p == q for p, q in known)
        print(f"  {seq}: {len(log)} rematches, {len(known)} checkable, {right} same person, {len(known) - right} wrong")


def report():
    done = pickle.loads(tune.RESULTS.read_bytes())
    table = {n: tune.combine(t["per_seq"]) for n, t in done.items()}
    fmt = lambda c: f"HOTA {c['HOTA']:.2f}  AssA {c['AssA']:.2f}  IDF1 {c['IDF1']:.2f}  IDSW {c['IDSW']}  IDs {c['IDs']}"
    print(f"trials: {len(done)}\ndefault: {fmt(table['default'])}\n")
    for buffer in BUFFERS[1:]:
        print(f"buffer {buffer}, no rematch: {fmt(table[f'buffer-{buffer}'])}")
    ranked = sorted((n for n in table if "rematch_thr" in done[n]["params"]), key=lambda n: -table[n]["HOTA"])
    print("\nbest 10 with rematch, by HOTA on all four sequences:")
    for n in ranked[:10]:
        print(f"  {fmt(table[n])}  {done[n]['params']}")
    best = ranked[0]
    print("\nbest vs default per sequence (HOTA / IDF1 / IDSW):")
    for s in tune.SEQS:
        a, b = tune.combine(done["default"]["per_seq"], [s]), tune.combine(done[best]["per_seq"], [s])
        print(f"  {s}: {a['HOTA']:.2f}/{a['IDF1']:.2f}/{a['IDSW']} -> {b['HOTA']:.2f}/{b['IDF1']:.2f}/{b['IDSW']}")

    held = {}
    print("\nleave-one-sequence-out selection:")
    for s in tune.SEQS:
        others = [x for x in tune.SEQS if x != s]
        pick = max(done, key=lambda n: tune.combine(done[n]["per_seq"], others)["HOTA"])
        held[s] = done[pick]["per_seq"][s]
        print(f"  held out {s}: HOTA {tune.combine(held, [s])['HOTA']:.2f}  chosen {done[pick]['params']}")
    print(f"  pooled held-out: {fmt(tune.combine(held))}")
    print(f"\nare the rematches right? {done[best]['params']}")
    rematch_precision(done[best]["params"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["search", "report"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    import lost_track_rematch  # noqa: F401  patches TRACKTRACK before workers fork

    if args.command == "report":
        return report()
    for s in tune.SEQS:
        tune.DATA[s] = tune.load_cache(s)
    tune.run_trials(grid(), args.workers)


if __name__ == "__main__":
    main()
