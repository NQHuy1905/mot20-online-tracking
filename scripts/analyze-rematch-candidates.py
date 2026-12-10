"""How many newly confirmed tracks are a lost person coming back, and can ReID distance tell which one?

Replays the tuning cache without changing any ID. For every track confirmed after the start, it compares against all
still-lost tracks and uses the ground truth (training sequences only) to label each pair same / different person.
"""

import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("search_lost_rematch", ROOT / "scripts/search-lost-rematch.py")
search = importlib.util.module_from_spec(spec)
sys.modules["search_lost_rematch"] = search
spec.loader.exec_module(search)
tune = search.tune


def candidates(job):
    """One row per newly confirmed track whose person is known: best distances and where the right lost track is."""
    seq, buffer = job
    import lost_track_rematch as patch
    from ultralytics.trackers.track_tracker import _cosine_distance

    gt, rows = search.gt_boxes(seq), []

    def observe(tracker, threshold, radius):
        fresh = []
        for t in tracker.tracked_stracks:
            if t.is_activated and not getattr(t, "confirmed_before", False):
                t.confirmed_before = True
                if t.frame_id == tracker.frame_id and tracker.frame_id > 3 and t.smooth_feat is not None:
                    fresh.append(t)
        for new in fresh:
            first_frame, first = new._history[0]
            person = search.person_at(gt, tracker.frame_id, new._history[-1][1])
            if person is None:
                continue
            old = [o for o in tracker.lost_stracks if o.end_frame < first_frame and o.smooth_feat is not None]
            dist = _cosine_distance(old, [new])[:, 0] if old else np.zeros(0)
            same = np.array([search.person_at(gt, o.end_frame, o._history[-1][1]) == person for o in old], bool)
            row = {"same": None, "rank1": False, "other": dist[~same].min() if (~same).any() else np.nan}
            if same.any():
                k = np.flatnonzero(same)[dist[same].argmin()]
                last = old[k]._history[-1][1]
                row.update(same=float(dist[k]), rank1=bool(dist[k] == dist.min()),
                           gap=first_frame - old[k].end_frame,
                           jump=float(np.linalg.norm(patch._centre(first) - patch._centre(last)) / (last[3] - last[1])))
            rows.append(row)
        return False

    patch._rematch = observe
    tune.DATA[seq] = tune.load_cache(seq)
    tune.replay(seq, {"rematch_thr": 1, "track_buffer": buffer})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buffer", type=int, default=120)
    args = ap.parse_args()
    with Pool(len(tune.SEQS)) as pool:
        per_seq = pool.map(candidates, [(s, args.buffer) for s in tune.SEQS])
    q = lambda v: " / ".join(f"{x:.2f}" for x in np.percentile(v, [10, 25, 50, 75, 90])) if len(v) else "-"
    print(f"track_buffer {args.buffer}\nseq: new tracks | of them a lost person returning | right one is closest in ReID")
    rows = []
    for seq, r in zip(tune.SEQS, per_seq):
        back = [x for x in r if x["same"] is not None]
        print(f"  {seq}: {len(r)} | {len(back)} | {sum(x['rank1'] for x in back)}")
        rows += r
    back = [x for x in rows if x["same"] is not None]
    new = [x for x in rows if x["same"] is None and not np.isnan(x["other"])]
    print(f"  all: {len(rows)} | {len(back)} | {sum(x['rank1'] for x in back)}")
    print("\npercentiles 10 / 25 / 50 / 75 / 90")
    print(f"  distance to own lost track (returning):      {q([x['same'] for x in back])}")
    print(f"  closest wrong lost track (returning):        {q([x['other'] for x in back if not np.isnan(x['other'])])}")
    print(f"  closest lost track (not a returning person): {q([x['other'] for x in new])}")
    print(f"  gap in frames (returning):                   {q([x['gap'] for x in back])}")
    print(f"  jump in box heights (returning):             {q([x['jump'] for x in back])}")
    print("\nthreshold: right rematches / wrong rematches if the closest lost track under it is taken")
    for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        right = sum(x["rank1"] and x["same"] < thr for x in back)
        wrong = sum(not x["rank1"] and x["other"] < thr for x in back) + sum(x["other"] < thr for x in new)
        print(f"  {thr}: {right} / {wrong}")


if __name__ == "__main__":
    main()
