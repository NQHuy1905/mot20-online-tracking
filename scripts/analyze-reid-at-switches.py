"""At every ID switch of the best tracker: could ReID tell the right person from the neighbours?

Replays the tuning cache twice per sequence: once to find the switches, once to look inside the main association step
at the switch frames. For the track that held the person (the old ID) it asks, in order: was the track still alive,
did the person's box have a ReID feature, was the pair allowed (IoU > 0.1), and was the person's box closer in ReID
than the competing boxes. A "clean memory" (mean feature of the person's earlier, mostly visible boxes, from ground
truth) separates a weak model from a polluted track memory. Frames where the ID was kept serve as the control.
"""

import importlib.util
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plots", ROOT / "scripts/plot-top-failures.py")
plots = importlib.util.module_from_spec(spec)
sys.modules["plots"] = plots
spec.loader.exec_module(plots)
occ, tune = plots.occ, plots.tune

CONTROL_EVERY = 50  # sample one kept-ID frame in this many


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def run(seq):
    from ultralytics.trackers.track_tracker import TRACKTRACK, _cosine_distance, _hmiou_distance

    tune.DATA[seq] = tune.load_cache(seq)
    feats = tune.DATA[seq]["feats"]
    update, cost_matrix = TRACKTRACK.update, TRACKTRACK._cost_matrix
    det_index, wanted, seen = {}, set(), {}

    def recording_update(self, *args, **kwargs):
        out = update(self, *args, **kwargs)
        for row in out:
            det_index[(self.frame_id, int(row[4]))] = int(row[7])
        return out

    def recording_cost(self, tracks, dets):
        cost = cost_matrix(self, tracks, dets)
        f = self.frame_id
        if f in wanted and f not in seen:  # the first call in a frame is the main association
            xyxy = np.array([d.xyxy for d in dets]).reshape(-1, 4)
            seen[f] = {"ids": [t.track_id for t in tracks], "boxes": np.c_[xyxy[:, :2], xyxy[:, 2:] - xyxy[:, :2]],
                       "memory": [t.smooth_feat for t in tracks], "feat": [d.curr_feat for d in dets],
                       "score": [d.score for d in dets], "recovered": np.array([d.idx < 0 for d in dets], bool), "high": self.args.track_high_thresh,
                       "match": self.args.match_thresh, "cos": _cosine_distance(tracks, dets), "iou": _hmiou_distance(tracks, dets)[0], "cost": cost}
        return cost

    TRACKTRACK.update, TRACKTRACK._cost_matrix = recording_update, recording_cost
    pred = np.array([r.split(",")[:7] for r in tune.replay(seq, {})], float)
    gt = np.loadtxt(tune.TRAIN / seq / "gt/gt.txt", delimiter=",")
    found = plots.clear_match(gt, pred)
    ped = (gt[:, 6] == 1) & (gt[:, 7] == 1)

    cases, kept = [], 0  # (kind, person rows, index before, index after)
    for person in np.unique(gt[ped, 1]):
        rows = np.flatnonzero(ped & (gt[:, 1] == person))
        rows = rows[gt[rows, 0].argsort()]
        matched = np.flatnonzero(found[rows] >= 0)
        for a, b in zip(matched[:-1], matched[1:]):
            if pred[found[rows[a]], 1] != pred[found[rows[b]], 1]:
                cases.append(("switch", rows, a, b))
            elif b == a + 1:
                kept += 1
                if kept % CONTROL_EVERY == 0:
                    cases.append(("kept", rows, a, b))
    wanted.update(int(gt[rows[b], 0]) for _, rows, _, b in cases)
    tune.replay(seq, {})

    results = []
    for kind, rows, a, b in cases:
        frame, old = int(gt[rows[b], 0]), int(pred[found[rows[a]], 1])
        new = int(pred[found[rows[b]], 1])
        s = seen[frame]
        truth = gt[rows[b], 2:6]
        overlap = occ.iou_matrix(truth[None], s["boxes"])[0]
        # the person's box: a normal detection if one fits, else a recovered one (mostly near-copies of normal boxes)
        normal = np.where(s["recovered"], 0, overlap)
        right = int(normal.argmax()) if normal.max() >= 0.5 else int(overlap.argmax())
        held = [pred[found[r], 1] for r in rows[: a + 1] if found[r] >= 0]
        r = {"kind": kind, "seq": seq, "person": int(gt[rows[b], 1]), "frame": frame,
             "trading": kind == "switch" and new in held, "outcome": None, "clean": None}
        results.append(r)

        # clean memory: earlier boxes of this person that were at least half visible
        past = [feats[int(gt[q, 0]) - 1][det_index.get((int(gt[q, 0]), int(pred[found[q], 1])), -1)]
                for q in rows[:b] if found[q] >= 0 and gt[q, 8] >= 0.5
                and det_index.get((int(gt[q, 0]), int(pred[found[q], 1])), -1) >= 0]
        past = [unit(f) for f in past if not np.isnan(f[0])]
        others = [j for j in range(len(overlap)) if j != right and overlap[j] > 0.1 and s["feat"][j] is not None]

        if old not in s["ids"]:
            r["outcome"] = "old track already dropped"
            continue
        i = s["ids"].index(old)
        taken = det_index.get((frame, old))  # the box the old ID ended up on, if any
        if taken is not None and taken >= 0:
            box = tune.DATA[seq]["boxes"][frame - 1][taken, :4]
            j = int(occ.iou_matrix(np.r_[box[:2], box[2:] - box[:2]][None], s["boxes"])[0].argmax())
            if j != right and j not in others and s["feat"][j] is not None:
                others.append(j)
        if overlap[right] < 0.5:
            r["outcome"] = "no candidate box on the person"
        elif s["feat"][right] is None:
            low = s["score"][right] < s["high"]
            r["outcome"] = ("no ReID feature: box score under the high threshold" if low
                            else "no ReID feature: box recovered by the loose NMS")
            r["score"] = float(s["score"][right])
        elif s["iou"][i, right] <= 0.1:
            r["outcome"] = "pair blocked: box overlap 0.1 or less"
        elif not others:
            r["outcome"] = "no competing box to confuse it with"
        else:
            wrong = min(s["cos"][i, j] for j in others)
            r["right_cos"], r["wrong_cos"] = float(s["cos"][i, right]), float(wrong)
            r["outcome"] = "ReID prefers the right box" if s["cos"][i, right] < wrong else "ReID prefers a wrong box"
            r["over"] = bool(s["cost"][i, right] >= s["match"])
        if past and others and s["feat"][right] is not None:
            clean = unit(np.mean(past, axis=0))
            r["clean"] = bool(clean @ unit(s["feat"][right]) > max(clean @ unit(s["feat"][j]) for j in others))
    TRACKTRACK.update, TRACKTRACK._cost_matrix = update, cost_matrix
    return results


def share(n, d):
    return f"{n:5d} {100 * n / max(d, 1):5.1f}%"


def main():
    with Pool(len(tune.SEQS)) as pool:
        results = [r for part in pool.map(run, tune.SEQS) for r in part]
    switches = [r for r in results if r["kind"] == "switch"]
    groups = {"all switches": switches, "trading (back to an ID the person had)": [r for r in switches if r["trading"]],
              "control: ID kept": [r for r in results if r["kind"] == "kept"]}
    for name, group in groups.items():
        print(f"\n{name}: {len(group)}")
        for outcome, n in Counter(r["outcome"] for r in group).most_common():
            print(f"  {share(n, len(group))}  {outcome}")
        contest = [r for r in group if "right_cos" in r]
        if contest:
            ok = sum(r["right_cos"] < r["wrong_cos"] for r in contest)
            gap = np.array([r["wrong_cos"] - r["right_cos"] for r in contest])
            print(f"  where ReID had to choose ({len(contest)}): right box closest in {100 * ok / len(contest):.1f}%, "
                  f"median distance right {np.median([r['right_cos'] for r in contest]):.2f} vs wrong "
                  f"{np.median([r['wrong_cos'] for r in contest]):.2f}, clearly right (margin > 0.1) "
                  f"{100 * (gap > 0.1).mean():.1f}%, clearly wrong {100 * (gap < -0.1).mean():.1f}%")
            both = [r for r in contest if r["clean"] is not None]
            if both:
                print(f"  same cases with clean memory ({len(both)}): right box closest in "
                      f"{100 * np.mean([r['clean'] for r in both]):.1f}% "
                      f"(track memory on these: {100 * np.mean([r['right_cos'] < r['wrong_cos'] for r in both]):.1f}%)")
    right = [r for r in switches if r["outcome"] == "ReID prefers the right box"]
    print(f"\nReID preferred the right box but the old ID did not get it ({len(right)}): total cost over the match "
          f"threshold in {sum(r['over'] for r in right)}, under it (another pairing won) in "
          f"{sum(not r['over'] for r in right)}")
    low = [r["score"] for r in switches if "score" in r and r["outcome"].endswith("threshold")]
    if low:  # empty once low-score boxes carry a ReID feature
        print(f"score of the boxes under the high threshold: 25th/50th/75th percentile "
              + " / ".join(f"{v:.2f}" for v in np.percentile(low, [25, 50, 75])))
    print("\nper sequence, switches where ReID had to choose: right box closest")
    for seq in tune.SEQS:
        c = [r for r in switches if r["seq"] == seq and "right_cos" in r]
        print(f"  {seq}: {sum(r['right_cos'] < r['wrong_cos'] for r in c)} of {len(c)}")
    print("\nthe four worst people (see plot-top-failures.py)")
    for seq, person in [("MOT20-01", 29), ("MOT20-02", 177), ("MOT20-03", 628), ("MOT20-05", 834)]:
        c = Counter(r["outcome"] for r in switches if r["seq"] == seq and r["person"] == person)
        print(f"  {seq} person {person}: " + "; ".join(f"{n} x {o}" for o, n in c.most_common()))


if __name__ == "__main__":
    main()
