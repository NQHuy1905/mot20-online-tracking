"""Build pseudo ground truth for MOT20 test from the raw results of the best leaderboard trackers, and measure it.

Per sequence, the top-K trackers by HOTA vote: a box is kept when at least --votes of them have it (IoU >= 0.5), and
two kept boxes share an ID when the trackers' own IDs say it is the same person.

    build            download, fuse, and write the test pseudo GT
    check            (after build) score leaderboard trackers that did not vote, and compare with their official HOTA
    score DIR NAME   score your own test results (DIR/MOT20-0x.txt) against the pseudo GT

A score against pseudo GT measures agreement with other trackers. It is not a benchmark result.
"""

import argparse
import csv
import re
import shutil
import subprocess
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/mot20_raw/MOT20"
RAW = ROOT / "datasets/leaderboard-raw"
OUT = ROOT / "eval/pseudo-gt"
SITE = "https://motchallenge.net"
SEQS = ["MOT20-04", "MOT20-06", "MOT20-07", "MOT20-08"]  # test; train uploads are placeholders, so unusable as a check


def fetch(url, path):
    """Download once; later runs reuse the file."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        path.write_bytes(data)
    return path


def leaderboard():
    with open(fetch(f"{SITE}/results/MOT20/MOT20_results.csv", RAW / "MOT20_results.csv")) as f:
        return list(csv.DictReader(f))


def top(rows, seq, k):
    """Method ids of the k best entries on one sequence ('OVERALL' = all test sequences)."""
    here = [r for r in rows if r["sequence"] == seq]
    return [r["method_id"] for r in sorted(here, key=lambda r: -float(r["HOTA"]))[:k]]


def result_file(method, seq):
    """Raw result file of one method; its folder name is linked from the method page."""
    if not method.isdigit():
        sys.exit(f"unexpected method id {method!r}")
    page = fetch(f"{SITE}/methods/MOT-{method}-13.html", RAW / method / "method.html").read_text()
    found = re.search(r'href="(/raw/MOT20/[\w.+ %()-]+/)"', page)
    if not found or ".." in found[1]:
        sys.exit(f"no raw result link for method {method}")
    return fetch(SITE + found[1].replace(" ", "%20") + f"{seq}.txt", RAW / method / f"{seq}.txt")


def load(path):
    """MOT result file -> array of [frame, id, x, y, w, h]."""
    text = path.read_text().replace(",", " ")
    rows = [line.split()[:6] for line in text.splitlines() if line.strip()]
    return np.array(rows, dtype=float).reshape(-1, 6)


def iou_matrix(a, b):
    """IoU between two sets of xywh boxes."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, :2] + a[:, None, 2:], b[None, :, :2] + b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    union = a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter
    return inter / np.maximum(union, 1e-9)


def median_box(boxes):
    """Per-coordinate median; same result as np.median, which is too slow to call this often."""
    a, n = np.sort(np.array(boxes), axis=0), len(boxes)
    return (a[(n - 1) // 2] + a[n // 2]) / 2


def cluster_frame(per_tracker):
    """Group the boxes of one frame so that each group holds at most one box per tracker.

    per_tracker: list (best tracker first) of arrays [id, x, y, w, h]. Returns [(median box, {tracker: id})].
    """
    groups = []  # [list of boxes, {tracker: id}]
    for k, dets in enumerate(per_tracker):
        unmatched = set(range(len(dets)))
        if groups and len(dets):
            centres = np.array([median_box(g[0]) for g in groups])
            iou = iou_matrix(dets[:, 1:5], centres)
            for i, j in zip(*linear_sum_assignment(-np.where(iou >= 0.5, iou, 0))):
                if iou[i, j] >= 0.5:
                    groups[j][0].append(dets[i, 1:5])
                    groups[j][1][k] = int(dets[i, 0])
                    unmatched.discard(i)
        groups += [[[dets[i, 1:5]], {k: int(dets[i, 0])}] for i in sorted(unmatched)]
    return [(median_box(boxes), ids) for boxes, ids in groups]


def fuse(results, votes):
    """results: one [frame, id, x, y, w, h] array per tracker. Returns MOT GT rows [frame, id, x, y, w, h]."""
    owner = {}  # (tracker, its id) -> consensus id that last contained it
    by_frame = []
    for r in results:
        r = r[np.argsort(r[:, 0], kind="stable")]
        frames, starts = np.unique(r[:, 0].astype(int), return_index=True)
        by_frame.append(dict(zip(frames, np.split(r[:, 1:], starts[1:]))))
    n_ids, out = 0, []
    for frame in sorted(set().union(*by_frame)):
        kept = [g for g in cluster_frame([d.get(frame, np.empty((0, 5))) for d in by_frame]) if len(g[1]) >= votes]
        support = [Counter(owner[key] for key in ids.items() if key in owner) for _, ids in kept]
        candidates = sorted({t for s in support for t in s})
        assigned = {}
        if candidates:
            score = np.array([[s[t] for t in candidates] for s in support])
            for i, j in zip(*linear_sum_assignment(-score)):
                if score[i, j] >= 2:  # a single tracker's ID is not enough to continue a person
                    assigned[i] = candidates[j]
        for i, (box, ids) in enumerate(kept):
            if i not in assigned:
                n_ids += 1
                assigned[i] = n_ids
            for key in ids.items():
                owner[key] = assigned[i]
            out.append([frame, assigned[i], *box])
    return np.array(out)


def write_gt(root, seq, rows):
    """TrackEval GT layout: frame,id,x,y,w,h,consider,class(1 = pedestrian),visibility."""
    folder = root / "gt/MOT20-test" / seq
    (folder / "gt").mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / "test" / seq / "seqinfo.ini", folder / "seqinfo.ini")
    np.savetxt(folder / "gt/gt.txt", np.c_[rows, np.ones((len(rows), 3))], delimiter=",",
               fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%d"])


def add_tracker(root, name, files):
    folder = root / "trackers/MOT20-test" / name / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for seq, path in files.items():
        # Some uploads carry extra columns that TrackEval would read as an object class, so keep frame, id and box.
        rows = load(path)
        np.savetxt(folder / f"{seq}.txt", np.c_[rows, np.ones(len(rows)), -np.ones((len(rows), 3))], delimiter=",",
                   fmt=["%d", "%d", "%.2f", "%.2f", "%.2f", "%.2f", "%d", "%d", "%d", "%d"])


def trackeval(root, names):
    """Run TrackEval and return {name: {sequence or 'COMBINED': (HOTA, MOTA, IDF1)}} in percent."""
    gt_dir, trackers = root / "gt/MOT20-test", root / "trackers/MOT20-test"
    seqmap = gt_dir / "seqmaps/MOT20-test.txt"  # TrackEval's default; its --SEQMAP_FILE flag is broken
    seqmap.parent.mkdir(exist_ok=True)
    seqmap.write_text("name\n" + "\n".join(SEQS) + "\n")
    subprocess.run(
        [sys.executable, str(ROOT / "TrackEval/scripts/run_mot_challenge.py"),
         "--BENCHMARK", "MOT20", "--SPLIT_TO_EVAL", "test", "--SKIP_SPLIT_FOL", "True",
         "--GT_FOLDER", str(gt_dir),
         "--TRACKERS_FOLDER", str(trackers), "--TRACKERS_TO_EVAL", *names,
         "--METRICS", "HOTA", "CLEAR", "Identity", "--PRINT_CONFIG", "False", "--PRINT_RESULTS", "False",
         "--PLOT_CURVES", "False", "--USE_PARALLEL", "True", "--NUM_PARALLEL_CORES", "8"],
        check=True, cwd=ROOT / "TrackEval", stdout=subprocess.DEVNULL,
    )
    scores = defaultdict(dict)
    for name in names:
        with open(trackers / name / "pedestrian_detailed.csv") as f:
            for row in csv.DictReader(f):
                scores[name][row["seq"]] = tuple(100 * float(row[c]) for c in ("HOTA___AUC", "MOTA", "IDF1"))
    return scores


def build(args):
    rows = leaderboard()
    names = {r["method_id"]: r["short_name"] for r in rows}
    for seq in SEQS:
        methods = top(rows, seq, args.top)
        results = []
        print(f"\n{seq}")
        for m in methods:
            results.append(load(result_file(m, seq)))
            official = next(r for r in rows if r["method_id"] == m and r["sequence"] == seq)
            # Files hold more rows than TP + FP: the official scorer first drops boxes on ignore-class people (sitting,
            # static, reflections). Those labels are not public, so such boxes stay in the pseudo GT.
            print(f"  {names[m]:14s} HOTA {float(official['HOTA']):.2f}  rows in file {len(results[-1]):7d}"
                  f"  leaderboard TP+FP {int(official['TP']) + int(official['FP']):7d}")
        fused = fuse(results, args.votes)
        write_gt(OUT / "test", seq, fused)
        print(f"  -> {len(fused)} boxes, {len(np.unique(fused[:, 1]))} IDs, "
              f"official GT has {official['GT']} boxes")
    print(f"\npseudo GT written to {OUT / 'test/gt/MOT20-test'}")


def check_test(rows, k, held_out):
    """Score trackers that did not vote against the pseudo GT and compare with their official test scores."""
    used = {m for seq in SEQS for m in top(rows, seq, k)}
    official = {(r["method_id"], r["sequence"]): float(r["HOTA"]) for r in rows}
    rest = [m for m in top(rows, "OVERALL", len(rows)) if m not in used and official[m, "OVERALL"] > 0]  # 0 = missing
    picked = [rest[i] for i in np.linspace(0, len(rest) - 1, held_out).astype(int)]
    names = {r["method_id"]: r["short_name"] for r in rows}
    root = OUT / "test"
    for m in picked:
        add_tracker(root, f"held-{m}", {s: result_file(m, s) for s in SEQS})
    scores = trackeval(root, [f"held-{m}" for m in picked])
    print("\nTEST: HOTA of trackers that did not vote, official vs against pseudo GT")
    print(f"  {'tracker':22s} official  pseudo")
    for m in picked:
        print(f"  {names[m][:22]:22s} {official[m, 'OVERALL']:7.2f}  {scores[f'held-{m}']['COMBINED'][0]:6.2f}")
    strong = [m for m in picked if official[m, "OVERALL"] >= 60]
    groups = [(seq, seq, picked) for seq in ["OVERALL", *SEQS]] + [(f"OVERALL, {len(strong)} with HOTA >= 60", "OVERALL", strong)]
    for label, seq, group in groups:
        a = np.array([official[m, seq] for m in group])
        b = np.array([scores[f"held-{m}"]["COMBINED" if seq == "OVERALL" else seq][0] for m in group])
        pairs = [(i, j) for i in range(len(a)) for j in range(i) if a[i] != a[j]]
        agree = np.mean([(a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in pairs])
        offset = np.mean(b - a)
        print(f"  {label:28s} mean offset {offset:+.2f}, error after offset {np.abs(b - a - offset).mean():.2f}, "
              f"pairs ranked the same way {100 * agree:.0f}%")


def check(args):
    rows = leaderboard()
    if not (OUT / "test/gt/MOT20-test").is_dir():
        sys.exit("run `build` first")
    check_test(rows, args.top, args.held_out)


def score(args):
    add_tracker(OUT / "test", args.name, {s: Path(args.dir) / f"{s}.txt" for s in SEQS})
    scores = trackeval(OUT / "test", [args.name])[args.name]
    print("agreement with pseudo GT (not a benchmark score)\n             HOTA   MOTA   IDF1")
    for seq in [*SEQS, "COMBINED"]:
        print("  {:12s}{:.2f}  {:.2f}  {:.2f}".format(seq, *scores[seq]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", type=int, default=5, help="trackers that vote per sequence")
    ap.add_argument("--votes", type=int, default=3, help="trackers that must have a box to keep it")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(func=build)
    c = sub.add_parser("check")
    c.add_argument("--held-out", type=int, default=15)
    c.set_defaults(func=check)
    s = sub.add_parser("score")
    s.add_argument("dir")
    s.add_argument("name")
    s.set_defaults(func=score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
