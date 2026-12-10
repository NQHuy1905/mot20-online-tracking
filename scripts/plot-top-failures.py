"""Draw the worst identity failure of every MOT20 train sequence for the current best tracker.

"Worst" = the ground-truth person whose tracker ID changes most often (matched as TrackEval's CLEAR does, which keeps
an existing match when it can). Per sequence it writes a timeline and a sheet of frames around the ID changes to
eval/failures/, and prints what happened at every change.
"""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("occ", ROOT / "scripts/analyze-occlusion-cost.py")
occ = importlib.util.module_from_spec(spec)
sys.modules["occ"] = occ
spec.loader.exec_module(occ)
tune = occ.tune

OUT = ROOT / "eval/failures"
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
WHITE, BLACK, GREY, ORANGE, MAGENTA = (255, 255, 255), (0, 0, 0), (170, 170, 170), (48, 114, 244), (172, 127, 238)
PANEL = 420  # pixel size of one square crop in the sheet
MAX_EVENTS = 4


def clear_match(gt, pred):
    """Matched prediction row per ground-truth row (-1 = missed), following TrackEval's CLEAR matching.

    Predictions on distractor classes are dropped first; then the pairing from the previous frame is preferred.
    """
    found = np.full(len(gt), -1)
    previous = {}  # person -> tracker ID matched in the previous frame
    ped = (gt[:, 6] == 1) & (gt[:, 7] == 1)
    for f in np.unique(gt[:, 0]):
        every, p = np.flatnonzero(gt[:, 0] == f), np.flatnonzero(pred[:, 0] == f)
        now = {}
        if len(p):
            iou = occ.iou_matrix(gt[every, 2:6], pred[p, 2:6])
            iou[iou < 0.5] = 0
            ignored = [j for i, j in zip(*linear_sum_assignment(-iou)) if iou[i, j] and gt[every[i], 7] in occ.DISTRACTORS]
            p = np.delete(p, ignored)
        g = every[ped[every]]
        if len(p) and len(g):
            iou = occ.iou_matrix(gt[g, 2:6], pred[p, 2:6])
            keep = np.array([[pred[j, 1] == previous.get(gt[i, 1]) for j in p] for i in g])
            gain = np.where(iou >= 0.5, iou + 1000 * keep, 0)
            for i, j in zip(*linear_sum_assignment(-gain)):
                if gain[i, j]:
                    found[g[i]] = p[j]
                    now[gt[g[i], 1]] = pred[p[j], 1]
        previous = now
    return found


def events_of(rows, found, pred):
    """(index before, index after) in the person's timeline for every change of tracker ID."""
    matched = np.flatnonzero(found[rows] >= 0)
    return [(a, b) for a, b in zip(matched[:-1], matched[1:]) if pred[found[rows[a]], 1] != pred[found[rows[b]], 1]]


def describe(gt, pred, found, rows, a, b):
    old, new = pred[found[rows[a]], 1], pred[found[rows[b]], 1]
    window = rows[a : b + 1]
    low = window[gt[window, 8].argmin()]
    here = gt[(gt[:, 0] == gt[low, 0]) & (gt[:, 1] != gt[low, 1]) & (gt[:, 7] == 1) & (gt[:, 6] == 1)]
    cover = occ.iou_matrix(gt[low : low + 1, 2:6], here[:, 2:6])[0] if len(here) else np.zeros(0)
    later = np.flatnonzero((pred[:, 1] == old) & (pred[:, 0] >= gt[rows[b], 0]))
    taker = None
    if len(later):
        r = later[pred[later, 0].argmin()]
        owners = gt[found == r, 1]
        taker = (int(owners[0]) if len(owners) else "no person", int(pred[r, 0]))
    born = int(pred[pred[:, 1] == new, 0].min())
    return {"old": int(old), "new": int(new), "from": int(gt[rows[a], 0]), "to": int(gt[rows[b], 0]),
            "low_row": low, "vis": float(gt[low, 8]), "overlaps": int((cover > 0.3).sum()),
            "new_is": "a new ID" if born >= gt[rows[a], 0] else f"an ID that already existed (frame {born})",
            "old_goes": "is never used again" if taker is None else
                        f"continues on person {taker[0]} from frame {taker[1]}"}


def census(gt, pred, found, people, tally):
    """How often each pattern seen in the worst cases occurs over every ID change."""
    for rows in people.values():
        had = set()
        for a, b in events_of(rows, found, pred):
            old, new = pred[found[rows[a]], 1], pred[found[rows[b]], 1]
            had.add(old)
            gap = int(gt[rows[b], 0] - gt[rows[a], 0]) - 1
            still = pred[(pred[:, 0] == gt[rows[b], 0]) & (pred[:, 1] == old), 2:6]
            tally["all"] += 1
            tally["back to an ID this person already had"] += new in had
            tally["old ID's box still overlaps the person (IoU > 0.3) at the change"] += bool(
                len(still) and occ.iou_matrix(gt[rows[b] : rows[b] + 1, 2:6], still)[0, 0] > 0.3)
            tally["gap 0 frames"] += gap == 0
            tally["gap 1-30 frames"] += 0 < gap <= 30
            tally["gap over 30 frames (longer than the track buffer)"] += gap > 30
            tally["visible >= 50% throughout"] += gt[rows[a : b + 1], 8].min() >= 0.5


def crop(seq, frame, gt, pred, person_row, centre, side, old, new):
    """Square crop around `centre`: true box of the person in white, relevant tracker boxes coloured."""
    img = cv2.imread(str(tune.TRAIN / seq / "img1" / f"{int(frame):06d}.jpg"))
    scale = PANEL / side
    x0, y0 = centre[0] - side / 2, centre[1] - side / 2
    view = cv2.warpAffine(img, np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]]), (PANEL, PANEL))

    def box(b, colour, width, label=None):
        x, y = int((b[0] - x0) * scale), int((b[1] - y0) * scale)
        x2, y2 = x + int(b[2] * scale), y + int(b[3] * scale)
        cv2.rectangle(view, (x, y), (x2, y2), colour, width)
        if label and 0 <= x < PANEL - 20 and 0 <= y < PANEL:
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(view, (x, y - h - 6), (x + w + 4, y), colour, -1)
            cv2.putText(view, label, (x + 2, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLACK, 2)

    for r in pred[pred[:, 0] == frame]:
        tid = int(r[1])
        if tid in (old, new):
            box(r[2:6], ORANGE if tid == old else MAGENTA, 3, str(tid))
        else:
            box(r[2:6], GREY, 1)
    box(gt[person_row, 2:6], BLACK, 4)
    box(gt[person_row, 2:6], WHITE, 2)
    caption = f"frame {int(frame)}   visible {gt[person_row, 8]:.0%}"
    cv2.rectangle(view, (0, PANEL - 28), (PANEL, PANEL), BLACK, -1)
    cv2.putText(view, caption, (8, PANEL - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
    return view


def sheet(seq, gt, pred, rows, events):
    """One row per ID change: last frame with the old ID, most hidden frame in between, first with the new ID."""
    lines = []
    for e, a, b in events:
        shots = [rows[a], e["low_row"], rows[b]]
        boxes = gt[shots, 2:6]
        centre = (boxes[:, :2] + boxes[:, 2:] / 2).mean(0)
        spread = np.ptp(boxes[:, 0] + boxes[:, 2] / 2)
        side = max(2.6 * boxes[:, 3].max(), spread + 4 * boxes[:, 2].max())
        panels = [crop(seq, gt[r, 0], gt, pred, r, centre, side, e["old"], e["new"]) for r in shots]
        title = np.full((34, 3 * PANEL + 16, 3), 255, np.uint8)
        cv2.putText(title, f"ID {e['old']} (orange) -> {e['new']} (magenta)   before | most hidden | after", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, BLACK, 1)
        gap = np.full((PANEL, 8, 3), 255, np.uint8)
        lines += [title, np.hstack([panels[0], gap, panels[1], gap, panels[2]])]
    return np.vstack(lines)


def timeline(seq, person, gt, pred, found, rows, path):
    frames, vis = gt[rows, 0], gt[rows, 8]
    ids = np.array([pred[found[r], 1] if found[r] >= 0 else np.nan for r in rows])
    order = list(dict.fromkeys(int(i) for i in ids[~np.isnan(ids)]))  # tracker IDs in order of first use
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 2.2 + 0.28 * len(order)), sharex=True,
                                      gridspec_kw={"height_ratios": [1.6, 0.4 * len(order) + 1]})
    top.plot(frames, 100 * vis, color=BLUE, linewidth=1.5)
    top.axhline(30, color=MUTED, linewidth=0.8, linestyle="--")
    top.set_ylabel("visible %", color=INK)
    top.set_ylim(-3, 103)
    top.set_title(f"{seq}, ground-truth person {int(person)}: how visible, and which tracker ID covered them",
                  color=INK, loc="left")
    for row, tid in enumerate(order):
        on = frames[ids == tid]
        bottom.scatter(on, np.full(len(on), row), marker="s", s=14, color=BLUE, linewidths=0)
    lost = frames[np.isnan(ids)]
    bottom.scatter(lost, np.full(len(lost), len(order)), marker="s", s=14, color="#b5b5b5", linewidths=0)
    bottom.set_yticks(range(len(order) + 1), [f"ID {t}" for t in order] + ["missed"])
    bottom.invert_yaxis()
    bottom.set_xlabel("frame", color=INK)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tally = Counter()
    for seq in tune.SEQS:
        tune.DATA[seq] = tune.load_cache(seq)
        pred = np.array([r.split(",")[:7] for r in tune.replay(seq, {})], float)
        gt = np.loadtxt(tune.TRAIN / seq / "gt/gt.txt", delimiter=",")
        found = clear_match(gt, pred)
        ped = (gt[:, 6] == 1) & (gt[:, 7] == 1)
        people = {}
        for person in np.unique(gt[ped, 1]):
            rows = np.flatnonzero(ped & (gt[:, 1] == person))
            people[person] = rows[gt[rows, 0].argsort()]
        changes = Counter({p: len(events_of(r, found, pred)) for p, r in people.items()})
        census(gt, pred, found, people, tally)
        person = max(people, key=lambda p: (changes[p], (found[people[p]] < 0).sum()))
        rows = people[person]
        events = [(describe(gt, pred, found, rows, a, b), a, b) for a, b in events_of(rows, found, pred)]
        used = len({pred[found[r], 1] for r in rows if found[r] >= 0})
        print(f"\n{seq}: person {int(person)}, {len(rows)} frames, {changes[person]} ID changes, {used} different IDs, "
              f"missed {(found[rows] < 0).sum()} frames, visible < 30% in {(gt[rows, 8] < 0.3).sum()} frames, "
              f"median box height {np.median(gt[rows, 5]):.0f} px")
        print(f"  people with 0 changes: {sum(v == 0 for v in changes.values())}/{len(people)}, "
              f"with 5 or more: {sum(v >= 5 for v in changes.values())}, they hold "
              f"{100 * sum(v for v in changes.values() if v >= 5) / sum(changes.values()):.0f}% of all changes")
        for e, a, b in events:
            print(f"  frames {e['from']}->{e['to']}: ID {e['old']} -> {e['new']} ({e['new_is']}); lowest visibility "
                  f"{e['vis']:.0%}, {e['overlaps']} boxes overlap IoU>0.3 then; old ID {e['old_goes']}")
        timeline(seq, person, gt, pred, found, rows, OUT / f"{seq}-timeline.png")
        picks = sorted({int(i) for i in np.linspace(0, len(events) - 1, min(MAX_EVENTS, len(events)))})
        cv2.imwrite(str(OUT / f"{seq}-frames.jpg"), sheet(seq, gt, pred, rows, [events[i] for i in picks]),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"\nevery ID change, all four sequences ({tally['all']}); the groups overlap:")
    for name, n in tally.items():
        if name != "all":
            print(f"  {n:5d} {100 * n / tally['all']:5.1f}%  {name}")


if __name__ == "__main__":
    main()
