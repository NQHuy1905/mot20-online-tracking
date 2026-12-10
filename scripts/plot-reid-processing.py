"""Pictures of what ReID does, for the report (docs/images/). CPU only, uses the cache of `tune-tracktrack.py`.

reid-matching.jpg         two real decisions of the current tracker (low-score ReID on): one kept ID, one ID switch
reid-training-inputs.jpg  what the network is fed in training, plain and occlusion variant
"""

import importlib.util
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


plots = load("plots", "plot-top-failures.py")
occ, tune = plots.occ, plots.tune
train = load("train_reid", "train-reid.py")

import reid_extra_boxes  # noqa: E402,F401  the current pipeline embeds low-score boxes too
from ultralytics.trackers.track_tracker import TRACKTRACK  # noqa: E402

OUT = ROOT / "docs/images"
SEQ = "MOT20-01"
LOW = {"reid_extra": "low", "reid_extra_memory": 0}
WHITE, BLACK, GREY, GREEN, ORANGE, RED = (255, 255, 255), (0, 0, 0), (150, 150, 150), (70, 160, 40), (30, 140, 240), (40, 40, 210)


def text(img, s, xy, scale=0.55, colour=BLACK, width=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, width, cv2.LINE_AA)


def frame_image(frame):
    return cv2.imread(str(tune.TRAIN / SEQ / "img1" / f"{int(frame):06d}.jpg"))


def network_view(frame, box, size=170):
    """The tracker's own crop of an xywh box, stretched to a square as the ReID model receives it."""
    from ultralytics.trackers.utils.reid import ReID

    xywh = np.float32([[box[0] + box[2] / 2, box[1] + box[3] / 2, box[2], box[3]]])
    return cv2.resize(ReID._crop_detections(frame_image(frame), xywh)[0], (size, size))


def record(wanted):
    """Replay the sequence and keep what the main association saw in the wanted frames."""
    seen, original = {}, TRACKTRACK._cost_matrix

    def recording(self, tracks, dets):
        cost = original(self, tracks, dets)
        f = self.frame_id
        if f in wanted and f not in seen:
            xywh = np.array([[*d.tlwh] for d in dets]).reshape(-1, 4)
            feats = [d.curr_feat if d.curr_feat is not None else self.low_features.get(int(d.idx)) for d in dets]
            seen[f] = {"tracks": {t.track_id: (t.smooth_feat, t.end_frame, [*t._history[-1][1]]) for t in tracks},
                       "boxes": xywh, "feats": feats, "scores": [d.score for d in dets],
                       "recovered": [d.idx < 0 for d in dets]}
        return cost

    TRACKTRACK._cost_matrix = recording
    rows = tune.replay(SEQ, LOW)
    TRACKTRACK._cost_matrix = original
    return np.array([r.split(",")[:7] for r in rows], float), seen


def cosine(a, b):
    return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def decisions(gt, pred, found, seen):
    """Candidate decisions: the person's track against every embedded box that overlaps it enough to be allowed."""
    ped = (gt[:, 6] == 1) & (gt[:, 7] == 1)
    for person in np.unique(gt[ped, 1]):
        rows = np.flatnonzero(ped & (gt[:, 1] == person))
        rows = rows[gt[rows, 0].argsort()]
        matched = np.flatnonzero(found[rows] >= 0)
        for a, b in zip(matched[:-1], matched[1:]):
            frame, old = int(gt[rows[b], 0]), int(pred[found[rows[a]], 1])
            s = seen.get(frame)
            if s is None or old not in s["tracks"]:
                continue
            memory, last_frame, last_box = s["tracks"][old]
            normal = [j for j in range(len(s["boxes"])) if not s["recovered"][j] and s["feats"][j] is not None]
            if memory is None or not normal:
                continue
            overlap = occ.iou_matrix(gt[rows[b] : rows[b] + 1, 2:6], s["boxes"][normal])[0]
            if overlap.max() < 0.5:
                continue
            right = normal[int(overlap.argmax())]
            previous = np.r_[last_box[:2], np.subtract(last_box[2:], last_box[:2])]
            near = occ.iou_matrix(previous[None], s["boxes"][normal])[0]
            others = [j for j, v in zip(normal, near) if v > 0.1 and j != right]
            # a fair choice: the track was on this person one frame ago, and the right box was allowed for it
            if not others or gt[rows[a], 0] != frame - 1 or last_frame != frame - 1 or near[normal.index(right)] <= 0.1:
                continue
            dist = {j: cosine(memory, s["feats"][j]) for j in [right, *others]}
            yield {"switch": pred[found[rows[b]], 1] != old, "frame": frame, "old": old, "right": right,
                   "others": sorted(others, key=dist.get)[:3], "dist": dist, "last": (last_frame, previous),
                   "seen": s, "margin": min(dist[j] for j in others) - dist[right],
                   "visible": gt[rows[b], 8], "height": gt[rows[b], 5]}


def row(case, title):
    """Left: the frame with the candidate boxes. Right: the track's last view and each candidate as the model sees it."""
    s, frame, right = case["seen"], case["frame"], case["right"]
    picks = [right, *case["others"]]
    img = frame_image(frame).copy()
    for n, j in enumerate(picks):
        x, y, w, h = s["boxes"][j].astype(int)
        colour = GREEN if j == right else ORANGE
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, 3)
        text(img, "ABCD"[n], (x + 3, y + 24), 0.9, colour, 2)
    x, y, w, h = s["boxes"][right]
    side = int(max(2.2 * h, 5 * w))
    x0, y0 = int(x + w / 2 - side / 2), int(y + h / 2 - side / 2)
    view = cv2.warpAffine(img, np.float32([[1, 0, -x0], [0, 1, -y0]]), (side, side))
    canvas = np.full((300, 300 + 20 + 190 * 5, 3), 255, np.uint8)
    canvas[40:300, 0:260] = cv2.resize(view, (260, 260))
    text(canvas, title, (4, 24), 0.7, BLACK, 2)
    last_frame, last_box = case["last"]
    canvas[40:210, 300:470] = network_view(last_frame, last_box)
    text(canvas, f"track {case['old']}: last box", (300, 232))
    text(canvas, f"(frame {last_frame})", (300, 254), colour=GREY)
    cv2.line(canvas, (484, 40), (484, 290), GREY, 1)
    best = min(picks, key=lambda j: case["dist"][j])
    for n, j in enumerate(picks):
        left = 500 + 190 * n
        canvas[40:210, left : left + 170] = network_view(frame, s["boxes"][j])
        colour = GREEN if j == right else ORANGE
        cv2.rectangle(canvas, (left - 3, 37), (left + 172, 212), colour, 3)
        text(canvas, f"{'ABCD'[n]}  score {s['scores'][j]:.2f}", (left, 232))
        text(canvas, f"distance {case['dist'][j]:.2f}", (left, 254), 0.6, RED if j == best else BLACK, 2 if j == best else 1)
        text(canvas, "same person" if j == right else "someone else", (left, 276), colour=colour)
    return canvas


def matching_figure():
    tune.DATA[SEQ] = tune.load_cache(SEQ)
    gt = np.loadtxt(tune.TRAIN / SEQ / "gt/gt.txt", delimiter=",")
    wanted = set(range(1, int(gt[:, 0].max()) + 1))
    pred, seen = record(wanted)
    cases = list(decisions(gt, pred, plots.clear_match(gt, pred), seen))
    tall = [c for c in cases if c["height"] > 120]
    good = [c for c in tall if not c["switch"] and len(c["others"]) >= 2 and 0.4 < c["visible"] < 0.8 and c["margin"] > 0.1]
    bad = [c for c in tall if c["switch"] and c["margin"] < 0 and c["visible"] > 0.2]
    good_case = max(good, key=lambda c: c["margin"])
    bad_case = min(bad, key=lambda c: c["margin"])
    sheet = np.vstack([
        row(good_case, f"ID kept: frame {good_case['frame']}, person {good_case['visible']:.0%} visible"),
        np.full((16, 1270, 3), 200, np.uint8),
        row(bad_case, f"ID switch: frame {bad_case['frame']}, person {bad_case['visible']:.0%} visible"),
    ])
    cv2.imwrite(str(OUT / "reid-matching.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    for name, c in (("kept", good_case), ("switch", bad_case)):
        print(name, "frame", c["frame"], "track", c["old"], "right", round(c["dist"][c["right"]], 2),
              "others", [round(c["dist"][j], 2) for j in c["others"]])


def training_figure():
    random.seed(3), torch.manual_seed(3)
    data = train.Crops(["MOT20-02", "MOT20-03", "MOT20-05"], occluded=True)  # the fold that holds out MOT20-01
    hidden = [i for i in range(len(data)) if i not in data.is_visible]

    def tile(img):
        x = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
        return cv2.resize(cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2BGR), (130, 130))

    def resized(img):
        return torch.nn.functional.interpolate(img.float().div(255)[None], size=(448, 448), mode="bilinear")[0]

    picks = random.sample(data.visible, 8)
    plain = [train.read_rgb(data.items[i][0]) for i in picks]
    others = [train.read_rgb(data.items[i][0]) for i in random.sample(data.visible, 8)]
    rows = [
        ("visible crop (> 40%)", [resized(x) for x in plain]),
        ("random erasing", [train.v2.RandomErasing(p=1, value="random")(resized(x)) for x in plain]),
        ("new: pasted person", [resized(train.paste_person(x, o)) for x, o in zip(plain, others)]),
        ("new: hidden (10-40%)", [resized(train.read_rgb(data.items[i][0])) for i in random.sample(hidden, 8)]),
    ]
    lines = []
    for label, images in rows:
        head = np.full((130, 220, 3), 255, np.uint8)
        text(head, label, (6, 70), 0.55, BLACK, 1)
        lines += [np.hstack([head, *[np.hstack([tile(x), np.full((130, 4, 3), 255, np.uint8)]) for x in images]]),
                  np.full((6, 220 + 8 * 134, 3), 255, np.uint8)]
    cv2.imwrite(str(OUT / "reid-training-inputs.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    matching_figure()
    training_figure()
