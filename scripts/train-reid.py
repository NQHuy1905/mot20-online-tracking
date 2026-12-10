"""Fine-tune yolo26m-reid on MOT20 identities, leave-one-sequence-out.

    prepare                      cut identity crops from every train sequence -> datasets/mot20_reid/
    train --holdout MOT20-01     train on the other three sequences, export an ONNX model for the tracker
Add --occluded to both for the occlusion variant: also train on mostly hidden crops (visibility 0.1-0.4) and paste
other people over visible ones. It writes datasets/mot20_reid_lowvis/ and runs/reid-finetune-occ/.
Add --hidden instead for the hidden-person variant (implies --occluded): 40 hidden crops per person, another person
pasted over 70% of the visible crops, and every batch holds crops of people who overlap each other in the video, so the
triplet loss trains against the people the tracker actually confuses. It writes datasets/mot20_reid_hidden/ and
runs/reid-finetune-hidden/.

Recipe: identity cross-entropy (label smoothing) + batch-hard triplet, BNNeck head, P x K batches
(Bag of Tricks strong baseline). The held-out sequence is never read, and the last epoch is kept.
Output: runs/reid-finetune/holdout-<seq>/{last.pt, yolo26m-reid-448.onnx, log.csv}
"""

import argparse
import math
from collections import defaultdict
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import v2

from yolo_reid_compat import load_reid

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "datasets/mot20_raw/MOT20/train"
CROPS = ROOT / "datasets/mot20_reid"
SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
SIZE = 448
MIN_VISIBILITY = 0.4  # as BoT-SORT: mostly hidden boxes show someone else
PER_ID = 40  # 25 fps frames are near-duplicates, so spread a fixed number over each track
P, K = 24, 4  # identities per batch, crops per identity
LOWVIS = ROOT / "datasets/mot20_reid_lowvis"
LOWVIS_RANGE = (0.1, MIN_VISIBILITY)  # below 0.1 the box shows almost only other people
LOWVIS_PER_ID = 20
PASTE = 0.5  # share of visible crops that get another person pasted over them


def prepare(occluded):
    from ultralytics.trackers.utils.reid import ReID

    for seq in SEQS:
        gt = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")  # frame,id,x,y,w,h,flag,class,visibility
        low, high = LOWVIS_RANGE if occluded else (MIN_VISIBILITY, 1.0)
        gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1) & (gt[:, 8] > low) & (gt[:, 8] <= high)]
        known = {int(f.name.split("_")[0]) for f in (CROPS / seq).glob("*.jpg")} if occluded else None
        per_id, minimum = (LOWVIS_PER_ID, 1) if occluded else (PER_ID, K)
        picked = []
        for pid in np.unique(gt[:, 1]):
            rows = gt[gt[:, 1] == pid]
            if len(rows) >= minimum and (known is None or int(pid) in known):  # hidden crops only add to known people
                picked.append(rows[np.unique(np.linspace(0, len(rows) - 1, per_id).astype(int))])
        picked = np.concatenate(picked)
        out = (LOWVIS if occluded else CROPS) / seq
        out.mkdir(parents=True, exist_ok=True)
        n = 0
        for frame in np.unique(picked[:, 0]).astype(int):
            img = cv2.imread(str(SRC / seq / "img1" / f"{frame:06d}.jpg"))
            rows = picked[picked[:, 0] == frame]
            xywh = np.c_[rows[:, 2:4] + rows[:, 4:6] / 2, rows[:, 4:6]].astype(np.float32)
            for row, crop in zip(rows, ReID._crop_detections(img, xywh)):  # same crop as at tracking time
                if crop.size:
                    cv2.imwrite(str(out / f"{int(row[1]):05d}_{frame:06d}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    n += 1
        print(f"{seq}: {len(np.unique(picked[:, 1]))} identities, {n} crops", flush=True)


def read_rgb(path):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def paste_person(img, other):
    """Cover part of `img` with another person's crop, standing in front: lower down and to one side."""
    _, h, w = img.shape
    scale = random.uniform(0.9, 1.15)
    oh, ow = max(2, round(h * scale)), max(2, round(w * scale))
    other = v2.functional.resize(other, [oh, ow], antialias=True)
    x, y = round(random.uniform(-0.7, 0.7) * w), round(random.uniform(0.2, 0.6) * h)
    x0, x1, y1 = max(x, 0), min(x + ow, w), min(y + oh, h)
    img = img.clone()
    if x1 > x0 and y1 > y:
        img[:, y:y1, x0:x1] = other[:, : y1 - y, x0 - x : x1 - x]
    return img


class Crops(Dataset):
    def __init__(self, seqs, occluded=False):
        self.items, labels, self.visible = [], {}, []
        for seq in seqs:
            for root in [CROPS, LOWVIS] if occluded else [CROPS]:
                for path in sorted((root / seq).glob("*.jpg")):
                    key = (seq, path.name.split("_")[0])  # identity numbers restart in every sequence
                    if root == CROPS:
                        self.visible.append(len(self.items))
                    self.items.append((str(path), labels.setdefault(key, len(labels))))
        self.n_ids, self.keys = len(labels), labels
        self.occluded, self.is_visible = occluded, set(self.visible)
        self.augment = v2.Compose([
            v2.RandomHorizontalFlip(),
            v2.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.9, 1.1)),  # detector box noise
            v2.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.2),
        ])  # applied to the small native crop: far cheaper than at 448
        self.erase = v2.RandomErasing(p=0.5, value="random")  # stands in for occlusion

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = self.augment(read_rgb(path))
        pasted = False
        if self.occluded and i in self.is_visible and random.random() < PASTE:
            j = random.choice(self.visible)
            if self.items[j][1] != label:  # same training sequences only, never the held-out one
                img, pasted = paste_person(img, read_rgb(self.items[j][0])), True
        img = img.float().div(255)[None]
        img = nn.functional.interpolate(img, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0]
        return img if pasted else self.erase(img), label  # not both: little of the person would be left


class PKSampler(Sampler):
    """Every epoch visits each identity once, P identities per batch with K crops each."""

    def __init__(self, items):
        self.by_id = {}
        for i, (_, label) in enumerate(items):
            self.by_id.setdefault(label, []).append(i)

    def __len__(self):
        return len(self.by_id) // P

    def __iter__(self):
        ids = random.sample(list(self.by_id), len(self.by_id))
        for b in range(len(self)):
            batch = []
            for pid in ids[b * P:(b + 1) * P]:
                pool = self.by_id[pid]
                batch += random.sample(pool, K) if len(pool) >= K else random.choices(pool, k=K)
            yield batch


class NeighbourSampler(PKSampler):
    """Like PKSampler, but half of every batch is people who overlap one person in the video (hard negatives)."""

    def __init__(self, items, neighbours):
        super().__init__(items)
        self.neighbours = neighbours

    def __iter__(self):
        ids = random.sample(list(self.by_id), len(self.by_id))
        for b in range(len(self)):
            chosen = [ids[b]]
            near = [n for n in self.neighbours.get(ids[b], ()) if n != ids[b]]
            chosen += random.sample(near, min(len(near), P // 2 - 1))
            while len(chosen) < P:
                other = random.choice(ids)
                if other not in chosen:
                    chosen.append(other)
            batch = []
            for pid in chosen:
                pool = self.by_id[pid]
                batch += random.sample(pool, K) if len(pool) >= K else random.choices(pool, k=K)
            yield batch


def overlapping_people(seqs, keys, every=10, min_iou=0.05):
    """label -> labels of people whose ground-truth boxes overlap theirs in some frame (every `every`-th frame)."""
    near = defaultdict(set)
    for seq in seqs:
        gt = np.loadtxt(SRC / seq / "gt/gt.txt", delimiter=",")
        gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]
        for frame in np.unique(gt[:, 0])[::every]:
            rows = gt[gt[:, 0] == frame]
            xy1, xy2 = rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]
            wh = np.clip(np.minimum(xy2[:, None], xy2[None]) - np.maximum(xy1[:, None], xy1[None]), 0, None)
            inter = wh.prod(2)
            area = rows[:, 4] * rows[:, 5]
            iou = inter / (area[:, None] + area[None] - inter)
            labels = [keys.get((seq, f"{int(i):05d}")) for i in rows[:, 1]]
            for a, b in zip(*np.nonzero(np.triu(iou > min_iou, 1))):
                if labels[a] is not None and labels[b] is not None:
                    near[labels[a]].add(labels[b])
                    near[labels[b]].add(labels[a])
    return {k: sorted(v) for k, v in near.items()}


def hard_triplet(feat, labels, margin=0.3):
    """Farthest same-identity and closest other-identity crop for every anchor, on unit-length features."""
    feat = nn.functional.normalize(feat, dim=1)  # raw features are large; unnormalized, this swamps the ID loss
    dist = torch.cdist(feat, feat)
    same = labels[:, None] == labels[None]
    positive = dist.masked_fill(~same, 0).amax(1)
    negative = dist.masked_fill(same, float("inf")).amin(1)
    return nn.functional.relu(positive - negative + margin).mean()


def export(model, path):
    """Static height/width so the tracker's ReID wrapper reads 448 from the file; dynamic batch."""
    model = model.float().eval().cpu()
    torch.onnx.export(
        model, torch.zeros(2, 3, SIZE, SIZE), str(path), input_names=["images"], output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}}, opset_version=17, dynamo=False,
    )


def train(args):
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    device = torch.device("cuda:0")
    data = Crops([s for s in SEQS if s != args.holdout], args.occluded)
    if args.hidden:
        near = overlapping_people([s for s in SEQS if s != args.holdout], data.keys)
        print(f"{len(near)} identities with an overlapping neighbour, mean {np.mean([len(v) for v in near.values()]):.0f}")
        sampler = NeighbourSampler(data.items, near)
    else:
        sampler = PKSampler(data.items)
    loader = DataLoader(data, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                        persistent_workers=True)

    model = load_reid(ROOT / "weights/yolo26m-reid.pt")
    reid_head = model.model[-1]
    reid_head.classifier = nn.Linear(512, data.n_ids, bias=False)
    nn.init.normal_(reid_head.classifier.weight, std=0.001)
    for name, p in model.named_parameters():
        p.requires_grad = "bottleneck.bias" not in name  # BNNeck has no shift
    model.to(device)

    new = list(reid_head.classifier.parameters())
    pretrained = [p for p in model.parameters() if p.requires_grad and all(p is not q for q in new)]
    optimizer = torch.optim.Adam(
        [{"params": pretrained, "lr": 1e-4}, {"params": new, "lr": 1e-3}], weight_decay=5e-4)
    steps, warm = args.epochs * len(loader), 5 * len(loader)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 0.1 + 0.9 * i / warm if i < warm else
                                                 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (i - warm) / (steps - warm))))
    scaler = torch.amp.GradScaler()
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    run = "reid-finetune-hidden" if args.hidden else "reid-finetune-occ" if args.occluded else "reid-finetune"
    out = ROOT / "runs" / run / f"holdout-{args.holdout}"
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.csv").open("w")
    log.write("epoch,ce_loss,triplet_loss,id_accuracy,seconds\n")
    print(f"{data.n_ids} identities, {len(data)} crops, {len(loader)} batches/epoch", flush=True)

    backbone = model.model[:-1]
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs  # let the new classifier settle before moving the backbone
        model.train()
        backbone.requires_grad_(not frozen)
        if frozen:
            backbone.eval()
        sums = np.zeros(3)
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast("cuda"):
                logits, _, feat = model(images)
            ce_loss = ce(logits.float(), labels)
            triplet = hard_triplet(feat.float(), labels)
            optimizer.zero_grad()
            scaler.scale(ce_loss + triplet).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            sums += [ce_loss.item(), triplet.item(), (logits.argmax(1) == labels).float().mean().item()]
        c, t, a = sums / len(loader)
        log.write(f"{epoch},{c:.4f},{t:.4f},{a:.4f},{time.time() - start:.0f}\n")
        log.flush()
        print(f"epoch {epoch}/{args.epochs} ce {c:.4f} triplet {t:.4f} acc {a:.4f}", flush=True)

    torch.save({"state_dict": model.state_dict(), "n_ids": data.n_ids, "holdout": args.holdout}, out / "last.pt")
    export(model, out / "yolo26m-reid-448.onnx")
    print("saved", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train"])
    ap.add_argument("--holdout", choices=SEQS)
    ap.add_argument("--occluded", action="store_true", help="occlusion variant: hidden crops and pasted people")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--freeze-epochs", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--hidden", action="store_true", help="hidden-person variant (implies --occluded)")
    args = ap.parse_args()
    if args.hidden:
        global LOWVIS, LOWVIS_PER_ID, PASTE
        args.occluded = True
        LOWVIS, LOWVIS_PER_ID, PASTE = ROOT / "datasets/mot20_reid_hidden", 40, 0.7
    if args.mode == "prepare":
        return prepare(args.occluded)
    if not args.holdout:
        ap.error("train needs --holdout")
    train(args)


if __name__ == "__main__":
    main()
