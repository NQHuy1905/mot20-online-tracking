"""Convert extracted CrowdHuman into a one-class YOLO dataset.

Input:  datasets/crowdhuman/zips/annotation_{train,val}.odgt and images under datasets/crowdhuman/raw/
Output: datasets/crowdhuman/yolo/{images,labels}/{train,val}/ (images are symlinks) and crowdhuman.yaml

Boxes are the full-body boxes (`fbox`), which like MOT20 cover hidden body parts, clipped to the image.
Ignore regions (tag "mask" or extra.ignore) get no label.
"""

import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/crowdhuman"
OUT = BASE / "yolo"


def main():
    images = {p.stem: p for p in (BASE / "raw").rglob("*.jpg")}
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (OUT / sub / split).mkdir(parents=True, exist_ok=True)
        n_images = n_boxes = n_missing = 0
        for line in (BASE / "zips" / f"annotation_{split}.odgt").read_text().splitlines():
            record = json.loads(line)
            name = record["ID"]
            source = images.get(name)
            if source is None:
                n_missing += 1
                continue
            if Path(name).name != name:
                raise ValueError(f"unexpected image ID: {name!r}")
            with Image.open(source) as im:
                width, height = im.size
            rows = []
            for box in record["gtboxes"]:
                if box["tag"] != "person" or box.get("extra", {}).get("ignore", 0) == 1:
                    continue
                x, y, w, h = box["fbox"]
                x1, y1 = max(x, 0), max(y, 0)
                x2, y2 = min(x + w, width), min(y + h, height)
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                rows.append(
                    f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                    f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n"
                )
            (OUT / "labels" / split / f"{name}.txt").write_text("".join(rows))
            link = OUT / "images" / split / f"{name}.jpg"
            if not link.is_symlink():
                link.symlink_to(source)
            n_images += 1
            n_boxes += len(rows)
        print(f"{split}: {n_images} images, {n_boxes} boxes, {n_missing} annotated images not found")
    (OUT / "crowdhuman.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n")


if __name__ == "__main__":
    main()
