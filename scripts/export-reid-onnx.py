"""Export the pretrained yolo26m-reid checkpoint to the 448x448 ONNX file used by the reid448 control run.

    python scripts/export-reid-onnx.py [--out weights/yolo26m-reid-448.onnx]
"""

import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "weights/yolo26m-reid-448.onnx"))
args = ap.parse_args()
spec = importlib.util.spec_from_file_location("train_reid", ROOT / "scripts/train-reid.py")
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
tr.export(tr.load_reid(str(ROOT / "weights/yolo26m-reid.pt")), args.out)
