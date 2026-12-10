"""Numbers behind the dataset and fine-tuning tables: sequence statistics, fold sizes, training runs."""

import configparser, csv, glob, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
R=Path("datasets/mot20_raw/MOT20")
for split in ("train","test"):
    for d in sorted((R/split).iterdir()):
        c=configparser.ConfigParser(); c.read(d/"seqinfo.ini"); s=c["Sequence"]
        line=f"{split} {d.name} frames={s['seqLength']} {s['imWidth']}x{s['imHeight']} fps={s['frameRate']}"
        g=d/"gt/gt.txt"
        if g.exists():
            a=np.loadtxt(g,delimiter=",")
            p=a[(a[:,7]==1)&(a[:,6]==1)]
            line+=f" boxes={len(p)} ids={len(np.unique(p[:,1]))} per_frame={len(p)/int(s['seqLength']):.1f} medvis={np.median(p[:,8]):.2f} medh={np.median(p[:,5]):.0f} static={int((a[:,7]==7).sum())}"
        print(line, "files:", sorted(x.name for x in d.iterdir()))
for f in sorted(glob.glob("datasets/mot20_yolo/folds/*.yaml")):
    print("==",f); print(open(f).read())
for f in sorted(glob.glob("datasets/mot20_yolo/folds/*.txt")):
    print(f, sum(1 for _ in open(f)))
for run in sorted(glob.glob("runs/detect-finetune/*/results.csv")):
    rows=list(csv.DictReader(open(run))); r={k.strip():v for k,v in rows[-1].items()}
    print(run, len(rows), "time_h=%.2f"%(float(r["time"])/3600), r["metrics/mAP50(B)"], r["metrics/mAP50-95(B)"])
    a=open(os.path.dirname(run)+"/args.yaml").read()
    print({l.split(':')[0]:l.split(':',1)[1].strip() for l in a.splitlines() if l.split(':')[0] in ("epochs","batch","imgsz","optimizer","lr0","nbs","close_mosaic","device","model","data")})
