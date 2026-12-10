# MOT20 experiments: commands to reproduce

Companion to [the report](mot20-detection-and-reid-report.md). Step numbers match its experiment trail.
Commands come from the session logs (GPU numbers and log redirection removed). The runs were not all repeated
from scratch to check this page.

- [Rules for every command](#rules-for-every-command)
- [0. Environment, data, weights](#0-environment-data-weights)
- [Detection experiments](#detection-experiments)
- [Tracking and ReID experiments](#tracking-and-reid-experiments)
- [Settings search](#settings-search)
- [Checks and side studies](#checks-and-side-studies)

## Rules for every command

```bash
cd <project root>
source ~/switch-cuda.sh 12.8      # host-specific CUDA 12.8 switch
conda activate mot-ultra
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

- Pick free GPUs with `nvidia-smi`: `CUDA_VISIBLE_DEVICES=<n>` or the script's `--gpus`.
- Reusing a `--name` or `--out` overwrites the recorded result. Use a new one to keep both.
- `configs/*.yaml` hold absolute paths to the ReID weights; edit them if the project moves.
- Scripts now fix the ReID batch at 64 and resize crops on the GPU. Several runs below predate this; features
  are unchanged (cosine >= 0.999999).

## 0. Environment, data, weights

```bash
# code (versions used)
git clone https://github.com/ultralytics/ultralytics.git && git -C ultralytics checkout a8aeae8b79dd7ddb51eb6e6657ba637445b10ec2
git clone https://github.com/JonathonLuiten/TrackEval.git && git -C TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
# TrackEval uses NumPy aliases that no longer exist
perl -pi -e 's/\bnp\.(float|int|bool|object)\b(?![\w])/$1/g' $(grep -rlE "\bnp\.(float|int|bool|object)\b" TrackEval/trackeval)

conda create -y -n mot-ultra python=3.12 && conda activate mot-ultra
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ultralytics lap scipy matplotlib pandas tabulate scikit-image pycocotools opencv-python kaggle
pip install "onnxruntime-gpu[cuda,cudnn]<1.27" onnx

# MOT20 (needs a Kaggle API token in ~/.kaggle)
kaggle datasets download -d ismailelbouknify/mot-20 -p datasets/mot20_raw --unzip

# weights
mkdir -p weights && cd weights
for f in yolo11x.pt yolo26x.pt yolo26m-reid.onnx yolo26m-reid.pt; do
  curl -fL -O https://github.com/ultralytics/assets/releases/download/v8.4.0/$f
done
cd ..
```

Versions: torch 2.11.0+cu128, torchvision 0.26.0, ultralytics 8.4.229 (editable), onnxruntime-gpu 1.26.0,
numpy 2.5.4. The weight loop is an equivalent of how the files were first fetched (only the address of
`yolo26m-reid.pt` was checked, by file size).

Dataset and fine-tuning table numbers: `python scripts/report-dataset-stats.py` (after the datasets are built).

## Detection experiments

```bash
EV="python scripts/eval-detector.py"
```

**Step 2: yolo26x COCO, detector only**

```bash
$EV dump --weights weights/yolo26x.pt --out eval/detector/base-yolo26x
$EV score --runs base=eval/detector/base-yolo26x --out eval/detector/base-yolo26x.csv
```

**Step 3: fine-tune on MOT20, four folds**

```bash
python scripts/build-yolo-dataset.py
for s in MOT20-01 MOT20-02 MOT20-03 MOT20-05; do        # 0.8-1.1 h each; can run on separate GPUs
  (cd weights && python ../scripts/train-fold.py --holdout $s)
done
for s in MOT20-01 MOT20-02 MOT20-03 MOT20-05; do        # each fold predicts only its held-out sequence
  $EV dump --weights runs/detect-finetune/yolo26x-holdout-$s/weights/last.pt --seqs $s --out eval/detector/finetuned-yolo26x
done
$EV score --runs base=eval/detector/base-yolo26x finetuned=eval/detector/finetuned-yolo26x --out eval/detector/base-vs-finetuned.csv
```

**Steps 4 and 5: worst frames, then NMS IoU and input size**

```bash
python scripts/analyze-worst-frames.py            # -> eval/detector/worst-frames/
python scripts/probe-inference-settings.py        # -> eval/detector/inference-settings.csv
```

**Step 6: CrowdHuman only, 20 epochs**

```bash
mkdir -p datasets/crowdhuman/zips && cd datasets/crowdhuman/zips
for f in annotation_train.odgt annotation_val.odgt CrowdHuman_train0{1,2,3}.zip CrowdHuman_val.zip; do
  curl -fL -C - --retry 8 -o $f https://huggingface.co/datasets/sshao0516/CrowdHuman/resolve/main/$f
done
cd ../../..
for n in train01 train02 train03 val; do
  mkdir -p datasets/crowdhuman/raw/$n && unzip -q datasets/crowdhuman/zips/CrowdHuman_$n.zip -d datasets/crowdhuman/raw/$n
done
python -I scripts/build-crowdhuman-dataset.py

(cd weights && CUDA_VISIBLE_DEVICES=0,1 python -I ../scripts/train-fold.py --data ../datasets/crowdhuman/yolo/crowdhuman.yaml \
  --name yolo26x-crowdhuman --device 0,1 --batch 8 --epochs 20)     # 5.3 h on two GPUs
$EV dump --weights runs/detect-finetune/yolo26x-crowdhuman/weights/best.pt --out eval/detector/crowdhuman-yolo26x-e20
$EV score --runs crowdhuman_e20=eval/detector/crowdhuman-yolo26x-e20 --out eval/detector/crowdhuman-e20.csv
```

**Step 7: CrowdHuman, 30 more epochs**

```bash
(cd weights && CUDA_VISIBLE_DEVICES=0,1 python -I ../scripts/train-fold.py --data ../datasets/crowdhuman/yolo/crowdhuman.yaml \
  --name yolo26x-crowdhuman-plus30 --weights ../runs/detect-finetune/yolo26x-crowdhuman/weights/best.pt \
  --lr0 0.002 --device 0,1 --batch 8 --epochs 30)                    # 7.2 h
$EV dump --weights runs/detect-finetune/yolo26x-crowdhuman-plus30/weights/best.pt --out eval/detector/crowdhuman-yolo26x-e50
$EV score --runs crowdhuman_e50=eval/detector/crowdhuman-yolo26x-e50 --out eval/detector/crowdhuman-e50.csv
```

**Step 8: night (brightness against misses, then gamma and CLAHE)**

```bash
python scripts/analyze-brightness.py              # prints miss rate by box brightness; needs steps 3 and 6
python scripts/probe-night-enhancement.py         # -> eval/detector/night-enhancement.csv
```

**Step 9: occlusion**

```bash
python scripts/analyze-occlusion-gaps.py
```

## Tracking and ReID experiments

Every run tracks the four train sequences and scores them with TrackEval (HOTA, CLEAR, Identity). Output:
`eval/trackers/mot_challenge/MOT20-train/<name>/`. To rescore without tracking add `--skip-tracking`.

```bash
FT="$PWD/runs/detect-finetune/yolo26x-holdout-{seq}/weights/last.pt"    # {seq} is filled in per sequence
track() { python scripts/run-mot20-eval.py --name "$1" --tracker "$PWD/configs/$2" "${@:3}"; }
```

| Step | Run | Command |
|---|---|---|
| 1 | baseline | `track botsort-reid-gmc botsort-reid-gmc.yaml --weights weights/yolo11x.pt` |
| 10 | BoT-SORT, fine-tuned detector | `track ft-botsort botsort-reid-gmc.yaml --weights "$FT"` |
| 11 | buffer 60 | `track ft-botsort-buffer60 botsort-reid-gmc-buffer60.yaml --weights "$FT"` |
| 12 | NMS IoU 0.7 | `track ft-botsort-nms07 botsort-reid-gmc.yaml --weights "$FT" --iou 0.7` |
| 13 | Deep OC-SORT | `track ft-deepocsort deepocsort-reid-gmc.yaml --weights "$FT"` |
| 13 | FastTracker | `track ft-fasttrack fasttrack.yaml --weights "$FT"` |
| 14 | Deep OC-SORT, no ReID | `track ft-deepocsort-noreid deepocsort-gmc.yaml --weights "$FT"` |
| 12, 13 | Deep OC-SORT, NMS 0.7 | `track ft-deepocsort-nms07 deepocsort-reid-gmc.yaml --weights "$FT" --iou 0.7` |
| 15 | TrackTrack, defaults | `track ft-tracktrack tracktrack-reid-gmc.yaml --weights "$FT"` |
| 15 | TrackTrack, low thresholds | `track ft-tracktrack-low-thresholds tracktrack-reid-gmc-low-thresholds.yaml --weights "$FT"` |
| 16 | TrackTrack, no ReID | `track ft-tracktrack-noreid tracktrack-gmc.yaml --weights "$FT"` |

**Step 17: ReID matching study (pretrained)**

```bash
for s in 01 02 03 05; do python scripts/analyze-reid-discrimination.py run --seq MOT20-$s; done
python scripts/analyze-reid-discrimination.py report > eval/reid-discrimination/summary.txt
```

**Step 18: pretrained ReID at 448**

```bash
python scripts/export-reid-onnx.py                # -> weights/yolo26m-reid-448.onnx
track ft-tracktrack-reid448 tracktrack-reid448-gmc.yaml --weights "$FT"
```

**Step 19: fine-tuned ReID** (needs the fold detectors from step 3)

```bash
python scripts/train-reid.py prepare
for s in 01 02 03 05; do python scripts/train-reid.py train --holdout MOT20-$s --workers 8; done
track ft-tracktrack-reid-ft "reid-folds/tracktrack-reid-ft-{seq}.yaml" --weights "$FT"
# matching test with each fold's own model
for s in 01 02 03 05; do
  python scripts/analyze-reid-discrimination.py run --seq MOT20-$s --label "fine-tuned 448x448" \
    --weights $PWD/runs/reid-finetune/holdout-MOT20-$s/yolo26m-reid-448.onnx --out eval/reid-discrimination-finetuned
done
python scripts/analyze-reid-discrimination.py report --out eval/reid-discrimination eval/reid-discrimination-finetuned \
  > eval/reid-discrimination-finetuned/summary.txt
```

**Step 20: three single-setting tests**

```bash
for t in t1-reid-weight t2-lost-match t3-buffer60; do
  track ft-tracktrack-reid-ft-$t "tuning/tracktrack-$t-{seq}.yaml" --weights "$FT"
done
```

## Settings search

Detections, ReID features and camera motion are cached once per sequence on a GPU; trials replay the tracker on
CPU. Needs steps 3 and 19.

```bash
for s in 01 02 03 05; do python scripts/tune-tracktrack.py cache --seq MOT20-$s; done   # about 70 min on four GPUs
python scripts/tune-tracktrack.py check          # replay must equal the live run row for row
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/tune-tracktrack.py search --workers 12 --random 200 --seed 0   # resumable: eval/tuning/results.pkl
python scripts/tune-tracktrack.py report
```

**Rematch and occlusion studies** (CPU only, use the cache above; run from the project root)

```bash
export OMP_NUM_THREADS=1 PYTHONPATH=scripts
python scripts/analyze-rematch-candidates.py > eval/tuning/rematch-candidates.txt
python scripts/search-lost-rematch.py search --workers 16     # resumable: eval/tuning/rematch-results.pkl
python scripts/search-lost-rematch.py report > eval/tuning/rematch-report.txt
python scripts/analyze-occlusion-cost.py > eval/tuning/occlusion-cost.txt   # switch causes, ceilings, gap filling
python scripts/plot-top-failures.py > eval/failures/summary.txt             # worst case per sequence, pictures
python scripts/analyze-reid-at-switches.py > eval/failures/reid-at-switches.txt

# ReID on low-score / recovered boxes; embed needs a GPU (one process per sequence)
for s in 01 02 03 05; do python scripts/search-reid-extra.py embed --seq MOT20-$s; done
python scripts/search-reid-extra.py search --workers 16
python scripts/search-reid-extra.py report > eval/tuning/reid-extra-report.txt
```

**ReID on low-score boxes, live** (current pipeline; needs steps 3 and 19)

```bash
FT="$PWD/runs/detect-finetune/yolo26x-holdout-{seq}/weights/last.pt"
python scripts/run-mot20-eval.py --name ft-tracktrack-reid-ft-lowfeat \
  --tracker "$PWD/configs/reid-folds/tracktrack-reid-low-{seq}.yaml" --weights "$FT"
```

## Checks and side studies

```bash
python scripts/check-gpu-resize.py               # CPU against GPU crop resize: time, pixels, embeddings
python scripts/profile-tracking-frame.py         # per-stage frame time with the stock CPU resize
python scripts/check-reid-memory.py whole /tmp/reid-whole.npy    # may run out of GPU memory: that is the bug
python scripts/check-reid-memory.py fixed /tmp/reid-fixed.npy
```

Timings depend on how busy the host is; expect different absolute numbers.

**Pseudo ground truth for the MOT20 test sequences.** Test has no public labels. This votes labels from the top
leaderboard trackers (downloads their public result files) and measures how well that ranks other trackers.

```bash
python scripts/build-test-pseudo-gt.py build
python scripts/build-test-pseudo-gt.py check > eval/pseudo-gt/check.txt
python scripts/build-test-pseudo-gt.py score <dir with MOT20-0x.txt> <name>
```

Sanity check only: it ranks 95% of tracker pairs like the official HOTA, but only 67% among trackers above 60
HOTA (`eval/pseudo-gt/check.txt`). Its scores are not benchmark results.

## Known pitfalls

- Do not run Python that imports `ultralytics` from the project root with `-c`/stdin: the `ultralytics/`
  folder shadows the package. Script files are fine.
- Set `OMP_NUM_THREADS=4`; the default thread count made ReID preprocessing ~40x slower on this host.
- Tracking an image folder needs `persist=True`, or the tracker resets every frame.
- The dynamic-batch ONNX ReID model gets all of a frame's crops at once, and onnxruntime GPU memory then grows
  until it fails (`Failed to allocate memory`). `run-tracking.py` fixes the ReID batch at 64: in a test with a
  steadily growing crowd, peak 6.8 GB against failure at 22.7 GB; features unchanged (cosine >= 0.9999996).
- Do not train with `single_cls=True`: it renames the class to `item` and the COCO person head is lost.
- `scripts/reid_tracking_patches.py` moves ReID crop resizing to the GPU without editing the Ultralytics clone
  (max pixel difference 1.8e-7, embedding cosine >= 0.9999995 against the CPU path).

## Report figures and occlusion ReID

```bash
python scripts/plot-reid-processing.py      # CPU, PYTHONPATH=scripts -> docs/images/reid-*.jpg
for f in eval/failures/MOT20-0*; do cp $f docs/images/failure-$(basename $f); done

python scripts/train-reid.py prepare --occluded     # needs the crops from `prepare` first
for s in 01 02 03 05; do python scripts/train-reid.py train --holdout MOT20-$s --occluded --workers 8; done

# matching test, then full tracking
for s in 01 02 03 05; do python scripts/analyze-reid-discrimination.py run --seq MOT20-$s --label "occlusion 448x448" \
  --weights $PWD/runs/reid-finetune-occ/holdout-MOT20-$s/yolo26m-reid-448.onnx --out eval/reid-discrimination-occ; done
python scripts/analyze-reid-discrimination.py report --out eval/reid-discrimination-finetuned eval/reid-discrimination-occ
python scripts/run-mot20-eval.py --name ft-tracktrack-reid-occ-lowfeat \
  --tracker "$PWD/configs/reid-folds/tracktrack-reid-occ-b30w5-{seq}.yaml" --weights "$FT" --gpus 0 1 2 3

# buffer 60, ReID weight 0.7 (configs tracktrack-reid-occ-b60w7-{seq}.yaml); the adopted weight 0.6 is tracktrack-reid-occ-{seq}.yaml
python scripts/run-mot20-eval.py --name ft-tracktrack-reid-occ-b60w7 \
  --tracker "$PWD/configs/reid-folds/tracktrack-reid-occ-b60w7-{seq}.yaml" --weights "$FT" --gpus 0 1 2 3
# adopted: buffer 60, ReID weight 0.6
python scripts/run-mot20-eval.py --name ft-tracktrack-reid-occ-b60w6 \
  --tracker "$PWD/configs/reid-folds/tracktrack-reid-occ-{seq}.yaml" --weights "$FT" --gpus 0 1 2 3
```

## Current failure analysis

```bash
S=scripts/analyze-current-failures.py
for s in 01 02 03 05; do python $S embed --seq MOT20-$s --part 0 --parts 1; done   # GPU; split with --part I --parts N
python $S merge; python $S check          # features for low-score boxes -> eval/tuning/cache-occ/
python $S missed > eval/failures-occ/missed.txt
python $S ceilings > eval/failures-occ/ceilings.txt     # uses eval/tuning/trials-occ
python $S switches > eval/failures-occ/switches.txt
python $S pictures                        # eval/failures-occ/MOT20-0x-frames.jpg, -timeline.png
python scripts/probe-failure-fixes.py --workers 14 [--only gallery reid_weight buffer grid start] > eval/failures-occ/probes3.txt   # also prints the leave-one-out table
```

Results and ranking: [mot20-current-failures.md](mot20-current-failures.md).

## Hidden-person ReID

```bash
python scripts/train-reid.py prepare --hidden        # datasets/mot20_reid_hidden/, needs the crops from `prepare`
for s in 01 02 03 05; do CUDA_VISIBLE_DEVICES=<gpu> python scripts/train-reid.py train --holdout MOT20-$s --hidden --workers 6 & done; wait
for s in 01 02 03 05; do python scripts/analyze-reid-discrimination.py run --seq MOT20-$s --label "hidden-person 448x448" \
  --weights $PWD/runs/reid-finetune-hidden/holdout-MOT20-$s/yolo26m-reid-448.onnx --out eval/reid-discrimination-hidden; done
python scripts/run-mot20-eval.py --name ft-tracktrack-reid-hidden \
  --tracker "$PWD/configs/reid-folds/tracktrack-reid-hidden-{seq}.yaml" --weights "$FT" --gpus 0 1 2 3
```

Pitfall (zsh): a loop over `"01 0"` pairs does not split on spaces, so the sequence argument became `MOT20-01 0`; use a function or a bash script.

## Motion for hidden people

```bash
python scripts/analyze-motion-prediction.py > eval/failures-occ/motion.txt        # ground truth only, CPU
python scripts/analyze-motion-prediction.py --window 5 --damp 0.98                # variants
python scripts/probe-failure-fixes.py --workers 14 --only "lost velocity" > eval/failures-occ/probes4.txt
python scripts/probe-failure-fixes.py --workers 14 --only "adopted, lost" "buffer 60 + reid" > eval/failures-occ/probes5.txt
```

`--only` matches probe names as plain text: a filter that is not a substring of any name runs only the baselines.

