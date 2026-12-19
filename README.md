# POVa — traffic sign detection & recognition

Proposal: `POVa-Proposal.pdf`. Two implementations over one shared detector
(union label space, see `datasets/README.md` §4 and `pova/common/mapping.py`):

* **Pipeline A (online)** — one YOLO does detection + classification +
  ByteTrack sign tracking. `pova/online/`.
* **Pipeline B (offline)** — the same YOLO provides boxes; a fine-tuned
  ViT-B/16 classifies crops with per-track majority voting. `pova/offline/`.

One model is trained on school-data + DFG + GTSDB merged into the **union
label space** (365 Czech ids untouched + 33 DFG-only + 19 composite UNIT
classes = 417) and then scored natively on all three test sets.

## Environment

PyTorch/ROCm come from **system packages** (RX 9070 XT); the venv only layers
ultralytics/timm/pycocotools on top:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -c constraints.txt -r requirements.txt
```

## Build the union dataset (derived, git-ignored)

```bash
.venv/bin/python -m pova.common.union_dataset      # -> datasets/union/
.venv/bin/python scripts/check_union.py --full     # box counts vs README
```

`datasets/union/` merges: school train/val/test (as-is) + DFG `aug/train.json`
and `default/test.json` (COCO→YOLO, string-typed values handled, `ignore`
dropped, image lists from JSONs only) + GTSDB train/val/test with class ids
remapped into the union space.

## Train (the big runs — ~16 GB VRAM)

```bash
# 0. deal with the excluded signs FIRST (see next section), then:

# 1. integration check first (~30 min on GPU): tiny model, GTSDB-sized subset
.venv/bin/python -m pova.common.union_dataset --out datasets/union_smoke \
    --limit-train 300 --limit-val 60 --limit-test 60
.venv/bin/python -m pova.online.train --data datasets/union_smoke/dataset.yaml \
    --weights yolov8n.pt --imgsz 640 --epochs 40 --name integration --device 0

# 2. the main detector (yolo11s @1280: batch auto-fits ~32 on 16 GB, ~10 min/epoch,
#    80 epochs ~13 h on the 9070 XT; --weights yolo11m.pt buys ~2 mAP for 2x time)
.venv/bin/python -m pova.online.train --name union11s

# 3. crops + ViT (hours)
.venv/bin/python -m pova.offline.build_crops --dfg-crops-min 150
.venv/bin/python -m pova.offline.train_vit --name vitb16
```

## Precision (pinned per stage, not left to defaults)

`--amp` on every entry point; each run also writes `runs/.../<name>/precision.json`
next to `args.yaml`, so any number can be traced to the precision that made it.

| stage | default | why |
|---|---|---|
| YOLO detector (`pova.online.train`) | **fp16** | conv fwd+bwd is 13–24% faster than bf16 on gfx1201 |
| ViT classifier (`pova.offline.train_vit`) | **bf16** | matmul/attention 2–6% faster than fp16, and it never overflows so no GradScaler |
| scoring (`pova.online.evaluate`) | **fp32** | a reported mAP must not move because inference went through autocast |
| mining (`pova.online.mine_excluded`) | **fp16** | pure inference; precision cannot change which region is erased |

Master weights, gradients and the loss stay fp32 in every case — only the
compute path is narrow. The numbers above come from `scripts/precision_bench.py`
(real `torch.autocast`, forward and forward+backward, interleaved medians);
re-run it after a ROCm/driver/torch upgrade before trusting the defaults.

## Excluded signs (the annotator's `.excluded.txt` files are not here)

school-data contains ~76 745 real signs deliberately left unannotated. They
would teach the detector "sign = background" and poison school-side scoring.
The corpus README prescribes inpainting them out
(`render_synthetic.py --synthetic none`) but that renderer lives on the
annotator machine — so we recover the regions ourselves and reproduce the
step locally:

```bash
# 1. pass-1 detector on the union as-is (labels still noisy -- fine for mining)
.venv/bin/python -m pova.online.train --name union11s_pass1

# 2. mine: an excluded sign = a detection tracked across >=15 consecutive
#    frames that overlaps NO annotation in ANY frame (dashcam structure makes
#    this near-unambiguous)
.venv/bin/python -m pova.online.mine_excluded --weights runs/union11s_pass1/weights/best.pt

# 3. render an excluded-free copy of school-data (inpaint Telea; untouched
#    images symlinked; regions overlapping annotated signs are NEVER painted)
.venv/bin/python -m pova.common.inpaint_excluded

# 4. rebuild the union on the rendered root -- everything downstream inherits it
.venv/bin/python -m pova.common.union_dataset --school-root datasets/school-data-rendered
.venv/bin/python scripts/check_union.py --full
.venv/bin/python -m pova.online.train --name union11s       # the real run
```

## Evaluate one checkpoint everywhere

```bash
.venv/bin/python -m pova.online.evaluate --weights runs/union11s/weights/best.pt
# -> runs/eval/union11s/metrics.json  (school mAP, DFG mAP over all 200 classes,
#    GTSDB mAP; cross-taxonomy matching per the crosswalk)
.venv/bin/python -m pova.offline.train_vit --eval-only \
    --weights runs/vit/vitb16/best.pt   # -> top-1 / top-3 / macro-F1 on val crops
```

## Video: detection + tracking + classification

```bash
# A: YOLO only
.venv/bin/python -m pova.online.run_video --weights runs/union11s/weights/best.pt \
    --video clips/drive.mp4 --imgsz 1280
# B: YOLO boxes + ViT classes (per-track vote)
.venv/bin/python -m pova.offline.run_video --detector runs/union11s/weights/best.pt \
    --vit runs/vit/vitb16/best.pt --video clips/drive.mp4
```

Both write `runs/tracks/<clip>_<weights>/annotated.mp4` + `tracks.jsonl`
(one record per detection: track id, class, confidence, box). Make a test
clip from the dashcam frames with `scripts/make_clip.py`.

## Smoke (runs on CPU, ~5 min)

```bash
bash scripts/smoke.sh
```

Exercises: union build + integrity counts, 1-epoch YOLO, clip tracking,
three-stage evaluation, crop building, 1-epoch ViT, offline video pipeline.

## Layout

```
pova/common/   labels.py mapping.py dfg_coco.py gtsdb.py crops.py union_dataset.py
pova/online/   train.py run_video.py evaluate.py
pova/offline/  build_crops.py train_vit.py run_video.py
pova/eval/     coco_equiv.py          COCO scoring with class equivalence
scripts/       check_union.py make_clip.py smoke.sh
datasets/union|crops|...  derived artifacts (git-ignored)
runs/          training outputs (git-ignored)
```
