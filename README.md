# POVa — traffic sign detection & recognition

Video in, traffic signs out: each sign gets a bounding box, a class and a track id
across frames. One YOLO detector is trained on three corpora merged into a single
**union label space** and then scored natively on all three. Scope and method are
in `POVa-Proposal.pdf`; there is two variants in repo:

- **Pipeline A (online)** — one YOLO detects + classifies, ByteTrack tracks signs. → `pova/online/`
- **Pipeline B (offline)** — the same YOLO gives the boxes, a fine-tuned ViT-B/16
  classifies the crops and votes per track. → `pova/offline/`

## Team

- Jiří Stehlík — xstehl23@vutbr.cz
- Filip Černý — xcerny81@vutbr.cz
- David Navrátil — xnavrad01@vutbr.cz

## Quick start

Models has been trained on AMD GPU. PyTorch/ROCm come from **system packages** (RX 9070 XT);
the venv only layers ultralytics/timm/pycocotools on top.

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -c constraints.txt -r requirements.txt
bash scripts/smoke.sh
```

`scripts/smoke.sh` runs the whole pipeline on tiny data in ~5 min on CPU — union
build + integrity counts, 1-epoch YOLO, clip tracking, three-stage evaluation,
crop building, 1-epoch ViT, the offline video pipeline, and the stop/resume and
evaluation-cache paths. Run it before anything else.

Then get the data: everything under `datasets/` is git-ignored and must be built
or downloaded locally — `datasets/README.md` is the single source of truth for
layout, fetch commands and integrity checks.

## Datasets and the union label space

| Corpus | Images | Boxes | Classes |
|---|---:|---:|---:|
| `school-data/` (internal corpus, dashcam + legacy) | 54 895 | 116 521 | 365 |
| `DFG/` (Slovenian benchmark, COCO jsons) | 16 264 | 44 091 | 200 |
| `GTSDB/` (German benchmark) | 899 | 1 211 | 43 |

The three taxonomies are not interchangeable, so training merges them into
**417 union classes** (the 365 Czech ids kept untouched + 33 DFG-only + 19
composite labels) and scoring goes through the crosswalk in `datasets/mapping/`
(177 labels; tiers `same`+`variant` only).Splits are fixed by the
annotator — never re-split.

## Train

```bash
# 1. merge the corpora -> datasets/union/  (42 863 images: 35 563 / 2 699 / 4 601)
.venv/bin/python -m pova.common.union_dataset --school-train-stride 2
.venv/bin/python scripts/check_union.py --full

# 2. the detector: yolo11s @1280, batch auto-fits, 80 epochs ≈ 40 h
.venv/bin/python -m pova.online.train --name union11s

# 3. crops, then the classifier
.venv/bin/python -m pova.offline.build_crops --dfg-crops-min 150
.venv/bin/python -m pova.offline.train_vit --name vitb16
```

`--school-train-stride 2` keeps every 2nd image of the **Czech train split only**;
val/test, DFG and GTSDB are never thinned, so the scored splits stay
identical. Always train through the union dataset, never a single-corpus yaml.

Both trainers checkpoint every epoch, so an interrupted run costs one epoch:

- continue with `--resume` on wrapper — a bare `resume=True` to ultralytics
  continues whatever run it last touched; extend the epoch budget with `--more-epochs N`;
- the ViT stores the augmentation/mixup/class-sampling RNG streams too, so resumed
  epochs are bit-identical to an uninterrupted run.

## Evaluate

```bash
.venv/bin/python -m pova.online.evaluate --weights runs/union11s/weights/best.pt
#  -> runs/eval/<name>/metrics.json (school / DFG / GTSDB), with a detection cache
#     per stage; --skip-done re-scores finished stages from it
.venv/bin/python -m pova.offline.evaluate --detector runs/union11s/weights/best.pt \
    --vit runs/vit/vitb16/best.pt           # pipeline B: same boxes, ViT classes
.venv/bin/python -m pova.eval.union_score --dets runs/eval/<name>/dfg_dets.json
.venv/bin/python -m pova.offline.train_vit --eval-only --weights runs/vit/vitb16/best.pt
```

## Results — DFG `default/test.json` (1 703 images, 3 438 scored boxes, 2026-12-21)

| Scoring | Pipeline A (YOLO) | Pipeline B (YOLO + ViT) |
|---|---:|---:|
| original, 200 DFG classes | 0.749 / 0.711 | 0.751 / 0.711 |
| union, 156 classes | **0.963 / 0.911** | **0.970 / 0.916** |

mAP50 / mAP50-95. The original score is low because of how DFG counts sibling
classes, not because of model quality. Full protocol and size breakdown: `dfg.md`.

## Video

```bash
.venv/bin/python -m pova.online.run_video  --weights runs/union11s/weights/best.pt --video <path to video>
.venv/bin/python -m pova.offline.run_video --detector runs/union11s/weights/best.pt \
    --vit runs/vit/vitb16/best.pt --video <path to video>
```

Both write `runs/tracks/<clip>_<weights>/annotated.mp4` + `tracks.jsonl` (track id,
class, confidence, box for every detection).

## Layout

```
pova/common/  labels mapping dfg_coco gtsdb crops union_dataset precision
pova/online/  train evaluate run_video                 # pipeline A
pova/offline/ build_crops train_vit evaluate run_video # pipeline B
pova/eval/    coco_equiv union_score                   # COCO scoring, class equivalence
scripts/      check_union make_clip precision_bench smoke.sh
datasets/     corpora + mapping/ (see datasets/README.md); union|crops are derived
runs/         training + evaluation outputs (git-ignored)
```

Docs: `train.md` (runbook), `dfg.md` (measurement protocol), `datasets/README.md` (data), `AGENTS.md`.
