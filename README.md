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
.venv/bin/python -m pova.common.union_dataset --school-train-stride 2   # -> datasets/union/
.venv/bin/python scripts/check_union.py --full     # box counts vs README
```

`datasets/union/` merges: school train/val/test (as-is) + DFG `aug/train.json`
and `default/test.json` (COCO→YOLO, string-typed values handled, `ignore`
dropped, image lists from JSONs only) + GTSDB train/val/test with class ids
remapped into the union space.

`--school-train-stride 2` keeps every 2nd image of the **Czech train split
only** (21 054 of 42 107) — the full corpus blew the GPU budget (13 h+); the
halved union train is 35 563 images (~8 h). school val/test (2 579 / 2 599),
GTSDB and DFG are never thinned, so the scored splits are unchanged. Rebuild
without the flag to get the full corpus back.

## Train (the big runs — ~16 GB VRAM)

```bash
# 0. no preprocessing of school-data needed -- see "Unannotated signs are
#    negatives, not label noise" below; the corpus is trained on as delivered

# 1. integration check first (~30 min on GPU): tiny model, GTSDB-sized subset
.venv/bin/python -m pova.common.union_dataset --out datasets/union_smoke \
    --limit-train 300 --limit-val 60 --limit-test 60
.venv/bin/python -m pova.online.train --data datasets/union_smoke/dataset.yaml \
    --weights yolov8n.pt --imgsz 640 --epochs 40 --name integration --device 0

# 2. the main detector (yolo11s @1280: batch auto-fits ~32 on 16 GB, ~6-7 min/epoch
#    on the halved union train, 80 epochs ~8 h on the 9070 XT; --weights yolo11m.pt
#    buys ~2 mAP for 2x time)
.venv/bin/python -m pova.online.train --name union11s

# 3. crops + ViT (hours)
.venv/bin/python -m pova.offline.build_crops --dfg-crops-min 150
.venv/bin/python -m pova.offline.train_vit --name vitb16
```

## Stopping and continuing a run

Both trainers checkpoint every epoch, so an interrupted run costs at most the
epoch in flight — never the whole run.

```bash
# detector (~8 h): writes runs/union11s/weights/last.pt at every epoch boundary
.venv/bin/python -m pova.online.train --name union11s --device 0
kill -TERM <pid>        # NOT Ctrl+C -- ultralytics swallows SIGINT and runs on
.venv/bin/python -m pova.online.train --name union11s --device 0 --resume

# classifier (hours): writes runs/vit/vitb16/last.pt at every epoch boundary
.venv/bin/python -m pova.offline.train_vit --name vitb16
.venv/bin/python -m pova.offline.train_vit --name vitb16 --resume
```

What a resume reuses, and what it refuses to change:

| stage | the checkpoint holds | on `--resume` |
|---|---|---|
| detector | weights + EMA + AdamW moments + scaler + epoch + early-stopping state, in `weights/last.pt` | the recipe comes from the checkpoint (only `imgsz/batch/device/patience/workers/cache/val/plots` are honoured). Its epoch budget lives inside `last.pt`, so extend it with `--more-epochs N`, not `--epochs`. LR keeps decaying where it stopped; the batch AutoBatch chose is reused instead of re-probed. |
| classifier | weights + AdamW moments + epoch + best metric + the RNG streams that feed augmentation, mixup and class sampling, in `last.pt` | pass the same flags; `--epochs` may be raised (the cosine curve stretches over the new budget). Verified on a tiny CPU run: the resumed epochs are bit-identical to an uninterrupted 3-epoch run. |
| scoring | per-stage detection caches in `runs/eval/<name>/` | `--skip-done` re-scores finished stages from the cache instead of running inference again; a cache made under a different `--conf` / `--imgsz` / `--limit` is rejected and re-run, because reusing it would silently change the measurement. |

A run that *finished* is not resumable on purpose: ultralytics strips the
optimizer from `last.pt` at the clean end, and `--resume` then says so instead of
quietly restarting the training. `--name` is what identifies a run — never
resume by handing ultralytics a bare `resume=True`, which continues whatever run
it last touched.

## Precision (pinned per stage, not left to defaults)

`--amp` on every entry point; each run also writes `runs/.../<name>/precision.json`
next to `args.yaml`, so any number can be traced to the precision that made it.

| stage | default | why |
|---|---|---|
| YOLO detector (`pova.online.train`) | **fp16** | conv fwd+bwd is 13–24% faster than bf16 on gfx1201 |
| ViT classifier (`pova.offline.train_vit`) | **bf16** | matmul/attention 2–6% faster than fp16, and it never overflows so no GradScaler |
| scoring (`pova.online.evaluate`) | **fp32** | a reported mAP must not move because inference went through autocast |

Master weights, gradients and the loss stay fp32 in every case — only the
compute path is narrow. The numbers above come from `scripts/precision_bench.py`
(real `torch.autocast`, forward and forward+backward, interleaved medians);
re-run it after a ROCm/driver/torch upgrade before trusting the defaults.

## Unannotated signs are negatives, not label noise

school-data shows ~76 745 real signs with no annotation **on purpose**: the
annotator excluded signs a human cannot recognise, and the model is meant to
behave the same way — not detect them. Those pixels are therefore correct
background, the corpus is trained on exactly as delivered, and there is one
training pass (no mining, no masking, no inpainting, no second pass):

```bash
.venv/bin/python -m pova.online.train --name union11s
```

The corpus README recommends rendering those signs out first
(`render_synthetic.py --synthetic none`, a tool that only exists on the
annotator's machine). We deliberately do **not** reproduce that step: it serves
the corpus's synthetic-sign-injection workflow, not a detector that is supposed
to ignore unrecognisable signs.

Read the two benchmark numbers with that in mind — the difficulty policies
differ. school-data keeps unrecognisable signs in the picture as negatives, so a
detection there is a *correct* false positive and must cost mAP; DFG instead
removes its difficult samples from training **and** scoring (`ignore=True`, 955
of 4 393 instances in `default/test.json`). The school and DFG mAP are therefore
not measured under the same conditions.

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
