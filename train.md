# TRAINING RUNBOOK — state of the repo on 2026-12-19

Work through the stages top to bottom. Each stage says what must be true
before it and what it leaves behind. Nothing here re-splits data or touches
the corpora — datasets are read-only inputs.

**Already done (do not redo):**
- `datasets/union/` — full union build, rebuilt 2026-12-19 with
  `--school-train-stride 2` (see why below), verified (`check_union.py --full`:
  42 863 images, train 35 563 / val 2 699 / test 4 601, DFG train 40 274 usable
  boxes, 0 bad coords). Training reads this; **never rebuild or edit it while
  a run is reading it**.
- **Czech train thinned to half** (user decision 2026-12-19): the union build
  keeps every 2nd image of the annotator-ordered school train split
  (21 054 of 42 107 — deterministic, keeps the positive/negative-frame mix).
  val/test, DFG and GTSDB are untouched, so **every scored split is unchanged**
  and school/DFG/GTSDB numbers stay comparable with any earlier plan. The ViT
  crops come from union train too, so stage 3 speeds up proportionally. State
  the half-corpus fact in the thesis methods; expect a slightly lower school
  mAP than a full-corpus run would give.
- GTSDB downloaded and verified; DFG unpacked; mapping tables built.
- `yolo11s.pt` (and `yolo11l.pt`, `yolov8n.pt`) already in the repo root —
  no weight download needed.
- All code committed locally (latest `18c9800`), smoke suite green through
  step 10. Not pushed to GitHub.

**Leftovers you can delete when convenient** (all git-ignored, harmless):
`runs/smoke runs/resume_yolo* runs/vit/smoke runs/eval/smoke runs/eval/cachetest
datasets/union_probe`. Keep `datasets/union_smoke` and `datasets/crops_smoke` —
`bash scripts/smoke.sh` uses them.

---

## 0. Preflight (once, ~5 min)

```bash
cd ~/Místní/POVa/Project

# 0.1 the GPU must be free — the local LLM server currently holds ~14 GB of
#     the 16 GB. Stop it, then confirm (want used < ~1 GB):
rocm-smi --showmeminfo vram

# 0.2 the union the run will read is intact:
.venv/bin/python scripts/check_union.py --full        # must be green

# 0.3 (optional, ~8 min, CPU) full end-to-end check of every stage below:
bash scripts/smoke.sh                                 # -> ALL SMOKE TESTS PASSED
```

If a ROCm/torch/driver upgrade happened since the last training, re-measure
precision first: `.venv/bin/python scripts/precision_bench.py` (the pinned
choices — YOLO fp16, ViT bf16, scoring fp32 — live in `pova/common/precision.py`).

---

## Why YOLO11 and not YOLO26 (decided 2026-12-19)

YOLO26 (Jan 2026) is fully supported by the installed ultralytics 8.4.249 —
tested on this stack: yolo26s trains, SIGTERM after epoch 1, `--resume`
continues it exactly like yolo11. Nothing forces 11; 11 is still the better
bet **at the scale and hardware we run**:

- Ultralytics' own table: 26 beats 11 by +1.6 mAP on COCO at 640 px, but the
  headline latency win is CPU/edge (26n −37 % CPU); on their dGPU the **s**
  model is *slower*: 11s 0.523 ms vs 26s 0.592 ms (TensorRT FP16).
- Independent controlled fine-tuning study (Electronics 15(6), 2026, A100):
  at nano/small scales YOLOv11 wins, YOLO26 only pulls ahead at l/x; v11 also
  trained 15–20 % faster there. We train **s** @1280 under a fixed ~8 h budget.
- YOLO26's big feature — NMS-free end-to-end — gains us nothing: we score with
  COCO/NMS metrics and track with ByteTrack, so we use the one-to-many head
  with NMS anyway. (Dropping DFL + STAL for many small classes is the one
  genuinely interesting bit for our ~570-class union space.)

YOLO27: announced Sept 2026, **unreleased** as of 2026-12-19 — no weights, no
code in ultralytics 8.4.249 (cfg/models stops at 26), launch "early 2027".
Nothing to evaluate; if it matters after the thesis, it is a `--weights` swap
plus a fresh ~8 h run.

Optional thesis ablation if GPU time allows (doubles the ~8 h): run stage 1 a
second time as `--name union26s --weights yolo26s.pt`, same everything else,
and keep the better val model as the main one. That turns the choice into a
measured result instead of a citation.

## 1. Detector, pipeline A/B backbone — ~8 h on GPU  ⏳ NOT STARTED

```bash
.venv/bin/python -m pova.online.train --name union11s --device 0
# yolo11s @ imgsz 1280, batch=-1 (AutoBatch fits ~32 into 16 GB), 80 epochs,
# patience 25, amp fp16. 35 563 train images (Czech half) -> ~6-7 min/epoch.
```

- Watch: `tail -f runs/union11s/results.csv` (one row per epoch).
- **Stop** with `kill -TERM <pid>` — NOT Ctrl+C: ultralytics swallows SIGINT
  and runs the whole schedule anyway (verified).
- **Continue**: `.venv/bin/python -m pova.online.train --name union11s --resume`
  (per-epoch `weights/last.pt` → costs at most the epoch in flight).
- Horizontal flips are disabled for directional signs. On resume the wrapper
  also sets `fliplr=0` in older checkpoints.
- **Extend budget** on resume: `--resume --more-epochs N` (plain `--epochs` is
  ignored on resume — the budget lives inside last.pt).
- Never resume with a bare ultralytics `resume=True` — it continues *its*
  "latest run", not the `--name` you typed.

Done when the process exits on schedule or by early-stop. Artifacts:
`runs/union11s/{weights/best.pt, weights/last.pt, results.csv, args.yaml,
precision.json}`. A cleanly finished `last.pt` is stripped and is *not*
resumable — `--resume` will say so; that is expected.

Sanity: `mAP50-95` on the union val split should be clearly above the smoke
runs; note the best epoch from results.csv for the thesis.

---

## 2. Classification crops for the ViT — ~5–10 min, CPU only  ⏳ NOT STARTED

Rebuild any crops generated before the symlink fix to use the remapped DFG and GTSDB labels.
Reads union **GT boxes** (not detector output), so it can run any time —
also during stage 1. The crop encode loop is now parallel across cores
(`--jobs N`, default = all cores; `--jobs 1` pins it to one core). On a busy
machine, cap it (`--jobs 4`) so it doesn't fight the detector's dataloader
workers; the manifest and crop bytes are identical for any `--jobs`.
Because union train was halved, the train crop pile is ~half of what the full
corpus would give; **val crops are full** (val/test never thinned), so the
reported top-1/F1 are on the complete crop set.

```bash
.venv/bin/python -m pova.offline.build_crops --dfg-crops-min 150
# union train+val boxes -> datasets/crops/<split>/<uid>/NNN.jpg (+ manifest.csv)
# + DFG category-info instance crops as split train_aug for classes with <150 crops
# encode loop uses all cores by default; add --jobs N to limit (output unchanged)
```

Has no checkpoint — if interrupted, just re-run the same command (it
overwrites). Done when `datasets/crops/manifest.csv` ends and the printed
stats show the per-uid crop counts. Expect a few GB of small images.

---

## 3. ViT classifier, pipeline B — ~2–3 h on GPU  ⏳ NOT STARTED

Start only after stage 1 releases the GPU (they can technically share it, but
`--batch -1`-style sizing and VRAM are both happier serially).

```bash
.venv/bin/python -m pova.offline.train_vit --name vitb16
# timm vit_base_patch16_224 (pretrained), imgsz 224, batch 128, 30 epochs,
# cosine LR + 3 warmup, mixup .2, sqrt-damped class sampler, amp bf16.
```

- **Stop**: Ctrl+C is fine here (our own loop, unwinds cleanly — unlike
  ultralytics). You lose at most the epoch in flight; `runs/vit/vitb16/last.pt`
  is rewritten every epoch (weights + AdamW + epoch + best + history + the RNG
  streams of augmentation/mixup/sampling — resumed epochs are bit-identical,
  checked).
- **Continue**: `.venv/bin/python -m pova.offline.train_vit --name vitb16 --resume`
  — recipe comes from last.pt; `--epochs N` with larger N is honoured and
  stretches the cosine curve. Keep the same `--crops` (uid-set guard aborts
  otherwise — that's a new experiment, use a new `--name`).
- Watch: `runs/vit/vitb16/history.json` (top1/top3/macro-F1 per epoch).

Done when `runs/vit/vitb16/{best.pt, last.pt, history.json, metrics.json}` exist;
`best.pt` carries the class head layout in `meta`, which `run_video` reads.

---

## 4. Scoring on all three benchmarks — ~1–2 h on GPU  ⏳ NOT STARTED

fp32 by default — reported mAP must not depend on autocast. Expensive
inference is cached per stage, so this is crash-safe too:

```bash
.venv/bin/python -m pova.online.evaluate \
    --weights runs/union11s/weights/best.pt --name union11s
# stages: Czech school test only (add union to --stages for the combined test),
#         DFG default/test.json (3 438 scored boxes, all 200 classes via crosswalk),
#         GTSDB official test (299 imgs / 359 boxes)
```

- If it dies mid-way, re-run the same command + `--skip-done`: finished stages
  are re-scored from `runs/eval/union11s/<stage>_dets.json` instead of hitting
  the GPU again. A cache made with different weights or `--conf/--imgsz/--limit` is
  rejected automatically (reusing it would change the measurement).
- Output: `runs/eval/union11s/metrics.json` — these are the thesis numbers.
- Thesis caveat (state it explicitly): the two mAPs are **not comparable** —
  school keeps unrecognisable signs as intentional negatives (a detection of
  an unannotated sign is a *correct* false positive and stays in the score),
  while DFG deletes its hard samples (`ignore=True`, 955 of 4 393 boxes) from
  both train and score.

---

## 5. Qualitative runs for the thesis (optional, minutes each)  ⏳

```bash
# pipeline A: detect + classify + track (ByteTrack + per-track class voting)
.venv/bin/python -m pova.online.run_video \
    --weights runs/union11s/weights/best.pt --video clips/<dashcam>.mp4

# pipeline B: YOLO boxes + ViT classes + track voting
.venv/bin/python -m pova.offline.run_video \
    --detector runs/union11s/weights/best.pt --vit runs/vit/vitb16/best.pt \
    --video clips/<dashcam>.mp4
```

Both write annotated frames/videos + tracks under `runs/tracks/`. A real
dashcam clip is needed — `clips/smoke.mp4` is only the 24-frame test clip.

---

## Quick reference — stop / continue matrix

| stage | checkpoint | stop | continue |
|---|---|---|---|
| detector | `runs/union11s/weights/last.pt` (per epoch) | `kill -TERM <pid>` | `--name union11s --resume` (+ `--more-epochs N`) |
| crops | none (cheap re-run) | Ctrl+C | re-run same command |
| ViT | `runs/vit/vitb16/last.pt` (per epoch, incl. RNG) | Ctrl+C ok | `--name vitb16 --resume` |
| scoring | `runs/eval/union11s/*_dets.json` per stage | Ctrl+C ok | same command + `--skip-done` |

After everything: commit `runs/eval/union11s/metrics.json` numbers into the
thesis notes (the runs/ tree itself stays git-ignored).
