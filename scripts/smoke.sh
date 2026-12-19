#!/usr/bin/env bash
# Smoke-test every code path with tiny data. Default is CPU-only so it can run
# while the GPU is otherwise busy; add GPU pieces later via GPU=1.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
DEV=${DEV:-cpu}

echo "== 1. tiny union dataset =="
$PY -m pova.common.union_dataset --out datasets/union_smoke \
    --limit-train 40 --limit-val 12 --limit-test 16
$PY scripts/check_union.py --union datasets/union_smoke

echo "== 2. dashcam clip for tracking =="
$PY scripts/make_clip.py --frames 60 --max-dim 1920 --out clips/smoke.mp4

echo "== 3. YOLO training smoke (1 epoch, imgsz 320) =="
$PY -m pova.online.train --smoke --device "$DEV"

W=runs/smoke/weights/best.pt

echo "== 4. online pipeline: track the clip =="
$PY -m pova.online.run_video --weights "$W" --video clips/smoke.mp4 \
    --imgsz 320 --device "$DEV" --frames 60

echo "== 5. evaluate all three stages (16 imgs each, smoke weights) =="
$PY -m pova.online.evaluate --smoke --weights "$W" --union datasets/union_smoke \
    --limit 16 --device "$DEV" --name smoke --stages school,dfg,gtsdb

echo "== 6. crops =="
$PY -m pova.offline.build_crops --union datasets/union_smoke \
    --out datasets/crops_smoke --splits train,val --limit 120

echo "== 7. ViT training smoke (tiny model, 1 epoch) =="
$PY -m pova.offline.train_vit --smoke --crops datasets/crops_smoke --device "$DEV"

echo "== 8. offline pipeline: detector + ViT + track voting on the clip =="
$PY -m pova.offline.run_video --detector "$W" --vit runs/vit/smoke/best.pt \
    --video clips/smoke.mp4 --classes datasets/union_smoke/classes_union.txt \
    --imgsz 320 --device "$DEV" --vit-device "$DEV" --frames 60

echo "== 9. excluded-sign mining (tiny: 2 runs, 60 frames each) =="
$PY -m pova.online.mine_excluded --weights "$W" --splits train \
    --out-dir datasets/excluded_smoke --min-run 8 --min-frames 3 \
    --min-conf 0.05 --conf 0.05 --limit-runs 2 --max-run-frames 60 \
    --imgsz 320 --device "$DEV"

echo "== 10. inpaint render (full split lists: symlink + inpaint mined) =="
$PY -m pova.common.inpaint_excluded --in datasets/excluded_smoke/train.json \
    --out datasets/school-rendered-smoke --workers 8
n_painted=$(find datasets/school-rendered-smoke -name '*.jpg' -type f | wc -l)
echo "painted real files: $n_painted"
test "$n_painted" -ge 1

echo "== 11. union build on the rendered root =="
$PY -m pova.common.union_dataset --out datasets/union_smoke2 \
    --school-root datasets/school-rendered-smoke \
    --limit-train 20 --limit-val 4 --limit-test 4 --no-gt
test -s datasets/school-rendered-smoke/train.txt && \
    test -s datasets/school-rendered-smoke/RENDER_INFO.txt && \
    test -s datasets/union_smoke2/dataset.yaml

echo "ALL SMOKE TESTS PASSED"
