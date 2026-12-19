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

echo "== 9. stop / resume: a stopped run continues where it stopped =="
YOLO_ARGS="--name resume_yolo --data datasets/union_smoke/dataset.yaml --weights yolov8n.pt --imgsz 480 --batch 4 --device $DEV --amp fp32"
rm -rf runs/resume_yolo
$PY -m pova.online.train $YOLO_ARGS --epochs 3 > runs/resume_yolo.log 2>&1 &
train_pid=$!
# stop the way a person would -- once epoch 1 is on disk. SIGTERM, not Ctrl+C:
# ultralytics swallows SIGINT and would run on to the end of its schedule.
while [ ! -f runs/resume_yolo/weights/last.pt ]; do
    kill -0 $train_pid 2>/dev/null || { echo "train died before finishing epoch 1:";
                                       tail -5 runs/resume_yolo.log; exit 1; }
    sleep 0.2
done
kill -TERM $train_pid; wait $train_pid || true
echo "stopped after $(($(wc -l < runs/resume_yolo/results.csv) - 1)) epoch(s)"
$PY -m pova.online.train $YOLO_ARGS --epochs 3 --resume 2>&1 \
    | grep -E "resume:|Resuming training"
rows=$(($(wc -l < runs/resume_yolo/results.csv) - 1))
echo "results.csv after the resume: $rows rows (want 3 -- nothing re-run)"
test "$rows" -eq 3

VIT_ARGS="--name resume_vit --model vit_tiny_patch16_224 --no-pretrained --crops datasets/crops_smoke --batch 8 --limit-train 200 --limit-val 60 --workers 0 --warmup 0 --device $DEV --amp fp32"
rm -rf runs/vit/resume_vit
$PY -m pova.offline.train_vit $VIT_ARGS --epochs 1 > /dev/null
$PY -m pova.offline.train_vit $VIT_ARGS --epochs 2 --resume 2>&1 | grep "^resume:"
$PY -c "import json,sys; h=json.load(open('runs/vit/resume_vit/history.json')); sys.exit(0 if [e['epoch'] for e in h]==[0,1] else 1)"
echo "vit resume: history now covers both epochs"

echo "== 10. scoring keeps its per-stage caches (--skip-done re-scores, no GPU) =="
test -s runs/eval/smoke/dfg_dets.json && test -s runs/eval/smoke/school_metrics.json
$PY -m pova.online.evaluate --smoke --weights "$W" --union datasets/union_smoke \
    --limit 16 --device "$DEV" --name smoke --stages school,gtsdb --skip-done \
    | grep -c "^cache:" | grep -qv '^0$'

echo "ALL SMOKE TESTS PASSED"
