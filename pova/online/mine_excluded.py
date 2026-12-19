"""Recover the deliberately-excluded signs WITHOUT the annotator's
.excluded.txt files (they never left /mnt/HDD/sdz-annotator, see datasets
README §1) by mining them from the video structure itself.

The corpus is consecutive dashcam frames. An excluded sign is a real sign
visible in many consecutive frames with NO annotation in ANY of them --
which a pass-1 detector + temporal association finds reliably:

    run  = maximal stretch of consecutively numbered frames in one source
    assoc= greedy IoU linking of detections between neighbouring frames
           (a tiny built-in tracker: ultralytics' ByteTrack refuses
            image-list sources, and a per-run clip would waste a re-encode)
    keep = a track with >= --min-frames frames, median conf >= --min-conf,
           and IoU <= --iou-gt with the GT boxes in EVERY frame it appears
           (an annotation gap on an annotated sign always overlaps -> drop)

Outputs regions as JSON for ONE split:
    {"summary": {...},
     "images": {"/abs/img.jpg": {"size": [W, H],
                                 "regions": [[x1, y1, x2, y2, conf], ...]}}}

Feed the JSONs to pova/common/inpaint_excluded.py -- this reproduces the
annotator's documented `render_synthetic.py --synthetic none` step
(inpaint excluded signs, symlink the rest).

    .venv/bin/python -m pova.online.mine_excluded \
        --weights runs/union11s_pass1/weights/best.pt --splits train,val,test
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from ultralytics import YOLO
from ultralytics.utils import LOGGER

from pova.common import precision
from pova.common.labels import img2label, load_split, read_labels

LOGGER.setLevel(40)
FRAME_RE = re.compile(r"0*(\d+)\.(jpe?g|png)$", re.I)


def group_runs(images: list[Path]) -> list[list[Path]]:
    """Maximal stretches of consecutively numbered frames per source dir."""
    by_src: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for p in images:
        m = FRAME_RE.search(p.name)
        if m:
            by_src[str(p.parent)].append((int(m.group(1)), p))
    runs: list[list[Path]] = []
    for items in by_src.values():
        items.sort()
        cur = [items[0][1]]
        for prev in range(1, len(items)):
            if items[prev][0] == items[prev - 1][0] + 1:
                cur.append(items[prev][1])
            else:
                runs.append(cur)
                cur = [items[prev][1]]
        runs.append(cur)
    return runs


def iou_px(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def gt_boxes_px(label_path: Path, W: int, H: int) -> list[list[float]]:
    out = []
    if label_path.is_file():
        for cls, cx, cy, w, h in read_labels(label_path):
            out.append([(cx - w / 2) * W, (cy - h / 2) * H,
                        (cx + w / 2) * W, (cy + h / 2) * H])
    return out


def mine_run(model, run: list[Path], args) -> tuple[list[dict], int]:
    """Greedy IoU association over the run; return (kept tracks, total).

    predict() runs in chunks of --chunk frames (a 16k-path list source would
    hold 16k PIL handles); the tracker is ours, so state spans chunks.
    """
    live: dict[int, dict] = {}
    done: list[dict] = []
    nid = 0
    for base in range(0, len(run), args.chunk):
        window = [str(x) for x in run[base: base + args.chunk]]
        results = model.predict(source=window, stream=True, imgsz=args.imgsz,
                                conf=args.conf, device=args.device,
                                quantize=precision.quantize(args.amp),
                                verbose=False, max_det=100)
        for j, r in enumerate(results):
            f_i = base + j
            W, H = r.orig_shape[1], r.orig_shape[0]
            dets = []
            if r.boxes is not None:
                for b in r.boxes:
                    dets.append(([float(v) for v in b.xyxy[0]],
                                 float(b.conf[0])))
            dets.sort(key=lambda d: -d[1])
            used = set()
            for box, conf in dets:
                best, best_iou = None, args.link_iou
                for tid, t in live.items():
                    if f_i - t["last_f"] > args.stride * 3 or tid in used:
                        continue
                    v = iou_px(box, t["obs"][-1][1])
                    if v >= best_iou:
                        best, best_iou = tid, v
                if best is None:
                    tid = nid
                    nid += 1
                    live[tid] = {"obs": [], "conf": [], "last_f": f_i}
                live[tid]["last_f"] = f_i
                live[tid]["obs"].append((f_i, box, (W, H)))
                live[tid]["conf"].append(conf)
                used.add(tid)
            for tid in [t for t, tr in live.items()
                        if f_i - tr["last_f"] > args.stride * 3]:
                done.append(live.pop(tid))
    done.extend(live.values())

    kept = []
    for t in done:
        if len(t["obs"]) < args.min_frames:
            continue
        med = statistics.median(t["conf"])
        if med < args.min_conf:
            continue
        bad = False
        for f_i, box, (w, h) in t["obs"]:
            gt = gt_boxes_px(img2label(run[f_i]), w, h)
            if any(iou_px(box, g) > args.iou_gt for g in gt):
                bad = True
                break
        if not bad:
            kept.append({"obs": t["obs"], "conf": med})
    return kept, len(done)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", required=True,
                   help="pass-1 union detector (trained on the noisy labels)")
    p.add_argument("--school-root",
                   default="datasets/school-data/dataset_by_source")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--out-dir", default="datasets/excluded")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.15,
                   help="detector input conf; the real filter is --min-conf")
    p.add_argument("--device", default="0")
    # mining is inference only (the model is a localizer here), fp16 is 2x the
    # conv throughput and cannot change which region gets erased
    precision.add_arg(p, default="fp16")
    p.add_argument("--min-run", type=int, default=25,
                   help="ignore runs shorter than N frames")
    p.add_argument("--min-frames", type=int, default=15,
                   help="a track must appear in >= N sampled frames")
    p.add_argument("--min-conf", type=float, default=0.4,
                   help="track median confidence floor")
    p.add_argument("--iou-gt", type=float, default=0.2,
                   help="max IoU vs GT in every frame (any bigger overlap = "
                        "the sign IS annotated somewhere -> not excluded)")
    p.add_argument("--link-iou", type=float, default=0.3,
                   help="frame-to-frame IoU to keep one track alive")
    p.add_argument("--limit-runs", type=int, default=0, help="smoke cap")
    p.add_argument("--max-run-frames", type=int, default=0,
                   help="truncate each run (0 = full; 0 on real runs)")
    p.add_argument("--stride", type=int, default=1,
                   help="subsample runs (halves GPU time; lower --min-frames "
                        "accordingly)")
    p.add_argument("--chunk", type=int, default=2000,
                   help="predict() window size per run")
    args = p.parse_args()

    school = Path(args.school_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)

    for split in (s.strip() for s in args.splits.split(",")):
        images = load_split(school / f"{split}.txt")
        runs = [r for r in group_runs(images) if len(r) >= args.min_run]
        if args.limit_runs:
            runs = runs[: args.limit_runs]
        regions: dict[str, dict] = {}
        n_tracks = n_kept = 0
        for run_i, run in enumerate(runs, 1):
            run = run[::args.stride]
            if args.max_run_frames:
                run = run[: args.max_run_frames]
            kept, total = mine_run(model, run, args)
            n_tracks += total
            n_kept += len(kept)
            for t in kept:
                for f_i, box, (W, H) in t["obs"]:
                    path = str(run[f_i])
                    rec = regions.setdefault(path, {"size": [W, H],
                                                    "regions": []})
                    rec["regions"].append([box[0], box[1], box[2], box[3],
                                           t["conf"]])
            if run_i % 20 == 0 or run_i == len(runs):
                print(f"{split}: run {run_i}/{len(runs)} tracks={n_tracks} "
                      f"excluded={n_kept}", flush=True)
        out = out_dir / f"{split}.json"
        n_regions = sum(len(v["regions"]) for v in regions.values())
        out.write_text(json.dumps(
            {"summary": {"split": split, "runs": len(runs),
                         "tracks": n_tracks, "excluded_tracks": n_kept,
                         "images": len(regions), "regions": n_regions,
                         "params": {k: getattr(args, k) for k in
                                    ("min_run", "min_frames", "min_conf",
                                     "iou_gt", "link_iou", "stride",
                                     "weights")}},
             "images": regions}, indent=1), encoding="utf-8")
        print(f"{split}: {n_kept} excluded tracks / {n_regions} regions in "
              f"{len(regions)} images -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
