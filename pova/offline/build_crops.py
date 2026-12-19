"""Build the classification crop dataset for the ViT (derived artifact).

Every box of the union train/val image lists is cropped (squared + expanded
by --margin, see pova/common/crops.py -- the SAME rule the video pipeline
uses at inference) into:

    datasets/crops/
      manifest.csv                  src_image,split,cls_id,cls_name,crop,side
      crops/train/<cls_id:03d>/xxx.jpg
      crops/val/<cls_id:03d>/xxx.jpg

Crop split follows the IMAGE split, so two signs of one frame never straddle
train and val. --dfg-crops-min N additionally folds DFG `category-info/`
instance crops in as split ``train_aug`` for union classes that have fewer
than N own training crops (the Czech long tail; DFG class -> union id goes
through the same crosswalk as the boxes).

    .venv/bin/python -m pova.offline.build_crops            # full
    .venv/bin/python -m pova.offline.build_crops --splits val --limit 150 --out datasets/crops_smoke

The per-image decode+crop+encode loop is the CPU-bound cost, so it runs in a
process pool (--jobs N, 0 = all cores; 1 = single core). Manifest row order and
counts are identical regardless of --jobs: workers only write their crop files
and return their rows, the parent still writes manifest.csv in split/image/box
order. The DFG copy stage (--dfg-crops-min) is plain file I/O and stays serial.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from pova.common.crops import square_expand
from pova.common.labels import img2label, load_split, read_labels
from pova.common.mapping import build_union_space


def _crop_image(task: tuple[str, str, str, float, int, int]) -> list[tuple[int, str, int]]:
    """Worker: decode one image, write its crop files, return its manifest rows
    as ``(cls_id, rel, side)``. Top-level so it pickles to the pool. The parent
    adds the class name and writes manifest.csv, keeping single-core order."""
    img_s, split, out_s, margin, min_side, quality = task
    img_path = Path(img_s)
    out = Path(out_s)
    label = img2label(img_path)
    if not label.is_file():
        return []  # never happens for union trees; be loud in stats
    im = cv2.imread(str(img_path))
    if im is None:
        raise RuntimeError(f"cannot read {img_path}")
    H, W = im.shape[:2]
    rows: list[tuple[int, str, int]] = []
    for k, (cls, cx, cy, bw, bh) in enumerate(read_labels(label)):
        x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
        x2, y2 = (cx + bw / 2) * W, (cy + bh / 2) * H
        X1, Y1, X2, Y2 = square_expand(x1, y1, x2, y2, W, H, margin)
        if min(X2 - X1, Y2 - Y1) < min_side:
            continue
        crop = im[Y1:Y2, X1:X2]
        rel = f"crops/{split}/{cls:03d}/{img_path.stem}_{k}.jpg"
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), crop, [cv2.IMWRITE_JPEG_QUALITY, quality])
        rows.append((cls, rel, min(X2 - X1, Y2 - Y1)))
    return rows


def build(union: Path, out: Path, splits: list[str], margin: float,
          min_side: int, limit: int, quality: int, jobs: int) -> Counter:
    us = build_union_space(union.parent)
    counts: Counter = Counter()
    rows_path = out / "manifest.csv"
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rows_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["src_image", "split", "cls_id", "cls_name", "crop", "side"])
        for split in splits:
            images = load_split(union / f"{split}.txt")
            if limit:
                images = images[:limit]
            tasks = [(str(p), split, str(out), margin, min_side, quality)
                     for p in images]
            n_boxes = 0
            if jobs > 1:
                pool = ProcessPoolExecutor(max_workers=jobs)
                # map() yields results in submission order -> identical rows.
                results = pool.map(_crop_image, tasks, chunksize=8)
            else:
                pool = None
                results = (_crop_image(t) for t in tasks)
            try:
                for img_path, rows in zip(images, results):
                    for cls, rel, side in rows:
                        w.writerow([str(img_path), split, cls,
                                    us.names[cls], rel, side])
                        counts[(split, cls)] += 1
                        n_boxes += 1
            finally:
                if pool is not None:
                    pool.shutdown()
            print(f"{split}: {len(images)} images -> {n_boxes} crops")
    return counts


def add_dfg_crops(union: Path, out: Path, counts: Counter, min_own: int,
                  dfg_dir: Path) -> Counter:
    """DFG category-info instance crops -> train_aug for sparse union classes."""
    us = build_union_space(union.parent)
    per_uid: dict[int, list[str]] = {}
    for dfg_id, dfg_name in us.dfg_id2name.items():
        uid = us.dfg_to_union[dfg_id]
        src = dfg_dir / dfg_name
        if counts.get(("train", uid), 0) >= min_own or not src.is_dir():
            continue
        per_uid.setdefault(uid, []).append(src)
    added = 0
    with open(out / "manifest.csv", "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for uid, dirs in per_uid.items():
            dst_dir = out / f"crops/train_aug/{uid:03d}"
            dst_dir.mkdir(parents=True, exist_ok=True)
            for src in dirs:
                for png in src.glob("*.png"):
                    rel = f"crops/train_aug/{uid:03d}/{png.stem}.png"
                    shutil.copy2(png, out / rel)
                    w.writerow([f"dfg:category-info/{src.name}", "train_aug", uid,
                                us.names[uid], rel, -1])
                    added += 1
                    counts[("train_aug", uid)] += 1
    print(f"dfg crops: +{added} crops for {len(per_uid)} sparse classes")
    return counts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--union", default="datasets/union")
    p.add_argument("--out", default="datasets/crops")
    p.add_argument("--splits", default="train,val")
    p.add_argument("--margin", type=float, default=0.35)
    p.add_argument("--min-side", type=int, default=6,
                   help="skip crops smaller than N px (after margin)")
    p.add_argument("--limit", type=int, default=0, help="cap images per split")
    p.add_argument("--quality", type=int, default=92)
    p.add_argument("--jobs", type=int, default=0,
                   help="worker processes for the crop encode loop "
                        "(0 = all cores, 1 = single core)")
    p.add_argument("--dfg-crops-min", type=int, default=0,
                   help="augment union classes with < N train crops from DFG "
                        "category-info (0 = off)")
    args = p.parse_args()

    union = Path(args.union)
    out = Path(args.out)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    jobs = args.jobs if args.jobs > 0 else (os.cpu_count() or 1)
    counts = build(union, out, splits, args.margin, args.min_side,
                   args.limit, args.quality, jobs)
    if args.dfg_crops_min:
        dfg_dir = union.parent / "DFG/category-info"
        add_dfg_crops(union, out, counts, args.dfg_crops_min, dfg_dir)
    live = {cls for (sp, cls) in counts}
    print(f"classes with crops: {len(live)} / {build_union_space(union.parent).n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
