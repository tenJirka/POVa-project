"""Render an excluded-sign-free copy of school-data -- the local stand-in for
the annotator machine's `render_synthetic.py --synthetic none` (datasets
README §1: "vyplní vyřazené značky okolím; neupravené snímky jen hardlinkuje").

Input: the region JSONs from pova.online.mine_excluded. For every split
image:

* no mined regions      -> symlink the untouched original into the render tree
* one or more regions   -> cv2.inpaint (Telea) each region and write a copy

Safety rails:
* a region overlapping an ANNOTATED box (IoU > 0.1) is never painted over --
  that region is dropped, not the annotation;
* the render tree keeps the <src>/images + <src>/labels layout, labels are
  symlinked verbatim (datasets are read-only inputs, AGENTS.md);
* split txts are rewritten to absolute render-tree paths, so the whole
  pipeline (ultralytics /images/ -> /labels/ rule included) just works.

    .venv/bin/python -m pova.common.inpaint_excluded \
        --in datasets/excluded/train.json datasets/excluded/val.json \
             datasets/excluded/test.json
    # then rebuild the union dataset on top of the rendered tree:
    .venv/bin/python -m pova.common.union_dataset \
        --school-root datasets/school-data-rendered

Derived artifact under datasets/ (git-ignored). Resume-safe: existing
rendered images are skipped.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np

from pova.common.labels import img2label, load_split, read_labels


_DIRS: set[Path] = set()


def _symlink(target: Path, link: Path) -> None:
    # fast path for the ~100k untouched images: no stat probing, no relpath
    # math, each parent dir created exactly once; absolute targets are fine
    # (the render tree lives beside its sources on the same machine).
    if link.parent not in _DIRS:
        link.parent.mkdir(parents=True, exist_ok=True)
        _DIRS.add(link.parent)
    try:
        os.symlink(str(target), str(link))
    except FileExistsError:
        pass


def render_one(job):
    """Inpaint one image. Returns (status, src, dst, painted, skipped)."""
    src_s, dst_s, regions, margin, max_frac = job
    src, dst = Path(src_s), Path(dst_s)
    if dst.exists():
        return ("resume", src_s, dst_s, 0, 0)
    im = cv2.imread(str(src))
    if im is None:
        return ("unreadable", src_s, dst_s, 0, 0)
    H, W = im.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    painted = skipped = 0
    radii = []
    bbox = [W, H, 0, 0]                      # x1 y1 x2 y2 of the mask
    gt_px = []
    lbl = img2label(dst)  # label symlink already points at the original GT
    if lbl.is_file():
        for cls, cx, cy, w, h in read_labels(lbl):
            gt_px.append([(cx - w / 2) * W, (cy - h / 2) * H,
                          (cx + w / 2) * W, (cy + h / 2) * H])
    for x1, y1, x2, y2, *rest in regions:
        sx, sy = x2 - x1, y2 - y1
        if sx > max_frac * W or sy > max_frac * H:
            skipped += 1  # huge bogus box: inpainting half a frame is damage
            continue
        gx1, gy1, gx2, gy2 = x1 - margin * sx, y1 - margin * sy, \
            x2 + margin * sx, y2 + margin * sy
        overlap = False
        for g in gt_px:
            iw = max(0.0, min(gx2, g[2]) - max(gx1, g[0]))
            ih = max(0.0, min(gy2, g[3]) - max(gy1, g[1]))
            inter = iw * ih
            ua = (gx2 - gx1) * (gy2 - gy1) + (g[2] - g[0]) * (g[3] - g[1]) - inter
            if ua > 0 and inter / ua > 0.1:
                overlap = True
                break
        if overlap:
            skipped += 1  # would erase an annotated sign -- never do that
            continue
        X1, Y1 = max(0, int(gx1)), max(0, int(gy1))
        X2, Y2 = min(W, int(gx2)), min(H, int(gy2))
        if X2 - X1 < 2 or Y2 - Y1 < 2:
            skipped += 1
            continue
        mask[Y1:Y2, X1:X2] = 255
        radii.append(max(X2 - X1, Y2 - Y1))
        bbox = [min(bbox[0], X1), min(bbox[1], Y1),
                max(bbox[2], X2), max(bbox[3], Y2)]
        painted += 1
    if not painted:
        return ("no-op", src_s, dst_s, 0, skipped)
    radius = max(4, int(0.06 * max(radii)))
    # Telea cost is dominated by the mask bbox -- inpaint only that ROI and
    # paste back (pad so the algorithm has clean pixels at the border).
    pad = radius + 2
    rx1, ry1 = max(0, bbox[0] - pad), max(0, bbox[1] - pad)
    rx2, ry2 = min(W, bbox[2] + pad), min(H, bbox[3] + pad)
    out_roi = cv2.inpaint(im[ry1:ry2, rx1:rx2], mask[ry1:ry2, rx1:rx2],
                          inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
    out = im.copy()
    out[ry1:ry2, rx1:rx2] = out_roi
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return ("painted", src_s, dst_s, painted, skipped)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--in", dest="ins", nargs="*",
                   default=["datasets/excluded/train.json",
                            "datasets/excluded/val.json",
                            "datasets/excluded/test.json"],
                   help="region JSONs from pova.online.mine_excluded")
    p.add_argument("--splits", default="train,val,test",
                   help="splits to render; splits without a JSON are still "
                        "copied through untouched")
    p.add_argument("--school-root",
                   default="datasets/school-data/dataset_by_source")
    p.add_argument("--out", default="datasets/school-data-rendered")
    p.add_argument("--margin", type=float, default=0.12,
                   help="grow each region by this fraction of its side "
                        "(sign border + halo)")
    p.add_argument("--max-side-frac", type=float, default=0.4,
                   help="skip regions wider/taller than this fraction of "
                        "the frame (bogus full-frame detections)")
    p.add_argument("--workers", type=int, default=0, help="default: all cores")
    p.add_argument("--limit", type=int, default=0,
                   help="cap INPAINT jobs per split (smoke only)")
    p.add_argument("--limit-images", type=int, default=0,
                   help="cap split lines processed (smoke only)")
    args = p.parse_args()

    school = Path(args.school_root).resolve()
    out = Path(args.out).resolve()
    workers = args.workers or os.cpu_count() or 4

    mined: dict[str, dict] = {}
    for jpath in args.ins:
        jf = Path(jpath)
        if not jf.is_file():
            print(f"note: {jf} missing -- split rendered untouched")
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        mined[data["summary"]["split"]] = data["images"]

    for split in (s.strip() for s in args.splits.split(",")):
        imgs = mined.get(split, {})

        # 1) every image of the ORIGINAL split appears in the render tree:
        #    mined images get their label symlink + an inpaint job, the rest
        #    are plain symlinks (the annotator's "hardlink untouched" step).
        jobs: list[tuple[str, str, list, float, float]] = []
        whole: list[Path] = []
        n_link = 0
        lines = load_split(school / f"{split}.txt")   # resolved absolute
        if args.limit_images:
            lines = lines[: args.limit_images]
        for src in lines:
            dst = out / src.relative_to(school)
            whole.append(dst)
            lbl_src = img2label(src)
            if lbl_src.is_file():
                _symlink(lbl_src, img2label(dst))
            rec = imgs.get(str(src))
            if rec and rec["regions"]:
                if not args.limit or len(jobs) < args.limit:
                    jobs.append((str(src), str(dst), rec["regions"],
                                 args.margin, args.max_side_frac))
                else:
                    _symlink(src, dst)  # smoke cap reached: keep original
                    n_link += 1
            else:
                _symlink(src, dst)
                n_link += 1

        # 2) inpaint in parallel; regions that turned out to all overlap
        #    annotations ("no-op") fall back to a plain symlink.
        n_painted = n_skipped = 0
        if jobs:
            with mp.Pool(workers) as pool:
                for i, (status, src_s, dst_s, npnt, nsk) in enumerate(
                        pool.imap_unordered(render_one, jobs, chunksize=1), 1):
                    n_skipped += nsk
                    if status == "painted":
                        n_painted += 1
                    elif status in ("no-op", "unreadable", "resume"):
                        _symlink(Path(src_s), Path(dst_s))
                    if i % 500 == 0 or i == len(jobs):
                        print(f"{split}: inpainted {i}/{len(jobs)}", flush=True)
        (out / f"{split}.txt").write_text(
            "\n".join(map(str, whole)) + "\n", encoding="utf-8")
        print(f"{split}: {len(whole)} images ({n_painted} inpainted, "
              f"{n_link} untouched, {n_skipped} regions skipped for GT "
              f"overlap) -> {out}")

    (out / "RENDER_INFO.txt").write_text(
        "school-data copy with mined-excluded signs inpainted out.\n"
        "Regions: pova.online.mine_excluded (pass-1 detector + temporal "
        "tracking); renderer: pova.common.inpaint_excluded.\n"
        "Stand-in for the annotator's render_synthetic.py --synthetic none.\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
