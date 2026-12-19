#!/usr/bin/env python
"""Assemble a test clip from a consecutive dashcam frame run.

The school dashcam sources are consecutive frames of real drives -- a
200-frame window is a genuine 10-second drive clip at 20 fps, which is what
the tracking pipeline needs (no video material delivered yet, see datasets
README "Not obtained yet").

    .venv/bin/python scripts/make_clip.py --frames 120 --out clips/drive.mp4
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2

FRAME_RE = re.compile(r"^(image|frame)?-?0*(\d+)\.(jpg|jpeg|png)$")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", default="datasets/school-data/dataset_by_source/"
                                      "2025-03-19-07-54-57/images")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--start", type=int, default=None,
                   help="frame index to start at (default: first complete run)")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--out", default="clips/drive.mp4")
    p.add_argument("--max-dim", type=int, default=0,
                   help="downscale longest side (0 = native 4K)")
    args = p.parse_args()

    src = Path(args.src)
    found = []
    for f in sorted(src.iterdir()):
        m = FRAME_RE.match(f.name)
        if m:
            found.append((int(m.group(2)), f))
    if not found:
        p.error(f"no frame files in {src}")

    idx = {i: f for i, f in found}
    start = args.start
    if start is None:
        # first index with args.frames CONSECUTIVE files
        start = min(idx)
        for i in sorted(idx):
            if all(j in idx for j in range(i, i + args.frames)):
                start = i
                break
        else:
            p.error(f"no run of {args.frames} consecutive frames in {src}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = vh = 0
    writer = None
    n = 0
    for j in range(args.frames):
        f = idx.get(start + j)
        if f is None:
            break
        im = cv2.imread(str(f))
        if im is None:
            continue
        if args.max_dim and max(im.shape[:2]) > args.max_dim:
            s = args.max_dim / max(im.shape[:2])
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        h, w = im.shape[:2]
        if writer is None:
            vw, vh = w, h
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.fps, (vw, vh))
        writer.write(im)
        n += 1
    if writer:
        writer.release()
    print(f"{out}: {n} frames {vw}x{vh} @ {args.fps} fps (source frames "
          f"{start}..{start + n - 1})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
