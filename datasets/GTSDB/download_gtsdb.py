#!/usr/bin/env python3
"""Download GTSDB from the Ultralytics platform manifest into a YOLO dataset.

Source of truth is ``gtsdb.ndjson`` next to this script: one ``dataset`` record
(class names, byte total) followed by one record per image with a signed CDN
URL and the annotations already normalised to YOLO format::

    {"type":"image","file":"test__00214__5c684e2eb7.jpg","url":"https://cdn.ul.run/...",
     "width":1360,"height":800,"split":"test","annotations":{"boxes":[[cls,cx,cy,w,h],...]}}

Output layout produced here:

    GTSDB/
      classes.txt              43 names, line index == class id
      dataset.yaml             ultralytics config (train/val/test lists)
      images/<split>/<file>    480 train / 120 val / 299 test
      labels/<split>/<stem>.txt YOLO boxes, empty file for sign-free images
      checksums.sha256         "<sha256>  images/<split>/<file>" per image

Only the standard library is used. Re-running the script re-verifies what is
already on disk and fetches only what is missing or corrupt.

The CDN URLs are signed and stop working once they expire (currently
2026-12-26) -- re-export the manifest from https://platform.ultralytics.com/
ultralytics/datasets/gtsdb and run this again.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import struct
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "gtsdb.ndjson"
CHECKSUMS = HERE / "checksums.sha256"
USER_AGENT = "POVa-gtsdb-fetcher/1.0"


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """Return (width, height) from a JPEG's SOF marker, or None if not a JPEG."""
    if not data.startswith(b"\xff\xd8"):
        return None
    pos, end = 2, len(data)
    while pos + 9 < end:
        if data[pos] != 0xFF:  # skip fill bytes
            pos += 1
            continue
        marker = data[pos + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if marker == 0xD9:  # EOI
            break
        seg_len = struct.unpack(">H", data[pos + 2 : pos + 4])[0]
        # SOF0..SOF15 except the DHT/JPEG-extended ones used by other markers
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                      0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", data[pos + 5 : pos + 9])
            return w, h
        pos += 2 + seg_len
    return None


def read_manifest() -> tuple[dict, list[dict]]:
    dataset, images = None, []
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        if rec.get("type") == "dataset":
            dataset = rec
        elif rec.get("type") == "image":
            images.append(rec)
    if dataset is None or not images:
        raise SystemExit(f"manifest {MANIFEST} has no dataset/image records")
    return dataset, images


def load_checksums() -> dict[str, str]:
    if not CHECKSUMS.exists():
        return {}
    out = {}
    for line in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        digest, _, path = line.partition("  ")
        if digest and path:
            out[path] = digest
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, attempts: int = 5) -> bytes:
    last = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if not data:
                raise ValueError("empty response body")
            return data
        except (urllib.error.URLError, ValueError, OSError) as exc:  # retry
            last = exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"download failed after {attempts} attempts: {last}")


def handle_image(rec: dict, known: dict[str, str], force: bool) -> tuple[str, str, str]:
    """Return (file, status, detail); status in ok/cached/fail."""
    rel = f"images/{rec['split']}/{rec['file']}"
    target = HERE / rel
    if target.exists() and not force:
        digest = sha256_file(target)
        if known.get(rel) == digest and jpeg_size(target.read_bytes()) == (
            rec["width"],
            rec["height"],
        ):
            return rec["file"], "cached", digest
    data = fetch(rec["url"])
    dims = jpeg_size(data)
    if dims != (rec["width"], rec["height"]):
        return rec["file"], "fail", f"image dims {dims} != manifest {(rec['width'], rec['height'])}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()

    label = HERE / "labels" / rec["split"] / (target.stem + ".txt")
    label.parent.mkdir(parents=True, exist_ok=True)
    boxes = (rec.get("annotations") or {}).get("boxes", [])
    lines = []
    for cls, cx, cy, w, h in boxes:
        lines.append(f"{int(cls)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return rec["file"], "ok", digest


def write_classes(dataset: dict) -> int:
    names = dataset["class_names"]
    ids = sorted(int(k) for k in names)
    if ids != list(range(len(ids))):
        raise SystemExit("class ids are not a dense 0..n-1 range")
    (HERE / "classes.txt").write_text(
        "\n".join(names[str(i)] for i in ids) + "\n", encoding="utf-8"
    )
    return len(ids)


def write_yaml(nc: int) -> None:
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(
        (HERE / "classes.txt").read_text(encoding="utf-8").splitlines()))
    (HERE / "dataset.yaml").write_text(
        "# GTSDB – German Traffic Sign Detection Benchmark (Ultralytics platform export).\n"
        "# Built by download_gtsdb.py from gtsdb.ndjson; do not edit by hand.\n"
        f"path: {HERE}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {nc}\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )


def verify(images: list[dict]) -> tuple[int, int, list[str]]:
    problems: list[str] = []
    files = boxes = 0
    for rec in images:
        img = HERE / "images" / rec["split"] / rec["file"]
        lbl = HERE / "labels" / rec["split"] / (Path(rec["file"]).stem + ".txt")
        if not img.exists():
            problems.append(f"missing image {img.relative_to(HERE)}")
            continue
        files += 1
        if not lbl.exists():
            problems.append(f"missing label {lbl.relative_to(HERE)}")
            continue
        rows = [ln.split() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        expect = len((rec.get("annotations") or {}).get("boxes", []))
        if len(rows) != expect:
            problems.append(f"{lbl.relative_to(HERE)}: {len(rows)} boxes, manifest says {expect}")
        for row in rows:
            if len(row) != 5:
                problems.append(f"{lbl.relative_to(HERE)}: malformed row {row!r}")
                continue
            boxes += 1
            if not 0 <= int(row[0]) < 43:
                problems.append(f"{lbl.relative_to(HERE)}: class id {row[0]} out of range")
            if any(not -0.001 <= float(v) <= 1.001 for v in row[1:]):
                problems.append(f"{lbl.relative_to(HERE)}: coords out of 0..1 in {row}")
    return files, boxes, problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads (default 8)")
    ap.add_argument("--force", action="store_true", help="re-download images that look complete")
    ap.add_argument("--verify-only", action="store_true", help="check the tree, download nothing")
    args = ap.parse_args()

    dataset, images = read_manifest()
    if args.verify_only:
        files, boxes, problems = verify(images)
        print(f"images={files}/{len(images)} boxes={boxes} problems={len(problems)}")
        for p in problems[:40]:
            print("  !", p)
        return 1 if problems or files != len(images) else 0

    nc = write_classes(dataset)
    write_yaml(nc)

    known = load_checksums()
    counts: Counter[str] = Counter()
    digests: dict[str, str] = {}
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(handle_image, rec, known, args.force): rec for rec in images}
        for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            name, status, detail = fut.result()
            counts[status] += 1
            if status == "fail":
                print(f"  ! {name}: {detail}", file=sys.stderr)
            else:
                rec = futures[fut]
                digests[f"images/{rec['split']}/{rec['file']}"] = detail
            if done % 100 == 0:
                print(f"  {done}/{len(images)} ({dict(counts)})")

    # keep checksums of everything on disk, not only of what was fetched now
    for rec in images:
        rel = f"images/{rec['split']}/{rec['file']}"
        if (HERE / rel).exists():
            digests.setdefault(rel, sha256_file(HERE / rel))
    CHECKSUMS.write_text(
        "".join(f"{d}  {p}\n" for p, d in sorted(digests.items())), encoding="utf-8"
    )

    files, boxes, problems = verify(images)
    print(
        f"fetched={counts['ok']} cached={counts['cached']} failed={counts['fail']} "
        f"in {time.time() - started:.0f}s"
    )
    print(f"images={files}/{len(images)} labels_boxes={boxes} classes={nc} problems={len(problems)}")
    for p in problems[:40]:
        print("  !", p)
    return 0 if not problems and files == len(images) and not counts["fail"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
