"""GTSDB manifest access + COCO-style ground truth built from the local tree.

The on-disk ``labels/<split>/*.txt`` were verified against ``gtsdb.ndjson``
(899 images, 1 211 boxes, 159 empty files on purpose). Class ids in those
files are line indices of GTSDB/classes.txt; we remap them to union ids.
"""
from __future__ import annotations

import json
from pathlib import Path

from .labels import load_split, read_labels
from .mapping import UnionSpace


def load_manifest(ndjson: str | Path) -> tuple[dict, list[dict]]:
    """(dataset record, image records)."""
    ds: dict = {}
    images: list[dict] = []
    with open(ndjson, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "dataset":
                ds = r
            elif r.get("type") == "image":
                images.append(r)
    return ds, images


def gt_coco_json(gtsdb_dir: str | Path, split: str, out: str | Path) -> dict:
    """Build a pycocotools-ready COCO json from images/<split> + labels.

    image id = index in the manifest order (stable); bbox in pixels from the
    normalised YOLO rows; category ids = native GTSDB ids (classes.txt line
    index), so scoring stays comparable to the GTSDB taxonomy.
    """
    root = Path(gtsdb_dir)
    _, records = load_manifest(root / "gtsdb.ndjson")
    records = [r for r in records if r["split"] == split]
    images, anns, aid = [], [], 0
    for iid, rec in enumerate(records):
        stem = Path(rec["file"]).stem
        label = root / "labels" / split / f"{stem}.txt"
        images.append({"id": iid, "file_name": f"{stem}.jpg",
                       "width": int(rec["width"]), "height": int(rec["height"])})
        W, H = rec["width"], rec["height"]
        for cls, cx, cy, w, h in read_labels(label):
            x, y = (cx - w / 2) * W, (cy - h / 2) * H
            anns.append({"id": aid, "image_id": iid, "category_id": cls,
                         "bbox": [round(x, 2), round(y, 2), round(w * W, 2),
                                  round(h * H, 2)],
                         "area": round(w * W * h * H, 2), "iscrowd": 0})
            aid += 1
    names = {i: n for i, n in
             enumerate(l.rstrip("\n") for l in open(root / "classes.txt") if l.strip())}
    data = {
        "images": images,
        "categories": [{"id": i, "name": n} for i, n in sorted(names.items())],
        "annotations": anns,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return {"images": len(images), "annotations": len(anns)}
