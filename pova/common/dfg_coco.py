"""DFG COCO-flavoured annotation JSONs, with every gotcha from
datasets/README.md §2 handled in one place:

* numeric values may be STRINGS in the archived JSONs (``"bbox": "[299, 528,
  46, 126]"``, ``"ignore": "False"``); the unpacked copies on disk are typed.
  ``_num()`` accepts both.
* ``bbox`` is ``[x, y, w, h]`` in PIXELS (not YOLO).
* ``ignore=True`` instances (3 451 in aug-difficult) are neither trained on
  nor scored.
* ``category_id`` is 0-based (``classnames.txt`` is 1-based).
* image lists come from the JSONs, NEVER by globbing JPEGImages/ (532
  unannotated images would become false negatives).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .mapping import UnionSpace


def _num(v):
    """Coerce a JSON value that may be a string-encoded number/list/bool."""
    if isinstance(v, str):
        return json.loads(v)
    return v


def is_ignore(ann: dict) -> bool:
    return str(_num(ann.get("ignore", False))).lower() in ("true", "1")


@dataclass
class Coco:
    path: Path
    images: dict[int, dict]      # image id -> {file_name, width, height}
    anns: list[dict]             # raw dicts; use helpers below for fields
    categories: dict[int, str]   # category_id -> DFG class name ('I-1', ...)


def load_coco(path: str | Path) -> Coco:
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    images = {
        int(i["id"]): {
            "file_name": i["file_name"],
            "width": int(_num(i["width"])),
            "height": int(_num(i["height"])),
        }
        for i in d["images"]
    }
    cats = {int(c["id"]): c["name"] for c in d["categories"]}
    return Coco(path=path, images=images, anns=d["annotations"], categories=cats)


def ann_box_px(ann: dict) -> tuple[float, float, float, float]:
    """bbox as (x, y, w, h) pixels."""
    b = _num(ann["bbox"])
    x, y, w, h = (float(v) for v in b)
    return x, y, w, h


def ann_cat(ann: dict) -> int:
    return int(_num(ann["category_id"]))


def coco_to_yolo_rows(coco: Coco, image_id: int, us: UnionSpace) -> list[tuple]:
    """All (union_cls, cx, cy, w, h) rows for one COCO image.

    Every DFG category maps to a union id (merged -> Czech id, composite ->
    UNIT id, partial/none -> its own DFG: id). ``ignore=True`` is skipped.
    """
    img = coco.images[image_id]
    W, H = img["width"], img["height"]
    rows = []
    for ann in coco.anns:
        if int(_num(ann["image_id"])) != image_id:
            continue
        if is_ignore(ann):
            continue
        x, y, w, h = ann_box_px(ann)
        # Clamp to the image rect: some DFG boxes poke a few px past the edge;
        # ultralytics treats ANY negative/oversized coord as corruption and
        # drops the WHOLE image's labels (turns annotated imgs into negatives).
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(W), x + w), min(float(H), y + h)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue  # fully off-image after clamping -- no signal left
        uid = us.dfg_to_union[ann_cat(ann)]
        rows.append((uid, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H,
                     (x2 - x1) / W, (y2 - y1) / H))
    return rows


def grouped_anns(coco: Coco) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for ann in coco.anns:
        out.setdefault(int(_num(ann["image_id"])), []).append(ann)
    return out


def normalize_gt_json(src: str | Path, dst: str | Path) -> dict:
    """Rewrite a DFG COCO json with typed values and WITHOUT ignore=True
    annotations, so pycocotools can consume it directly. Returns counts."""
    coco = load_coco(src)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    anns_out = []
    n_ignore = 0
    for ann in coco.anns:
        if is_ignore(ann):
            n_ignore += 1
            continue
        x, y, w, h = ann_box_px(ann)
        anns_out.append({
            "id": int(_num(ann["id"])),
            "image_id": int(_num(ann["image_id"])),
            "category_id": ann_cat(ann),
            "bbox": [x, y, w, h],
            "area": float(_num(ann.get("area", w * h))),
            "iscrowd": int(_num(ann.get("iscrowd", 0))),
        })
    data = {
        "images": [{"id": i, **m} for i, m in coco.images.items()],
        "categories": [{"id": i, "name": n} for i, n in sorted(coco.categories.items())],
        "annotations": anns_out,
    }
    with open(dst, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return {"images": len(data["images"]), "annotations": len(anns_out),
            "dropped_ignore": n_ignore}
