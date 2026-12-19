"""COCO-style scoring with cross-taxonomy class equivalence.

Our model predicts UNION classes; the DFG/GTSDB ground truth uses native ids.
A detection may match a GT category iff the mapping says the two are the same
sign (tier same/variant) -- see pova/common/mapping.py. Implementation: the
detection is replicated once per allowed GT category with the same score; the
COCO matcher then treats at most one replica as TP and the rest as FP, so the
leniency is bounded (a wrong-twin guess still costs a false positive).
Detections of union classes with no allowed category (Czech-only classes on
DFG/GTSDB images) are counted and skipped, matching the baselines' taxonomy.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


@dataclass
class Det:
    file_name: str          # must match the GT images' file_name
    uid: int                # union class id
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


def evaluate(gt_json: str | Path, dets: list[Det],
             allowed: Callable[[int], set[int]]) -> dict:
    gt = COCO(str(gt_json))
    img_ids = {im["file_name"]: im["id"] for im in gt.dataset["images"]}
    results, skipped = [], 0
    for d in dets:
        cats = allowed(d.uid)
        if not cats or d.file_name not in img_ids:
            skipped += 1
            continue
        bbox = [d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1]
        for cid in sorted(cats):
            results.append({"image_id": img_ids[d.file_name], "category_id": cid,
                            "bbox": bbox, "score": float(d.score)})
    if not results:
        return {"mAP": 0.0, "mAP50": 0.0, "mAP75": 0.0, "AR": 0.0,
                "n_results": 0, "n_skipped": skipped}
    res = gt.loadRes(results)
    ev = COCOeval(gt, res, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    return {"mAP": s[0], "mAP50": s[1], "mAP75": s[2],
            "mAP_s": s[3], "mAP_m": s[4], "mAP_l": s[5],
            "AR100": s[6], "AR300": s[8],
            "n_results": len(results), "n_skipped": skipped}
