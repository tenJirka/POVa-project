"""Score DFG in union classes (no replication of detections into sibling classes).

Detections of union classes that do not occur on DFG (Czech classes without a
Slovenian counterpart) are skipped, same as in pova/eval/coco_equiv.py.

    python -m pova.eval.union_score --dets runs/eval/v2-35epochs/dfg_dets.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from pova.common.mapping import build_union_space


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    p.add_argument("--dets", required = True, help = "dfg_dets.json from the evaluation")
    p.add_argument("--datasets", default = "datasets")
    args = p.parse_args()

    us = build_union_space(args.datasets)
    gt = json.load(open(Path(args.datasets) / "union/gt/dfg_test.json"))

    # ground truth: map every DFG class to its union class
    for a in gt["annotations"]:
        a["category_id"] = us.dfg_to_union[a["category_id"]]
    uids = sorted({a["category_id"] for a in gt["annotations"]})
    gt["categories"] = [{"id": u, "name": us.names[u]} for u in uids]
    dets_path = Path(args.dets)
    gt_path = dets_path.with_name("gt_union.json")
    gt_path.write_text(json.dumps(gt))

    # detections as they are, without copies into sibling classes
    coco_gt = COCO(str(gt_path))
    img_ids = {im["file_name"]: im["id"] for im in gt["images"]}
    valid = set(uids)
    rows = json.load(open(dets_path))["payload"]
    results = [{"image_id": img_ids[f], "category_id": uid, "score": s,
                "bbox": [x1, y1, x2 - x1, y2 - y1]}
               for f, uid, s, x1, y1, x2, y2 in rows if uid in valid and f in img_ids]

    ev = COCOeval(coco_gt, coco_gt.loadRes(results), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    out = {"union_classes": len(uids), "mAP": s[0], "mAP50": s[1], "mAP75": s[2],
           "mAP_s": s[3], "mAP_m": s[4], "mAP_l": s[5],
           "AR1": s[6], "AR100": s[8],
           "n_results": len(results), "n_skipped": len(rows) - len(results)}
    (dets_path.with_name("union_metrics.json")).write_text(json.dumps(out, indent = 2))
    print(json.dumps(out, indent = 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())