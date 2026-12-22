"""Pipeline B (YOLO boxes + ViT classes): evaluation on the DFG / GTSDB test sets.

The detector only proposes boxes (its own class is ignored), every box is cropped
with the same margin rule as build_crops and classified by the ViT. Detections are
scored with the same function as the online pipeline (pova.eval.coco_equiv).

    python -m pova.offline.evaluate --detector runs/union11s/weights/best.pt \
        --vit runs/vit/vitb16/best.pt --name pipeline_b --stages dfg,gtsdb

Raw detections are saved to runs/eval/<name>/<stage>_dets.json (same format as the
online evaluation), so pova.eval.union_score can be run on dfg_dets.json afterwards.

Only the COCO-scored stages (dfg, gtsdb) are supported. The online 'school' and
'union' stages use ultralytics val on YOLO labels, which does not apply to a
detector + classifier pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import timm
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from pova.common import dfg_coco
from pova.common.crops import square_expand
from pova.common.mapping import build_union_space
from pova.common.precision import resolve_device
from pova.eval.coco_equiv import Det, evaluate
from pova.offline.train_vit import make_transforms

LOGGER.setLevel(40)


@torch.no_grad()
def vit_probs(model, transform, device, crops):
    # class probabilities for a list of crops, in fp32 (a reported score must
    # not depend on autocast)
    out = []
    for i in range(0, len(crops), 64):
        x = torch.stack([transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                         for c in crops[i:i + 64]]).to(device)
        out.append(torch.softmax(model(x).float(), dim = 1).cpu())
    return torch.cat(out)


def collect_dets(detector, vit, transform, device, uids, images, args):
    """Boxes from YOLO, classes from the ViT, for one list of images."""
    dets = []
    for i in range(0, len(images), 8):
        # YOLO only finds the boxes, its class is ignored (agnostic NMS)
        results = detector.predict(source = images[i:i + 8], imgsz = args.imgsz,
                                   conf = args.conf, iou = args.iou, max_det = 1000,
                                   agnostic_nms = True, device = args.device, verbose = False)
        for r in results:
            if len(r.boxes) == 0:
                continue
            H, W = r.orig_img.shape[:2]
            boxes = [b.xyxy[0].tolist() for b in r.boxes]
            confs = [float(b.conf.item()) for b in r.boxes]
            # crops with the same rule as during ViT training
            crops = []
            for x1, y1, x2, y2 in boxes:
                X1, Y1, X2, Y2 = square_expand(x1, y1, x2, y2, W, H, args.margin)
                crops.append(r.orig_img[Y1:Y2, X1:X2])
            probs = vit_probs(vit, transform, device, crops)
            for (x1, y1, x2, y2), conf, pr in zip(boxes, confs, probs):
                top_p, top_i = pr.topk(args.topk)
                for pv, hi in zip(top_p.tolist(), top_i.tolist()):
                    # score = detection confidence * ViT class probability
                    dets.append(Det(Path(r.path).name, int(uids[hi]), conf * pv,
                                    x1, y1, x2, y2))
    return dets


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    p.add_argument("--detector", required = True, help = "YOLO checkpoint")
    p.add_argument("--vit", required = True, help = "ViT checkpoint (best.pt, needs 'meta')")
    p.add_argument("--union", default = "datasets/union")
    p.add_argument("--stages", default = "dfg,gtsdb", help = "comma separated: dfg, gtsdb")
    p.add_argument("--name", default = "pipeline_b", help = "output name under runs/eval/")
    p.add_argument("--imgsz", type = int, default = 1280)
    p.add_argument("--conf", type = float, default = 0.001,
                   help = "low conf + iou 0.7 = COCO protocol for mAP")
    p.add_argument("--iou", type = float, default = 0.7)
    p.add_argument("--margin", type = float, default = 0.35,
                   help = "MUST match the margin used by build_crops")
    p.add_argument("--topk", type = int, default = 1,
                   help = "how many ViT classes to emit per box")
    p.add_argument("--device", default = "0")
    p.add_argument("--limit", type = int, default = 0,
                   help = "cap images per stage (smoke test only, the score is biased)")
    args = p.parse_args()

    union = Path(args.union)
    us = build_union_space(union.parent)
    device = resolve_device(args.device)

    # load the ViT from its checkpoint
    ck = torch.load(args.vit, map_location = "cpu", weights_only = False)
    meta = ck["meta"]
    uids = meta["uids"]
    vit = timm.create_model(meta["model"], pretrained = False, num_classes = len(uids))
    vit.load_state_dict(ck["state_dict"])
    vit.to(device).eval()
    transform = make_transforms(meta["imgsz"], meta["mean"], meta["std"], train = False)

    detector = YOLO(args.detector)

    out_dir = Path("runs/eval") / args.name
    out_dir.mkdir(parents = True, exist_ok = True)
    out = {}
    for stage in [s.strip() for s in args.stages.split(",") if s.strip()]:
        if stage == "dfg":
            # image list comes from the COCO json, same as in the online evaluation
            gt = union / "gt/dfg_test.json"
            coco = dfg_coco.load_coco(union.parent / "DFG/annotations/default/test.json")
            images = sorted(str((union / "dfg/images/test" / m["file_name"]).resolve())
                            for m in coco.images.values())
            allowed = us.allowed_dfg
        elif stage == "gtsdb":
            gt = union / "gt/gtsdb_test.json"
            images = sorted(str(f.resolve())
                            for f in (union / "gtsdb/images/test").glob("*.jpg"))
            allowed = us.allowed_gtsdb
        else:
            raise SystemExit(f"Unknown stage {stage!r}, use dfg and/or gtsdb")
        if args.limit:
            images = images[: args.limit]

        dets = collect_dets(detector, vit, transform, device, uids, images, args)
        out[stage] = evaluate(gt, dets, allowed)
        # save raw detections in the same format as the online evaluation
        rows = [[d.file_name, d.uid, d.score, d.x1, d.y1, d.x2, d.y2] for d in dets]
        (out_dir / f"{stage}_dets.json").write_text(json.dumps({"payload": rows}))

    (out_dir / "metrics.json").write_text(json.dumps(out, indent = 2))
    print(json.dumps(out, indent = 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())