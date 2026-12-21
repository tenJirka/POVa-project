"""Varianta 2 (YOLO boxy + ViT třídy): vyhodnocení na DFG test.

    python -m pova.offline.evaluate --detector /content/v1-30epochs.pt --vit /content/vit_best.pt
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
    # pravděpodobnosti tříd pro výřezy, v fp32 (skóre nesmí záviset na autocastu)
    out = []
    for i in range(0, len(crops), 64):
        x = torch.stack([transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
                         for c in crops[i:i + 64]]).to(device)
        out.append(torch.softmax(model(x).float(), dim = 1).cpu())
    return torch.cat(out)


def main() -> int:
    p = argparse.ArgumentParser(description = __doc__.splitlines()[0])
    p.add_argument("--detector", required = True, help = "váhy YOLO")
    p.add_argument("--vit", required = True, help = "váhy ViT (best.pt)")
    p.add_argument("--union", default = "datasets/union")
    p.add_argument("--name", default = "varianta2")
    p.add_argument("--imgsz", type = int, default = 1280)
    p.add_argument("--conf", type = float, default = 0.001)
    p.add_argument("--iou", type = float, default = 0.7)
    p.add_argument("--margin", type = float, default = 0.35, help = "stejný jako u build_crops")
    p.add_argument("--topk", type = int, default = 1, help = "kolik tříd z ViT na jednu krabičku")
    p.add_argument("--device", default = "0")
    p.add_argument("--limit", type = int, default = 0, help = "jen pro zkoušku, skóre je pak zkreslené")
    args = p.parse_args()

    union = Path(args.union)
    us = build_union_space(union.parent)
    device = resolve_device(args.device)

    # načtení ViT z checkpointu
    ck = torch.load(args.vit, map_location = "cpu", weights_only = False)
    meta = ck["meta"]
    uids = meta["uids"]
    vit = timm.create_model(meta["model"], pretrained = False, num_classes = len(uids))
    vit.load_state_dict(ck["state_dict"])
    vit.to(device).eval()
    transform = make_transforms(meta["imgsz"], meta["mean"], meta["std"], train = False)

    detector = YOLO(args.detector)

    # seznam testovacích snímků z JSON, stejně jako u první varianty
    gt = union / "gt/dfg_test.json"
    coco = dfg_coco.load_coco(union.parent / "DFG/annotations/default/test.json")
    images = sorted(str((union / "dfg/images/test" / m["file_name"]).resolve())
                    for m in coco.images.values())
    if args.limit:
        images = images[: args.limit]

    dets = []
    for i in range(0, len(images), 8):
        # YOLO jen hledá krabičky, jeho třída se ignoruje (agnostic_nms)
        results = detector.predict(source = images[i:i + 8], imgsz = args.imgsz,
                                   conf = args.conf, iou = args.iou, max_det = 1000,
                                   agnostic_nms = True, device = args.device, verbose = False)
        for r in results:
            if len(r.boxes) == 0:
                continue
            H, W = r.orig_img.shape[:2]
            boxes = [b.xyxy[0].tolist() for b in r.boxes]
            confs = [float(b.conf.item()) for b in r.boxes]
            # výřezy stejným pravidlem jako při tréninku ViT
            crops = []
            for x1, y1, x2, y2 in boxes:
                X1, Y1, X2, Y2 = square_expand(x1, y1, x2, y2, W, H, args.margin)
                crops.append(r.orig_img[Y1:Y2, X1:X2])
            probs = vit_probs(vit, transform, device, crops)
            for (x1, y1, x2, y2), conf, pr in zip(boxes, confs, probs):
                top_p, top_i = pr.topk(args.topk)
                for pv, hi in zip(top_p.tolist(), top_i.tolist()):
                    # jistota = jistota detekce * pravděpodobnost třídy z ViT
                    dets.append(Det(Path(r.path).name, int(uids[hi]), conf * pv,
                                    x1, y1, x2, y2))

    out = {"dfg": evaluate(gt, dets, us.allowed_dfg)}
    out_dir = Path("runs/eval") / args.name
    out_dir.mkdir(parents = True, exist_ok = True)
    (out_dir / "metrics.json").write_text(json.dumps(out, indent = 2))
    print(json.dumps(out, indent = 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())