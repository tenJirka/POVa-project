"""Score ONE checkpoint on all three benchmarks.

  school : Czech test split only
  union  : optional combined test split in union classes
  DFG    : default/test.json (3 438 scored boxes = 4 393 minus 955 ignore,
           all 200 classes), predictions mapped to DFG ids through the
           crosswalk (equivalence scoring, pova/eval/coco_equiv.py)
  GTSDB  : official test (299 images, 359 boxes), same equivalence scoring

    .venv/bin/python -m pova.online.evaluate --weights runs/union11s/weights/best.pt
    .venv/bin/python -m pova.online.evaluate --smoke --weights runs/smoke/weights/best.pt

Interrupt / continue: the DFG and GTSDB inference is the expensive part, so the
raw detections of every stage are cached in runs/eval/<name>/<stage>_dets.json
as soon as that stage finishes (--skip-done re-scores from the cache instead of
re-running the GPU). Scoring itself is deterministic -- the cache is only a
record of what the model saw -- so a finished stage never has to be redone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml
from ultralytics import YOLO
from ultralytics.utils import LOGGER

from pova.common import dfg_coco, precision
from pova.common.labels import load_split
from pova.common.mapping import build_union_space
from pova.eval.coco_equiv import Det, evaluate

LOGGER.setLevel(40)


def run_batched(model: YOLO, images: list[str], imgsz: int, device: str,
                max_det: int, conf: float, iou: float, quantize: int):
    # Ultralytics treats a list of paths as one batch even with stream=True.
    batch = 8
    for i in range(0, len(images), batch):
        yield from model.predict(source=images[i:i + batch], imgsz=imgsz, conf=conf,
                                 iou=iou, max_det=max_det, device=device,
                                 quantize=quantize, stream=True, verbose=False)


def collect_dets(model: YOLO, images: list[str], args) -> list[Det]:
    """All detections of one stage as (file, union cls, conf, xyxy)."""
    dets: list[Det] = []
    for r in run_batched(model, images, args.imgsz, args.device, args.max_det,
                         args.conf, args.iou, precision.quantize(args.amp)):
        fname = Path(r.path).name
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            dets.append(Det(fname, int(b.cls.item()), float(b.conf.item()),
                            x1, y1, x2, y2))
    return dets


def setup_key(args, images: int) -> dict:
    """A cached stage is only the same measurement if all of this matches --
    a run at a different --conf / --imgsz / --limit must not be reused."""
    return {"weights": str(args.weights), "images": images, "imgsz": args.imgsz,
            "conf": args.conf, "iou": args.iou, "max_det": args.max_det,
            "amp": args.amp, "sha256": args.weights_sha256}


def read_cache(path: Path, key: dict):
    """Cached payload if it exists and was made by the same setup, else None."""
    if not path.is_file():
        return None
    blob = json.loads(path.read_text(encoding="utf-8"))
    if blob.get("setup") != key:
        print(f"cache: {path.name} was made with a different setup -- re-running")
        return None
    return blob["payload"]


def write_cache(path: Path, key: dict, payload) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"setup": key, "payload": payload}),
                   encoding="utf-8")
    os.replace(tmp, path)


def cached_dets(path: Path, model: YOLO, images: list[str], args) -> list[Det]:
    """Detections of one stage: from the cache if it matches, else run and cache."""
    key = setup_key(args, len(images))
    if args.skip_done:
        rows = read_cache(path, key)
        if rows is not None:
            print(f"cache: {len(rows)} detections from {path.name} (no GPU pass)")
            return [Det(*r) for r in rows]
    dets = collect_dets(model, images, args)
    write_cache(path, key, [[d.file_name, d.uid, d.score, d.x1, d.y1, d.x2, d.y2]
                            for d in dets])
    print(f"cached: {len(dets)} detections -> {path}")
    return dets


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--weights", required=True)
    p.add_argument("--union", default="datasets/union")
    p.add_argument("--stages", default="school,dfg,gtsdb")
    p.add_argument("--name", default="", help="output name under runs/eval/")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.001,
                   help="low conf + iou 0.7 = COCO protocol for mAP")
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--device", default="0")
    # scores are reported in fp32: an mAP in the thesis must not move because
    # the inference ran through autocast. --amp fp16 is there for a quick look.
    precision.add_arg(p, default="fp32")
    p.add_argument("--limit", type=int, default=0, help="cap images per stage")
    p.add_argument("--skip-done", action="store_true",
                   help="re-score a finished stage from its <stage>_dets.json "
                        "cache instead of running the GPU over it again")
    p.add_argument("--smoke", action="store_true", help="imgsz 320, 24 imgs, cpu")
    args = p.parse_args()

    if args.smoke and args.device == "0":
        args.device = "cpu"
        args.imgsz = min(args.imgsz, 320)
        args.limit = args.limit or 24

    union = Path(args.union)
    us = build_union_space(union.parent)
    with open(args.weights, "rb") as f:
        args.weights_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    model = YOLO(args.weights)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    out: dict[str, dict] = {}

    name = args.name or Path(args.weights).parent.parent.name
    out_dir = Path("runs/eval") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    precision.report(out_dir, "yolo-scoring", args.amp, args.device,
                     weights=args.weights, imgsz=args.imgsz, conf=args.conf,
                     iou=args.iou, max_det=args.max_det, stages=stages)

    # ---- native union IDs, with the original Czech split for school ----
    for stage in ("school", "union"):
        if stage not in stages:
            continue
        data = union / "dataset.yaml"
        images = load_split(union / "test.txt")
        if stage == "school":
            root = (union.parent / "school-data/dataset_by_source").resolve()
            images = [p for p in images if p.is_relative_to(root)]
            if not images:
                raise SystemExit("No school test images in this union")
            test = out_dir / "school_test.txt"
            test.write_text("\n".join(map(str, images)) + "\n")
            cfg = yaml.safe_load(data.read_text())
            cfg["test"] = str(test.resolve())
            data = out_dir / "school.yaml"
            data.write_text(yaml.safe_dump(cfg))
        n_test = len(images)
        key = setup_key(args, n_test)
        metrics = out_dir / f"{stage}_metrics.json"
        cached = read_cache(metrics, key) if args.skip_done else None
        if cached is not None:
            out[stage] = cached
            print(f"cache: {stage} metrics from {metrics.name} (no GPU pass)")
        else:
            r = model.val(data=str(data), split="test",
                          imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                          max_det=args.max_det, device=args.device,
                          quantize=precision.quantize(args.amp),
                          project=str(Path("runs/eval").resolve()),
                          name=f"{name}_{stage}",
                          exist_ok=True, verbose=False)
            out[stage] = {"mAP50-95": float(r.box.map),
                          "mAP50": float(r.box.map50),
                          "mAP75": float(r.box.map75), "images": n_test}
            write_cache(metrics, key, out[stage])

    # ---- stage: DFG test ----
    if "dfg" in stages:
        gt = union / "gt/dfg_test.json"
        coco = dfg_coco.load_coco(
            union.parent / "DFG/annotations/default/test.json")
        images = sorted(str((union / "dfg/images/test" / m["file_name"]).resolve())
                        for m in coco.images.values())
        if args.limit:
            images = images[: args.limit]
        dets = cached_dets(out_dir / "dfg_dets.json", model, images, args)
        out["dfg"] = evaluate(gt, dets, us.allowed_dfg)

    # ---- stage: GTSDB test ----
    if "gtsdb" in stages:
        gt = union / "gt/gtsdb_test.json"
        images = sorted(str(p.resolve()) for p in (union / "gtsdb/images/test").glob("*.jpg"))
        if args.limit:
            images = images[: args.limit]
        dets = cached_dets(out_dir / "gtsdb_dets.json", model, images, args)
        out["gtsdb"] = evaluate(gt, dets, us.allowed_gtsdb)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
