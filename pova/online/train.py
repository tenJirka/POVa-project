"""Pipeline A -- YOLO only: detector training on the union dataset.

One detector for everything (Czech school-data + DFG + GTSDB merged in the
union label space, see pova/common/union_dataset.py).

    .venv/bin/python -m pova.online.train --name union11s            # the run
    .venv/bin/python -m pova.online.train --smoke                    # tiny CI
"""
from __future__ import annotations

import argparse

from pova.common import precision


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--weights", default="yolo11s.pt",
                   help="pretrained checkpoint; yolo11s fits the 16GB card at "
                        "imgsz=1280 with batch ~32 (~10 min/epoch). yolo11m "
                        "~22 min/epoch, yolo11l ~40 min/epoch -- l only pays "
                        "off for the final run if you have days to spare")
    p.add_argument("--data", default="datasets/union/dataset.yaml")
    p.add_argument("--name", default="union11s")
    p.add_argument("--project", default="runs", help="all training outputs go here")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="dashcam frames are 3840x2160 -- do not go lower "
                        "(signs are ~40-120px at 1280)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=-1,
                   help="-1 = ultralytics auto-chooses the largest batch that "
                        "fits the GPU on the day you run it")
    p.add_argument("--patience", type=int, default=25, help="early stopping")
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--cache", default="", choices=["", "ram", "disk"])
    p.add_argument("--fraction", type=float, default=1.0,
                   help="fraction of train to use (<1 for debugging only)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    precision.add_arg(p, default="fp16")
    p.add_argument("--smoke", action="store_true",
                   help="yolov8n @320, 1 epoch on datasets/union_smoke")
    args = p.parse_args()

    if args.smoke:
        args.weights = "yolov8n.pt"
        args.data = "datasets/union_smoke/dataset.yaml"
        args.imgsz, args.epochs, args.batch = 320, 1, 4
        args.name = "smoke"
        if args.device == "0":
            args.device = "cpu"  # the smoke run must not fight the desktop GPU

    from pathlib import Path

    from ultralytics import YOLO

    # ABSOLUTE on purpose: the global ultralytics settings.json on this box
    # points runs_dir into a ComfyUI tree; a relative project= would land there.
    project = str(Path(args.project).resolve())

    model = YOLO(args.weights)
    # precision and determinism are pinned, never inherited from whatever the
    # installed ultralytics happens to default to; args.yaml + precision.json
    # in the run dir are the record of what the numbers were made with.
    precision.report(Path(project) / args.name, "yolo-detector", args.amp,
                     args.device, weights=args.weights, imgsz=args.imgsz,
                     ultralytics_amp=precision.ultralytics_amp(args.amp))
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        cache=args.cache or False,
        fraction=args.fraction,
        project=project,
        name=args.name,
        seed=args.seed,
        amp=precision.ultralytics_amp(args.amp),
        deterministic=True,
        exist_ok=True,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
