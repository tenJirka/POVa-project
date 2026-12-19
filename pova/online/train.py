"""Pipeline A -- YOLO only: detector training on the union dataset.

One detector for everything (Czech school-data + DFG + GTSDB merged in the
union label space, see pova/common/union_dataset.py).

    .venv/bin/python -m pova.online.train --name union11s           # the run
    .venv/bin/python -m pova.online.train --name union11s --resume  # continue it
    .venv/bin/python -m pova.online.train --smoke                   # tiny CI

Stop / continue (checked on ultralytics 8.4.249, not assumed):

  * Every epoch writes weights/last.pt -- weights + EMA + optimizer + scaler +
    epoch + early-stopping state -- so a stopped or crashed run continues where
    it stopped and at most the epoch in flight is lost.
  * Ctrl+C does NOT stop the trainer: a SIGINT is swallowed and the run keeps
    going to its full schedule. Stop it with  kill -TERM <pid>.
  * --resume here resolves last.pt for THIS --name. Bare resume=True makes
    ultralytics take its "latest run" (newest args.yaml anywhere under runs/),
    which silently continues a different run when several exist.
  * ultralytics rebuilds the recipe from the checkpoint on resume and honours
    only imgsz/batch/device/patience/workers/cache/freeze/val/plots/time. The
    epoch budget comes from the checkpoint too, so --epochs cannot be raised
    there -- use --more-epochs, which rewrites it inside last.pt.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from pova.common import precision


def _ckpt(last: Path) -> dict:
    """last.pt as a plain dict (it embeds the model, hence weights_only=False)."""
    import torch
    return torch.load(last, map_location="cpu", weights_only=False)


def resume_plan(run: Path, args) -> str:
    """--resume -> this run's own weights/last.pt, and a report of what continues."""
    last = run / "weights" / "last.pt"
    if not last.is_file():
        why = ("nothing has been trained under this name"
               if not run.is_dir()
               else "no epoch has finished yet -- a run only becomes resumable "
                    "at its first epoch boundary")
        raise SystemExit(f"--resume: {last} is missing ({why}). "
                         "Drop --resume to start the run fresh.")

    ck = _ckpt(last)
    saved = dict(ck.get("train_args") or {})
    epochs = int(saved.get("epochs", 0))
    done = int(ck.get("epoch", -1)) + 1          # completed epochs (0-based field)
    if ck.get("optimizer") is None:
        raise SystemExit(
            f"--resume: {last} is a finished run -- ultralytics strips the "
            "optimizer from last.pt when training ends cleanly, so there is "
            f"nothing to continue (it ran {epochs} epochs). Fine for scoring; "
            "start a new --name to train more.")
    if done <= 0 or done >= epochs:
        raise SystemExit(
            f"--resume: {last} already reached epoch {done}/{epochs}. Pass a "
            "larger budget with --more-epochs N, or use a new --name.")

    # Ultralytics restores fliplr from the checkpoint even with a CLI override.
    if saved.get("fliplr") != 0.0:
        ck["train_args"]["fliplr"] = 0.0
        print("resume: disabling horizontal flips for directional signs")
    if args.more_epochs:
        epochs += args.more_epochs
        ck["train_args"]["epochs"] = epochs
        print(f"resume: epoch budget {epochs - args.more_epochs} -> {epochs} "
              "(the cosine LR horizon stretches over the new budget)")
    elif args.epochs != epochs:
        print(f"note: --epochs {args.epochs} is ignored on resume; the run's "
              f"budget ({epochs}) is stored in last.pt. Use --more-epochs.")

    if ck["train_args"] != saved:
        import torch
        tmp = last.with_suffix(".pt.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, last)

    # ultralytics takes the precision from the checkpoint, so make --amp say
    # what the run will really use instead of what was typed
    back = {True: "fp16", "fp16": "fp16", "bf16": "bf16", False: "fp32",
            "fp32": "fp32"}
    saved_amp = saved.get("amp")
    if saved_amp in back:
        if args.amp != back[saved_amp]:
            print(f"note: --amp {args.amp} ignored on resume -- precision is "
                  f"pinned per run, this one runs {back[saved_amp]} (see "
                  "pova/common/precision.py)")
        args.amp = back[saved_amp]

    if args.batch == -1 and isinstance(saved.get("batch"), int) and saved["batch"] > 0:
        args.batch = saved["batch"]
        print(f"resume: reusing the batch this run auto-chose "
              f"({args.batch}); pass --batch N to re-probe VRAM instead")

    print(f"resume: {run.name} continues at epoch {done + 1}/{epochs} "
          f"(imgsz={saved.get('imgsz')}, batch={args.batch}, "
          f"amp={args.amp}, patience={saved.get('patience')}) -- "
          f"results.csv keeps its {done} rows")
    return str(last)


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
    p.add_argument("--resume", action="store_true",
                   help="continue runs/<name> from its weights/last.pt")
    p.add_argument("--more-epochs", type=int, default=0,
                   help="with --resume: raise the run's epoch budget by N "
                        "(rewrites last.pt; ultralytics refuses --epochs on resume)")
    p.add_argument("--seed", type=int, default=0)
    precision.add_arg(p, default="fp16")
    p.add_argument("--smoke", action="store_true",
                   help="yolov8n @320, 1 epoch on datasets/union_smoke")
    args = p.parse_args()
    if args.more_epochs and not args.resume:
        p.error("--more-epochs only makes sense together with --resume")
    if args.smoke:
        args.weights = "yolov8n.pt"
        args.data = "datasets/union_smoke/dataset.yaml"
        args.imgsz, args.epochs, args.batch = 320, 1, 4
        args.name = "smoke"
        if args.device == "0":
            args.device = "cpu"  # the smoke run must not fight the desktop GPU

    from ultralytics import YOLO

    # ABSOLUTE on purpose: the global ultralytics settings.json on this box
    # points runs_dir into a ComfyUI tree; a relative project= would land there.
    project = str(Path(args.project).resolve())
    run = Path(project) / args.name

    # first thing: a bad --resume must abort before it creates any run dir
    resume = resume_plan(run, args) if args.resume else False

    # precision and determinism are pinned, never inherited from whatever the
    # installed ultralytics happens to default to; args.yaml + precision.json
    # in the run dir are the record of what the numbers were made with.
    precision.report(run, "yolo-detector", args.amp, args.device,
                     weights=resume or args.weights, imgsz=args.imgsz,
                     ultralytics_amp=precision.ultralytics_amp(args.amp))

    model = YOLO(resume or args.weights)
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
        fliplr=0.0,
        exist_ok=True,
        resume=resume,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
