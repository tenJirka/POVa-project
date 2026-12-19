"""Pipeline B classifier: fine-tune a timm ViT on the sign crops.

Recipe: ImageNet-pretrained ViT-B/16, AdamW + cosine LR with warmup, mixup +
cutmix, label smoothing, sqrt-damped class-balanced sampling (the 365-class
distribution is brutally skewed: Z11b has ~8k crops, rare classes a handful).
NO horizontal flips -- sign direction is meaning (bend left vs bend right,
C2b/C2c ...).

Reports on the val crops: top-1, top-3 and macro-F1 (the proposal's
classification metrics) plus recall per frequency group.

    .venv/bin/python -m pova.offline.train_vit --name vitb16
    .venv/bin/python -m pova.offline.train_vit --name vitb16 --resume   # continue
    .venv/bin/python -m pova.offline.train_vit --smoke
    .venv/bin/python -m pova.offline.train_vit --eval-only --weights runs/vit/vitb16/best.pt --crops datasets/crops

Interrupt / continue: this run is hours long, so every epoch writes
runs/vit/<name>/last.pt with the weights, AdamW moments, the epoch index, the
best metric so far and the RNG streams that augmentation / mixup / class
sampling draw from -- --resume continues from it and loses at most the epoch in
flight. A plain stop (Ctrl+C) is fine here: the loop is our own code, so the
signal just unwinds (unlike ultralytics, which swallows it). The cosine LR is
not stored -- timm's scheduler is absolute (step(epoch)), so it rebuilds to the
same value, and passing a larger --epochs on resume deliberately stretches it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image
from timm.data import Mixup, resolve_data_config
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.optim import param_groups_weight_decay
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from pova.common import precision

TRAIN_SPLITS = ("train", "train_aug")


def load_manifest(crops_dir: Path) -> tuple[list[dict], list[dict]]:
    with open(crops_dir / "manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r["split"] in TRAIN_SPLITS]
    val = [r for r in rows if r["split"] == "val"]
    return train, val


class CropDataset(Dataset):
    def __init__(self, rows, root, uid2head, transform):
        self.items = [(root / r["crop"], uid2head[int(r["cls_id"])])
                      for r in rows if int(r["cls_id"]) in uid2head]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, head = self.items[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), head


def make_transforms(imgsz: int, mean, std, train: bool):
    if train:
        # NOTE: deliberately NO RandomHorizontalFlip / wide aspect jitter --
        # sign direction and layout carry the class (bend left vs right).
        return T.Compose([
            T.RandomResizedCrop(imgsz, scale=(0.5, 1.0), ratio=(0.75, 1.33),
                                interpolation=T.InterpolationMode.BICUBIC),
            T.ColorJitter(0.25, 0.2, 0.2, 0.05),
            T.ToTensor(),
            T.Normalize(mean, std),
            T.RandomErasing(p=0.1),
        ])
    return T.Compose([
        T.Resize(int(round(imgsz * 1.125)), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(imgsz),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


@torch.no_grad()
def evaluate(model, loader, device, amp="bf16"):
    model.eval()
    top1 = top3 = total = 0
    preds, tgts = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with precision.autocast(device, amp):
            out = model(x)
        top3 += int(out.topk(3, dim=1).indices.eq(y[:, None]).any(1).sum())
        p = out.argmax(1)
        top1 += int((p == y).sum())
        total += y.numel()
        preds.append(p.cpu().numpy())
        tgts.append(y.cpu().numpy())
    if not preds:
        return {"top1": 0.0, "top3": 0.0, "n": 0, "macro_f1": 0.0,
                "per_class_recall": []}
    preds, tgts = np.concatenate(preds), np.concatenate(tgts)
    from sklearn.metrics import f1_score, recall_score
    return {"top1": top1 / total, "top3": top3 / total, "n": total,
            "macro_f1": float(f1_score(tgts, preds, average="macro",
                                       zero_division=0)),
            "per_class_recall": recall_score(tgts, preds, average=None,
                                             zero_division=0).tolist()}


# ---- stop / resume ----------------------------------------------------------
# What a ViT run needs to survive a crash is not only the weights: AdamW keeps
# per-parameter moments and the augmentation, mixup and class-sampling streams
# are all RNG-fed, so an exact continuation has to restore them too.
# last.pt is written tmp+rename: a kill in the middle of the write can never
# leave a truncated checkpoint behind.

def snapshot_rng(sampler_gen: torch.Generator | None = None) -> dict:
    d = {"torch": torch.random.get_rng_state(),
         "numpy": np.random.get_state(),
         "python": random.getstate()}
    if torch.cuda.is_available():
        d["cuda"] = torch.cuda.get_rng_state_all()
    if sampler_gen is not None:
        d["sampler"] = sampler_gen.get_state()
    return d


def restore_rng(d: dict):
    """Restore the global RNG streams; returns the sampler generator state."""
    torch.random.set_rng_state(d["torch"])
    np.random.set_state(d["numpy"])
    random.setstate(d["python"])
    if d.get("cuda"):
        torch.cuda.set_rng_state_all(d["cuda"])
    return d.get("sampler")


def save_last(path: Path, model, opt, scaler, args, meta: dict, epoch: int,
              best: float, history: list, sampler_gen: torch.Generator) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save({"epoch": epoch, "best": best, "history": history,
                "state_dict": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),        # {} when the amp needs none
                "rng": snapshot_rng(sampler_gen),
                "args": vars(args), "meta": meta}, tmp)
    os.replace(tmp, path)


def load_resume(out_dir: Path, args, passed: set[str]) -> dict:
    """--resume: the recipe comes from last.pt (a mid-run change of model,
    image size, mixup or precision is a different experiment, not a continuation)."""
    last = out_dir / "last.pt"
    if not last.is_file():
        raise SystemExit(
            f"--resume: {last} is missing -- nothing to continue. Drop --resume "
            "to start a fresh run (a run only becomes resumable at its first "
            "finished epoch).")
    ck = torch.load(last, map_location="cpu", weights_only=False)
    free = {"device", "workers", "batch", "epochs", "resume", "eval_only",
            "weights", "smoke", "name"}
    ignored = [k for k, v in ck["args"].items()
               if k not in free and k in passed and vars(args).get(k) != v]
    for k, v in ck["args"].items():
        if k not in free:
            setattr(args, k, v)
    if ignored:
        print("resume: the run keeps its own recipe, these flags you passed are "
              "ignored: " + ", ".join(f"{k}={ck['args'][k]!r}" for k in ignored))
    print(f"resume: {args.name} continues at epoch {ck['epoch'] + 2}"
          f"/{args.epochs} (best top1 {ck['best']:.4f}, "
          f"{len(ck['history'])} epochs already logged) on {ck['args']['crops']}"
          f" / {ck['args']['limit_train'] or 'all'} train crops")
    return ck


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--crops", default="datasets/crops")
    p.add_argument("--model", default="vit_base_patch16_224")
    p.add_argument("--pretrained", dest="pretrained", action="store_true", default=True)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--imgsz", type=int, default=224)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--mixup", type=float, default=0.2)
    p.add_argument("--drop-path", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--name", default="vitb16")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    precision.add_arg(p, default="bf16")   # matmul/attention path: bf16 wins
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="continue runs/vit/<name> from its last.pt")
    p.add_argument("--weights", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    # which flags the user actually typed (--smoke rewrites most of them below)
    passed = {k for k, v in vars(args).items() if v != p.get_default(k)}
    if args.eval_only and not args.weights:
        p.error("--eval-only requires --weights")

    if args.smoke:
        args.model = "vit_tiny_patch16_224"
        args.pretrained = False
        args.imgsz, args.batch, args.epochs = 224, 8, 1  # vit_tiny has fixed 224 pos-embeds
        args.mixup, args.warmup = 0.0, 0
        args.limit_train = args.limit_train or 400
        args.limit_val = args.limit_val or 100
        args.name = "smoke"
        if args.device == "cuda":
            args.device = "cpu"   # the smoke run must not fight the desktop GPU

    # timm's Mixup mirrors within the batch, so it needs an even batch size.
    # drop_last only fixes the tail: an odd --batch would fail every step.
    if args.mixup and args.batch % 2:
        args.batch -= 1
        print(f"mixup needs even batches --batch rounded to {args.batch}")

    # before anything is read: a resumed run carries its own recipe, crop root
    # and data caps (see load_resume)
    out_dir = Path("runs/vit") / args.name
    ck_resume = load_resume(out_dir, args, passed) if args.resume else None
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    crops = Path(args.crops)
    train_rows, val_rows = load_manifest(crops)
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    if args.limit_val:
        val_rows = val_rows[: args.limit_val]

    precision.report(out_dir, "vit-classifier", args.amp, device,
                     model=args.model, imgsz=args.imgsz, batch=args.batch,
                     grad_scaler=precision.needs_scaler(args.amp, device))

    if args.eval_only:
        ck = torch.load(args.weights, map_location="cpu", weights_only=False)
        meta = ck["meta"]
        args.model, args.imgsz = meta["model"], meta["imgsz"]
        uids = meta["uids"]
        uid2head = {u: i for i, u in enumerate(uids)}
        mean, std = meta["mean"], meta["std"]
        # score with the precision the checkpoint was trained under (recorded
        # in its own args) unless --amp was passed explicitly
        if "--amp" not in sys.argv:
            args.amp = ck.get("args", {}).get("amp", args.amp)
        model = timm.create_model(args.model, pretrained=False,
                                  num_classes=len(uids))
        model.load_state_dict(ck["state_dict"])
    else:
        cls_count = Counter(int(r["cls_id"]) for r in train_rows)
        uids = sorted(cls_count)
        uid2head = {u: i for i, u in enumerate(uids)}
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        model = timm.create_model(args.model, pretrained=args.pretrained,
                                  num_classes=len(uids),
                                  drop_path_rate=args.drop_path)
        if args.pretrained:
            cfg = resolve_data_config({}, model=model)
            mean, std = cfg["mean"], cfg["std"]
        if ck_resume is not None:
            # the head is POSITIONAL: the class set the run started with is part
            # of its identity, and the normalization goes with it
            meta = ck_resume["meta"]
            if list(meta["uids"]) != list(uids):
                raise SystemExit(
                    f"--resume: --crops {crops} now has {len(uids)} classes with "
                    f"data, but last.pt was built on {len(meta['uids'])}. A "
                    "changed crop set is a different experiment -- start it "
                    "under a new --name.")
            uids, mean, std = list(meta["uids"]), meta["mean"], meta["std"]
        print(f"train crops: {len(train_rows)} | classes with data: {len(uids)}")

    model.to(device)
    if args.compile:
        model = torch.compile(model)
    if ck_resume is not None:      # replace the freshly created weights
        model.load_state_dict(ck_resume["state_dict"])

    val_ds = CropDataset(val_rows, crops, uid2head,
                         make_transforms(args.imgsz, mean, std, train=False))
    val_loader = DataLoader(val_ds, batch_size=2 * args.batch, shuffle=False,
                            num_workers=args.workers,
                            pin_memory=device.type == "cuda")

    if args.eval_only:
        res = evaluate(model, val_loader, device, args.amp)
        res.pop("per_class_recall")
        print(json.dumps(res, indent=2))
        return 0

    # ---- sampler: sqrt-damped inverse frequency ----
    weights = [1.0 / math.sqrt(cls_count[int(r["cls_id"])]) for r in train_rows
               if int(r["cls_id"]) in uid2head]
    sampler_gen = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(weights, num_samples=len(weights),
                                    replacement=True, generator=sampler_gen)
    train_ds = CropDataset(train_rows, crops, uid2head,
                           make_transforms(args.imgsz, mean, std, train=True))
    # drop_last is REQUIRED, not tuning: timm's Mixup pairs every sample with
    # its mirror in the same batch (x.flip(0)), so it asserts len(x) % 2 == 0.
    # The sampler takes num_samples = len(train) indices, and with the corpus
    # delivered that leaves an odd tail (10 195 % 128 = 83) which killed the run
    # on the LAST batch of epoch 1 -- right before the first last.pt.
    train_loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler,
                              drop_last=True, num_workers=args.workers,
                              pin_memory=device.type == "cuda",
                              persistent_workers=args.workers > 0)

    # timm >=1.0 renamed these kwargs (mixup_alpha/cutmix_alpha); the old
    # Mixup(mixup=..., cutmix=...) call signature dies with a TypeError.
    mixup_fn = (Mixup(mixup_alpha=args.mixup, cutmix_alpha=1.0,
                      label_smoothing=args.smoothing, num_classes=len(uids))
                if args.mixup else None)
    loss_fn = (SoftTargetCrossEntropy() if mixup_fn
               else LabelSmoothingCrossEntropy(smoothing=args.smoothing))
    groups = param_groups_weight_decay(model, args.weight_decay)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    sched = CosineLRScheduler(opt, t_initial=args.epochs, warmup_t=args.warmup,
                              lr_min=args.min_lr, warmup_prefix=True)
    # fp16 backward underflows without a loss scale; bf16 has fp32's exponent
    # range and needs none. A disabled scaler is a no-op, so one code path
    # covers all three precisions.
    scaler = torch.amp.GradScaler("cuda",
                                  enabled=precision.needs_scaler(args.amp, device))

    # ---- continue where a stopped run left off ----
    start, best, history = 0, -1.0, []
    if ck_resume is not None:
        opt.load_state_dict(ck_resume["optimizer"])
        if ck_resume.get("scaler"):        # {} for bf16/fp32, which need no scale
            scaler.load_state_dict(ck_resume["scaler"])
        sampler_rng = restore_rng(ck_resume["rng"])
        if sampler_rng is not None:
            sampler_gen.set_state(sampler_rng)
        start, best = ck_resume["epoch"] + 1, ck_resume["best"]
        history = list(ck_resume["history"])
        if start >= args.epochs:
            raise SystemExit(
                f"--resume: last.pt is already at epoch {start}/{args.epochs}. "
                "Pass a larger --epochs to keep training (the cosine schedule "
                "stretches over the new budget) or use a new --name.")

    meta = {"model": args.model, "imgsz": args.imgsz, "uids": uids,
            "mean": list(mean), "std": list(std)}
    for epoch in range(start, args.epochs):
        sched.step(epoch)
        model.train()
        run_loss, nb = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if mixup_fn is not None:
                x, y = mixup_fn(x, y)
            with precision.autocast(device, args.amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss.detach())
            nb += 1
        res = evaluate(model, val_loader, device, args.amp)
        res.pop("per_class_recall")
        res.update({"epoch": epoch, "loss": run_loss / max(nb, 1),
                    "lr": opt.param_groups[0]["lr"]})
        history.append(res)
        print(json.dumps(res))
        if res["top1"] > best:
            best = res["top1"]
            torch.save({"state_dict": model.state_dict(), "meta": meta,
                        "args": vars(args)},
                       out_dir / "best.pt")
        # resume point + curve every epoch: an interrupted run still leaves a
        # plottable history.json and a last.pt that continues it exactly
        save_last(out_dir / "last.pt", model, opt, scaler, args, meta,
                  epoch, best, history, sampler_gen)
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    final = evaluate(model, val_loader, device, args.amp)
    recalls = final.pop("per_class_recall")
    val_counts = Counter(uid2head[int(r["cls_id"])] for r in val_rows
                         if int(r["cls_id"]) in uid2head)
    counts = [val_counts.get(i, 0) for i in range(len(uids))]
    groups_by_freq = {}
    for lo, hi in ((1, 50), (50, 200), (200, 10**9)):
        sel = [r for r, c in zip(recalls, counts) if lo <= c < hi]
        if sel:
            groups_by_freq[f"{lo}-{hi}"] = round(sum(sel) / len(sel), 4)
    final["recall_by_val_freq"] = groups_by_freq
    final["best_top1"] = best
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
