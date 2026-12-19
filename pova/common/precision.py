"""Train/inference precision -- decided per stage, written down per run.

Half precision is not one decision. Measured on this box (RX 9070 XT /
gfx1201, ROCm 7.17, torch 2.15) with scripts/precision_bench.py, which times
real torch.autocast forward AND forward+backward (the backward kernels differ
from the forward ones, and autocast's per-op casting is inside the timing).
Reproduced to ~1% across runs; the card was shared with another process, so
the RATIO between dtypes is the signal, not the absolute TFLOPS:

    conv3x3  8x128x128^2   fwd  fp16 69.7 bf16 41.6 fp32 33.2   TFLOPS
                         fwd+bwd fp16 32.5 bf16 26.3 fp32 12.8
    conv3x3  4x256x112^2   fwd  fp16 92.8 bf16 63.2 fp32 32.2
                         fwd+bwd fp16 43.1 bf16 38.0 fp32 26.9
    matmul   3x4096^3      fwd  fp16 134.8 bf16 148.9 fp32 36.9
                         fwd+bwd fp16 130.8 bf16 139.0 fp32 35.3
    depthwise 3x3          all three ~equal -- bandwidth-bound, not math-bound

=> YOLO detector trains in fp16 (its conv path is 13-24% faster per step than
   bf16 on RDNA4); the ViT classifier trains in bf16 (matmul/attention 1-6%
   faster than fp16, and it never overflows so no GradScaler is needed).

Numerics: bf16 has fp32's 8-bit exponent range (no overflow/underflow, no
loss scaler) but only 8 mantissa bits; fp16 has 10 mantissa bits but needs a
GradScaler in our own training loop -- ultralytics runs an empirical AMP check
and refuses fp16 if the model diverges. Either way the master weights,
gradients and the loss stay fp32; only the compute path is narrow.

Every entry point takes --amp and dumps the resolved setting to
<run dir>/precision.json, so any number in the report can be traced back to
the precision that produced it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

CHOICES = ("fp16", "bf16", "fp32")
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def add_arg(p: argparse.ArgumentParser, default: str) -> None:
    p.add_argument("--amp", default=default, choices=CHOICES,
                   help=f"compute precision; master weights/gradients stay "
                        f"fp32. YOLO default fp16 (conv path), ViT default "
                        f"bf16 (matmul path) -- see pova/common/precision.py "
                        f"for the measured TFLOPS; fp32 only to chase a "
                        f"numerical artefact")


def dtype_of(name: str) -> torch.dtype:
    return _DTYPES[name]


def autocast(device: torch.device, name: str):
    """autocast for our own loops; a no-op on CPU and for fp32."""
    dt = dtype_of(name)
    return torch.autocast("cuda", dtype=dt,
                          enabled=device.type == "cuda" and dt != torch.float32)


def needs_scaler(name: str, device: torch.device) -> bool:
    """fp16 backward can overflow -> GradScaler. bf16/fp32 need none."""
    return dtype_of(name) == torch.float16 and device.type == "cuda"


def ultralytics_amp(name: str):
    """--amp -> ultralytics' amp= (True = fp16 behind its AMP check)."""
    return {"fp16": True, "bf16": "bf16", "fp32": False}[name]


def quantize(name: str) -> int:
    """--amp -> ultralytics' quantize= for val/predict (16 = fp16 compute).

    8.4 deprecated half= in favour of quantize=; .pt compute only knows fp16
    and fp32, so bf16 falls back to fp32 for inference (it is a train-only
    win for us: matmul/attention kernels).
    """
    return 16 if name == "fp16" else 32


def resolve_device(spec) -> torch.device:
    """ultralytics-style device strings ('0', '0,1', 'cuda:1') -> torch.device."""
    if isinstance(spec, torch.device):
        return spec
    s = str(spec).split(",")[0].strip()
    if s.isdigit():
        s = f"cuda:{s}"
    return torch.device(s or "cpu")


def report(run_dir: str | Path, stage: str, amp: str, device, **extra) -> dict:
    """Record the precision + stack versions next to the run's other artifacts."""
    device = resolve_device(device)
    rec = {"stage": stage, "amp": amp,
           "compute_dtype": str(dtype_of(amp)), "master_weights": "fp32",
           "grad_scaler": needs_scaler(amp, device),
           "device": str(device),
           "gpu": (torch.cuda.get_device_name(device.index or 0)
                   if device.type == "cuda" and torch.cuda.is_available()
                   else "cpu"),
           "torch": torch.__version__, "hip": str(torch.version.hip), **extra}
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "precision.json").write_text(json.dumps(rec, indent=2),
                                            encoding="utf-8")
    print("precision:", json.dumps(rec))
    return rec
