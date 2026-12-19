#!/usr/bin/env python
"""Re-measure fp16 / bf16 / fp32 throughput on the local GPU.

pova/common/precision.py hard-codes per-stage defaults (YOLO fp16, ViT bf16)
that came from this script. Re-run it after a ROCm/driver/torch upgrade before
trusting those defaults -- kernel quality moved once already on RDNA4.

    .venv/bin/python scripts/precision_bench.py

Timed the way training does it: modules stay fp32 and torch.autocast casts per
op, so the cast overhead is inside the measurement; forward AND forward+backward
are timed separately because the backward kernels are different and dominate a
training step. Interleaved rounds + median so another process on the GPU
(e.g. a local LLM server) cannot bias one dtype. Peak footprint stays ~1 GiB.
"""
from __future__ import annotations

import argparse
import gc
import statistics

import torch

dev = "cuda"
DT = [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", None)]


def timed(fn, warmup: int, reps: int) -> float:
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps  # ms per rep


def run_under(dt, fn):
    if dt is None:
        return fn()
    with torch.autocast("cuda", dtype=dt):
        return fn()


def bench(name, flop_fwd, fwd, fwd_bwd, rounds, warmup, reps):
    res = {(m, n): [] for m in ("fwd", "fwd+bwd") for n, _ in DT}
    for _ in range(rounds):                      # interleave the dtypes
        for mode, fn in (("fwd", fwd), ("fwd+bwd", fwd_bwd)):
            for n, dt in DT:
                res[(mode, n)].append(timed(lambda dt=dt, fn=fn: run_under(dt, fn),
                                            warmup, reps))
    lines = []
    for mode, flops in (("fwd", flop_fwd), ("fwd+bwd", 3 * flop_fwd)):
        tf = {n: flops / (statistics.median(v) * 1e9)
              for n, _ in DT for v in [res[(mode, n)]]}
        base = tf["fp16"]
        lines.append(f"  {mode:8s} " + "  ".join(
            f"{n} {tf[n]:6.1f} TF ({tf[n] / base:+5.0%})" for n, _ in DT))
    print(f"{name}\n" + "\n".join(lines))


def conv(b, c, hw, **kw):
    x = torch.randn(b, c, hw, hw, device=dev, requires_grad=True)
    layer = torch.nn.Conv2d(c, c, 3, padding=1, device=dev)
    flop = 2 * b * c * c * hw * hw * 9
    bench(f"conv3x3 {b}x{c}x{hw}^2", flop,
          lambda: layer(x), lambda: (layer(x).square().mean().backward(),
                                     setattr(x, "grad", None)), **kw)
    del x, layer


def depthwise(b, c, hw, **kw):
    x = torch.randn(b, c, hw, hw, device=dev, requires_grad=True)
    layer = torch.nn.Conv2d(c, c, 3, padding=1, groups=c, device=dev)
    flop = 2 * b * c * 9 * hw * hw
    bench(f"depthwise3x3 {b}x{c}x{hw}^2", flop,
          lambda: layer(x), lambda: (layer(x).square().mean().backward(),
                                     setattr(x, "grad", None)), **kw)
    del x, layer


def matmul(n, depth, **kw):
    a = torch.randn(n, n, device=dev, requires_grad=True)
    b_ = torch.randn(n, n, device=dev, requires_grad=True)
    flop = depth * 2 * n ** 3

    def fwd():
        z = a
        for _ in range(depth - 1):
            z = z @ b_
        return z

    def fwd_bwd():
        z = a
        for _ in range(depth - 1):
            z = z @ b_
        z.square().mean().backward()
        a.grad = b_.grad = None
    bench(f"matmul {depth}x {n}^3", flop, fwd, fwd_bwd, **kw)
    del a, b_


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--reps", type=int, default=15)
    a = ap.parse_args()
    print("device:", torch.cuda.get_device_name(0),
          "|", torch.cuda.get_device_properties(0).gcnArchName,
          "| torch", torch.__version__, "| hip", torch.version.hip)
    free, total = torch.cuda.mem_get_info()
    print(f"VRAM free {free / 2**30:.2f} / {total / 2**30:.2f} GiB "
          f"(other processes: {(total - free) / 2**30:.2f} GiB)")
    print(f"rounds={a.rounds} warmup={a.warmup} reps={a.reps}; "
          "fwd+bwd flops ~ 3x fwd; ratios vs fp16\n")
    import functools
    cfgs = [functools.partial(conv, 8, 128, 128),
            functools.partial(conv, 4, 256, 112),
            functools.partial(depthwise, 8, 256, 160),
            functools.partial(matmul, 2048, 3),
            functools.partial(matmul, 4096, 3)]
    for cfg in cfgs:
        cfg(rounds=a.rounds, warmup=a.warmup, reps=a.reps)
        gc.collect()
        torch.cuda.empty_cache()
    print("\nrule of thumb on this card: conv -> fp16, matmul/attention -> bf16")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
