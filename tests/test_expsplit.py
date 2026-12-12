#!/usr/bin/env python3
"""expsplit.gather against oMLX's sorted NVFP4 gather_qmm on Inkling 2 Mini's real experts: closeness and speed.

  $OMLX_PY -I tests/test_expsplit.py

Not bit-identical by design (split K). For w13 and w2 of a mid-stack layer, random BF16 rows at the scale of the
hidden state, random and skewed top-8 routing at batched-verify pair counts (skewed: experts with 35-93 pairs, so
the 16-row passes repeat). Reported: the share of outputs equal to stock's and the largest difference relative to
the row's largest output (one BF16 rounding step there is 2^-8 = 3.9e-3). test_expsplit_logits.py checks the
model's logits. Then the time per call in a dependent chain of 48 for a few kernel shapes (S: simdgroups
splitting K; PF: weights loaded one chunk ahead).
"""
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import expsplit  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402

model, tok = db.load()
layers = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Layer"]
ex = layers[9].mlp.experts
E, H = int(ex.w13.weight.shape[0]), int(ex.w2.weight.shape[1])
I = int(ex.w2.weight.shape[2]) * 8
TOPK = 8
mx.random.seed(11)


def gather_sort(x, indices):
    """The rows of x in expert order, the sorted pairs and the inverse order (oMLX 0.8.4's `_gather_sort`; later
    versions sort inside the experts' call)."""
    m = indices.shape[-1]
    flat = indices.flatten()
    order = mx.argsort(flat)
    return x.flatten(0, -3)[order // m], flat[order], mx.argsort(order)


def routing(rows, skew):
    if not skew:
        return mx.argsort(mx.random.uniform(shape=(rows, E)), axis=-1)[:, :TOPK].astype(mx.uint32)
    # popular experts: logits with a heavy head, so a few experts take 30-60 pairs
    z = mx.random.uniform(shape=(rows, E)) + mx.where(mx.arange(E) < 4, 0.9, 0.0)
    return mx.argsort(-z, axis=-1)[:, :TOPK].astype(mx.uint32)


def compare(proj, xs, idx):
    y0 = proj(xs, idx, True).reshape(xs.shape[0], -1)
    y1 = expsplit.gather(proj, xs, idx).reshape(xs.shape[0], -1)
    mx.eval(y0, y1)
    eq = float(mx.mean(y0 == y1).item())
    a, b = y0.astype(mx.float32), y1.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b) / mx.max(mx.abs(a), axis=-1, keepdims=True)).item())
    return eq, rel


bad = 0
for rows in (36, 48, 64, 72, 96):
    for skew in (False, True):
        x = (0.5 * mx.random.normal((rows, H))).astype(mx.bfloat16)
        inds = routing(rows, skew)
        xs, idx, inv = gather_sort(mx.expand_dims(x, (-2, -3)), inds)
        xs = xs.reshape(-1, 1, H)
        top = int(mx.max(expsplit.offsets(idx, E)[1:] - expsplit.offsets(idx, E)[:-1]).item())
        y = ex.w13(xs, idx, True)
        a = (0.3 * mx.random.normal((xs.shape[0], 1, I))).astype(mx.bfloat16)
        for name, proj, inp in (("w13", ex.w13, xs), ("w2", ex.w2, a)):
            eq, rel = compare(proj, inp, idx)
            ok = rel < 1e-2
            bad += not ok
            print(f"{rows} rows{' skewed' if skew else ''} (most pairs on one expert {top}) {name}: {eq:.2%} equal, "
                  f"max diff {rel:.2e} of the row's largest output{'' if ok else '  <-- FAIL'}")


def timed(fn, n=48, reps=7):
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(n))
        out.append((time.perf_counter() - t0) / n * 1e6)
    return sorted(out)[reps // 2]


def chain(call, x0, width):
    def run(n):
        z = x0
        for _ in range(n):
            r = call(z)
            z = z + (0 * r[..., :width]).astype(z.dtype)
        return z
    return run


nbytes = {p: (getattr(ex, p).weight.nbytes + getattr(ex, p).scales.nbytes) / E for p in ("w13", "w2")}
for rows in (48, 72, 96):
    x = (0.5 * mx.random.normal((rows, H))).astype(mx.bfloat16)
    inds = routing(rows, False)
    xs, idx, inv = gather_sort(mx.expand_dims(x, (-2, -3)), inds)
    xs = xs.reshape(-1, 1, H)
    a = (0.3 * mx.random.normal((xs.shape[0], 1, I))).astype(mx.bfloat16)
    mx.eval(xs, idx, a)
    touched = len(set(idx.tolist()))
    for name, proj, inp, width in (("w13", ex.w13, xs, H), ("w2", ex.w2, a, I)):
        t0 = timed(chain(lambda z: proj(z, idx, True), inp, width))
        line = f"{rows} rows ({xs.shape[0]} pairs) {name}: stock {t0:.0f} us ({touched * nbytes[name] / t0 / 1e3:.0f} GB/s)"
        for s, pf in ((2, 1), (4, 0), (4, 1), (8, 1)):
            t1 = timed(chain(lambda z: expsplit.gather(proj, z, idx, s=s, pf=pf), inp, width))
            line += f"; S{s} PF{pf} {t1:.0f}"
        print(line)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
