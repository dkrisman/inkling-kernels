#!/usr/bin/env python3
"""Fused expert block (INKLING_EXPERT_SPLITK_FUSE) against the split-K path and oMLX's stock path.

  $OMLX_PY -I tests/test_expsplit_fused.py

For a mid-stack layer's experts, random BF16 rows and random top-8 routing at batched-verify sizes (8-32 requests x 3
rows): expsplit.fused_routes against Inkling2Experts.routes with the split-K matmuls (same matmul arithmetic; the
SwiGLU moves into the kernel) and against stock routes. Then the expert block per visit (routes + moe_sum, chain of
48): stock, fused.
"""
import os
import sys
import time
from pathlib import Path

os.environ["INKLING_EXPERT_SPLITK"] = "1"
os.environ.setdefault("INKLING_EXPERT_SPLITK_MIN", "128")
import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import expsplit  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402

model, tok = db.load()
ex = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Layer"][9].mlp.experts
E, H = int(ex.w13.weight.shape[0]), int(ex.w2.weight.shape[1])
stock_call, stock_routes = M.ExpertProj.__call__, M.Inkling2Experts.routes
expsplit.install()
split_call, split_routes = M.ExpertProj.__call__, M.Inkling2Experts.routes
mx.random.seed(9)


def stock(x, inds):
    M.ExpertProj.__call__, M.Inkling2Experts.routes = stock_call, stock_routes
    try:
        return M.Inkling2Experts.routes(ex, x, inds, call=(max(512, inds.size), inds.shape[0], E))
    finally:
        M.ExpertProj.__call__, M.Inkling2Experts.routes = split_call, split_routes


def e70(x, inds):
    return stock_routes(ex, x, inds, call=(max(512, inds.size), inds.shape[0], E))   # sorted path, split-K matmuls


def fused(x, inds):
    return expsplit.fused_routes(ex, x, inds)


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.max(mx.abs(a - b)).item() / mx.max(mx.abs(a)).item()), float(mx.mean(a == b).item())


def timed(fn, n=48, reps=9):
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(n))
        out.append((time.perf_counter() - t0) / n * 1e6)
    return sorted(out)[reps // 2]


def chain(f, x, inds, w):
    def run(n):
        z = x
        for _ in range(n):
            y = M.moe_sum(f(z, inds), w)
            z = z + (0 * y[:, :1]).astype(z.dtype)
        return z
    return run


bad = 0
for rows in (24, 30, 36, 48, 72, 96):
    x = (0.5 * mx.random.normal((rows, H))).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(rows, E)), axis=-1)[:, :8].astype(mx.uint32)
    w = mx.softmax(mx.random.normal((rows, 8)), axis=-1)
    mx.eval(x, inds, w)
    z0, z1, z2 = stock(x, inds), e70(x, inds), fused(x, inds)
    mx.eval(z0, z1, z2)
    r12, eq12 = rel(z1, z2)
    r02, _ = rel(z0, z2)
    r01, _ = rel(z0, z1)
    ok = z2.shape == z1.shape and r12 <= max(2 * r01, 1e-2)
    bad += not ok
    ts = [timed(chain(f, x, inds, w)) for f in (stock, e70, fused)]
    print(f"{rows} rows ({rows * 8} pairs): fused vs split-K {eq12:.2%} equal, max diff {r12:.1e} (split-K vs stock {r01:.1e}, "
          f"fused vs stock {r02:.1e}); per visit stock {ts[0]:.0f} us, split-K {ts[1]:.0f}, fused {ts[2]:.0f}"
          f"{'' if ok else '  <-- FAIL'}", flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
