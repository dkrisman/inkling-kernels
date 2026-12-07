#!/usr/bin/env python3
"""rowmm.matmul (prototype) against stock FP32 `x @ w` and rowsplit.matmul (S16) on the router and
loop-controller weights: closeness against a float64 reference (stock MLX FP32 matmul and rowsplit's split, which uses it,
are only ~1e-3 close to it on this GPU; the kernel's 8x8 FP32 simdgroup products are ~4e-7), the router's top-8 set
against the reference, then us per call (dependent chain, cold).

  $OMLX_PY -I tests/test_rowmm.py         (VARIANTS="8:4,16:4,16:2,32:4" as S:CB)
"""
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import rowmm  # noqa: E402
import rowsplit  # noqa: E402

VARIANTS = [tuple(int(v) for v in s.split(":")) for s in os.environ.get("VARIANTS", "8:4,16:4,16:2,32:4,8:8").split(",")]
model, tok = db.load()
layers = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Layer"]
routers = [l.mlp.router_weight for l in layers if hasattr(l.mlp, "router_weight")]
downs = [l.loop_down[:3].reshape(6, l.loop_down.shape[-2], -1) for l in layers if "loop_down" in l]
H = int(routers[0].shape[1])
mx.random.seed(5)
import numpy as np  # noqa: E402

bad = 0
for rows in (24, 27, 48, 96):
    x = mx.random.normal((rows, H)).astype(mx.float32)
    z = mx.random.normal((6, rows, H)).astype(mx.bfloat16).astype(mx.float32)
    for name, a, w in (("router", x, routers[7].T), ("loop down", z, downs[3])):
        ref = np.asarray(a).astype(np.float64) @ np.asarray(w).astype(np.float64)
        scale = np.abs(ref).max(axis=-1, keepdims=True)
        err = lambda y: float(np.max(np.abs(np.asarray(y).astype(np.float64) - ref) / scale))
        line = f"{rows} rows {name}: vs float64, stock {err(a @ w):.1e}, split-K {err(rowsplit.matmul(a, w, 16)):.1e}"
        for s, cb in VARIANTS:
            if not rowmm.eligible(a, w, s, cb):
                continue
            y1 = rowmm.matmul(a, w, s, cb)
            e = err(y1)
            ok = e < 1e-5 and y1.shape == a.shape[:-1] + (w.shape[-1],)
            if name == "router":
                t0 = np.sort(np.argpartition(-ref, 8, axis=-1)[:, :8], axis=-1)
                t1 = np.sort(np.argpartition(-np.asarray(y1), 8, axis=-1)[:, :8], axis=-1)
                ok = ok and bool(np.all(t0 == t1))
            bad += not ok
            line += f"; S{s} CB{cb} {e:.1e}{'' if ok else ' FAIL'}"
        print(line, flush=True)
print("closeness", "ok" if bad == 0 else "FAIL", flush=True)


def timed(fn, reps=9):
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(4))
        out.append((time.perf_counter() - t0) / 4)
    return sorted(out)[reps // 2]


def chain(ws, x0, f, dep_only=False):
    def run(n):
        z = x0
        for _ in range(n):
            for w in ws:
                r = z if dep_only else f(z, w)
                z = x0 + 0 * r.reshape(-1)[:1]
        return z
    return run


for rows in (24, 48, 96):
    x = mx.random.normal((rows, H)).astype(mx.float32)
    z = mx.random.normal((6, rows, H)).astype(mx.float32)
    mx.eval(x, z)
    for name, a, ws in (("router", x, [w.T for w in routers]), ("loop down", z, downs)):
        dep = timed(chain(ws, a, None, True))
        per = lambda f: 1e6 * (timed(chain(ws, a, f)) - dep) / len(ws)
        line = f"{rows} rows {name} x{len(ws)}: stock {per(lambda a_, w: a_ @ w):.1f} us; split-K S16 {per(lambda a_, w: rowsplit.matmul(a_, w, 16)):.1f}"
        for s, cb in VARIANTS:
            if rowmm.eligible(a, ws[0], s, cb):
                line += f"; S{s} CB{cb} {per(lambda a_, w, s=s, cb=cb: rowmm.matmul(a_, w, s, cb)):.1f}"
        print(line, flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
