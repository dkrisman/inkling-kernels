#!/usr/bin/env python3
"""rowsplit.matmul against stock FP32 `x @ w` on Inkling 2 Mini's router and loop-controller weights.

  $OMLX_PY -I tests/test_rowsplit.py

Closeness: largest difference relative to the row's largest output (FP32: a few 1e-7 to 1e-6 is a different
summation order), and for the router whether the top-8 experts of each row stay the same set. Then us per call in a
dependent chain over the layers' own weights (cold), stock against S = 8 / 16 / 32.
"""
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import rowsplit  # noqa: E402

model, tok = db.load()
layers = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Layer"]
routers = [l.mlp.router_weight for l in layers if hasattr(l.mlp, "router_weight")]
downs = [l.loop_down[:3].reshape(6, l.loop_down.shape[-2], -1) for l in layers if "loop_down" in l]
H = int(routers[0].shape[1])
mx.random.seed(5)
print(f"{len(routers)} routers {list(routers[0].shape)}, {len(downs)} loop down weights {list(downs[0].shape)}")

bad = 0
for rows in (24, 48, 96):
    x = mx.random.normal((rows, H)).astype(mx.float32)
    z = mx.random.normal((6, rows, H)).astype(mx.bfloat16).astype(mx.float32)
    for name, a, w in (("router", x, routers[7].T), ("loop down", z, downs[3])):
        assert rowsplit.eligible(a, w), name
        y0, y1 = a @ w, rowsplit.matmul(a, w)
        rel = float(mx.max(mx.abs(y0 - y1) / mx.max(mx.abs(y0), axis=-1, keepdims=True)).item())
        line = f"{rows} rows {name}: max diff {rel:.1e} of the row's largest output"
        if name == "router":
            t0 = mx.sort(mx.argpartition(-y0, 8, axis=-1)[:, :8], axis=-1)
            t1 = mx.sort(mx.argpartition(-y1, 8, axis=-1)[:, :8], axis=-1)
            same = float(mx.mean(mx.all(t0 == t1, axis=-1)).item())
            line += f", top-8 set unchanged in {same:.1%} of rows"
        ok = rel < 1e-5
        bad += not ok
        print(line + ("" if ok else "  <-- FAIL"), flush=True)


def timed(fn, reps=7):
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
        line = f"{rows} rows {name}: stock {per(lambda a_, w: a_ @ w):.1f} us"
        for s in (8, 16, 32):
            line += f"; S{s} {per(lambda a_, w, s=s: rowsplit.matmul(a_, w, s)):.1f}"
        print(line, flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
