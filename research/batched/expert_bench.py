#!/usr/bin/env python3
"""E63: the expert block alone at batched-verify row counts, three ways, in a dependent chain of 48 calls
(one layer's experts; x' = x + 0 * y so each call waits for the last). Random top-8 routing over 128 experts.
  stock-pair   oMLX's Inkling2Experts.routes + moe_sum as a [rows] batch below 512 pairs runs it (per pair)
  stock-sort   the same with verify_experts.PAIRS_PER_EXPERT = 0 (oMLX's sorted / expert_mma path)
  dd16         this repo's moe.fused_experts (moe_dd K1W + K2) in chunks of 16 rows
  $OMLX_PY -I research/batched/expert_bench.py [ROWS ...]
"""
import os
import statistics as st
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import mlx.core as mx
import decode_bench as db
import moe
from omlx.patches.inkling2 import model as M
from omlx.patches.inkling2 import verify_experts as VE

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
layers = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Layer"]
ex = layers[9].mlp.experts
H = ex.w2.weight.shape[1]
E = ex.w13.weight.shape[0]
K = layers[9].mlp.top_k
ROWS = [int(r) for r in sys.argv[1:]] or [24, 36, 48, 60]


def chain(fn, x, inds, w, n=48):
    for _ in range(n):
        y = fn(x, inds, w)
        x = x + (0 * y[..., :1]).astype(x.dtype)
    return x


def stock(x, inds, w):
    z, ww = ex.unreduced(x, inds, w)
    return M.moe_sum(z, ww)


def pad512(x, inds, w):
    """Pad to 512 pairs with dummy rows that repeat already-routed rows' experts (zero weight, no new expert
    read), so oMLX takes its batched path; then drop the dummy rows."""
    rows = x.shape[0]
    need = max(0, -(-VE.PAIRS_PER_EXPERT * E // K) - rows)
    if need == 0:
        return stock(x, inds, w)
    reps = -(-need // rows)
    xp = mx.concatenate([x] + [x] * reps, axis=0)[:rows + need]
    ip = mx.concatenate([inds] + [inds] * reps, axis=0)[:rows + need]
    wp = mx.concatenate([w] + [mx.zeros_like(w)] * reps, axis=0)[:rows + need]
    return stock(xp, ip, wp)[:rows]


def dd16(x, inds, w):
    outs = [moe.fused_experts(ex, x[i:i + 16], inds[i:i + 16], w[i:i + 16]) for i in range(0, x.shape[0], 16)]
    return mx.concatenate(outs, axis=0)


for rows in ROWS:
    key = mx.random.key(rows)
    x = (mx.random.normal((rows, H), key=key) * 0.7).astype(mx.bfloat16)
    inds = mx.argsort(mx.random.uniform(shape=(rows, E), key=mx.random.key(rows + 1)), axis=-1)[:, :K].astype(mx.uint32)
    w = mx.softmax(mx.random.normal((rows, K), key=mx.random.key(rows + 2)), axis=-1).astype(mx.float32)
    distinct = len(set(inds.reshape(-1).tolist()))
    res = {}
    for name, fn, ppe in (("stock-pair", stock, 4), ("pad512", pad512, 4)):
        VE.PAIRS_PER_EXPERT = ppe
        mx.eval(chain(fn, x, inds, w, 4))
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            mx.eval(chain(fn, x, inds, w))
            ts.append((time.perf_counter() - t0) / 48 * 1e6)
        res[name] = st.median(ts)
    VE.PAIRS_PER_EXPERT = 4
    print(f"rows {rows:3d} ({rows * K} pairs, {distinct} distinct experts): "
          + ", ".join(f"{k} {v:6.0f} us/call" for k, v in res.items()), flush=True)
