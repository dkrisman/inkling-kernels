#!/usr/bin/env python3
"""draftattn.attend against oMLX's batched-draft attention (concatenate ring and block keys, MLX SDPA with the
ring-validity mask and sinks) on synthetic drafter-shaped inputs: closeness and us per call.

  $OMLX_PY -I tests/test_draftattn.py
"""
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import draftattn  # noqa: E402

HQ, HKV, L, D, C = 24, 8, 8, 128, 1031
mx.random.seed(2)


def stock(q, rk, rv, pk, pv, scale, valid, sinks):
    b = q.shape[0]
    mask = mx.concatenate([valid, mx.ones((b, L), dtype=mx.bool_)], axis=1)[:, None, None, :]
    return mx.fast.scaled_dot_product_attention(q, mx.concatenate([rk, pk], axis=2), mx.concatenate([rv, pv], axis=2),
                                                scale=scale, mask=mask, sinks=sinks)


def inputs(b, fill):
    q = (mx.random.normal((b, HQ, L, D))).astype(mx.bfloat16)
    rk = (mx.random.normal((b, HKV, C, D))).astype(mx.bfloat16)
    rv = (mx.random.normal((b, HKV, C, D))).astype(mx.bfloat16)
    pk = (mx.random.normal((b, HKV, L, D))).astype(mx.bfloat16)
    pv = (mx.random.normal((b, HKV, L, D))).astype(mx.bfloat16)
    # each request attends a different window of slots (ring positions), some nearly empty
    lo = mx.random.randint(0, C, (b, 1))
    n = (mx.random.uniform(shape=(b, 1)) * fill * C).astype(mx.int32)
    idx = mx.arange(C)[None, :]
    valid = ((idx - lo) % C) < n
    sinks = (mx.random.normal((HQ,)) * 2.0).astype(mx.bfloat16)
    return q, rk, rv, pk, pv, valid, sinks


bad = 0
for b, fill in ((3, 1.0), (8, 0.5), (16, 0.02), (32, 1.0)):
    q, rk, rv, pk, pv, valid, sinks = inputs(b, fill)
    scale = D ** -0.5
    for s in (sinks, None):
        y0 = stock(q, rk, rv, pk, pv, scale, valid, s).astype(mx.float32)
        y1 = draftattn.attend(q, rk, rv, pk, pv, scale, valid, s).astype(mx.float32)
        d = float(mx.max(mx.abs(y0 - y1)).item())
        ref = float(mx.max(mx.abs(y0)).item())
        ok = d <= 2e-2 * max(ref, 1e-3)
        bad += not ok
        print(f"{b} requests, fill {fill}, sinks {'yes' if s is not None else 'no'}: max |diff| {d:.2e} (max |out| {ref:.2f})"
              f"{'' if ok else '  <-- FAIL'}", flush=True)


def timed(fn, reps=15):
    out = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn())
        out.append(time.perf_counter() - t0)
    return 1e3 * sorted(out)[reps // 2]


for b in (8, 16, 32):
    q, rk, rv, pk, pv, valid, sinks = inputs(b, 1.0)
    mx.eval(q, rk, rv, pk, pv, valid, sinks)
    scale = D ** -0.5
    line = f"{b} requests: concat + SDPA {timed(lambda: stock(q, rk, rv, pk, pv, scale, valid, sinks)):.3f} ms"
    for ch, ns in ((128, 4), (256, 4), (512, 4), (256, 8)):
        line += f"; kernel chunk {ch} nsg {ns} {timed(lambda: draftattn.attend(q, rk, rv, pk, pv, scale, valid, sinks, ch, ns)):.3f}"
    print(line, flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
