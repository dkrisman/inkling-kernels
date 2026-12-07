#!/usr/bin/env python3
"""Correctness + chained microbenchmark of attn.decode_attention vs the stock path.

  $OMLX_PY -I tests/test_attn.py
"""

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import attn  # noqa: E402
from omlx.patches.inkling2 import kernels  # noqa: E402

ref = kernels._decode_attention
HQ, HKV, D, R = 24, 8, 128, 1024


def case(s, window, cap_extra=37, dtype=mx.bfloat16):
    mx.random.seed(s + window)
    q = (mx.random.normal((1, HQ, 1, D)) * 0.3).astype(dtype)
    # K/V as a strided view into a larger buffer, like the sliding cache
    kb = (mx.random.normal((1, HKV, s + cap_extra, D))).astype(dtype)
    vb = (mx.random.normal((1, HKV, s + cap_extra, D))).astype(dtype)
    k, v = kb[:, :, 5 : 5 + s], vb[:, :, 5 : 5 + s] if s + 5 <= s + cap_extra else (kb[:, :, :s], vb[:, :, :s])
    rel = (mx.random.normal((1, 1, HQ, R)) * 2.0).astype(dtype)
    sink = (mx.random.normal((1, 1, HQ)) * 2.0).astype(dtype)
    return q, k, v, rel, sink


def chained(fn, args, scale, window, n=48, iters=50):
    q, k, v, rel, sink = args

    def run():
        x = q
        for _ in range(n):
            x = fn(x, k, v, rel, sink, scale, window)
        return x

    for _ in range(3):
        mx.eval(run())
    tb = te = 0.0
    for _ in range(iters):
        t0 = time.perf_counter()
        x = run()
        t1 = time.perf_counter()
        mx.eval(x)
        t2 = time.perf_counter()
        tb += t1 - t0
        te += t2 - t1
    print(f"    [{fn.__module__}.{fn.__name__}] build {1e6 * tb / iters / n:.1f} us + eval {1e6 * te / iters / n:.1f} us per visit")
    return 1e6 * (tb + te) / iters / n


def main():
    scale = D ** -0.5
    worst = 0.0
    for s, window in ((1, 1024), (17, 1024), (1000, 1024), (1024, 1024), (1100, 1024), (1500, 0), (4096, 0), (33000, 0)):
        args = case(s, window)
        want = ref(*args, scale, window).astype(mx.float32)
        got = attn.decode_attention(*args, scale, window).astype(mx.float32)
        err = mx.max(mx.abs(want - got)).item()
        mag = mx.max(mx.abs(want)).item()
        worst = max(worst, err / mag)
        print(f"S={s:>6} window={window:>5}: max abs err {err:.2e} (|out| max {mag:.2f})")
    for s, window in ((1100, 1024), (4096, 0)):
        args = case(s, window)
        t_ref = chained(ref, args, scale, window)
        t_new = chained(attn.decode_attention, args, scale, window)
        print(f"S={s} window={window}: stock {t_ref:.1f} us/visit, fused {t_new:.1f} us/visit (48 chained)")
    print("PASS" if worst < 2e-2 else "FAIL", f"worst rel err {worst:.2e} (bf16 output)")


if __name__ == "__main__":
    main()
