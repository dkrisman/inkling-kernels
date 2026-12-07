#!/usr/bin/env python3
"""Correctness + chained microbenchmark of moe.fused_experts vs Inkling2Experts on real weights.

  $OMLX_PY -I tests/test_moe.py
"""

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import moe  # noqa: E402


def timed(fn, n=48, iters=30):
    for _ in range(3):
        mx.eval(fn())
    t = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    return 1e6 * (time.perf_counter() - t) / iters / n


def main():
    model, _ = db.load()
    layers = model.model.layers
    worst = 0.0
    for li in (0, 7, 19, 20, 23):
        layer = layers[li]
        mlp = layer.mlp
        mx.random.seed(li)
        for rows in (1, 3, 16):
            x = (mx.random.normal((rows, 2304)) * 1.0).astype(mx.bfloat16)
            inds, w = mlp.route(x)
            want = mlp.experts(x, inds, w)
            got = moe.fused_experts(mlp.experts, x, inds, w)
            err = mx.max(mx.abs(want - got)).item()
            mag = mx.max(mx.abs(want)).item()
            worst = max(worst, err / mag)
            one = moe.fused_experts(mlp.experts, x[:1], inds[:1], w[:1])
            print(f"layer {li:>2} ({mlp.experts.w13.mode:>6}) rows={rows:>2}: max abs err {err:.2e} "
                  f"(|out| {mag:.2f}), row-exact={mx.array_equal(one, got[:1]).item()}")
    # chained timing over 48 visits worth of layers (decode row)
    x = mx.random.normal((1, 2304)).astype(mx.bfloat16)
    sched = [layers[i % 24].mlp for i in range(48)]

    def stock():
        h = x
        for mlp in sched:
            inds, w = mlp.route(h)
            h = mlp.experts(h, inds, w).astype(mx.bfloat16)
        return h

    def fused():
        h = x
        for mlp in sched:
            inds, w = mlp.route(h)
            h = moe.fused_experts(mlp.experts, h, inds, w).astype(mx.bfloat16)
        return h

    print(f"48 chained MoE visits: stock {timed(stock):.1f} us/visit, fused {timed(fused):.1f} us/visit")
    print("PASS" if worst < 5e-3 else "FAIL", f"worst rel err {worst:.2e}")


if __name__ == "__main__":
    main()
