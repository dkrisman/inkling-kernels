#!/usr/bin/env python3
"""Correctness + chained timing of the fused sliding-layer _pre vs stock, on real weights.

  $OMLX_PY -I tests/test_preproj.py
"""

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import loopmix  # noqa: E402
import preproj  # noqa: E402

NAMES = ["q", "k", "v", "rel", "gate", "sink", "ks", "vs", "h_n"]


def inputs(layer, rows, looped, seed):
    mx.random.seed(seed)
    H = 2304
    h = (mx.random.normal((1, rows, H)) * 3).astype(mx.bfloat16)
    nblocks = layer.layer_idx // 6 + (0 if layer.layer_idx % 6 == 0 else 1)
    unit = lambda x: mx.fast.rms_norm(x, None, 1e-6)
    blocks = [unit(mx.random.normal((1, rows, H))) for _ in range(max(1, nblocks))]
    ks = mx.random.normal((1, 3, 1024)) * 2
    vs = mx.random.normal((1, 3, 1024)) * 2
    msgs = unit(mx.random.normal((1, rows, 4, H))) if looped else None
    return h, blocks, ks, vs, msgs


def main():
    from omlx.patches.inkling2 import model as M

    model, _ = db.load()
    db.prime(model)
    loopmix.install(model)  # the fused path calls M._mix_messages; compare like with like
    for l in model.model.layers:
        if preproj.supported(l, 1, mx.bfloat16):
            preproj.prepare(l)
    stock = M.Inkling2Layer._pre
    worst = {}
    for li, looped in ((7, True), (13, True), (1, False), (20, False)):
        layer = model.model.layers[li]
        assert preproj.supported(layer, 1, mx.bfloat16), li
        for rows in (1, 3, 4):
            h, blocks, ks, vs, msgs = inputs(layer, rows, looped, li * 10 + rows)
            want = stock(layer, h, list(blocks), ks, vs, None, msgs)
            got = preproj._pre_fused.__wrapped__(layer, h, list(blocks), ks, vs, None, msgs) \
                if hasattr(preproj._pre_fused, "__wrapped__") else None
            preproj._ORIG_PRE = stock
            got = preproj._pre_fused(layer, h, list(blocks), ks, vs, None, msgs)
            line = []
            for name, a, b in zip(NAMES, want, got):
                a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
                if a.shape != b.shape:
                    line.append(f"{name}: SHAPE {a.shape} vs {b.shape}")
                    worst[name] = float("inf")
                    continue
                err = mx.max(mx.abs(a32 - b32)).item()
                mag = max(mx.max(mx.abs(a32)).item(), 1e-6)
                # fraction of elements that differ (bf16 one-ulp flips are expected)
                diff = mx.mean((a32 != b32).astype(mx.float32)).item()
                worst[name] = max(worst.get(name, 0.0), err / mag)
                line.append(f"{name} {err / mag:.1e}/{100 * diff:.1f}%")
            print(f"layer {li:>2} {'looped' if looped else 'plain '} rows={rows}: " + "  ".join(line))
    print("worst rel err per output:", {k: f"{v:.1e}" for k, v in worst.items()})

    # chained timing: 40 sliding visits
    layer = model.model.layers[7]
    h, blocks, ks, vs, msgs = inputs(layer, 1, True, 0)
    preproj._ORIG_PRE = stock
    cs = mx.compile(lambda *a: stock(layer, *a))
    cf = mx.compile(lambda *a: preproj._pre_fused(layer, *a))

    def chain(fn):
        x = h
        for _ in range(40):
            out = fn(x, blocks, ks, vs, None, msgs)
            x = (out[0].sum() * 0 + x.astype(mx.float32)).astype(mx.bfloat16)
        return x

    for name, fn in (("stock", cs), ("fused", cf)):
        for _ in range(3):
            mx.eval(chain(fn))
        t = time.perf_counter()
        for _ in range(20):
            mx.eval(chain(fn))
        print(f"{name}: {1e6 * (time.perf_counter() - t) / 20 / 40:.1f} us per sliding _pre (compiled, chained)")


if __name__ == "__main__":
    main()
