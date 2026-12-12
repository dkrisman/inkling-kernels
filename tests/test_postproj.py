#!/usr/bin/env python3
"""Correctness of the fused attention-output stage vs stock _post, on real weights.

  $OMLX_PY -I tests/test_postproj.py
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import loopmix  # noqa: E402
import moe  # noqa: E402
import postproj  # noqa: E402


def main():
    from omlx.patches.inkling2 import model as M

    model, _ = db.load()
    db.prime(model)
    loopmix.install(model)
    moe.install(model)
    stock = M.Inkling2Layer._post
    postproj._ORIG_POST = stock
    worst = {}
    unit = lambda x: mx.fast.rms_norm(x, None, 1e-6)
    for li, looped in ((5, False), (6, False), (7, True), (11, True), (20, False)):
        layer = model.model.layers[li]
        postproj.prepare(layer)
        for rows in (1, 3, 4):
            mx.random.seed(li * 10 + rows)
            out = (mx.random.normal((1, 24, rows, 128)) * 0.5).astype(mx.bfloat16)
            gate = (mx.random.normal((1, rows, 3072)) * 2).astype(mx.bfloat16)
            h = (mx.random.normal((1, rows, 2304)) * 3).astype(mx.bfloat16)
            blocks = [unit(mx.random.normal((1, rows, 2304))) for _ in range(li // 6 + 1)]
            s2 = mx.random.normal((1, 3, 2304)) * 2
            s3 = mx.random.normal((1, 3, 2304)) * 2
            msgs = unit(mx.random.normal((1, rows, 4, 2304))) if looped else None
            want = stock(layer, out, gate, h, blocks, s2, s3, msgs)
            got = postproj._post_fused(layer, out, gate, h, blocks, s2, s3, msgs)
            line = []
            for name, a, b in zip(("h", "s2", "s3"), want, got):
                a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
                err = mx.max(mx.abs(a32 - b32)).item()
                mag = max(mx.max(mx.abs(a32)).item(), 1e-6)
                diff = mx.mean((a32 != b32).astype(mx.float32)).item()
                worst[name] = max(worst.get(name, 0.0), err / mag)
                line.append(f"{name} {err / mag:.1e}/{100 * diff:.1f}%")
            print(f"layer {li:>2} {'boundary' if layer.is_boundary else 'inner   '} rows={rows}: " + "  ".join(line))
    print("worst rel err:", {k: f"{v:.1e}" for k, v in worst.items()})


if __name__ == "__main__":
    main()
