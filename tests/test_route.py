#!/usr/bin/env python3
"""Correctness of route.fused_route vs stock norm + router + top-k, and of the fused _post.

  $OMLX_PY -I tests/test_route.py
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import loopmix  # noqa: E402
import moe  # noqa: E402
import route  # noqa: E402


def main():
    from omlx.patches.inkling2 import model as M

    model, _ = db.load()
    db.prime(model)
    loopmix.install(model)
    moe.install(model)
    stock_post = M.Inkling2Layer._post
    route._ORIG_POST = stock_post
    unit = lambda x: mx.fast.rms_norm(x, None, 1e-6)
    bad_routes = total_routes = 0
    worst_h = 0.0
    for li in (0, 5, 7, 11, 19, 23):
        layer = model.model.layers[li]
        assert route.prepare(layer), f"router of layer {li} is not exactly bf16"
        for rows in (1, 3, 4):
            mx.random.seed(li * 10 + rows)
            y = mx.random.normal((1, rows, 2304)) * 2
            xn, inds, w = route.fused_route(layer, y)
            ref_x = M._norm(layer.mlp_norm, y).astype(mx.bfloat16)
            ref_i, ref_w = layer.mlp.route(ref_x.reshape(rows, 2304))
            same_x = mx.array_equal(ref_x.reshape(rows, 2304), xn).item()
            si = mx.sort(inds, axis=-1)
            sr = mx.sort(ref_i.astype(mx.uint32), axis=-1)
            match = mx.all(si == sr, axis=-1)
            bad_routes += int((~match).sum().item())
            total_routes += rows
            werr = mx.max(mx.abs(mx.sort(w, -1) - mx.sort(ref_w, -1))).item()
            # full _post comparison
            out = (mx.random.normal((1, 24, rows, 128)) * 0.5).astype(mx.bfloat16)
            gate = (mx.random.normal((1, rows, 3072)) * 2).astype(mx.bfloat16)
            h = (mx.random.normal((1, rows, 2304)) * 3).astype(mx.bfloat16)
            blocks = [unit(mx.random.normal((1, rows, 2304))) for _ in range(li // 6 + 1)]
            s2 = mx.random.normal((1, 3, 2304))
            s3 = mx.random.normal((1, 3, 2304))
            msgs = unit(mx.random.normal((1, rows, 4, 2304))) if 6 <= li < 18 else None
            want = stock_post(layer, out, gate, h, blocks, s2, s3, msgs)
            got = route._post_fused(layer, out, gate, h, blocks, s2, s3, msgs)
            herr = (mx.max(mx.abs(want[0].astype(mx.float32) - got[0].astype(mx.float32))) /
                    mx.max(mx.abs(want[0].astype(mx.float32)))).item()
            worst_h = max(worst_h, herr)
            print(f"layer {li:>2} rows={rows}: xn exact={same_x} experts match {int(match.sum().item())}/{rows} "
                  f"weight err {werr:.1e}  _post h rel err {herr:.1e}")
    print(f"expert sets differing: {bad_routes}/{total_routes}; worst _post rel err {worst_h:.1e}")


if __name__ == "__main__":
    main()
