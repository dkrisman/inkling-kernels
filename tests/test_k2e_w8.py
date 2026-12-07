#!/usr/bin/env python3
"""K2E reading the 8-bit copy of w2's codes (INKLING_MOE_K2E_W8) against the live K2E, bit for
bit: real weights, NVFP4 and affine layers, 1-4 rows (the 4-row blocks take the 16-lane kernel).

  source tools/live_env.sh; INKLING_MOE_K2E_W8=1 $OMLX_PY -I tests/test_k2e_w8.py
"""

import os
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]


def main():
    assert os.environ.get("INKLING_MOE_K2E_W8") == "1", "set INKLING_MOE_K2E_W8=1 (compiles the kernels)"
    import decode_bench as db
    import moe
    model, _ = db.load()
    db.install_kernels(model, os.environ.get("LIVE_KERNELS", "moe").replace(",overlap", ""))
    ok = True
    for li in (0, 7, 19, 21):
        layer = model.model.layers[li]
        ex = layer.mlp.experts
        h = layer.mlp_conv.shape[0]
        for rows in (1, 2, 3, 4):
            mx.random.seed(rows * 31 + li)
            inds = mx.stack([mx.random.permutation(128)[:8] for _ in range(rows)]).astype(mx.uint32)
            w = mx.softmax(mx.random.normal((rows, 8)), axis=-1).astype(mx.float32)
            st = mx.random.normal((1, layer._conv_k - 1, h)).astype(mx.float32)
            res = (mx.random.normal((1, rows, h)) * 3).astype(mx.bfloat16)
            xin = (mx.random.normal((rows, h)) * 0.5).astype(mx.bfloat16)
            out = []
            for on in (False, True):
                moe.K2E_W8 = on
                out.append(moe.fused_experts_conv(ex, xin, inds, w, layer.mlp_conv, st, layer._conv_scale, res))
                mx.eval(*out[-1])
            (a_h, a_xp), (b_h, b_xp) = out
            same = mx.array_equal(a_h, b_h).item() and mx.array_equal(a_xp, b_xp).item()
            d = mx.abs(a_h.astype(mx.float32) - b_h.astype(mx.float32)).max().item()
            print(f"layer {li:2d} ({ex.w2.mode}) rows {rows}: {'equal' if same else f'DIFF max {d:.3g}'}"
                  f"{' (w8 copy built)' if ex.__dict__.get('_w2_i8') is not None else ''}")
            ok &= same
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
