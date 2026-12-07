#!/usr/bin/env python3
"""K1N (LUT-free K1, vectorized SwiGLU tail) and K1G (decode once per expert group) against the live
K1: SwiGLU activations must be bit-identical, for every units-per-simdgroup setting of K1N and, for
K1G, with the real routing and with every row on the same experts.

  INKLING_MOE_FAST=1 $OMLX_PY -I tests/test_k1n.py
"""
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import moe  # noqa: E402


def main():
    assert moe.FP4_FAST, "run with INKLING_MOE_FAST=1"
    model, _ = db.load()
    bad = 0
    for li in (0, 7, 13, 20, 23):
        mlp = model.model.layers[li].mlp
        moe._prepare(mlp.experts)
        if mlp.experts.w13.mode == "nvfp4" and not mlp.experts.__dict__["_plain_scales"]:
            print(f"layer {li:>2}: not plain NVFP4 scales, K1N falls back to K1")
            continue
        mx.random.seed(li)
        for rows in (1, 3, 4, 8):
            x = mx.random.normal((rows, 2304)).astype(mx.bfloat16)
            inds, w = mlp.route(x)
            moe.K1N = 0
            want = moe.fused_experts(mlp.experts, x, inds, w, stage="k1")
            mx.eval(want)
            res = []
            for ups in (1, 2, 4, 8, 16, 32):
                moe.K1N = ups
                got = moe.fused_experts(mlp.experts, x, inds, w, stage="k1")
                same = mx.array_equal(want, got).item()
                bad += not same
                res.append(f"{ups}:{'=' if same else 'DIFF'}")
            moe.K1N = 0
            if rows <= 4:      # K1G: natural routing, and every row on row 0's experts (groups of `rows`)
                for name, ii in (("g", inds), ("g-same", mx.broadcast_to(inds[:1], inds.shape))):
                    moe.K1G = 0
                    ref = moe.fused_experts(mlp.experts, x, ii, w, stage="k1")
                    moe.K1G = 1
                    got = moe.fused_experts(mlp.experts, x, ii, w, stage="k1")
                    moe.K1G = 0
                    same = mx.array_equal(ref, got).item()
                    bad += not same
                    res.append(f"{name}:{'=' if same else 'DIFF'}")
            print(f"layer {li:>2} ({mlp.experts.w13.mode}) rows={rows}: " + " ".join(res))
    # K2F + KS against K2E through fused_experts_conv (K1 the same on both sides)
    moe.K2E_HALF = 0   # the reference is the 32-lane K2E (INKLING_MOE_K2E_HALF's 16-lane rows differ in rare bf16 flips)
    for li in (0, 7, 13):
        layer = model.model.layers[li]
        ex = layer.mlp.experts
        h = layer.mlp_conv.shape[0]
        res = []
        for rows in (1, 2, 3, 4):
            mx.random.seed(rows * 31 + li)
            x = (mx.random.normal((rows, h)) * 0.5).astype(mx.bfloat16)
            nat = mx.stack([mx.random.permutation(128)[:8] for _ in range(rows)]).astype(mx.uint32)
            part = mx.concatenate([nat[:, :4], mx.broadcast_to(nat[:1, 4:], (rows, 4))], axis=1)   # 4 shared slots
            w = mx.softmax(mx.random.normal((rows, 8)), axis=-1).astype(mx.float32)
            st = mx.random.normal((1, layer._conv_k - 1, h)).astype(mx.float32)
            rs = (mx.random.normal((1, rows, h)) * 3).astype(mx.bfloat16)
            for name, ii in (("nat", nat), ("shared", part), ("same", mx.broadcast_to(nat[:1], nat.shape))):
                moe.K2F = 0
                r_h, r_xp = moe.fused_experts_conv(ex, x, ii, w, layer.mlp_conv, st, layer._conv_scale, rs)
                mx.eval(r_h, r_xp)
                moe.K2F = 1
                g_h, g_xp = moe.fused_experts_conv(ex, x, ii, w, layer.mlp_conv, st, layer._conv_scale, rs)
                moe.K2F = 0
                same = mx.array_equal(r_h, g_h).item() and mx.array_equal(r_xp, g_xp).item()
                bad += not same
                res.append(f"{rows}/{name}:{'=' if same else 'DIFF'}")
        print(f"K2F layer {li:>2}: " + " ".join(res))
    print("PASS" if not bad else f"FAIL ({bad})")


if __name__ == "__main__":
    main()
