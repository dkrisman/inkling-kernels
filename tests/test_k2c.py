#!/usr/bin/env python3
"""K2C (expert w2 + weighted sum + MLP short conv + residual in one kernel) against K2 followed by
the stock short_conv: unit (real weights, 1-4 rows) and verify-block logits over blocks with
rollback, all bit for bit.

  $OMLX_PY -I tests/test_k2c.py [ctx] [blocks]
"""

import os
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def unit(model):
    import moe
    from omlx.patches.inkling2 import kernels as KN
    ok = True
    for li in (0, 7, 21):
        layer = model.model.layers[li]
        ex = layer.mlp.experts
        h = layer.mlp_conv.shape[0]
        for rows in (1, 2, 3, 4):
            mx.random.seed(rows * 31 + li)
            x = (mx.random.normal((rows, h)) * 0.5).astype(mx.bfloat16)
            inds = mx.stack([mx.random.permutation(128)[:8] for _ in range(rows)]).astype(mx.uint32)
            w = mx.softmax(mx.random.normal((rows, 8)), axis=-1).astype(mx.float32)
            st = mx.random.normal((1, layer._conv_k - 1, h)).astype(mx.float32)
            res = (mx.random.normal((1, rows, h)) * 3).astype(mx.bfloat16)
            m = moe.fused_experts(ex, x, inds, w).reshape(1, rows, h)
            r_h, r_xp = KN.short_conv(m, layer.mlp_conv, st, layer._conv_scale, residual=res, dtype=mx.bfloat16)
            g_h, g_xp = moe.fused_experts_conv(ex, x, inds, w, layer.mlp_conv, st, layer._conv_scale, res)
            same = mx.array_equal(r_h, g_h).item() and mx.array_equal(r_xp, g_xp).item()
            if not same:
                d = mx.abs(r_h.astype(mx.float32) - g_h.astype(mx.float32)).max().item()
                print(f"layer {li} rows {rows}: MISMATCH h diff {d:.3e} "
                      f"xp diff {mx.abs(r_xp - g_xp).max().item():.3e}")
            ok &= same
    print("unit:", "bit-identical" if ok else "MISMATCH")
    return ok


def model_test(model, tok, ctx, blocks):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text * 4)[:ctx + 2 * blocks + 4]
    mx.disable_compile()   # so the switch takes effect in the (otherwise traced) post stage

    def run(on):
        os.environ["INKLING_MOE_K2C"] = "1" if on else "0"
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + 2 * b: ctx + 2 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
            model.mtp_partial_rollback(cache, 1, 2)
        os.environ["INKLING_MOE_K2C"] = "1"
        return mx.concatenate(outs)

    got, ref = run(True), run(False)
    same = (got == ref) | (mx.isnan(got) & mx.isnan(ref))
    nbad = (~same).sum().item()
    print(f"{got.shape[0]} verify rows: non-identical logits {nbad}")
    return nbad == 0


def main(ctx=3000, blocks=40):
    import decode_bench as db
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    ok = unit(model) and model_test(model, tok, ctx, blocks)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*[int(x) for x in sys.argv[1:]]) else 1)
