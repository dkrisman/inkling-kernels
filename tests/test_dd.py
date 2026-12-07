#!/usr/bin/env python3
"""moe_dd (expert kernels deduplicated per distinct expert, wide blocks) against the live K1 + K2C,
bit for bit: unit (real weights, 5-16 rows, routing with heavy expert reuse) and wide verify-block
logits.

  $OMLX_PY -I tests/test_dd.py [ctx] [blocks] [rows]
"""

import os
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def _set(mode):
    import moe
    import moe_dd
    moe.DD = mode
    moe_dd.MODE_DD = mode


def unit(model):
    import moe
    import moe_dd
    ok = True
    for li in (0, 7, 21):
        layer = model.model.layers[li]
        ex = layer.mlp.experts
        h = layer.mlp_conv.shape[0]
        for rows in (5, 8, 12, 16):
            mx.random.seed(rows * 31 + li)
            x = (mx.random.normal((rows, h)) * 0.5).astype(mx.bfloat16)
            pool = mx.random.permutation(128)[:24]          # 24 experts for all rows: heavy reuse
            inds = mx.stack([pool[mx.random.permutation(24)[:8]] for _ in range(rows)]).astype(mx.uint32)
            w = mx.softmax(mx.random.normal((rows, 8)), axis=-1).astype(mx.float32)
            st = mx.random.normal((1, layer._conv_k - 1, h)).astype(mx.float32)
            res = (mx.random.normal((1, rows, h)) * 3).astype(mx.bfloat16)
            a_live = moe.fused_experts(ex, x, inds, w, stage="k1")
            a_dd = moe_dd.k1(ex, x, inds)
            _set("0")
            r = moe.fused_experts_conv(ex, x, inds, w, layer.mlp_conv, st, layer._conv_scale, res)
            _set(os.environ.get("TEST_DD", "all"))
            g = moe.fused_experts_conv(ex, x, inds, w, layer.mlp_conv, st, layer._conv_scale, res)
            _set("0")
            mx.eval(a_live, a_dd, *r, *g)
            s1 = mx.array_equal(a_live, a_dd).item()
            s2 = mx.array_equal(r[0], g[0]).item() and mx.array_equal(r[1], g[1]).item()
            if not (s1 and s2):
                print(f"layer {li} rows {rows}: act {'ok' if s1 else 'DIFF %.3e' % mx.abs(a_live.astype(mx.float32) - a_dd.astype(mx.float32)).max().item()}"
                      f", h {'ok' if s2 else 'DIFF %.3e' % mx.abs(r[0].astype(mx.float32) - g[0].astype(mx.float32)).max().item()}")
            ok &= s1 and s2
    print("unit:", "bit-identical" if ok else "MISMATCH", "| mode", ex.w13.mode, ex.w2.mode)
    return ok


def model_test(model, tok, ctx, blocks, rows):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    import moe_dd
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text * 4)[:ctx + rows * blocks + rows + 4]
    mx.disable_compile()

    def run(mode):
        _set(mode)
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + b: ctx + b + rows]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
            model.mtp_partial_rollback(cache, 0, rows - 1)
        _set("0")
        return mx.concatenate(outs)

    n0 = moe_dd.STATS["dd"]
    got = run(os.environ.get("TEST_DD", "all"))
    used = moe_dd.STATS["dd"] - n0
    ref = run("0")
    same = (got == ref) | (mx.isnan(got) & mx.isnan(ref))
    nbad = (~same).sum().item()
    print(f"{got.shape[0]} verify rows ({rows}-row blocks, dd calls {used}): non-identical logits {nbad}")
    return nbad == 0 and used > 0


def main(ctx=3000, blocks=20, rows=8):
    import decode_bench as db
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    ok = unit(model) and model_test(model, tok, ctx, blocks, rows)
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*[int(x) for x in sys.argv[1:]]) else 1)
