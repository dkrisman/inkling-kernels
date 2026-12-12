#!/usr/bin/env python3
"""Where do the dedup expert kernels (moe_dd: K1W, K2X) and the kernels of narrower blocks disagree?

Wraps moe.fused_experts_conv during 8-row (or wider) verify blocks on real text: every call is computed on both paths
from the same inputs, stage by stage (K1 alone; both K2 kernels on the same K1 output via moe.K1_HOOK), and the calls
that differ are counted per layer, stage and weight format.

  source tools/live_env.sh; $OMLX_PY -I tools/dd_stage_diff.py [ctx] [blocks] [rows] [save.npz]     (defaults 3000 20 8)
  DD_PAIR=1   rebuild the dedup kernels in memory with the fast decode's (j, j+4) sum order (the repo is not changed;
              the switch INKLING_MOE_DD_PAIR=1 gives the same order; use one or the other)
  DD_BRIEF=1  counts only
Run under tools/gpulock.py and research/small/memguard.sh.
"""
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:0] = [ROOT, ROOT + "/experiments", ROOT + "/tools", ROOT + "/tests"]
KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def f32(a):
    return np.array(a.astype(mx.float32))


def main(ctx=3000, blocks=20, rows=8, save=""):
    import decode_bench as db
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    import moe
    import moe_dd
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    if os.environ.get("DD_PAIR") == "1":      # the dedup kernels with the fast decode's (j, j+4) order; nothing in the repo changes
        src = moe_dd._k1w_source()
        reps = [("for (int j = 0; j < 8; ++j) { ag += xv[j] * fg[j]; au += xv[j] * fu[j]; }",
                 "for (int j = 0; j < 4; ++j) { ag += xv[j] * fg[j] + xv[j + 4] * fg[j + 4]; au += xv[j] * fu[j] + xv[j + 4] * fu[j + 4]; }"),
                ("for (int j = 0; j < 8; ++j) { ag += xv[j] * fg[j]; au += xv[j] * fu[j]; sx += xv[j]; }",
                 "for (int j = 0; j < 4; ++j) { ag += xv[j] * fg[j] + xv[j + 4] * fg[j + 4]; au += xv[j] * fu[j] + xv[j + 4] * fu[j + 4]; sx += xv[j] + xv[j + 4]; }")]
        for a, b in reps:
            assert src.count(a) == 1, a
            src = src.replace(a, b)
        moe_dd._k1w = mx.fast.metal_kernel(name="inkling_moe_w13_dd_pair", input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
                                           output_names=["act"], source=src, header=moe_dd._DD_HEADER)
        src = moe_dd._K2X_SOURCE
        a = "for (int j = 0; j < 8; ++j) a += xv[j] * f[g][j];"
        assert src.count(a) == 2
        src = src.replace(a, "for (int j = 0; j < 4; ++j) a += xv[j] * f[g][j] + xv[j + 4] * f[g][j + 4];")
        a = "for (int j = 0; j < 8; ++j) sx += xv[j];"
        assert src.count(a) == 1
        src = src.replace(a, "for (int j = 0; j < 4; ++j) sx += xv[j] + xv[j + 4];")
        moe_dd._K2X_SOURCE = src
        moe_dd._k2x = None
        print("DD_PAIR: dedup kernels rebuilt with the (j, j+4) pair order")
    lay = {id(l.mlp.experts): i for i, l in enumerate(model.model.layers)}
    orig = moe.fused_experts_conv
    active, rec, saved = [False], [], []

    def set_(m):
        moe.DD = m
        moe_dd.MODE_DD = m

    def wrap(experts, x, inds, weights, cw, state, cscale, residual, seqs=1, rag=None):
        if not active[0] or not (5 <= x.shape[0] <= 32) or seqs != 1 or rag is not None:
            return orig(experts, x, inds, weights, cw, state, cscale, residual, seqs, rag)
        a_live = moe.fused_experts(experts, x, inds, weights, stage="k1")
        a_dd = moe_dd.k1(experts, x, inds)
        n0 = moe_dd.STATS["dd"]
        set_("0"); r = orig(experts, x, inds, weights, cw, state, cscale, residual)
        set_("x"); g = orig(experts, x, inds, weights, cw, state, cscale, residual)
        used = moe_dd.STATS["dd"] - n0
        moe.K1_HOOK = lambda act: a_live                       # both K2 paths on the live K1's output
        set_("0"); r2 = orig(experts, x, inds, weights, cw, state, cscale, residual)
        set_("x"); g2 = orig(experts, x, inds, weights, cw, state, cscale, residual)
        moe.K1_HOOK = None
        mx.eval(a_live, a_dd, *r, *g, *r2, *g2)
        e = {"layer": lay.get(id(experts), -1), "rows": x.shape[0], "dd": used,
             "k1": bool(mx.array_equal(a_live, a_dd).item()),
             "k2_out": bool(mx.array_equal(r2[0], g2[0]).item()), "k2_xp": bool(mx.array_equal(r2[1], g2[1]).item()),
             "all_out": bool(mx.array_equal(r[0], g[0]).item()), "all_xp": bool(mx.array_equal(r[1], g[1]).item()),
             "modes": (experts.w13.mode, experts.w2.mode), "plain": bool(experts.__dict__.get("_plain_scales"))}
        if not (e["k1"] and e["k2_out"] and e["k2_xp"]):
            al, ad = f32(a_live), f32(a_dd)
            bad = np.argwhere(al != ad)
            e["k1_bad"] = len(bad)
            if len(bad):
                e["k1_first"] = [tuple(int(v) for v in b) for b in bad[:6]]
                e["k1_maxdiff"] = float(np.abs(al - ad).max()); e["k1_shape"] = al.shape
                e["k1_vals"] = [(float(al[tuple(b)]), float(ad[tuple(b)])) for b in bad[:6]]
            ro, go = f32(r2[0]), f32(g2[0]); rx, gx = np.array(r2[1]), np.array(g2[1])
            bo, bx = np.argwhere(ro != go), np.argwhere(rx != gx)
            e["k2_out_bad"], e["k2_xp_bad"] = len(bo), len(bx)
            if len(bx):
                e["k2_xp_first"] = [tuple(int(v) for v in b) for b in bx[:6]]
                e["k2_xp_vals"] = [(float(rx[tuple(b)]), float(gx[tuple(b)])) for b in bx[:6]]
                e["k2_xp_rel"] = float(np.max(np.abs(rx - gx)[rx != gx] / np.maximum(np.abs(rx[rx != gx]), 1e-30)))
            if len(bo):
                e["k2_out_first"] = [tuple(int(v) for v in b) for b in bo[:6]]
                e["k2_out_vals"] = [(float(ro[tuple(b)]), float(go[tuple(b)])) for b in bo[:6]]
            ii = np.array(inds)
            e["distinct_experts"] = int(len(np.unique(ii))); e["slots"] = int(ii.size)
            if save and not saved:
                saved.append(1)
                np.savez(save, layer=e["layer"], x=f32(x), inds=ii, weights=np.array(weights.astype(mx.float32)), cw=f32(cw),
                         state=np.array(state), residual=f32(residual), cscale=float(cscale), x_dtype=str(x.dtype), cw_dtype=str(cw.dtype),
                         a_live=al, a_dd=ad, out_live=ro, out_dd=go, xp_live=rx, xp_dd=gx)
        rec.append(e)
        return g

    moe.fused_experts_conv = wrap
    text = (Path(ROOT) / "NOTES.md").read_text()
    ids = tok.encode(text * 4)[:ctx + rows * blocks + rows + 4]
    mx.disable_compile()
    set_("x")
    cache = make_prompt_cache(model)
    for s0 in range(0, ctx, 2048):
        mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
    active[0] = True
    for b in range(blocks):
        blk = mx.array([ids[ctx + b: ctx + b + rows]])
        lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(lg)
        model.mtp_partial_rollback(cache, 0, rows - 1)
    active[0] = False
    sw = {k: os.environ.get(k) for k in ("INKLING_MOE_FAST", "INKLING_MOE_DD_FAST", "INKLING_LAYER0_FUSE", "INKLING_MOE_K1N", "INKLING_MOE_K1G", "INKLING_MOE_DD")}
    print(f"switches {sw}")
    print(f"{len(rec)} expert calls in {blocks} blocks of {rows} rows; dedup path taken in {sum(1 for e in rec if e['dd'])}; modes seen {sorted(set(e['modes'] for e in rec))}; plain scales {sorted(set(e['plain'] for e in rec))}")
    print(f"K1 differs (live K1 vs moe_dd.k1) in {sum(1 for e in rec if not e['k1'])} calls; K2 differs on the same K1 output in {sum(1 for e in rec if not (e['k2_out'] and e['k2_xp']))} calls "
          f"(out {sum(1 for e in rec if not e['k2_out'])}, conv window {sum(1 for e in rec if not e['k2_xp'])}); whole call differs in {sum(1 for e in rec if not (e['all_out'] and e['all_xp']))}")
    def kind(e):
        return ("K1 " if not e["k1"] else "") + ("K2" if not (e["k2_out"] and e["k2_xp"]) else "")
    cnt = {}
    for e in rec:
        if kind(e):
            key = (e["layer"], kind(e).strip(), e["modes"][0 if not e["k1"] else 1], e["plain"])
            cnt[key] = cnt.get(key, 0) + 1
    print("  calls that differ, by (layer, stage, weight format, plain scales): " + ("; ".join(f"{k}: {v}" for k, v in sorted(cnt.items())) or "none"))
    if os.environ.get("DD_BRIEF") == "1":
        return
    by = {}
    for e in rec:
        if not (e["k1"] and e["k2_out"] and e["k2_xp"]):
            by.setdefault(e["layer"], []).append(e)
    for li in sorted(by):
        for e in by[li][:3]:
            print(f"  layer {li}: " + "; ".join(f"{k} {v}" for k, v in e.items() if k not in ("layer", "rows", "dd")))
        if len(by[li]) > 3:
            print(f"  layer {li}: ... {len(by[li])} calls in all")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*[int(v) for v in a[:3]], *(a[3:4]))
