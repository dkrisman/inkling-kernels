#!/usr/bin/env python3
"""Step 4: Fidelity / Bit-Identity Verification + Interleaved Block Benchmarks
for all scratch kernel & attention prototypes in carbon-scratch/repo/:
  1. INKLING_MOE_K2G=1 (Barrier-free atomic-ticket K2 + in-place simdgroup KS)
  2. INKLING_POSTMIX_OPROJ=2 (Column-major Kernel A2 for gate + o_proj)
  3. INKLING_LAYER0_FUSE=1 (Layer 0 preproj + attnfuse)
  4. lmhead.py (Column-major Kernel A2 for lm_head + fused softcap/vocab-mask)
  5. Question B: Fable Idea 5 ([1, 8, 3*L, 128] matrix SDPA vs sdpa_decode)
  6. Question H: INKLING_VATTN_NOMASK=1 (Mask-free grouped GQA full attention at 11k)
"""
import os
import sys
import time
from pathlib import Path

SCRATCH = Path("~/src/inkling-research/wave-beta/carbon-scratch")
REPO = SCRATCH / "repo"
OUT_PATH = SCRATCH / "bench_step4_results.txt"

# Configure base production kernel env BEFORE importing repo modules
os.environ.update({
    "MLX_MAX_OPS_PER_BUFFER": "1000",
    "MLX_MAX_MB_PER_BUFFER": "4000",
    "INKLING_OVERLAP_EARLY": "1,2",
    "INKLING_ATTNFUSE_ATTN": "omlx",
    "INKLING_VATTN_ATTN": "omlx",
    "INKLING_MOE_FAST": "1",
    "INKLING_MOE_DD_FAST": "1",
    "INKLING_MOE_DD": "x",
    "INKLING_PREPROJ_A2": "1",
    "INKLING_FULLPROJ_A2": "3",
    "INKLING_MOE_K1N": "1",
    "INKLING_MOE_K1G": "2",
})

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "omlx_hook"))


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


sys.stdout = Tee(OUT_PATH)

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from omlx.custom_kernels.attention.fast import sdpa_decode
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.row_exact_qmv import quantized_linear as row_exact_linear

import attnfuse
import decode_bench as db
import lmhead
import moe
import overlap
import postmix
import preproj
import vattn


def bench_question_b_sdpa():
    print("=== 0. Question B: Fable Idea 5 ([1, 8, 3*L, 128] matrix SDPA vs omlx sdpa_decode) ===", flush=True)
    mx.random.seed(42)
    scale = 128 ** -0.5
    n_chain = 40
    for L in (3, 4):
        for S in (1028, 1024):
            q_dec = mx.random.normal((1, 24 * L, 1, 128)).astype(mx.bfloat16)
            k = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16)
            v = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16)
            mask_dec = (mx.random.normal((1, 24 * L, 1, S)) * 0.1).astype(mx.bfloat16)
            sinks_dec = (mx.random.normal((24 * L,)) * 0.5).astype(mx.bfloat16)

            q_mat = q_dec.reshape(1, 8, 3 * L, 128)
            mask_mat = mask_dec.reshape(1, 8, 3 * L, S)
            # With extra zero KV slot for exact per-(head,row) dynamic sinks
            k_ext = mx.concatenate([k, mx.zeros((1, 8, 1, 128), dtype=mx.bfloat16)], axis=2)
            v_ext = mx.concatenate([v, mx.zeros((1, 8, 1, 128), dtype=mx.bfloat16)], axis=2)
            mask_ext = mx.concatenate([mask_mat, sinks_dec.reshape(1, 8, 3 * L, 1)], axis=3)
            mx.eval(q_dec, k, v, mask_dec, sinks_dec, q_mat, mask_mat, k_ext, v_ext, mask_ext)

            # Verify exactness of extra-slot sink trick vs sdpa_decode
            ref = sdpa_decode(q_dec, k, v, scale, mask=mask_dec, sinks=sinks_dec).reshape(1, 8, 3 * L, 128)
            got_ext = mx.fast.scaled_dot_product_attention(q_mat, k_ext, v_ext, scale=scale, mask=mask_ext)
            mx.eval(ref, got_ext)
            diff_ext = float(mx.max(mx.abs(ref.astype(mx.float32) - got_ext.astype(mx.float32))).item())

            q_dec_list = [mx.random.normal((1, 24 * L, 1, 128)).astype(mx.bfloat16) for _ in range(n_chain)]
            q_mat_list = [qd.reshape(1, 8, 3 * L, 128) for qd in q_dec_list]
            mx.eval(*q_dec_list, *q_mat_list)

            def time_fn(fn_i, iters=25):
                for _ in range(4):
                    outs = [fn_i(i) for i in range(n_chain)]
                    mx.eval(outs)
                mx.synchronize()
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    outs = [fn_i(i) for i in range(n_chain)]
                    mx.eval(outs)
                    mx.synchronize()
                    ts.append((time.perf_counter() - t0) * 1e6 / n_chain)
                ts.sort()
                return ts[len(ts) // 2]

            t_omlx = time_fn(lambda i: sdpa_decode(q_dec_list[i], k, v, scale, mask=mask_dec, sinks=sinks_dec))
            t_mat_nosink = time_fn(lambda i: mx.fast.scaled_dot_product_attention(q_mat_list[i], k, v, scale=scale, mask=mask_mat))
            t_mat_extsink = time_fn(lambda i: mx.fast.scaled_dot_product_attention(q_mat_list[i], k_ext, v_ext, scale=scale, mask=mask_ext))
            print(f"  L={L} S={S}: sdpa_decode={t_omlx:5.1f} us/visit | matrix_sdpa(no_sink)={t_mat_nosink:5.1f} us | "
                  f"matrix_sdpa(exact_sink_col, max_diff={diff_ext:.2e})={t_mat_extsink:5.1f} us  "
                  f"(40-visit delta: {(t_mat_extsink - t_omlx)*40/1000:+.2f} ms)", flush=True)


def verify_fidelity(model):
    print("\n=== 1. Fidelity & Bit-Identity Verification ===", flush=True)
    # 1A. K2G bit-identity against K2E on NVFP4 (0, 7, 13) AND 4-bit affine (20, 23)
    bad_k2g = 0
    for li in (0, 7, 13, 20, 23):
        layer = model.model.layers[li]
        ex = layer.mlp.experts
        moe._prepare(ex)
        h = layer.mlp_conv.shape[0]
        res_s = []
        for rows in (1, 2, 3, 4):
            mx.random.seed(rows * 37 + li)
            x = (mx.random.normal((rows, h)) * 0.5).astype(mx.bfloat16)
            nat, w_real = layer.mlp.route(x)
            perm = mx.random.permutation(128).astype(mx.uint32)
            part = mx.stack([mx.concatenate([perm[4 + 4 * r: 8 + 4 * r], perm[:4]]) for r in range(rows)])
            same_r = mx.broadcast_to(nat[:1], nat.shape)
            w = w_real.astype(mx.float32)
            st = mx.random.normal((1, layer._conv_k - 1, h)).astype(mx.float32)
            rs = (mx.random.normal((1, rows, h)) * 3).astype(mx.bfloat16)
            for rname, ii in (("nat", nat), ("shared", part), ("same", same_r)):
                moe.K2G = 0
                r_h, r_xp = moe.fused_experts_conv(ex, x, ii, w, layer.mlp_conv, st, layer._conv_scale, rs)
                mx.eval(r_h, r_xp)
                moe.K2G = 1
                g_h, g_xp = moe.fused_experts_conv(ex, x, ii, w, layer.mlp_conv, st, layer._conv_scale, rs)
                mx.eval(g_h, g_xp)
                moe.K2G = 0
                ok = bool(mx.array_equal(r_h, g_h).item() and mx.array_equal(r_xp, g_xp).item())
                bad_k2g += not ok
                res_s.append(f"{rows}/{rname}:{'=' if ok else 'DIFF'}")
        print(f"  K2G layer {li:>2} ({ex.w2.mode}): " + " ".join(res_s), flush=True)
    assert bad_k2g == 0, f"K2G bit-identity failed ({bad_k2g})!"

    # 1B. oproj A2 fidelity + row-count invariance
    layer = model.model.layers[1]
    mx.random.seed(101)
    att4 = (mx.random.normal((1, 24, 4, 128)) * 0.5).astype(mx.bfloat16)
    y_full = (mx.random.normal((1, 4, 8600)) * 0.5).astype(mx.bfloat16)
    c3, c4 = layer.attn._cuts[2:4]
    # Wait: _cuts is (c0, c1, c2, c3, c4) -> gate is y[..., c3:c4]
    c3, c4 = layer.attn._cuts[3], layer.attn._cuts[4]
    gate4 = y_full[..., c3:c4]  # non-contiguous slice!
    mx.eval(att4, gate4)
    # Exact row-exact output: gate + row_exact_linear(o_proj)
    out_g = (att4.transpose(0, 2, 1, 3).reshape(1, 4, -1).astype(mx.float32) * mx.sigmoid(gate4.astype(mx.float32))).astype(mx.bfloat16)
    ref_op = row_exact_linear(layer.attn.o_proj, out_g)
    postmix.OPROJ_MODE = 2
    postmix.OPROJ = True
    for rpt in (16, 32):
        postmix._OP2_RPT = rpt
        got4 = postmix.gated_oproj(layer, att4, gate4)
        got2 = postmix.gated_oproj(layer, att4[:, :, :2, :], gate4[:, :2, :])
        mx.eval(ref_op, got4, got2)
        diff = float(mx.max(mx.abs(ref_op.astype(mx.float32) - got4.astype(mx.float32))).item())
        mean_d = float(mx.mean(mx.abs(ref_op.astype(mx.float32) - got4.astype(mx.float32))).item())
        rc_inv = bool(mx.array_equal(got4[:, :2, :], got2).item())
        print(f"  oproj_a2 (RPT={rpt}): max_abs={diff:.3e} mean_abs={mean_d:.3e} row_count_invariant(4->2)={rc_inv}", flush=True)
        assert rc_inv, "oproj_a2 failed row-count invariance!"
    postmix._OP2_RPT = 16
    postmix.OPROJ_MODE = 0
    postmix.OPROJ = False

    # 1C. lmhead_a2 fidelity + row-count invariance + standalone timing
    from omlx.patches.inkling2 import model as IM
    mx.random.seed(202)
    h4 = (mx.random.normal((1, 4, 2304)) * 0.8).astype(mx.bfloat16)
    mx.eval(h4)
    ref_lg = IM._logit_tail_compiled(row_exact_linear(model.lm_head, h4), model._softcap, model._vocab_bias)
    got_lg4 = lmhead.fused_logits_from_hidden(model, h4)
    got_lg2 = lmhead.fused_logits_from_hidden(model, h4[:, :2, :])
    mx.eval(ref_lg, got_lg4, got_lg2)
    rc_lm = bool(mx.array_equal(got_lg4[:, :2, :], got_lg2).item())
    unp = model.args.text.unpadded_vocab_size
    pad_ok = bool(mx.all(mx.isinf(got_lg4[:, :, unp:]) & (got_lg4[:, :, unp:] < 0)).item())
    r_valid = ref_lg[:, :, :unp]
    g_valid = got_lg4[:, :, :unp]
    max_dl = float(mx.max(mx.abs(r_valid - g_valid)).item())
    top1_eq = float(mx.mean((mx.argmax(ref_lg, axis=-1) == mx.argmax(got_lg4, axis=-1)).astype(mx.float32)).item())
    lp_r = ref_lg[0] - mx.logsumexp(ref_lg[0], axis=-1, keepdims=True)
    lp_g = got_lg4[0] - mx.logsumexp(got_lg4[0], axis=-1, keepdims=True)
    pr = mx.exp(lp_r)
    ok_m = mx.isfinite(lp_r) & mx.isfinite(lp_g)
    kl_lm = float(mx.mean(mx.sum(mx.where(ok_m, pr * (mx.where(ok_m, lp_r, 0.0) - mx.where(ok_m, lp_g, 0.0)), 0.0), axis=-1)).item())
    print(f"  lmhead_a2: top1_agree={100*top1_eq:.1f}% mean_KL={kl_lm:.3e} max_dlogit={max_dl:.3e} "
          f"pad_-inf={pad_ok} row_count_invariant(4->2)={rc_lm}", flush=True)
    assert rc_lm and pad_ok, "lmhead_a2 failed invariance or pad check!"

    # Standalone lm_head + _logit_tail microbench at L=2,3,4
    for L in (2, 3, 4):
        hL = h4[:, :L, :]
        mx.eval(hL)
        for _ in range(5):
            mx.eval(
                IM._logit_tail_compiled(row_exact_linear(model.lm_head, hL), model._softcap, model._vocab_bias),
                lmhead.fused_logits_from_hidden(model, hL),
            )
        mx.synchronize()
        ts_stock, ts_a2 = [], []
        for _ in range(25):
            t0 = time.perf_counter()
            o1 = IM._logit_tail_compiled(row_exact_linear(model.lm_head, hL), model._softcap, model._vocab_bias)
            mx.eval(o1)
            mx.synchronize()
            ts_stock.append((time.perf_counter() - t0) * 1e6)

            t0 = time.perf_counter()
            o2 = lmhead.fused_logits_from_hidden(model, hL)
            mx.eval(o2)
            mx.synchronize()
            ts_a2.append((time.perf_counter() - t0) * 1e6)
        ts_stock.sort()
        ts_a2.sort()
        print(f"  lmhead microbench L={L}: stock={ts_stock[12]:6.1f} us  lmhead_a2={ts_a2[12]:6.1f} us  "
              f"delta={ts_a2[12]-ts_stock[12]:+6.1f} us", flush=True)

    # 1D. vattn_gqa_rel (11k mask-free grouped GQA) fidelity + row-count invariance + 8-visit microbench
    mx.random.seed(303)
    S11 = 11264
    q_f = (mx.random.normal((1, 24, 4, 128)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3).transpose(0, 2, 1, 3)
    # Match exact model.py non-contiguous layout: [1, L, 24, 128].transpose(0, 2, 1, 3)
    q_raw = (mx.random.normal((1, 4, 24, 128)) * 0.5).astype(mx.bfloat16)
    q_f = q_raw.transpose(0, 2, 1, 3)
    k_f = (mx.random.normal((1, 8, S11, 128)) * 0.5).astype(mx.bfloat16)
    v_f = (mx.random.normal((1, 8, S11, 128)) * 0.5).astype(mx.bfloat16)
    rel_f = (mx.random.normal((1, 4, 24, 1024)) * 0.2).astype(mx.bfloat16)
    y_f = (mx.random.normal((1, 4, 8600)) * 0.5).astype(mx.bfloat16)
    sink_f = y_f[..., -24:]
    mx.eval(q_f, k_f, v_f, rel_f, sink_f)

    os.environ["INKLING_VATTN_NOMASK"] = "0"
    ref_va = vattn.verify_attention_sdpa(q_f, k_f, v_f, rel_f, sink_f, 128 ** -0.5, 0)
    got_va4 = vattn.verify_attention_gqa_rel(q_f, k_f, v_f, rel_f, sink_f, 128 ** -0.5)
    # Note: for L=2 at same KV prefix S11-4, slice k_f[:, :, :S11-2] so row 0..1 see exact same keys!
    got_va2 = vattn.verify_attention_gqa_rel(
        q_raw[:, :2].transpose(0, 2, 1, 3), k_f[:, :, :S11 - 2], v_f[:, :, :S11 - 2],
        rel_f[:, :2], y_f[:, :2, -24:], 128 ** -0.5)
    mx.eval(ref_va, got_va4, got_va2)
    diff_va = float(mx.max(mx.abs(ref_va.astype(mx.float32) - got_va4.astype(mx.float32))).item())
    mean_va = float(mx.mean(mx.abs(ref_va.astype(mx.float32) - got_va4.astype(mx.float32))).item())
    rc_va = bool(mx.array_equal(got_va4[:, :, :2, :], got_va2).item())
    print(f"  vattn_gqa_rel (S=11264, L=4): max_abs={diff_va:.3e} mean_abs={mean_va:.3e} row_count_invariant(4->2)={rc_va}", flush=True)
    assert rc_va, "vattn_gqa_rel failed row-count invariance!"

    for L in (3, 4):
        ql = q_raw[:, :L].transpose(0, 2, 1, 3)
        rl = rel_f[:, :L]
        sl = y_f[:, :L, -24:]
        mx.eval(ql, rl, sl)
        for kps in (32, 64, 128):
            os.environ["INKLING_VATTN_GQA_KPS"] = str(kps)
            for _ in range(4):
                mx.eval([vattn.verify_attention_gqa_rel(ql, k_f, v_f, rl, sl, 128 ** -0.5) for _ in range(8)])
            mx.synchronize()
            ts_g = []
            for _ in range(20):
                t0 = time.perf_counter()
                mx.eval([vattn.verify_attention_gqa_rel(ql, k_f, v_f, rl, sl, 128 ** -0.5) for _ in range(8)])
                mx.synchronize()
                ts_g.append((time.perf_counter() - t0) * 1e3)
            ts_g.sort()
            if kps == 64:
                os.environ["INKLING_VATTN_NOMASK"] = "0"
                ts_b = []
                for _ in range(20):
                    t0 = time.perf_counter()
                    mx.eval([vattn.verify_attention_sdpa(ql, k_f, v_f, rl, sl, 128 ** -0.5, 0) for _ in range(8)])
                    mx.synchronize()
                    ts_b.append((time.perf_counter() - t0) * 1e3)
                ts_b.sort()
                print(f"  8-visit full-attn @ S=11264 L={L}: stock_vattn={ts_b[10]:.3f} ms", flush=True)
            print(f"    vattn_gqa_rel (KPS={kps:>3}): {ts_g[10]:.3f} ms", flush=True)
    os.environ["INKLING_VATTN_GQA_KPS"] = "64"


def recompile_layers(model):
    """Refresh compiled _pre_exact / _post_exact closures on layers when toggling trace-time flags."""
    import weakref
    from omlx.patches.inkling2 import model as M
    for layer in model.model.layers:
        prx = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._pre(_p, *a))
        layer._post_compiled = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._post(_p, *a))
        layer._pre_exact = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._pre(_p, *a))
        layer._post_exact = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._post(_p, *a))


def apply_cfg(model, cfg):
    # Toggle flags cleanly
    postmix.OPROJ_MODE = cfg.get("oproj", 0)
    postmix.OPROJ = postmix.OPROJ_MODE > 0
    postmix._OP2_RPT = cfg.get("oproj_rpt", 16)

    preproj.LAYER0 = cfg.get("layer0", False)
    if preproj.LAYER0 and "_preproj_consts" not in model.model.layers[0].__dict__:
        preproj.prepare(model.model.layers[0])

    moe.K2G = cfg.get("k2g", 0)
    lmhead.ENABLED = cfg.get("lmhead", False)
    attnfuse._ATTN = cfg.get("attn", "omlx")
    os.environ["INKLING_VATTN_NOMASK"] = "1" if cfg.get("vattn_nomask", False) else "0"
    os.environ["INKLING_VATTN_GQA_KPS"] = str(cfg.get("vattn_kps", 64))
    overlap.EARLY = frozenset(cfg.get("early", (1, 2)))
    recompile_layers(model)


def time_blocks(model, ids, n_ctx, rows, n_blocks=35, warmup=5):
    cache = make_prompt_cache(model)
    # Chunked prefill for large n_ctx
    step = 2048
    for s in range(0, n_ctx, step):
        out_p = model(mx.array([ids[s:min(s + step, n_ctx)]]), cache=cache)
        mx.eval(out_p)
    mx.synchronize()

    # Synced blocks (through oMLX's verify wrapper bg._call_backbone_captured)
    ts_sync = []
    pos = n_ctx
    for i in range(warmup + n_blocks):
        blk = mx.array([ids[pos:pos + rows]])
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48])[0]
        mx.eval(out)
        mx.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            ts_sync.append(dt)
        model.mtp_partial_rollback(cache, 1, rows - 1)
        pos += 2

    # Pipelined blocks (bounded 2-in-flight queue, matching clean_audit.py)
    outs_p = []
    for _ in range(warmup):
        o = bg._call_backbone_captured(model, mx.array([ids[pos:pos + rows]]), cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48])[0]
        mx.async_eval(o)
        model.mtp_partial_rollback(cache, 1, rows - 1)
        pos += 2
        outs_p.append(o)
        if len(outs_p) > 2:
            mx.eval(outs_p.pop(0))
    mx.eval(outs_p)
    outs_p.clear()
    mx.synchronize()

    t_p0 = time.perf_counter()
    for _ in range(n_blocks):
        o = bg._call_backbone_captured(model, mx.array([ids[pos:pos + rows]]), cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48])[0]
        mx.async_eval(o)
        model.mtp_partial_rollback(cache, 1, rows - 1)
        pos += 2
        outs_p.append(o)
        if len(outs_p) > 2:
            mx.eval(outs_p.pop(0))
    mx.eval(outs_p)
    mx.synchronize()
    pipe_ms = (time.perf_counter() - t_p0) * 1e3 / n_blocks

    ts_sync.sort()
    return ts_sync[len(ts_sync) // 2], float(np.mean(ts_sync)), pipe_ms


def main():
    bench_question_b_sdpa()
    print("\nLoading model...", flush=True)
    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
    lmhead.install(model)
    lmhead.ENABLED = False  # off until enabled by cfg
    # Refresh layer 0 _oproj_ok too
    for layer in model.model.layers:
        if postmix.oproj_ok(layer):
            object.__setattr__(layer, "_oproj_ok", True)

    verify_fidelity(model)

    text = (REPO / "NOTES.md").read_text() * 6
    ids = tok.encode(text)

    configs_1k = [
        ("base",         dict()),
        ("+oproj_a2_16", dict(oproj=2, oproj_rpt=16)),
        ("+oproj_a2_32", dict(oproj=2, oproj_rpt=32)),
        ("+layer0",      dict(layer0=True)),
        ("+k2g",         dict(k2g=1)),
        ("+lmhead_a2",   dict(lmhead=True)),
        ("+gqa_mat",     dict(attn="gqa_mat")),
        ("+all_kernels", dict(oproj=2, oproj_rpt=16, layer0=True, k2g=1, lmhead=True, attn="gqa_mat")),
        ("+all+early2",  dict(oproj=2, oproj_rpt=16, layer0=True, k2g=1, lmhead=True, attn="gqa_mat", early=(2,))),
    ]

    print("\n=== 2. Interleaved In-Model Block Benchmarks @ ctx=1024 (3 rounds x 30 blocks) ===", flush=True)
    for rows in (3, 4, 2):
        print(f"\n--- ctx=1024, ROWS={rows} ---", flush=True)
        agg = {name: ([], []) for name, _ in configs_1k}
        for rnd in range(3):
            order = configs_1k if rnd % 2 == 0 else list(reversed(configs_1k))
            for name, cfg in order:
                apply_cfg(model, cfg)
                med_s, _, pipe_s = time_blocks(model, ids, 1024, rows, n_blocks=30, warmup=4)
                agg[name][0].append(med_s)
                agg[name][1].append(pipe_s)
        b_sync = float(np.mean(agg["base"][0]))
        b_pipe = float(np.mean(agg["base"][1]))
        for name, _ in configs_1k:
            ms_s = float(np.mean(agg[name][0]))
            ms_p = float(np.mean(agg[name][1]))
            print(f"  {name:<15}  synced={ms_s:6.3f} ms ({ms_s - b_sync:+6.3f})  "
                  f"pipelined={ms_p:6.3f} ms ({ms_p - b_pipe:+6.3f})  "
                  f"[rounds sync: {', '.join(f'{x:.2f}' for x in agg[name][0])}]", flush=True)

    configs_11k = [
        ("base_11k",       dict()),
        ("+vattn_nomask",  dict(vattn_nomask=True, vattn_kps=64)),
        ("+gqa_mat_11k",   dict(attn="gqa_mat")),
        ("+all_11k",       dict(oproj=2, oproj_rpt=16, layer0=True, k2g=1, lmhead=True, attn="gqa_mat", vattn_nomask=True, vattn_kps=64)),
        ("+all_11k+e2",    dict(oproj=2, oproj_rpt=16, layer0=True, k2g=1, lmhead=True, attn="gqa_mat", vattn_nomask=True, vattn_kps=64, early=(2,))),
    ]
    print("\n=== 3. Interleaved In-Model Block Benchmarks @ ctx=11264 (3 rounds x 25 blocks) ===", flush=True)
    for rows in (3, 4):
        print(f"\n--- ctx=11264, ROWS={rows} ---", flush=True)
        agg = {name: ([], []) for name, _ in configs_11k}
        for rnd in range(3):
            order = configs_11k if rnd % 2 == 0 else list(reversed(configs_11k))
            for name, cfg in order:
                apply_cfg(model, cfg)
                med_s, _, pipe_s = time_blocks(model, ids, 11264, rows, n_blocks=25, warmup=4)
                agg[name][0].append(med_s)
                agg[name][1].append(pipe_s)
        b_sync = float(np.mean(agg["base_11k"][0]))
        b_pipe = float(np.mean(agg["base_11k"][1]))
        for name, _ in configs_11k:
            ms_s = float(np.mean(agg[name][0]))
            ms_p = float(np.mean(agg[name][1]))
            print(f"  {name:<15}  synced={ms_s:6.3f} ms ({ms_s - b_sync:+6.3f})  "
                  f"pipelined={ms_p:6.3f} ms ({ms_p - b_pipe:+6.3f})  "
                  f"[rounds sync: {', '.join(f'{x:.2f}' for x in agg[name][0])}]", flush=True)


if __name__ == "__main__":
    main()
