#!/usr/bin/env python3
"""Step 4B: Surgical follow-up benchmarks on the 4 targeted insights from bench_step4:
  1. Why Fable Idea 5 (gqa_mat) added +4.1 ms in-model: prove MLX SDPA strided-KVCache fallback!
  2. K2G WITHOUT init_value=0 (self-resetting persistent ctr -> 0 fill_gpu launches instead of 192!)
  3. gated_oproj row-major high-occupancy (OPROJ_MODE=1 with TG=128/256, RPS=2 -> 288 TGs)
  4. 11k vattn_gqa_rel with HQ=48 (L queries/TG -> 28 float regs, zero register spill, zero 4MB mask!)
"""
import os
import sys
import time
import weakref
from pathlib import Path

SCRATCH = Path("~/src/inkling-research/wave-beta/carbon-scratch")
REPO = SCRATCH / "repo"
OUT_PATH = SCRATCH / "bench_step4b_results.txt"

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

import attnfuse
import decode_bench as db
import lmhead
import moe
import overlap
import postmix
import preproj
import vattn


def check_strided_kv_sdpa():
    print("=== 0. Root Cause of Fable Idea 5 (+4.1 ms): Contiguous vs Strided Ring-Buffer K/V ===", flush=True)
    mx.random.seed(7)
    L = 3
    S = 1028
    cap = 1280
    scale = 128 ** -0.5
    q_list = [mx.random.normal((1, 8, 3 * L, 128)).astype(mx.bfloat16) for _ in range(40)]
    q_dec_list = [q.reshape(1, 24 * L, 1, 128) for q in q_list]
    kb = mx.random.normal((1, 8, cap, 128)).astype(mx.bfloat16)
    vb = mx.random.normal((1, 8, cap, 128)).astype(mx.bfloat16)
    k_slice = kb[:, :, :S, :]
    v_slice = vb[:, :, :S, :]
    k_contig = mx.contiguous(k_slice)
    v_contig = mx.contiguous(v_slice)
    mask_mat = (mx.random.normal((1, 8, 3 * L, S)) * 0.1).astype(mx.bfloat16)
    mask_dec = mask_mat.reshape(1, 24 * L, 1, S)
    sinks = mx.zeros((24 * L,), dtype=mx.bfloat16)
    mx.eval(*q_list, *q_dec_list, kb, vb, k_contig, v_contig, mask_mat, mask_dec, sinks)

    def t40(fn):
        for _ in range(4):
            mx.eval([fn(i) for i in range(40)])
        mx.synchronize()
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            mx.eval([fn(i) for i in range(40)])
            mx.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        return ts[10]

    ms_omlx_slice = t40(lambda i: sdpa_decode(q_dec_list[i], k_slice, v_slice, scale, mask=mask_dec, sinks=sinks))
    ms_mat_contig = t40(lambda i: mx.fast.scaled_dot_product_attention(q_list[i], k_contig, v_contig, scale=scale, mask=mask_mat))
    ms_mat_slice = t40(lambda i: mx.fast.scaled_dot_product_attention(q_list[i], k_slice, v_slice, scale=scale, mask=mask_mat))
    print(f"  40 visits (L=3, S=1028): omlx sdpa_decode (strided K/V) = {ms_omlx_slice:6.3f} ms ({ms_omlx_slice*25:5.1f} us/visit)", flush=True)
    print(f"  40 visits (L=3, S=1028): MLX matrix SDPA  (contig  K/V) = {ms_mat_contig:6.3f} ms ({ms_mat_contig*25:5.1f} us/visit)", flush=True)
    print(f"  40 visits (L=3, S=1028): MLX matrix SDPA  (strided K/V) = {ms_mat_slice:6.3f} ms ({ms_mat_slice*25:5.1f} us/visit)", flush=True)


def recompile_layers(model):
    from omlx.patches.inkling2 import model as M
    for layer in model.model.layers:
        prx = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._pre(_p, *a))
        layer._post_compiled = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._post(_p, *a))
        layer._pre_exact = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._pre(_p, *a))
        layer._post_exact = mx.compile(lambda *a, _p=prx: M.Inkling2Layer._post(_p, *a))


def apply_cfg(model, cfg):
    postmix.OPROJ_MODE = cfg.get("oproj", 0)
    postmix.OPROJ = postmix.OPROJ_MODE > 0
    postmix._OP_TG = cfg.get("op_tg", 1024)
    postmix._OP_RPS = cfg.get("op_rps", 1)

    preproj.LAYER0 = cfg.get("layer0", False)
    if preproj.LAYER0 and "_preproj_consts" not in model.model.layers[0].__dict__:
        preproj.prepare(model.model.layers[0])

    moe.K2G = cfg.get("k2g", 0)
    os.environ["INKLING_VATTN_NOMASK"] = "1" if cfg.get("vattn_nomask", False) else "0"
    os.environ["INKLING_VATTN_GQA_KPS"] = str(cfg.get("vattn_kps", 128))
    overlap.EARLY = frozenset(cfg.get("early", (1, 2)))
    overlap.EVERY = cfg.get("every", 4)
    recompile_layers(model)


def time_blocks(model, ids, n_ctx, rows, n_blocks=30, warmup=4):
    cache = make_prompt_cache(model)
    step = 2048
    for s in range(0, n_ctx, step):
        mx.eval(model(mx.array([ids[s:min(s + step, n_ctx)]]), cache=cache))
    mx.synchronize()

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
    return ts_sync[len(ts_sync) // 2], pipe_ms


def main():
    check_strided_kv_sdpa()
    print("\nLoading model...", flush=True)
    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
    for layer in model.model.layers:
        if postmix.oproj_ok(layer):
            object.__setattr__(layer, "_oproj_ok", True)

    # 1. Verify K2G multi-call bit-identity (self-resetting ctr across 10 consecutive calls!)
    print("\n=== 1. K2G Self-Resetting ctr Multi-Call Bit-Identity ===", flush=True)
    for li in (0, 7, 20, 23):
        layer = model.model.layers[li]
        ex = layer.mlp.experts
        moe._prepare(ex)
        h = layer.mlp_conv.shape[0]
        for rows in (2, 3, 4):
            mx.random.seed(rows * 53 + li)
            for call_idx in range(5):
                x = (mx.random.normal((rows, h)) * 0.5).astype(mx.bfloat16)
                ii, w_r = layer.mlp.route(x)
                st = mx.random.normal((1, layer._conv_k - 1, h)).astype(mx.float32)
                rs = (mx.random.normal((1, rows, h)) * 3).astype(mx.bfloat16)
                moe.K2G = 0
                r_h, r_xp = moe.fused_experts_conv(ex, x, ii, w_r, layer.mlp_conv, st, layer._conv_scale, rs)
                mx.eval(r_h, r_xp)
                moe.K2G = 1
                g_h, g_xp = moe.fused_experts_conv(ex, x, ii, w_r, layer.mlp_conv, st, layer._conv_scale, rs)
                mx.eval(g_h, g_xp)
                moe.K2G = 0
                assert mx.array_equal(r_h, g_h).item() and mx.array_equal(r_xp, g_xp).item(), f"K2G mismatch li={li} rows={rows} call={call_idx}"
    print("  PASS: 60/60 consecutive multi-call checks bit-identical!", flush=True)

    # 2. Verify HQ=48 (true full-attention shape!) vattn_gqa_rel @ S=11264
    print("\n=== 2. True HQ=48 (G=6) Full-Attention 8-Visit Microbench @ S=11264 ===", flush=True)
    mx.random.seed(99)
    S11 = 11264
    q_raw = (mx.random.normal((1, 4, 48, 128)) * 0.5).astype(mx.bfloat16)
    kb11 = (mx.random.normal((1, 8, 11520, 128)) * 0.5).astype(mx.bfloat16)
    vb11 = (mx.random.normal((1, 8, 11520, 128)) * 0.5).astype(mx.bfloat16)
    k_f = kb11[:, :, :S11, :]
    v_f = vb11[:, :, :S11, :]
    rel_f = (mx.random.normal((1, 4, 48, 1024)) * 0.2).astype(mx.bfloat16)
    y_f = (mx.random.normal((1, 4, 11672)) * 0.5).astype(mx.bfloat16)
    sink_f = y_f[..., -48:]
    mx.eval(q_raw, kb11, vb11, rel_f, y_f)

    ref_va = vattn.verify_attention_sdpa(q_raw.transpose(0, 2, 1, 3), k_f, v_f, rel_f, sink_f, 128 ** -0.5, 0)
    got_va = vattn.verify_attention_gqa_rel(q_raw.transpose(0, 2, 1, 3), k_f, v_f, rel_f, sink_f, 128 ** -0.5)
    got_va2 = vattn.verify_attention_gqa_rel(
        q_raw[:, :2].transpose(0, 2, 1, 3), kb11[:, :, :S11 - 2, :], vb11[:, :, :S11 - 2, :],
        rel_f[:, :2], y_f[:, :2, -48:], 128 ** -0.5)
    mx.eval(ref_va, got_va, got_va2)
    diff_va = float(mx.max(mx.abs(ref_va.astype(mx.float32) - got_va.astype(mx.float32))).item())
    rc_va = bool(mx.array_equal(got_va[:, :, :2, :], got_va2).item())
    print(f"  HQ=48 S=11264 fidelity: max_abs={diff_va:.3e} row_count_invariant={rc_va}", flush=True)
    assert rc_va

    for L in (3, 4):
        ql = q_raw[:, :L].transpose(0, 2, 1, 3)
        rl = rel_f[:, :L]
        sl = y_f[:, :L, -48:]
        mx.eval(ql, rl, sl)
        os.environ["INKLING_VATTN_NOMASK"] = "0"
        for _ in range(4):
            mx.eval([vattn.verify_attention_sdpa(ql, k_f, v_f, rl, sl, 128 ** -0.5, 0) for _ in range(8)])
        mx.synchronize()
        ts_b = []
        for _ in range(20):
            t0 = time.perf_counter()
            mx.eval([vattn.verify_attention_sdpa(ql, k_f, v_f, rl, sl, 128 ** -0.5, 0) for _ in range(8)])
            mx.synchronize()
            ts_b.append((time.perf_counter() - t0) * 1e3)
        ts_b.sort()
        print(f"  8-visit HQ=48 @ S=11264 L={L}: stock_vattn={ts_b[10]:.3f} ms", flush=True)
        for kps in (64, 128, 256):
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
            print(f"    vattn_gqa_rel (KPS={kps:>3}): {ts_g[10]:.3f} ms ({ts_g[10]-ts_b[10]:+.3f} ms)", flush=True)

    text = (REPO / "NOTES.md").read_text() * 6
    ids = tok.encode(text)

    configs_1k = [
        ("base",           dict()),
        ("+layer0",        dict(layer0=True)),
        ("+k2g_nofill",    dict(k2g=1)),
        ("+op1_256_1",     dict(oproj=1, op_tg=256, op_rps=1)),
        ("+op1_128_2",     dict(oproj=1, op_tg=128, op_rps=2)),
        ("+early2_ev4",    dict(early=(2,), every=4)),
        ("+early2_ev6",    dict(early=(2,), every=6)),
        ("+l0+k2g+e2",     dict(layer0=True, k2g=1, early=(2,), every=4)),
    ]

    print("\n=== 3. Interleaved In-Model Block Benchmarks @ ctx=1024 (3 rounds x 30 blocks) ===", flush=True)
    for rows in (3, 4, 2):
        print(f"\n--- ctx=1024, ROWS={rows} ---", flush=True)
        agg = {name: ([], []) for name, _ in configs_1k}
        for rnd in range(3):
            order = configs_1k if rnd % 2 == 0 else list(reversed(configs_1k))
            for name, cfg in order:
                apply_cfg(model, cfg)
                med_s, pipe_s = time_blocks(model, ids, 1024, rows, n_blocks=30, warmup=4)
                agg[name][0].append(med_s)
                agg[name][1].append(pipe_s)
        b_sync = float(np.mean(agg["base"][0]))
        b_pipe = float(np.mean(agg["base"][1]))
        for name, _ in configs_1k:
            ms_s = float(np.mean(agg[name][0]))
            ms_p = float(np.mean(agg[name][1]))
            print(f"  {name:<15}  synced={ms_s:6.3f} ms ({ms_s - b_sync:+6.3f})  "
                  f"pipelined={ms_p:6.3f} ms ({ms_p - b_pipe:+6.3f})  "
                  f"[sync: {', '.join(f'{x:.2f}' for x in agg[name][0])}]", flush=True)

    configs_11k = [
        ("base_11k",          dict()),
        ("+vattn_hq48_128",   dict(vattn_nomask=True, vattn_kps=128)),
        ("+vattn_hq48_256",   dict(vattn_nomask=True, vattn_kps=256)),
        ("+l0+vattn+e2_11k",  dict(layer0=True, vattn_nomask=True, vattn_kps=128, early=(2,), every=4)),
    ]
    print("\n=== 4. Interleaved In-Model Block Benchmarks @ ctx=11264 (3 rounds x 25 blocks) ===", flush=True)
    for rows in (3, 4):
        print(f"\n--- ctx=11264, ROWS={rows} ---", flush=True)
        agg = {name: ([], []) for name, _ in configs_11k}
        for rnd in range(3):
            order = configs_11k if rnd % 2 == 0 else list(reversed(configs_11k))
            for name, cfg in order:
                apply_cfg(model, cfg)
                med_s, pipe_s = time_blocks(model, ids, 11264, rows, n_blocks=25, warmup=4)
                agg[name][0].append(med_s)
                agg[name][1].append(pipe_s)
        b_sync = float(np.mean(agg["base_11k"][0]))
        b_pipe = float(np.mean(agg["base_11k"][1]))
        for name, _ in configs_11k:
            ms_s = float(np.mean(agg[name][0]))
            ms_p = float(np.mean(agg[name][1]))
            print(f"  {name:<17}  synced={ms_s:6.3f} ms ({ms_s - b_sync:+6.3f})  "
                  f"pipelined={ms_p:6.3f} ms ({ms_p - b_pipe:+6.3f})  "
                  f"[sync: {', '.join(f'{x:.2f}' for x in agg[name][0])}]", flush=True)


if __name__ == "__main__":
    main()
