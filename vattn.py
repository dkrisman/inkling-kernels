"""Verify-row attention for Inkling 2 MTP (INKLING_KERNELS=...,vattn; live).

oMLX's row-exact verify runs each of the L verify rows as its own decode attention
(`kernels._decode_attention`): per row a bias-mask build (relative band + zeros) and an MLX
SDPA, ~4 dispatches per row, 3 rows per visit, 48 visits per forward.

Live path (`verify_attention_sdpa`): the rows become heads. One small kernel lays out
q [1, Hq*L, 1, D] ordered (kv head, group, row) so MLX's GQA mapping still picks each row's KV
head, the per-(head, row) sinks, and an additive mask [1, Hq*L, 1, S] with each row's relative
bias, causal limit and window; then a single MLX SDPA with those sinks. Full-attention visits
are bit-identical to oMLX's path; sliding visits differ by bf16 rounding (one SDPA covers all
rows' keys, masked, instead of exactly 1024 per row).

`verify_attention` (flash-decode pass 1 + merge) is a tried alternative kept for reference: a
custom kernel lost to MLX's tuned SDPA vector kernel at these shapes (see NOTES.md).
"""

from __future__ import annotations

import logging

import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")

CH = 256          # keys per inner chunk (one per thread)
NT = 256          # threads per threadgroup
SPLIT_KEYS = 1024 # keys per threadgroup when a visit is split (long contexts)

# One threadgroup per (KV head, split): loops over 256-key chunks with an online softmax.
# Phase 1: one thread per key computes all NQ = L*G scores (queries in threadgroup memory).
# Phase 2: threads split the 128 dims (two halves of the chunk's keys) and accumulate p*v.
# FINAL (one split): applies the per-row sink and writes the output; otherwise partials.
_P1 = """
    const uint NQ = L * G;
    uint tg = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
    uint sgi = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    int S = int(k_shape[2]);
    uint nsp = FINAL ? 1u : (uint(S) + SPK - 1) / SPK;
    uint kvh = tg / nsp, sp = tg % nsp;
    int js = FINAL ? 0 : int(sp * SPK), je = FINAL ? S : min(S, js + int(SPK));
    float scale = params[0];
    threadgroup float qs[NQ][128];
    threadgroup half pr[NQ][CH];
    threadgroup float red[NQ][NT / 32];
    threadgroup float hsum[NQ][128];
    for (uint i = tid; i < NQ * 128; i += NT) {
        uint n = i / 128, d = i % 128, r = n / G, h = kvh * G + n % G;
        qs[n][d] = float(q[h * q_strides[1] + r * q_strides[2] + d * q_strides[3]]) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device auto* kb = k + kvh * k_strides[1];
    const device auto* vb = v + kvh * v_strides[1];
    float m[NQ], l[NQ], acc[NQ];       // running stats (uniform per query) and this thread's dim
    for (uint n = 0; n < NQ; ++n) { m[n] = -INFINITY; l[n] = 0.0f; acc[n] = 0.0f; }
    uint d = tid % 128, half_ = tid / 128;
    for (int c0 = js; c0 < je; c0 += CH) {
        int j = c0 + int(tid);
        float sc[NQ];
        bool live_j = j < je;
        if (live_j) {
            const device auto* kr = kb + j * k_strides[2];
            for (uint n = 0; n < NQ; ++n) sc[n] = 0.0f;
            for (uint e = 0; e < 128; ++e) {
                float kv_ = float(kr[e * k_strides[3]]);
                for (uint n = 0; n < NQ; ++n) sc[n] += qs[n][e] * kv_;
            }
        }
        for (uint n = 0; n < NQ; ++n) {
            uint r = n / G, h = kvh * G + n % G;
            int dist = S - int(L) + int(r) - j;          // backward distance for row r
            bool ok = live_j && dist >= 0 && !(W > 0 && dist >= int(W));
            float s = ok ? sc[n] + (dist < int(R) ? float(rel[r * rel_strides[1] + h * rel_strides[2] + dist * rel_strides[3]]) : 0.0f) : -INFINITY;
            sc[n] = s;
            float mx_ = simd_max(s);
            if (lane == 0) red[n][sgi] = mx_;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float cm[NQ];
        for (uint n = 0; n < NQ; ++n) {
            float mm = -INFINITY;
            for (uint t = 0; t < NT / 32; ++t) mm = max(mm, red[n][t]);
            cm[n] = max(m[n], mm);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint n = 0; n < NQ; ++n) {
            float p = sc[n] == -INFINITY ? 0.0f : exp(sc[n] - cm[n]);
            pr[n][tid] = half(p);
            float ps = simd_sum(p);
            if (lane == 0) red[n][sgi] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int cn = min(int(CH), je - c0);
        for (uint n = 0; n < NQ; ++n) {
            float ss = 0.0f;
            for (uint t = 0; t < NT / 32; ++t) ss += red[n][t];
            float corr = m[n] == -INFINITY ? 0.0f : exp(m[n] - cm[n]);
            l[n] = l[n] * corr + ss;
            acc[n] *= corr;
            m[n] = cm[n];
        }
        for (int jj = int(half_); jj < cn; jj += 2) {
            float vv = float(vb[(c0 + jj) * v_strides[2] + d * v_strides[3]]);
            for (uint n = 0; n < NQ; ++n) acc[n] += float(pr[n][jj]) * vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // join the two halves of the dims' key sets
    if (half_ == 1) for (uint n = 0; n < NQ; ++n) hsum[n][d] = acc[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (half_ == 0) {
        for (uint n = 0; n < NQ; ++n) {
            float a = acc[n] + hsum[n][d];
            uint r = n / G, h = kvh * G + n % G;
            //FIN{
                float snk = float(sink[r * sink_strides[1] + h * sink_strides[2]]);
                float mm = max(m[n], snk);
                float den = l[n] * exp(m[n] - mm) + exp(snk - mm);
                float num = a * exp(m[n] - mm);
                out[(r * HQ + h) * 128 + d] = static_cast<OUT_T>(num / den);
            //}FIN
            //PART{
                uint o = tg * NQ + n;
                pacc[o * 128 + d] = a;
                if (d == 0) { pm[o] = m[n]; pl[o] = l[n]; }
            //}PART
        }
    }
"""
_P2 = """
    // one threadgroup per (row r, query head h); one thread per dim
    const uint NQ = L * G;
    uint og = threadgroup_position_in_grid.x, d = thread_position_in_threadgroup.x;
    uint r = og / HQ, h = og % HQ;
    int S = int(kshape[2]);
    uint nch = (uint(S) + SPK - 1) / SPK;
    uint kvh = h / G, n = r * G + h % G;
    float snk = float(sink[r * sink_strides[1] + h * sink_strides[2]]);
    float mm = snk;
    for (uint c = 0; c < nch; ++c) mm = max(mm, pm[(kvh * nch + c) * NQ + n]);
    float ll = exp(snk - mm), aa = 0.0f;
    for (uint c = 0; c < nch; ++c) {
        uint o = (kvh * nch + c) * NQ + n;
        float w = exp(pm[o] - mm);
        ll += pl[o] * w;
        aa += pacc[o * 128 + d] * w;
    }
    out[(r * HQ + h) * 128 + d] = static_cast<OUT_T>(aa / ll);
"""

_K = {}


def _variant(src, keep, drop):
    import re
    src = re.sub(r"//%s\{.*?//\}%s" % (drop, drop), "", src, flags=re.S)
    return src.replace("//%s{" % keep, "").replace("//}%s" % keep, "")


def _kernels():
    if not _K:
        _K["fin"] = mx.fast.metal_kernel(name="ik_vattn_fin", input_names=["q", "k", "v", "rel", "sink", "params"],
                                         output_names=["out"], source=_variant(_P1, "FIN", "PART"),
                                         ensure_row_contiguous=False)
        _K["p1"] = mx.fast.metal_kernel(name="ik_vattn_p1", input_names=["q", "k", "v", "rel", "sink", "params"],
                                        output_names=["pm", "pl", "pacc"], source=_variant(_P1, "PART", "FIN"),
                                        ensure_row_contiguous=False)
        _K["p2"] = mx.fast.metal_kernel(name="ik_vattn_p2",
                                        input_names=["pm", "pl", "pacc", "sink", "kshape"],
                                        output_names=["out"], source=_P2,
                                        ensure_row_contiguous=False)
    return _K


def verify_attention(q, k, v, rel, sink, scale, window):
    """Row-exact verify attention for all L rows: q [1, Hq, L, 128]; k, v [1, Hkv, S, 128];
    rel [1, L, Hq, R]; sink [1, L, Hq]. Returns [1, Hq, L, 128] (a transposed view)."""
    _, hq, L, d = q.shape
    hkv, S = int(k.shape[1]), int(k.shape[2])
    g = hq // hkv
    R = int(rel.shape[-1])
    K = _kernels()
    params = mx.array([float(scale)], dtype=mx.float32)
    nq = L * g
    t = [("L", L), ("G", g), ("CH", CH), ("NT", NT), ("W", int(window or 0)), ("R", R), ("HQ", hq),
         ("OUT_T", q.dtype), ("SPK", SPLIT_KEYS)]
    if S <= 2 * SPLIT_KEYS:
        out, = K["fin"](inputs=[q, k, v, rel, sink, params], template=t + [("FINAL", 1)],
                        grid=(hkv * NT, 1, 1), threadgroup=(NT, 1, 1),
                        output_shapes=[(1, L, hq, 128)], output_dtypes=[q.dtype])
        return out.transpose(0, 2, 1, 3)
    nsp = (S + SPLIT_KEYS - 1) // SPLIT_KEYS
    pm, pl, pacc = K["p1"](inputs=[q, k, v, rel, sink, params], template=t + [("FINAL", 0)],
                           grid=(hkv * nsp * NT, 1, 1), threadgroup=(NT, 1, 1),
                           output_shapes=[(hkv * nsp * nq,), (hkv * nsp * nq,), (hkv * nsp * nq * 128,)],
                           output_dtypes=[mx.float32, mx.float32, mx.float32])
    kshape = mx.array([1, hkv, S, d], dtype=mx.int32)
    out, = K["p2"](inputs=[pm, pl, pacc, sink, kshape],
                   template=[("L", L), ("G", g), ("SPK", SPLIT_KEYS), ("HQ", hq), ("OUT_T", q.dtype)],
                   grid=(L * hq * 128, 1, 1), threadgroup=(128, 1, 1),
                   output_shapes=[(1, L, hq, 128)], output_dtypes=[q.dtype])
    return out.transpose(0, 2, 1, 3)


# Rows as heads: one kernel lays out q [1, Hq*L, 1, D] (ordered kv head, group, row, so MLX's
# GQA mapping head // (Hq*L/Hkv) still picks the right KV head), the per-(head, row) sinks, and
# an additive mask [1, Hq*L, 1, S] carrying each row's relative bias, causal limit and window.
# Then one MLX SDPA call with those sinks: per row the same math as _decode_attention.
_PREP = """
    uint gid = thread_position_in_grid.x;
    int S = int(kshape[2]);
    uint total = HQ * L * uint(S);
    if (gid < total) {
        uint hr = gid / uint(S), j = gid % uint(S);
        uint h = hr / L, r = hr % L;
        int dist = S - int(L) + int(r) - int(j);
        float bias;
        if (dist < 0 || (W > 0 && dist >= int(W))) bias = -INFINITY;
        else if (dist < int(R)) bias = float(rel[r * rel_strides[1] + h * rel_strides[2] + dist * rel_strides[3]]);
        else bias = 0.0f;
        mask[gid] = static_cast<OUT_T>(bias);
    }
    if (gid < HQ * L * 128) {
        uint hr = gid / 128, d = gid % 128, h = hr / L, r = hr % L;
        qo[gid] = q[h * q_strides[1] + r * q_strides[2] + d * q_strides[3]];
    }
    if (gid < HQ * L) {
        uint h = gid / L, r = gid % L;
        so[gid] = static_cast<OUT_T>(sink[r * sink_strides[1] + h * sink_strides[2]]);
    }
"""


_VFA = __import__("vfa") if os.environ.get("INKLING_VATTN_FA", "0") == "1" else None
LONG_MIN = int(os.environ.get("INKLING_VATTN_LONG_MIN", "0") or 0)


def verify_attention_sdpa(q, k, v, rel, sink, scale, window):
    if _VFA is not None and _VFA.ok(q, k, window):       # INKLING_VATTN_FA: full attention, no dense mask
        return _VFA.attention(q, k, v, rel, sink, scale)
    _, hq, L, d = q.shape
    S = int(k.shape[2])
    R = int(rel.shape[-1])
    if "prep" not in _K:
        _K["prep"] = mx.fast.metal_kernel(name="ik_vattn_prep", input_names=["q", "rel", "sink", "kshape"],
                                          output_names=["mask", "qo", "so"], source=_PREP,
                                          ensure_row_contiguous=False)
    kshape = mx.array([1, int(k.shape[1]), S, d], dtype=mx.int32)
    n = max(hq * L * S, hq * L * 128)
    mask, qo, so = _K["prep"](inputs=[q, rel, sink, kshape],
                              template=[("HQ", hq), ("L", L), ("W", int(window or 0)), ("R", R), ("OUT_T", q.dtype)],
                              grid=(n, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(1, hq * L, 1, S), (1, hq * L, 1, d), (hq * L,)],
                              output_dtypes=[q.dtype, q.dtype, q.dtype])
    if os.environ.get("INKLING_VATTN_ATTN") == "omlx":   # oMLX's native decode SDPA (experiment)
        from omlx.custom_kernels.attention.fast import sdpa_decode
        out = sdpa_decode(qo, k, v, scale, mask=mask, sinks=so)
    else:
        out = mx.fast.scaled_dot_product_attention(qo, k, v, scale=scale, mask=mask, sinks=so)
    return out.reshape(1, hq, L, d)


def eligible(q, k, rel, left_padding) -> bool:
    return (
        q.shape[0] == 1 and 2 <= q.shape[2] <= min(16, int(__import__("os").environ.get("INKLING_WIDE_ROWS", "16"))) and left_padding is None
        and q.shape[3] == 128 and k.shape[3] == 128 and q.shape[1] % k.shape[1] == 0
        and q.shape[2] * (q.shape[1] // k.shape[1]) <= 3 * min(16, int(__import__("os").environ.get("INKLING_WIDE_ROWS", "16")))
        and q.dtype in (mx.bfloat16, mx.float16)
    )


_ORIG = {}


def install_text_model(text_model) -> int:
    """Route row-exact verify attention (batch 1, 2-8 rows) through verify_attention.
    Opted in on looped checkpoints (Inkling 2 Mini) only."""
    from omlx.patches.inkling2 import kernels as KN
    from omlx.patches.qwen35_verify_qmm import is_row_exact_armed

    if not getattr(text_model.args, "loop_config", None):
        return 0
    object.__setattr__(text_model, "_vattn_on", True)
    if "bsa" not in _ORIG:
        orig = _ORIG["bsa"] = KN.banded_sink_attention

        # oMLX 0.8.5 passes ``tails`` (ragged batch rows); a row-exact verify block is one request, so it has none
        def banded_sink_attention(q, k, v, rel, sink, *, scale, window=0, left_padding=None, **kw):
            if kw.get("tails") is None and is_row_exact_armed() and eligible(q, k, rel, left_padding):
                return verify_attention_sdpa(q, k, v, rel, sink, scale, window)
            return orig(q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding, **kw)

        KN.banded_sink_attention = banded_sink_attention
    # oMLX 0.8.4 and 0.8.5 send full-attention visits with >= 32K keys to its own long-decode attention before
    # banded_sink_attention; on row-exact verify rows ours is faster (64K context: 3-row block
    # 14.28 -> see NOTES), so those rows skip it and reach the patched banded_sink_attention.
    # INKLING_VATTN_Q8_DENSE=S (experiment): with oMLX's 8-bit KV cache (affine8) its attend() runs decode-sized
    # queries in its own kernel over the codes. On a short history that is slower than the SDPA above (
    # -11% decode with the packed cache), so row-exact verify rows over at most S keys decline it: attend() then
    # dequantizes K and V (S keys, cheap) and reaches the patched banded_sink_attention, in the cache's rotated space.
    q8_max = int(os.environ.get("INKLING_VATTN_Q8_DENSE", "0") or 0)
    if q8_max > 0 and hasattr(KN, "q8_decode_ok") and "q8ok" not in _ORIG:
        orig_q8 = _ORIG["q8ok"] = KN.q8_decode_ok

        def q8_decode_ok(q, kv):
            # the history by the cache's size(): its physical end, for a single cache and for a batch one. Not
            # ``offset`` (a batch cache's is per row and relative: a lane's 110k keys read as 0 and were
            # dequantized every cycle, +20 GB with three such requests) and not the packed state's capacity
            # (newly appended keys wait outside it: an 11k history read as short on its first cycles)
            if is_row_exact_armed() and q.shape[0] == 1 and 2 <= q.shape[2] <= 16:
                try:
                    if int(kv.size()) <= q8_max:
                        return False
                except Exception:
                    pass
            return orig_q8(q, kv)

        KN.q8_decode_ok = q8_decode_ok
    from omlx.patches.inkling2 import model as M
    if hasattr(M.Inkling2Attention, "_long_attention") and "long" not in _ORIG:
        orig_long = _ORIG["long"] = M.Inkling2Attention._long_attention

        def _long_attention(self, q, k, v, rel, sink, left_padding):
            # INKLING_VATTN_LONG_MIN=S (default 0 = off): from S keys the rows go to oMLX's long path after
            # all. Per visit it is faster than the masked SDPA from ~130k keys (850k keys: 4.3 ms against 11.7).
            if is_row_exact_armed() and eligible(q, k, rel, left_padding) and not (0 < LONG_MIN <= k.shape[2]):
                return None
            return orig_long(self, q, k, v, rel, sink, left_padding)

        M.Inkling2Attention._long_attention = _long_attention
    return len(text_model.layers)


def install(model) -> int:
    return install_text_model(model.model)
