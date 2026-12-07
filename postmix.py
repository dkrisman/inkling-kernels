"""Post-attention chain of an Inkling 2 layer visit as two kernels (``Inkling2Layer._post``).

After ``attn.output`` (gate + o_proj) the stock ``_post`` runs, for 1..MAX_ROWS rows:

  short_conv(+residual) -> unit RMS -> attention-residual mix (mlp_input) -> [loop controller]
  -> mlp_norm + casts -> router matmul (FP32) -> top-k            (~8 dependent kernels)

Here:
  P1  one threadgroup per row: short conv + residual, unit RMS, the mix and (without a loop
      controller) mlp_norm; writes the residual, the conv's padded window and the expert input.
  P2  router logits, 8 experts per threadgroup (all rows share each weight load); the last
      threadgroup to finish (atomic counter) does the top-k exactly as kernels.route_topk.

Loop visits keep the controller (loopmix) and the stock mlp_norm between P1 and P2.
The conv follows kernels.short_conv statement by statement; the mix follows
kernels._attn_res_kernel's arithmetic order (same TG); RMS reductions and the router dot
products use their own summation order (FP32 last-bit differences from stock).
Rows are computed independently (row-exact for MTP verify).
"""

from __future__ import annotations

import os

import mlx.core as mx


def _LW(layer):
    """Loop-controller weights (down, gain_forget) in loopmix's kernel layout when loopmix converted
    them (kept beside the originals, which oMLX's own loop path reads, 0.8.4 and 0.8.5), else the originals."""
    w = layer.__dict__.get("_ik_loop")
    return w if w is not None else (layer.loop_down, layer.loop_gain_forget)

MAX_ROWS = int(__import__("os").environ.get("INKLING_POSTMIX_ROWS", __import__("os").environ.get("INKLING_WIDE_ROWS", "16")))
_TG = int(os.environ.get("INKLING_POSTMIX_P1_TG", "768"))   # P1 (loop visits): one threadgroup per row
_P2_SG = 8         # experts per P2 threadgroup
_K = {}

_HDR = """
inline float pm_tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint j = 0; j < nsg; ++j) t += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
"""


def _p1_source(nb: int) -> str:
    ns = nb + 1
    srcs = [f"b{i}" for i in range(nb)]
    loads = "".join(f"            s[{i}] = {name}[(size_t)l * H + c];\n" for i, name in enumerate(srcs))
    mix = " + ".join([f"w[{i}] * s[{i}]" for i in range(nb)] + [f"w[{nb}] * pn[k]"])
    return f"""
    constexpr uint NPT = H / TG;
    constexpr uint NSG = TG / 32;
    constexpr int P = KC - 1;
    constexpr uint NS = {ns};
    const uint l = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float cscale = consts[0], ascale = consts[1], eps = consts[2];
    threadgroup float red[NSG];
    threadgroup float mred[NS][NSG];

    // short conv over the padded window [state, a] (kernels.short_conv, statement by statement)
    float r[NPT];
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        float win[KC];
        for (int j = 0; j < KC; ++j) {{
            const int i = (int)l + j;
            win[j] = i < P ? st[i * H + c] : float(bfloat(a[(size_t)(i - P) * H + c]));
        }}
        float acc = float(cw[c * KC]) * win[0];
        for (int j = 1; j < KC; ++j) {{
            const float tap = float(cw[c * KC + j]);
            const float term = tap * win[j];
            acc = acc + term;
        }}
        const float conv = float(W(acc));
        const float rs = conv + win[KC - 1];
        const float o = rs * cscale;
        float v = float(bfloat(o));
        if (HAS_RES) v = float(hres[(size_t)l * H + c]) + v;
        r[k] = v;
        res[(size_t)l * H + c] = v;
        xp[(size_t)(P + l) * H + c] = win[KC - 1];
        if (l == 0)
            for (int i = 0; i < P; ++i) xp[(size_t)i * H + c] = st[i * H + c];
    }}

    // unit RMS of the residual
    float ss = 0.0f;
    for (uint k = 0; k < NPT; ++k) ss += r[k] * r[k];
    ss = pm_tg_sum(ss, red, lane, sg, NSG);
    const float inv = metal::precise::rsqrt(ss / H + 1e-6f);
    float pn[NPT];
    for (uint k = 0; k < NPT; ++k) pn[k] = r[k] * inv;

    // attention-residual mix (kernels._attn_res_kernel, Q = 1)
    float d[NS];
    for (uint i = 0; i < NS; ++i) d[i] = 0.0f;
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        float s[NS];
{loads}        const float qv = query[c];
        for (uint i = 0; i < NS - 1; ++i) d[i] += s[i] * qv;
        d[NS - 1] += pn[k] * qv;
    }}
    for (uint i = 0; i < NS; ++i) {{
        float v = simd_sum(d[i]);
        if (lane == 0) mred[i][sg] = v;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[NS];
    for (uint i = 0; i < NS; ++i) {{
        float t = 0.0f;
        for (uint j = 0; j < NSG; ++j) t += mred[i][j];
        w[i] = t * ascale;
    }}
    float m = -INFINITY;
    for (uint i = 0; i < NS; ++i) m = max(m, w[i]);
    float z = 0.0f;
    for (uint i = 0; i < NS; ++i) {{ w[i] = metal::exp(w[i] - m); z += w[i]; }}
    for (uint i = 0; i < NS; ++i) w[i] /= z;
    float y[NPT];
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        float s[NS];
{loads}        y[k] = {mix};
    }}
    if (!NORM) {{
        for (uint k = 0; k < NPT; ++k) xo[(size_t)l * H + tid + k * TG] = OUT_T(y[k]);
        return;
    }}
    // mlp_norm (rms_norm with the FP32 weight copy), rounded to the activation dtype
    float s2 = 0.0f;
    for (uint k = 0; k < NPT; ++k) s2 += y[k] * y[k];
    s2 = pm_tg_sum(s2, red, lane, sg, NSG);
    const float inv2 = metal::precise::rsqrt(s2 / H + eps);
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        xo[(size_t)l * H + c] = OUT_T((y[k] * inv2) * nw[c]);
    }}
"""


_P2_SOURCE = """
    constexpr uint NSG = TG / 32;
    constexpr uint PER = E / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    coherent(device) device float* lgc = (coherent(device) device float*)lg;
    device atomic_uint* cnt = (device atomic_uint*)ctr;
    const uint e = tg * NSG + sg;
    float acc[L];
    for (uint r = 0; r < L; ++r) acc[r] = 0.0f;
    const device float4* wr4 = (const device float4*)(wr + (size_t)e * H);
    for (uint i = lane; i < H / 4; i += 32) {
        const float4 wv = wr4[i];
        for (uint r = 0; r < L; ++r) {
            const float4 xv = float4(((const device bfloat4*)(x + (size_t)r * H))[i]);
            acc[r] += dot(xv, wv);
        }
    }
    for (uint r = 0; r < L; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) lgc[r * E + e] = v;
    }
    threadgroup bool last;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (thread_position_in_threadgroup.x == 0)
        last = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == threadgroups_per_grid.x - 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (sg >= L) return;
    // top-k of row sg, as kernels._ROUTER_SOURCE
    const uint row = sg;
    float sc[PER];
    float key[PER];
    for (uint j = 0; j < PER; ++j) {
        uint ex = lane + 32 * j;
        float s = 1.0f / (1.0f + metal::exp(-lgc[row * E + ex]));
        sc[j] = s;
        key[j] = s + bias[ex];
    }
    float picked[K];
    uint chosen[K];
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        float best = -INFINITY;
        uint bj = 0;
        for (uint j = 0; j < PER; ++j) {
            if (key[j] > best) { best = key[j]; bj = j; }
        }
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win = simd_min(mine);
        float s = (lane == win % 32) ? sc[win / 32] : 0.0f;
        s = simd_sum(s);
        if (lane == win % 32) key[win / 32] = -INFINITY;
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }
    if (lane == 0) {
        float norm = rscale[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {
            inds[row * K + k] = chosen[k];
            wts[row * K + k] = picked[k] * norm;
        }
    }
"""


def _seq_conv(src: str) -> str:
    """Shared forward (sharedfwd.py): the conv of P1 / PR over SEQ sequences of SL rows each (the rows of
    sequence q are q*SL .. q*SL+SL-1), each with its own state [P, H] and padded window [P + SL, H].
    Per row the arithmetic is unchanged; with one sequence (SL = L) it is the kernel above."""
    reps = [
        ("const int i = (int)l + j;", "const int i = (int)(l % SL) + j;"),
        ("i < P ? st[i * H + c] : float(bfloat(a[(size_t)(i - P) * H + c]))",
         "i < P ? st[((l / SL) * P + i) * H + c] : float(bfloat(a[(size_t)((l / SL) * SL + i - P) * H + c]))"),
        ("xp[(size_t)(P + l) * H + c]", "xp[(size_t)((l / SL) * (P + SL) + P + l % SL) * H + c]"),
        ("if (l == 0)", "if (l % SL == 0)"),
        ("xp[(size_t)i * H + c] = st[i * H + c]", "xp[(size_t)((l / SL) * (P + SL) + i) * H + c] = st[((l / SL) * P + i) * H + c]"),
    ]
    for a, b in reps:
        assert a in src, a
        src = src.replace(a, b)
    return src


def _rag_conv(src: str, l_decl: str) -> str:
    """Ragged shared forward: the conv of P1 / PR over sequences of different lengths. seqrow[l] =
    (sequence << 8) | index within it; sequence q's rows are contiguous; its state is st[q], its padded window
    sits at rows q*P + start_q .. of the flat window output [B*P + L, H]. Per row the arithmetic is unchanged."""
    reps = [
        (l_decl, l_decl + "\n    const uint SQ = seqrow[l] >> 8, SLL = seqrow[l] & 255u;"),
        ("const int i = (int)l + j;", "const int i = (int)SLL + j;"),
        ("i < P ? st[i * H + c] : float(bfloat(a[(size_t)(i - P) * H + c]))",
         "i < P ? st[(SQ * P + i) * H + c] : float(bfloat(a[(size_t)(l - SLL + i - P) * H + c]))"),
        ("xp[(size_t)(P + l) * H + c]", "xp[(size_t)(SQ * P + P + l) * H + c]"),
        ("if (l == 0)", "if (SLL == 0)"),
        ("xp[(size_t)i * H + c] = st[i * H + c]", "xp[(size_t)(SQ * P + l + i) * H + c] = st[(SQ * P + i) * H + c]"),
    ]
    for a, b in reps:
        assert a in src, a
        src = src.replace(a, b)
    return src


def _p1(nb, seq: bool = False, rag: bool = False):
    k = ("p1", nb, seq, rag)
    if k not in _K:
        src = _p1_source(nb)
        if rag:
            src = _rag_conv(src, "const uint l = threadgroup_position_in_grid.x;")
        elif seq:
            src = _seq_conv(src)
        _K[k] = mx.fast.metal_kernel(
            name=f"ik_postmix_p1_{nb}" + ("_seq" if seq else "") + ("_rag" if rag else ""),
            input_names=["a", "cw", "st", "hres", *[f"b{i}" for i in range(nb)], "query", "nw", "consts"]
                        + (["seqrow"] if rag else []),
            output_names=["res", "xp", "xo"], source=src, header=_HDR)
    return _K[k]


def _p2():
    if "p2" not in _K:
        _K["p2"] = mx.fast.metal_kernel(
            name="ik_postmix_p2", input_names=["x", "wr", "bias", "rscale"],
            output_names=["inds", "wts", "lg", "ctr"], source=_P2_SOURCE)
    return _K["p2"]


def p1(a, cw, state, hres, blocks, query, nw, cscale, ascale, eps, norm: bool, seqs: int = 1, rag=None):
    """a [1, L, H] (activation dtype), state [1, K-1, H] FP32. Returns (residual FP32,
    padded window FP32 [1, K-1+L, H], expert input (activation dtype) if norm else mix FP32).
    seqs > 1 (shared forward): the rows are seqs sequences of L / seqs rows, state [seqs, K-1, H],
    window [seqs, K-1+L/seqs, H]."""
    _, L, H = a.shape
    kc = cw.shape[-1]
    has_res = hres is not None
    consts = mx.array([cscale, ascale, eps], dtype=mx.float32)
    out_t = a.dtype if norm else mx.float32
    if rag is not None:   # (seqrow [L] uint32, sequences): window output flat [1, B*P + L, H]
        res, xp, xo = _p1(len(blocks), False, True)(
            inputs=[a, cw, state, hres if has_res else a, *blocks, query, nw if norm else query, consts, rag[0]],
            template=[("H", H), ("TG", _TG), ("KC", kc), ("W", cw.dtype), ("HAS_RES", has_res),
                      ("NORM", norm), ("OUT_T", out_t)],
            grid=(L * _TG, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(1, L, H), (1, rag[1] * (kc - 1) + L, H), (1, L, H)],
            output_dtypes=[mx.float32, mx.float32, out_t])
        return res, xp, xo
    sl = L // seqs
    res, xp, xo = _p1(len(blocks), seqs > 1)(
        inputs=[a, cw, state, hres if has_res else a, *blocks, query, nw if norm else query, consts],
        template=[("H", H), ("TG", _TG), ("KC", kc), ("W", cw.dtype), ("HAS_RES", has_res),
                  ("NORM", norm), ("OUT_T", out_t)] + ([("SL", sl)] if seqs > 1 else []),
        grid=(L * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[(1, L, H), (seqs, kc - 1 + sl, H), (1, L, H)],
        output_dtypes=[mx.float32, mx.float32, out_t])
    return res, xp, xo


def p2(x, router_weight, router_bias, top_k, route_scale):
    """x [L, H] (activation dtype). Returns ([L, K] uint32, [L, K] FP32)."""
    L, H = x.shape
    E = router_weight.shape[0]
    tg = _P2_SG * 32
    inds, wts, _, _ = _p2()(
        inputs=[x, router_weight, router_bias, mx.array([route_scale], dtype=mx.float32)],
        template=[("L", L), ("H", H), ("E", E), ("K", top_k), ("TG", tg)],
        grid=(E // _P2_SG * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(L, top_k), (L, top_k), (L, E), (1024,)],
        output_dtypes=[mx.uint32, mx.float32, mx.float32, mx.uint32], init_value=0)
    return inds, wts


def _pr_source(nb: int, mode: int) -> str:
    """PR: G threadgroups per row. Each recomputes its row's expert input (mode 0: short conv +
    residual, unit RMS, mix, mlp_norm; mode 1: mlp_norm of a given FP32 input), keeps it in
    threadgroup memory, computes E/G router logits and the row's last threadgroup does top-k.
    Threadgroup g == 0 writes the row's residual, conv window and expert input."""
    ns = nb + 1
    loads = "".join(f"            s[{i}][k] = b{i}[(size_t)l * H + c];\n" for i in range(nb))
    mix = " + ".join([f"w[{i}] * s[{i}][k]" for i in range(nb)] + [f"w[{nb}] * pn[k]"])
    phase_a = f"""
        float win[NPT][KC];
        float tap[NPT][KC];
        float hr[NPT];
        float s[NS][NPT];
        float qv[NPT];
        for (uint k = 0; k < NPT; ++k) {{
            const uint c = tid + k * TG;
            for (int j = 0; j < KC; ++j) {{
                const int i = (int)l + j;
                win[k][j] = i < P ? st[i * H + c] : float(bfloat(a[(size_t)(i - P) * H + c]));
                tap[k][j] = float(cw[c * KC + j]);
            }}
            hr[k] = HAS_RES ? float(hres[(size_t)l * H + c]) : 0.0f;
{loads}            qv[k] = query[c];
        }}
        float r[NPT];
        for (uint k = 0; k < NPT; ++k) {{
            const uint c = tid + k * TG;
            float acc = tap[k][0] * win[k][0];
            for (int j = 1; j < KC; ++j) {{
                const float term = tap[k][j] * win[k][j];
                acc = acc + term;
            }}
            const float conv = float(W(acc));
            const float rs = conv + win[k][KC - 1];
            const float o = rs * cscale;
            float v = float(bfloat(o));
            if (HAS_RES) v = hr[k] + v;
            r[k] = v;
            if (g == 0) {{
                res[(size_t)l * H + c] = v;
                xp[(size_t)(P + l) * H + c] = win[k][KC - 1];
                if (l == 0)
                    for (int i = 0; i < P; ++i) xp[(size_t)i * H + c] = st[i * H + c];
            }}
        }}
        float ss = 0.0f;
        for (uint k = 0; k < NPT; ++k) ss += r[k] * r[k];
        ss = pm_tg_sum(ss, red, lane, sg, NSG);
        const float inv = metal::precise::rsqrt(ss / H + 1e-6f);
        float pn[NPT];
        for (uint k = 0; k < NPT; ++k) pn[k] = r[k] * inv;
        float d[NS];
        for (uint i = 0; i < NS; ++i) d[i] = 0.0f;
        for (uint k = 0; k < NPT; ++k) {{
            for (uint i = 0; i < NS - 1; ++i) d[i] += s[i][k] * qv[k];
            d[NS - 1] += pn[k] * qv[k];
        }}
        for (uint i = 0; i < NS; ++i) {{
            float v = simd_sum(d[i]);
            if (lane == 0) mred[i][sg] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float w[NS];
        for (uint i = 0; i < NS; ++i) {{
            float t = 0.0f;
            for (uint j = 0; j < NSG; ++j) t += mred[i][j];
            w[i] = t * ascale;
        }}
        float m = -INFINITY;
        for (uint i = 0; i < NS; ++i) m = max(m, w[i]);
        float z = 0.0f;
        for (uint i = 0; i < NS; ++i) {{ w[i] = metal::exp(w[i] - m); z += w[i]; }}
        for (uint i = 0; i < NS; ++i) w[i] /= z;
        for (uint k = 0; k < NPT; ++k) y[k] = {mix};
""" if mode == 0 else """
        for (uint k = 0; k < NPT; ++k) y[k] = yin[(size_t)l * H + tid + k * TG];
"""
    return f"""
    constexpr uint NPT = H / TG;
    constexpr uint NSG = TG / 32;
    constexpr int P = KC - 1;
    constexpr uint NS = {ns};
    constexpr uint EPT = E / G;          // experts per threadgroup
    constexpr uint SPE = NSG / EPT;      // simdgroups per expert
    constexpr uint PART = H / SPE;
    constexpr uint PER = E / 32;
    const uint l = threadgroup_position_in_grid.x / G;
    const uint g = threadgroup_position_in_grid.x % G;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float cscale = consts[0], ascale = consts[1], eps = consts[2];
    threadgroup float red[NSG];
    threadgroup float mred[NS][NSG];
    threadgroup float xs[H];
    float nwv[NPT];
    for (uint k = 0; k < NPT; ++k) nwv[k] = nw[tid + k * TG];
    float y[NPT];
    {{
{phase_a}
    }}
    float s2 = 0.0f;
    for (uint k = 0; k < NPT; ++k) s2 += y[k] * y[k];
    s2 = pm_tg_sum(s2, red, lane, sg, NSG);
    const float inv2 = metal::precise::rsqrt(s2 / H + eps);
    for (uint k = 0; k < NPT; ++k) {{
        const uint c = tid + k * TG;
        const bfloat xb = bfloat((y[k] * inv2) * nwv[k]);
        xs[c] = float(xb);
        if (g == 0) xo[(size_t)l * H + c] = xb;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // router logits: expert e = g * EPT + sg / SPE, part sg % SPE of H
    coherent(device) device float* lgc = (coherent(device) device float*)lg;
    device atomic_uint* cnt = (device atomic_uint*)ctr;
    {{
        const uint e = g * EPT + sg / SPE;
        const uint h0 = (sg % SPE) * PART;
        const device float4* wr4 = (const device float4*)(wr + (size_t)e * H + h0);
        const threadgroup float4* xs4 = (const threadgroup float4*)(xs + h0);
        float acc = 0.0f;
        for (uint i = lane; i < PART / 4; i += 32) acc += dot(xs4[i], wr4[i]);
        acc = simd_sum(acc);
        if (lane == 0) red[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && sg % SPE == 0) {{
            float t = 0.0f;
            for (uint j = 0; j < SPE; ++j) t += red[sg + j];
            lgc[l * E + e] = t;
        }}
    }}
    threadgroup bool last;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) last = atomic_fetch_add_explicit(cnt + l, 1u, memory_order_relaxed) == G - 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last || sg != 0) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    // top-k of row l, as kernels._ROUTER_SOURCE
    float sc[PER];
    float key[PER];
    for (uint j = 0; j < PER; ++j) {{
        uint ex = lane + 32 * j;
        float sv = 1.0f / (1.0f + metal::exp(-lgc[l * E + ex]));
        sc[j] = sv;
        key[j] = sv + bias[ex];
    }}
    float picked[K];
    uint chosen[K];
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {{
        float best = -INFINITY;
        uint bj = 0;
        for (uint j = 0; j < PER; ++j) {{
            if (key[j] > best) {{ best = key[j]; bj = j; }}
        }}
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win2 = simd_min(mine);
        float sv = (lane == win2 % 32) ? sc[win2 / 32] : 0.0f;
        sv = simd_sum(sv);
        if (lane == win2 % 32) key[win2 / 32] = -INFINITY;
        picked[k] = sv;
        chosen[k] = win2;
        total += sv;
    }}
    if (lane == 0) {{
        float norm = rscale[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {{
            inds[l * K + k] = chosen[k];
            wts[l * K + k] = picked[k] * norm;
        }}
    }}
"""


_PR_TG = int(os.environ.get("INKLING_POSTMIX_TG", "768"))
_PR_G = int(os.environ.get("INKLING_POSTMIX_G", "16"))
PR_BF16 = os.environ.get("INKLING_POSTMIX_PR_BF16", "0") == "1"


def _pr(nb, mode, bf16_wr: bool = False, seq: bool = False, rag: bool = False):
    k = ("pr", nb, mode, bf16_wr, seq, rag)
    if k not in _K:
        ins = (["a", "cw", "st", "hres", *[f"b{i}" for i in range(nb)], "query"] if mode == 0 else ["yin"])
        src = _pr_source(nb, mode)
        if rag:
            src = _rag_conv(src, "const uint l = threadgroup_position_in_grid.x / G;")
        elif seq:
            src = _seq_conv(src)
        if bf16_wr:
            src = src.replace(
                "const device float4* wr4 = (const device float4*)(wr + (size_t)e * H + h0);\n"
                "        const threadgroup float4* xs4 = (const threadgroup float4*)(xs + h0);\n"
                "        float acc = 0.0f;\n"
                "        for (uint i = lane; i < PART / 4; i += 32) acc += dot(xs4[i], wr4[i]);",
                "const device bfloat4* wr4 = (const device bfloat4*)(wr + (size_t)e * H + h0);\n"
                "        const threadgroup float4* xs4 = (const threadgroup float4*)(xs + h0);\n"
                "        float acc = 0.0f;\n"
                "        for (uint i = lane; i < PART / 4; i += 32) acc += dot(xs4[i], float4(wr4[i]));",
            )
        _K[k] = mx.fast.metal_kernel(
            name=f"ik_postmix_pr_{mode}_{nb}" + ("_bf16" if bf16_wr else "") + ("_seq" if seq else "") + ("_rag" if rag else ""),
            input_names=[*ins, "nw", "consts", "wr", "bias", "rscale"] + (["seqrow"] if rag else []),
            output_names=["res", "xp", "xo", "inds", "wts", "lg", "ctr"],
            source=src, header=_HDR)
    return _K[k]


def pr(mlp, nw, eps, y=None, a=None, cw=None, state=None, hres=None, blocks=(), query=None,
       cscale=1.0, ascale=1.0, seqs: int = 1, rag=None):
    """Mode 0 (a given): returns (residual, window, expert input, inds, weights); mode 1 (y FP32
    given): (expert input, inds, weights). seqs > 1 (mode 0, shared forward): seqs sequences of L / seqs
    rows, state [seqs, KC-1, H], window [seqs, KC-1+L/seqs, H]."""
    mode = 0 if a is not None else 1
    src = a if mode == 0 else y
    _, L, H = src.shape
    E, K = mlp.router_weight.shape[0], mlp.top_k
    kc = cw.shape[-1] if mode == 0 else 4
    consts = mx.array([cscale, ascale, eps], dtype=mx.float32)
    ins = ([a, cw, state, hres if hres is not None else a, *blocks, query] if mode == 0 else [y])
    tmpl = [("H", H), ("TG", _PR_TG), ("KC", kc), ("G", _PR_G), ("E", E), ("K", K)]
    rg = mode == 0 and rag is not None     # ragged: (seqrow [L] uint32, sequences); window flat [1, B*P + L, H]
    seq = mode == 0 and seqs > 1 and not rg
    sl = L // seqs if seq else L
    if mode == 0:
        tmpl += [("W", cw.dtype), ("HAS_RES", hres is not None)] + ([("SL", sl)] if seq else [])
    rw_bf16 = mlp.__dict__.get("_router_weight_bf16") if PR_BF16 else None
    wr = rw_bf16 if rw_bf16 is not None else mlp.router_weight
    outs = _pr(len(blocks), mode, rw_bf16 is not None, seq, rg)(
        inputs=[*ins, nw, consts, wr, mlp.router_bias,
                mx.array([mlp.route_scale], dtype=mx.float32)] + ([rag[0]] if rg else []),
        template=tmpl, grid=(L * _PR_G * _PR_TG, 1, 1), threadgroup=(_PR_TG, 1, 1),
        output_shapes=[(1, L, H), ((1, rag[1] * (kc - 1) + L, H) if rg else ((seqs if seq else 1), kc - 1 + sl, H)),
                       (1, L, H), (L, K), (L, K), (L, E), (1024,)],
        output_dtypes=[mx.float32, mx.float32, mx.bfloat16, mx.uint32, mx.float32, mx.float32, mx.uint32],
        init_value=0)
    if mode == 0:
        return outs[0], outs[1], outs[2], outs[3], outs[4]
    return outs[2], outs[3], outs[4]


# Gate + o_proj (start of _post): bf16(float(att) * sigmoid(float(gate))) staged in threadgroup
# memory (read through strides, so no transpose copy), then 8-bit qmv with each weight load
# shared by all rows. RPS output channels per simdgroup.
_OP_SOURCE = """
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup bfloat xs[L][IN];
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < IN; i += TG) {
            const uint h = i / D, d = i % D;
            const float a = float(att[h * att_strides[1] + l * att_strides[2] + d * att_strides[3]]);
            const float g = float(gate[l * gate_strides[1] + i * gate_strides[2]]);
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));   // MLX Sigmoid
            const float sgm = (g < 0) ? y : 1.0f - y;
            xs[l][i] = bfloat(a * sgm);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = (tg * NSG + sg) * RPS;
    float acc[RPS][L];
    for (uint j = 0; j < RPS; ++j) for (uint l = 0; l < L; ++l) acc[j][l] = 0.0f;
    for (uint v4 = lane; v4 < IN / 16; v4 += 32) {
        const uint e = v4 * 16;
        float xv16[L][16];
        float xsum[L];
        for (uint l = 0; l < L; ++l) {
            xsum[l] = 0.0f;
            for (uint t = 0; t < 16; ++t) { xv16[l][t] = float(xs[l][e + t]); xsum[l] += xv16[l][t]; }
        }
        for (uint j = 0; j < RPS; ++j) {
            const uint row = r0 + j;
            const uint4 q4 = ((const device uint4*)(w + (size_t)row * (IN / 4)))[v4];
            const float sc = float(ws[(size_t)row * (IN / 64) + v4 / 4]);
            const float bi = float(wb[(size_t)row * (IN / 64) + v4 / 4]);
            const uint qq[4] = {q4.x, q4.y, q4.z, q4.w};
            for (uint l = 0; l < L; ++l) {
                float dd = 0.0f;
                for (uint u = 0; u < 4; ++u) {
                    const uint q = qq[u];
                    dd += xv16[l][4*u] * float(q & 0xff) + xv16[l][4*u+1] * float((q >> 8) & 0xff)
                        + xv16[l][4*u+2] * float((q >> 16) & 0xff) + xv16[l][4*u+3] * float(q >> 24);
                }
                acc[j][l] += sc * dd + bi * xsum[l];
            }
        }
    }
    for (uint j = 0; j < RPS; ++j)
        for (uint l = 0; l < L; ++l) {
            const float v = simd_sum(acc[j][l]);
            if (lane == 0) out[(size_t)l * C + r0 + j] = bfloat(v);
        }
"""
_OP_TG = int(os.environ.get("INKLING_OPROJ_TG", "1024"))
_OP_RPS = int(os.environ.get("INKLING_OPROJ_RPS", "1"))
OPROJ = os.environ.get("INKLING_POSTMIX_OPROJ", "0") == "1"   # gate+o_proj kernel
_OP_FASTMATH = os.environ.get("INKLING_OPROJ_FASTMATH", "0") == "1"
_OP_FAST_SOURCE = r"""
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    threadgroup bfloat xs[L][IN];
    for (uint l = 0; l < L; ++l) {
        for (uint i4 = tid; i4 < IN / 4; i4 += TG) {
            const uint c = i4 * 4;
            const uint h = c / D, d = c % D;
            const float4 av = float4(*(const device bfloat4*)(att + h * ash + l * asl + d));
            const float4 gv = float4(*(const device bfloat4*)(gate + l * gsl + c));
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            ((threadgroup bfloat4*)(&xs[l][0]))[i4] = bfloat4(av * sgv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg * NSG + sg;
    float acc[L];
    for (uint l = 0; l < L; ++l) acc[l] = 0.0f;
    const device uint4* wr4 = (const device uint4*)(w + (size_t)row * (IN / 4));
    const device bfloat* wsr = ws + (size_t)row * (IN / 64);
    const device bfloat* wbr = wb + (size_t)row * (IN / 64);
    for (uint v4 = lane; v4 < IN / 16; v4 += 32) {
        const uint4 q4 = wr4[v4];
        const float sc = float(wsr[v4 >> 2]);
        const float bi = float(wbr[v4 >> 2]);
        const float4 w0 = float4(as_type<uchar4>(q4.x));
        const float4 w1 = float4(as_type<uchar4>(q4.y));
        const float4 w2 = float4(as_type<uchar4>(q4.z));
        const float4 w3 = float4(as_type<uchar4>(q4.w));
        for (uint l = 0; l < L; ++l) {
            const threadgroup bfloat4* xp4 = (const threadgroup bfloat4*)(&xs[l][v4 * 16]);
            const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
            const float dd = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
            const float xs_sum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
                               + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            acc[l] += fma(sc, dd, bi * xs_sum);
        }
    }
    for (uint l = 0; l < L; ++l) {
        const float v = simd_sum(acc[l]);
        if (lane == 0) out[(size_t)l * C + row] = bfloat(v);
    }
"""


# Wide rows (INKLING_OPROJ_WIDE=1): the fast kernel for blocks whose gated input does not fit in
# threadgroup memory at once (L * IN * 2 > 32 KB: 6+ rows at IN = 3072). The input is staged IC
# columns at a time (IC a multiple of 512 = 32 lanes x 16 values), so every lane still walks its
# weight words v4 = lane, lane + 32, ... in one sequence and each row's sum is the same bits as
# the one-chunk kernel's. Weights are read once for all L rows.
_OP_WIDE = os.environ.get("INKLING_OPROJ_WIDE", "0") == "1"
_OP_WIDE_MAX = int(os.environ.get("INKLING_OPROJ_WIDE_MAX", "10"))   # stock o_proj ties at 12 rows, wins at 16
_OP_WIDE_SOURCE = r"""
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    threadgroup bfloat xs[L][IC];
    const uint row = tg * NSG + sg;
    float acc[L];
    for (uint l = 0; l < L; ++l) acc[l] = 0.0f;
    const device uint4* wr4 = (const device uint4*)(w + (size_t)row * (IN / 4));
    const device bfloat* wsr = ws + (size_t)row * (IN / 64);
    const device bfloat* wbr = wb + (size_t)row * (IN / 64);
    for (uint c0 = 0; c0 < IN; c0 += IC) {
        if (c0) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0; l < L; ++l) {
            for (uint i4 = tid; i4 < IC / 4; i4 += TG) {
                const uint c = c0 + i4 * 4;
                const uint h = c / D, d = c % D;
                const float4 av = float4(*(const device bfloat4*)(att + h * ash + l * asl + d));
                const float4 gv = float4(*(const device bfloat4*)(gate + l * gsl + c));
                const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
                const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
                ((threadgroup bfloat4*)(&xs[l][0]))[i4] = bfloat4(av * sgv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint vb = c0 / 16;
        for (uint v4 = lane; v4 < IC / 16; v4 += 32) {
            const uint4 q4 = wr4[vb + v4];
            const float sc = float(wsr[(vb + v4) >> 2]);
            const float bi = float(wbr[(vb + v4) >> 2]);
            const float4 w0 = float4(as_type<uchar4>(q4.x));
            const float4 w1 = float4(as_type<uchar4>(q4.y));
            const float4 w2 = float4(as_type<uchar4>(q4.z));
            const float4 w3 = float4(as_type<uchar4>(q4.w));
            for (uint l = 0; l < L; ++l) {
                const threadgroup bfloat4* xp4 = (const threadgroup bfloat4*)(&xs[l][v4 * 16]);
                const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
                const float dd = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                const float xs_sum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
                                   + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
                acc[l] += fma(sc, dd, bi * xs_sum);
            }
        }
    }
    for (uint l = 0; l < L; ++l) {
        const float v = simd_sum(acc[l]);
        if (lane == 0) out[(size_t)l * C + row] = bfloat(v);
    }
"""


def oproj_wide_ic(length: int, inn: int) -> int:
    """Columns staged per chunk for a wide gate + o_proj block, or 0 if none fits."""
    if not _OP_WIDE or _OP_RPS != 1 or inn % 512 or length > _OP_WIDE_MAX:
        return 0
    for ic in range(inn, 0, -512):
        if inn % ic == 0 and length * ic * 2 <= 32768:
            return ic
    return 0


def oproj_ok(layer) -> bool:
    import mlx.nn as nn
    a = layer.attn
    p = a.o_proj
    return (type(p) is nn.QuantizedLinear and p.bits == 8 and p.group_size == 64
            and getattr(p, "mode", "affine") == "affine" and "bias" not in p
            and p.weight.shape[0] % (_OP_TG // 32 * _OP_RPS) == 0 and a.head_dim == 128
            and a.n_heads % 4 == 0 and a.d_rel % 4 == 0)


def gated_oproj(layer, out, gate):
    """out [1, HQ, L, D] (any strides), gate [1, L, HQ*D]. Returns o_proj(gate(out)) [1, L, C]."""
    p = layer.attn.o_proj
    _, hq, L, d = out.shape
    c = p.weight.shape[0]
    if L * hq * d * 2 > 32768:
        ic = oproj_wide_ic(L, hq * d)
        if "op_wide" not in _K:
            _K["op_wide"] = mx.fast.metal_kernel(name="ik_postmix_oproj_wide", input_names=["att", "gate", "w", "ws", "wb"],
                                                 output_names=["out"], source=_OP_WIDE_SOURCE, ensure_row_contiguous=False)
        return _K["op_wide"](inputs=[out, gate, p.weight, p.scales, p.biases],
                             template=[("L", L), ("IN", hq * d), ("IC", ic), ("C", c), ("D", d), ("TG", _OP_TG)],
                             grid=(c // (_OP_TG // 32) * _OP_TG, 1, 1), threadgroup=(_OP_TG, 1, 1),
                             output_shapes=[(1, L, c)], output_dtypes=[mx.bfloat16])[0]
    if _OP_RPS == 1 and d % 4 == 0:
        if "op_fast" not in _K:
            src = _OP_FAST_SOURCE.replace("metal::precise::exp(", "metal::fast::exp(") if _OP_FASTMATH else _OP_FAST_SOURCE
            _K["op_fast"] = mx.fast.metal_kernel(name="ik_postmix_oproj_fast" + ("_fm" if _OP_FASTMATH else ""),
                                                 input_names=["att", "gate", "w", "ws", "wb"],
                                                 output_names=["out"], source=src, ensure_row_contiguous=False)
        return _K["op_fast"](inputs=[out, gate, p.weight, p.scales, p.biases],
                             template=[("L", L), ("IN", hq * d), ("C", c), ("D", d), ("TG", _OP_TG)],
                             grid=(c // (_OP_TG // 32) * _OP_TG, 1, 1), threadgroup=(_OP_TG, 1, 1),
                             output_shapes=[(1, L, c)], output_dtypes=[mx.bfloat16])[0]
    if "op" not in _K:
        _K["op"] = mx.fast.metal_kernel(name="ik_postmix_oproj", input_names=["att", "gate", "w", "ws", "wb"],
                                        output_names=["out"], source=_OP_SOURCE, ensure_row_contiguous=False)
    return _K["op"](inputs=[out, gate, p.weight, p.scales, p.biases],
                    template=[("L", L), ("IN", hq * d), ("C", c), ("D", d), ("TG", _OP_TG), ("RPS", _OP_RPS)],
                    grid=(c // (_OP_TG // 32 * _OP_RPS) * _OP_TG, 1, 1), threadgroup=(_OP_TG, 1, 1),
                    output_shapes=[(1, L, c)], output_dtypes=[mx.bfloat16])[0]


MODE = os.environ.get("INKLING_POSTMIX_MODE", "merged")   # merged (PR) | split (P1 + P2)


def supported(layer, length: int, dtype) -> bool:
    mlp = layer.mlp
    return (
        "_postmix_ok" in layer.__dict__
        and 1 <= length <= MAX_ROWS
        and dtype == mx.bfloat16
        and mlp.__dict__.get("_inkling_fused", False)
    )


_ORIG_POST = None
ENABLED = True     # read at trace time (tests toggle it with compile disabled)


def _post_fused(self, out, gate, h, mlp_blocks, s2, s3, messages=None):
    from omlx.patches.inkling2 import kernels as KN, model as M
    import moe

    b, length, hidden = h.shape
    if (not ENABLED or b != 1 or not supported(self, length, h.dtype)
            or any(x.dtype != mx.float32 for x in mlp_blocks)):
        return _ORIG_POST(self, out, gate, h, mlp_blocks, s2, s3, messages)
    if (OPROJ and "_oproj_ok" in self.__dict__ and gate.dtype == mx.bfloat16
            and out.dtype == mx.bfloat16 and (length * out.shape[1] * out.shape[3] * 2 <= 32768
                                              or oproj_wide_ic(length, out.shape[1] * out.shape[3]) > 0)):
        a = gated_oproj(self, out, gate)
    else:
        a = self.attn.output(out, gate)
    q = self.mlp_input
    held = self.mlp_norm.__dict__.get("_omlx_fp32_weight")
    nw = held[1] if held is not None and held[0] is self.mlp_norm.weight else self.mlp_norm.weight.astype(mx.float32)
    norm_here = messages is None
    mlp = self.mlp
    if MODE == "merged":
        if norm_here:
            residual, s2, x, inds, w = pr(mlp, nw, self.mlp_norm.eps, a=a, cw=self.attn_conv, state=s2,
                                          hres=None if self.is_boundary else h, blocks=list(mlp_blocks),
                                          query=q.query.reshape(-1), cscale=self._conv_scale, ascale=q.scale)
        else:
            import loopfuse
            hres = None if self.is_boundary else h
            if "pd" in loopfuse.SIDES and loopfuse.ok(self, mlp_blocks, a, messages):
                residual, s2, y = loopfuse.mlp_side(self, a, self.attn_conv, s2, hres, list(mlp_blocks),
                                                    q.query.reshape(-1), self._conv_scale, q.scale, messages)
            else:
                residual, s2, y = p1(a, self.attn_conv, s2, hres, list(mlp_blocks),
                                     q.query.reshape(-1), nw, self._conv_scale, q.scale, self.mlp_norm.eps, False)
                if loopfuse.inplace_ok(self, y, messages):
                    y = loopfuse.down_up(self, y, messages, 1, 3)[0]
                else:
                    y = M._mix_messages(y[None], messages[None, :, :, 3], _LW(self)[0][3:],
                                        _LW(self)[1][3:]).squeeze(0)
            x, inds, w = pr(mlp, nw, self.mlp_norm.eps, y=y)
        h, s3 = _experts_conv(self, x.reshape(-1, hidden), inds, w, s3, residual, h)
        return h, s2, s3
    residual, s2, xo = p1(a, self.attn_conv, s2, None if self.is_boundary else h, list(mlp_blocks),
                          q.query.reshape(-1), nw, self._conv_scale, q.scale, self.mlp_norm.eps, norm_here)
    if norm_here:
        x = xo
    else:
        y = M._mix_messages(xo[None], messages[None, :, :, 3], _LW(self)[0][3:],
                            _LW(self)[1][3:]).squeeze(0)
        x = M._norm(self.mlp_norm, y).astype(h.dtype)
    flat = x.reshape(-1, hidden)
    inds, w = p2(flat, mlp.router_weight, mlp.router_bias, mlp.top_k, mlp.route_scale)
    h, s3 = _experts_conv(self, flat, inds, w, s3, residual, h)
    return h, s2, s3


_RAG_TABLES = {}


def rag_tables(widths, p: int):
    """(seqrow [L], xmap [B*P + L]) uint32 for requests of these widths with P state rows (cached), and each
    request's (row start, window start) in the flat rows / windows."""
    key = (tuple(widths), p)
    t = _RAG_TABLES.get(key)
    if t is None:
        seqrow, xmap, starts = [], [], []
        r0 = 0
        for q, w in enumerate(widths):
            starts.append((r0, q * p + r0))
            seqrow += [(q << 8) | i for i in range(w)]
            xmap += [(q << 8) | y for y in range(p + w)]
            r0 += w
        arrs = (mx.array(seqrow, dtype=mx.uint32), mx.array(xmap, dtype=mx.uint32))
        mx.eval(*arrs)
        t = _RAG_TABLES[key] = (arrs[0], arrs[1], starts)
    return t


def post_shared(self, out, gate, h, mlp_blocks, s2, s3, messages, widths):
    """``_post_fused`` for a shared forward (sharedfwd.py): the rows of h [1, L, H] are requests' blocks of
    `widths` rows (any widths), s2 / s3 [B, KC-1, H] their conv states. Returns (h, [s2 window per request],
    [s3 window per request]), each [1, KC-1+w, H]. Only the merged mode; None where a piece has no
    sequence-aware kernel (the caller falls back to per-request posts)."""
    import moe
    from omlx.patches.inkling2 import model as M

    b, length, hidden = h.shape
    mlp = self.mlp
    nseq = len(widths)
    kc = self.mlp_conv.shape[-1]
    if (not ENABLED or MODE != "merged" or b != 1 or not supported(self, length, h.dtype)
            or any(x.dtype != mx.float32 for x in mlp_blocks) or max(widths) > 255 or nseq > 255
            or not moe.conv_seq_ok(mlp.experts, length, mlp.top_k, kc, nseq, ragged=True)):
        return None
    if not (OPROJ and "_oproj_ok" in self.__dict__ and gate.dtype == mx.bfloat16 and out.dtype == mx.bfloat16
            and max(widths) * out.shape[1] * out.shape[3] * 2 <= 32768):
        return None
    seqrow, xmap, starts = rag_tables(widths, kc - 1)
    # o_proj per request: the kernel's arithmetic per row does not depend on the rows beside it
    a = mx.concatenate([gated_oproj(self, out[:, :, r0:r0 + w], gate[:, r0:r0 + w])
                        for (r0, _), w in zip(starts, widths)], axis=1)
    q = self.mlp_input
    held = self.mlp_norm.__dict__.get("_omlx_fp32_weight")
    nw = held[1] if held is not None and held[0] is self.mlp_norm.weight else self.mlp_norm.weight.astype(mx.float32)
    hres = None if self.is_boundary else h
    rag = (seqrow, nseq)
    if messages is None:
        residual, s2x, x, inds, w = pr(mlp, nw, self.mlp_norm.eps, a=a, cw=self.attn_conv, state=s2, hres=hres,
                                       blocks=list(mlp_blocks), query=q.query.reshape(-1), cscale=self._conv_scale,
                                       ascale=q.scale, rag=rag)
    else:
        import loopfuse
        if "pd" in loopfuse.SIDES and loopfuse.ok(self, mlp_blocks, a, messages):
            return None
        residual, s2x, y = p1(a, self.attn_conv, s2, hres, list(mlp_blocks), q.query.reshape(-1), nw,
                              self._conv_scale, q.scale, self.mlp_norm.eps, False, rag=rag)
        if loopfuse.inplace_ok(self, y, messages):
            y = loopfuse.down_up(self, y, messages, 1, 3)[0]
        else:
            y = M._mix_messages(y[None], messages[None, :, :, 3], _LW(self)[0][3:], _LW(self)[1][3:]).squeeze(0)
        x, inds, w = pr(mlp, nw, self.mlp_norm.eps, y=y)
    h, s3x = moe.fused_experts_conv(mlp.experts, x.reshape(-1, hidden), inds, w, self.mlp_conv, s3,
                                    self._conv_scale, residual, rag=(xmap, nseq))
    p = kc - 1
    s2o = [s2x[:, x0:x0 + p + wd] for (_, x0), wd in zip(starts, widths)]
    s3o = [s3x[:, x0:x0 + p + wd] for (_, x0), wd in zip(starts, widths)]
    return h, s2o, s3o


def _experts_conv(self, flat, inds, w, s3, residual, h):
    """Experts, then the MLP short conv + residual: K1 + K2C when it applies (moe.conv_ok)."""
    from omlx.patches.inkling2 import kernels as KN
    import moe
    if h.shape[0] == 1 and moe.conv_ok(flat.shape[0], flat.shape[1], self.mlp_conv, s3, residual, h.dtype):
        return moe.fused_experts_conv(self.mlp.experts, flat, inds, w, self.mlp_conv, s3,
                                      self._conv_scale, residual)
    m = moe.fused_experts(self.mlp.experts, flat, inds, w).reshape(h.shape)
    return KN.short_conv(m, self.mlp_conv, s3, self._conv_scale, residual=residual, dtype=h.dtype)


def layer_ok_tg(text_model) -> bool:
    tg = int(os.environ.get("INKLING_ATTNRES_TG", "768"))
    return text_model.args.hidden_size % tg == 0 and tg % 32 == 0 and tg <= 1024


def install_text_model(text_model) -> int:
    """Route ``Inkling2Layer._post`` through P1/P2 (looped checkpoints only; needs ``moe``)."""
    global _ORIG_POST
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None) or os.environ.get("INKLING_POSTMIX") == "0":
        return 0
    n = 0
    for layer in text_model.layers:
        mlp = layer.mlp
        if (mlp.router_weight.dtype == mx.float32 and mlp.router_weight.shape[0] % (_P2_SG * 32 // 32) == 0
                and mlp.router_weight.shape[0] % 32 == 0 and layer.mlp_norm.weight.shape[0] % _TG == 0
                and layer.mlp_norm.weight.shape[0] % _PR_TG == 0 and mlp.router_weight.shape[0] % _PR_G == 0
                and layer.attn_conv.shape[-1] == 4):
            object.__setattr__(layer, "_postmix_ok", True)
            if oproj_ok(layer):
                object.__setattr__(layer, "_oproj_ok", True)
            if PR_BF16:
                rw = mlp.router_weight
                rw16 = rw.astype(mx.bfloat16)
                if mx.array_equal(rw16.astype(mx.float32), rw).item():
                    mx.eval(rw16)
                    object.__setattr__(mlp, "_router_weight_bf16", rw16)
            n += 1
    # The stock attention-residual mixes left (loop messages, final input) run one threadgroup
    # per row: 768 threads instead of 256 cut their latency (summation order changes, FP32).
    from omlx.patches.inkling2 import kernels as KN
    if layer_ok_tg(text_model):
        KN._ATTN_RES_TG = int(os.environ.get("INKLING_ATTNRES_TG", "768"))
    if _ORIG_POST is None:
        _ORIG_POST = M.Inkling2Layer._post
        M.Inkling2Layer._post = _post_fused
    return n


def install(model) -> int:
    return install_text_model(model.model)
