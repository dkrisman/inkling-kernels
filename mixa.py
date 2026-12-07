"""Attention-input mix folded into kernel A (non-loop sliding visits, used by attnfuse).

A non-loop sliding visit ran: attnres (attention-residual mix with the partial sum's unit RMS;
one 768-thread threadgroup per row) -> preproj kernel A (RMSNorm + 8-bit in_proj, every
threadgroup recomputes the norm of its input). Here every kernel-A threadgroup also recomputes
the mix: 768 of its 1024 threads run attnres's reductions with the same strides and order, so
the mix (and so y) is bit-identical; threadgroup 0 writes the unit-RMS partial sum (h_n). This
removes a dependent kernel per visit, and the mix's sources are read by many threadgroups
(hitting the caches) instead of by three.
"""

from __future__ import annotations

import os

import mlx.core as mx

import preproj

ENABLED = os.environ.get("INKLING_MIXA", "0") == "1"   # slower (see NOTES)
STATS = {"mixa": 0}
_MT = 768          # attnres threads (must match attnres._TG for bit-identity)
_K = {}


def _source(nb: int) -> str:
    ns = nb + 1
    loads = "\n".join(f"                float s{i} = b{i}[base + h];" for i in range(nb))
    loads += f"\n                float s{nb} = pnv[k];"
    dots = "\n".join(f"                macc[{i}] += s{i} * qv;" for i in range(ns))
    mix = " + ".join(f"wt[{i}] * s{i}" for i in range(ns))
    proj = preproj._PROJ_SOURCE
    qmv = proj[proj.index("    float acc[RPS][L];"):]
    return f"""
#define WPF 0
    constexpr uint NSG = TG / 32;
    constexpr uint MT = {_MT};
    constexpr uint MSG = MT / 32;
    constexpr uint NS = {ns};
    constexpr uint NPT = H / MT;
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row_base = tg * (NSG * RPS);
    const bool writer = (tg == 0);

    threadgroup bfloat xs[L][H];
    threadgroup float red[NSG];
    threadgroup float mxs[H];
    threadgroup float mr0[MSG];
    threadgroup float mred[NS][MSG];
    for (uint l = 0; l < L; ++l) {{
        const size_t base = (size_t)l * H;
        // attnres.attn_res_rms (Q = 1) for row l, threads [0, MT)
        if (tid < MT) {{
            float ss = 0.0f;
            for (uint h = tid; h < H; h += MT) {{ float v = float(p[base + h]); ss += v * v; }}
            ss = simd_sum(ss);
            if (lane == 0) mr0[sg] = ss;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float pnv[NPT];
        if (tid < MT) {{
            float tot = 0.0f;
            for (uint j = 0; j < MSG; ++j) tot += mr0[j];
            float inv = metal::precise::rsqrt(tot / H + 1e-6f);
            {{
                uint k = 0;
                for (uint h = tid; h < H; h += MT, ++k) {{
                    pnv[k] = float(p[base + h]) * inv;
                    if (writer) pn[base + h] = pnv[k];
                }}
            }}
            float macc[NS];
            for (uint i = 0; i < NS; ++i) macc[i] = 0.0f;
            {{
                uint k = 0;
                for (uint h = tid; h < H; h += MT, ++k) {{
{loads}
                float qv = query[h];
{dots}
                }}
            }}
            for (uint i = 0; i < NS; ++i) {{
                float v = simd_sum(macc[i]);
                if (lane == 0) mred[i][sg] = v;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < MT) {{
            float wt[NS];
            for (uint i = 0; i < NS; ++i) {{
                float t = 0.0f;
                for (uint j = 0; j < MSG; ++j) t += mred[i][j];
                wt[i] = t * scale[0];
            }}
            float m = -INFINITY;
            for (uint i = 0; i < NS; ++i) m = max(m, wt[i]);
            float z = 0.0f;
            for (uint i = 0; i < NS; ++i) {{
                wt[i] = metal::exp(wt[i] - m);
                z += wt[i];
            }}
            for (uint i = 0; i < NS; ++i) wt[i] /= z;
            uint k = 0;
            for (uint h = tid; h < H; h += MT, ++k) {{
{loads}
                mxs[h] = {mix};
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // kernel A's RMSNorm of the mix (as preproj, reading the mix from threadgroup memory)
        float ss = 0.0f;
        for (uint i = tid; i < H; i += TG) {{ float v = mxs[i]; ss += v * v; }}
        ss = simd_sum(ss);
        if (lane == 0) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint j = 0; j < NSG; ++j) tot += red[j];
        float inv = metal::precise::rsqrt(tot / H + 1e-6f);
        for (uint i = tid; i < H; i += TG) xs[l][i] = bfloat((mxs[i] * inv) * float(nw[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

""" + qmv


def _kernel(nb):
    if nb not in _K:
        _K[nb] = mx.fast.metal_kernel(
            name=f"inkling_mixa_proj_{nb}",
            input_names=[*[f"b{i}" for i in range(nb)], "p", "query", "scale", "nw", "w", "ws", "wb"],
            output_names=["y", "pn"], source=_source(nb))
    return _K[nb]


def ok(layer, h, blocks, messages) -> bool:
    import attnres
    if layer.layer_idx == 0:
        return False
    q_in = layer.attn_input
    return (ENABLED and messages is None and h.shape[0] == 1 and h.shape[-1] % _MT == 0
            and attnres._TG == _MT and preproj._ATG >= _MT and q_in.query.shape[0] == 1
            and "_rms_scale" in getattr(q_in, "__dict__", {})
            and all(x.dtype == mx.float32 for x in blocks))


def project(layer, h, blocks):
    """attnres mix + kernel A. h: [1, L, H] partial sum. Returns (y [1, L, NROWS] BF16, h_n FP32)."""
    a = layer.attn
    p = a.in_proj
    b, length, hidden = h.shape
    nrows = p.weight.shape[0]
    atg, rps = preproj._ATG, preproj._RPS
    rpt = atg // 32 * rps
    q_in = layer.attn_input
    STATS["mixa"] += 1
    y, pn = _kernel(len(blocks))(
        inputs=[*blocks, h, q_in.query.reshape(-1), q_in._rms_scale, layer.attn_norm.weight,
                p.weight, p.scales, p.biases],
        template=[("L", length), ("H", hidden), ("NROWS", nrows), ("TG", atg), ("RPS", rps)],
        grid=(-(-nrows // rpt) * atg, 1, 1),
        threadgroup=(atg, 1, 1),
        output_shapes=[(b, length, nrows), (b, length, hidden)],
        output_dtypes=[mx.bfloat16, mx.float32],
    )
    return y, pn
