"""Fused single-query banded-sink attention for Inkling 2 decode.

Replaces ``omlx.patches.inkling2.kernels._decode_attention`` (q: [1, Hq, 1, D];
k, v: [1, Hkv, S, D] views of the cache; rel: [1, 1, Hq, R] bias by backward
distance d = S-1-s, applied for d < R; sink: [1, 1, Hq] zero-value sink logits;
window > 0 keeps only the last ``window`` keys).

The stock path builds the bias mask with slice/reverse/concat/cast ops and calls
SDPA: ~8 dispatches per layer visit outside the compiled stages. Here it is two:

  1. partial: one threadgroup per (kv head, 128-key chunk); the three query heads
     of a GQA group share each K/V load; per-simdgroup online softmax, merged in
     threadgroup memory -> (max, sum, acc[D]) per (head, chunk).
  2. reduce: one threadgroup per query head merges the chunks and the sink.

K/V are read in place through their strides (no contiguous copy of the window).
As in the reference, the bias and sink are rounded to q's dtype and scores
accumulate in FP32.
"""

from __future__ import annotations

import mlx.core as mx

import os
_CHUNK = int(os.environ.get("INKLING_ATTN_CHUNK", "32"))
_TG = 256
_SG = _TG // 32

_PARTIAL_SOURCE = """
    // grid: (HKV * NCH) threadgroups of TG threads.
    uint tg = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint g = tg / NCH;             // kv head
    uint ch = tg % NCH;            // key chunk
    int S = int(meta[0]);          // total keys in the view
    int lo = int(meta[1]);         // first key attended (window start)
    int s0 = lo + int(ch) * CHUNK;
    int s1 = min(s0 + CHUNK, S);
    const float scale = scale_[0];

    // q for the G query heads of this kv head: lane holds dims [4*lane, 4*lane+4)
    float4 qv[G];
    for (uint j = 0; j < G; ++j) {
        uint h = g * G + j;
        const device T* qp = q + h * D + lane * 4;
        qv[j] = float4(qp[0], qp[1], qp[2], qp[3]) * scale;
    }
    float m[G], l[G];
    float4 acc[G];
    for (uint j = 0; j < G; ++j) { m[j] = -INFINITY; l[j] = 0.0f; acc[j] = 0.0f; }

    size_t kh = (size_t)g * k_strides[1];
    size_t vh = (size_t)g * v_strides[1];
    for (int s = s0 + int(sg); s < s1; s += SG) {
        const device T* kp = k + kh + (size_t)s * k_strides[2] + lane * 4;
        const device T* vp = v + vh + (size_t)s * v_strides[2] + lane * 4;
        float4 kk = float4(kp[0], kp[1], kp[2], kp[3]);
        float4 vv = float4(vp[0], vp[1], vp[2], vp[3]);
        int d = S - 1 - s;
        for (uint j = 0; j < G; ++j) {
            uint h = g * G + j;
            float sc = simd_sum(dot(qv[j], kk));
            if (d < R) sc += float(rel[h * R + d]);
            float mn = max(m[j], sc);
            float a = metal::fast::exp(m[j] - mn);
            float b = metal::fast::exp(sc - mn);
            l[j] = l[j] * a + b;
            acc[j] = acc[j] * a + vv * b;
            m[j] = mn;
        }
    }
    // merge the SG simdgroups
    threadgroup float tm[SG][G], tl[SG][G];
    threadgroup float4 tacc[SG][G][32];
    for (uint j = 0; j < G; ++j) {
        if (lane == 0) { tm[sg][j] = m[j]; tl[sg][j] = l[j]; }
        tacc[sg][j][lane] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < G) {
        uint j = sg;
        float M = -INFINITY;
        for (uint i = 0; i < SG; ++i) M = max(M, tm[i][j]);
        float L = 0.0f; float4 A = 0.0f;
        for (uint i = 0; i < SG; ++i) {
            float w = (tm[i][j] == -INFINITY) ? 0.0f : metal::fast::exp(tm[i][j] - M);
            L += tl[i][j] * w;
            A += tacc[i][j][lane] * w;
        }
        uint h = g * G + j;
        size_t o = (size_t)h * NCH + ch;
        if (lane == 0) { pm[o] = M; pl[o] = L; }
        *(device float4*)(pacc + o * D + lane * 4) = A;
    }
"""

_REDUCE_SOURCE = """
    // grid: HQ threadgroups of D/4 threads (one float4 of the output each).
    uint h = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    float sk = float(sink[h]);
    float M = sk;
    for (uint c = 0; c < NCH; ++c) M = max(M, pm[h * NCH + c]);
    float L = metal::fast::exp(sk - M);      // zero-value sink: denominator only
    float4 A = 0.0f;
    for (uint c = 0; c < NCH; ++c) {
        float mc = pm[h * NCH + c];
        float w = (mc == -INFINITY) ? 0.0f : metal::fast::exp(mc - M);
        L += pl[h * NCH + c] * w;
        A += *(const device float4*)(pacc + ((size_t)h * NCH + c) * D + t * 4) * w;
    }
    A /= L;
    device T* op = out + h * D + t * 4;
    op[0] = T(A.x); op[1] = T(A.y); op[2] = T(A.z); op[3] = T(A.w);
"""

_partial = mx.fast.metal_kernel(
    name="inkling_decode_attn_partial",
    input_names=["q", "k", "v", "rel", "meta", "scale_"],
    output_names=["pm", "pl", "pacc"],
    source=_PARTIAL_SOURCE,
    ensure_row_contiguous=False,
)
_reduce = mx.fast.metal_kernel(
    name="inkling_decode_attn_reduce",
    input_names=["pm", "pl", "pacc", "sink"],
    output_names=["out"],
    source=_REDUCE_SOURCE,
)


def decode_attention(q, k, v, rel, sink, scale, window):
    """Drop-in for ``kernels._decode_attention`` (batch 1, one query)."""
    _, hq, _, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    lo = max(0, s - window) if window else 0
    n = s - lo
    nch = max(1, -(-n // _CHUNK))
    r = rel.shape[-1]
    g = hq // hkv
    dtype = q.dtype
    qf = mx.contiguous(q.reshape(hq, d))
    relf = mx.contiguous(rel.reshape(hq, r).astype(dtype))  # mask is rounded to q's dtype
    pm, pl, pacc = _partial(
        inputs=[qf, k, v, relf, mx.array([s, lo], dtype=mx.int32), mx.array([scale], dtype=mx.float32)],
        template=[("T", dtype), ("D", d), ("G", g), ("R", r), ("NCH", nch), ("CHUNK", _CHUNK),
                  ("SG", _SG)],
        grid=(hkv * nch * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(hq * nch,), (hq * nch,), (hq * nch * d,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    out = _reduce(
        inputs=[pm, pl, pacc, mx.contiguous(sink.reshape(hq).astype(dtype))],
        template=[("T", dtype), ("D", d), ("NCH", nch)],
        grid=(hq * (d // 4), 1, 1),
        threadgroup=(d // 4, 1, 1),
        output_shapes=[(1, hq, 1, d)],
        output_dtypes=[dtype],
    )[0]
    return out


def install_text_model(text_model) -> int:
    from omlx.patches.inkling2 import kernels

    kernels._decode_attention = decode_attention
    return len(text_model.layers)


def install(model) -> int:
    return install_text_model(model.model)
