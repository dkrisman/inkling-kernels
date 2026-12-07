"""Grouped verify attention: all G*L queries of a KV head share every key and value load.

MLX's SDPA vector kernels run one query head at a time, so at verify (rows as heads, 9 queries
per KV head) each key/value row is read 9 times and every key costs a reduction per query.
Here kernel 1 splits the keys over threadgroups (KV head, chunk); within a simdgroup each lane
scores one key for all NQ queries (q in threadgroup memory, additive mask row read coalesced),
then one max/sum per query per 32 keys, then p.V with lanes over the head dims. Kernel 2
merges the chunks with the per-query sink (a zero-value logit, as MLX's `sinks`).

Inputs follow vattn/attnfuse's rows-as-heads layout: q [1, HKV*NQ, 1, D] ordered
(kv head, group, row); k, v [1, HKV, S, D] (any strides, last dim contiguous); mask
[1, HKV*NQ, 1, S] additive; sinks [HKV*NQ]. Output [1, HKV*NQ, 1, D].
"""

from __future__ import annotations

import os

import mlx.core as mx

KPS = int(os.environ.get("INKLING_GQA_KPS", "32"))    # keys per simdgroup (multiple of 32)
NSG = int(os.environ.get("INKLING_GQA_NSG", "4"))     # simdgroups per threadgroup
MERGE = os.environ.get("INKLING_GQA_MERGE", "0") == "1"  # merge simdgroups in threadgroup memory

_P1 = """
    constexpr uint NT = NSG * 32;
    constexpr uint CK = NSG * KPS;                 // keys per threadgroup
    const int S = int(k_shape[2]);
    const int nch = (S + int(CK) - 1) / int(CK);
    const uint tg = threadgroup_position_in_grid.x;
    const uint kvh = tg / uint(nch), ch = tg % uint(nch);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const float scale = sc[0];

    threadgroup float4 qs[NQ][D / 4];
    threadgroup float pt[NSG][NQ][32];
    for (uint i = tid; i < NQ * D / 4; i += NT) {
        const uint qi = i / (D / 4), e = i % (D / 4);
        const device bfloat* qr = q + (size_t)(kvh * NQ + qi) * D + e * 4;
        qs[qi][e] = float4(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (EXIT == 1) return;

    const device bfloat* kb = k + kvh * k_strides[1];
    const device bfloat* vb = v + kvh * v_strides[1];
    const device bfloat* mb = mask + (size_t)kvh * NQ * S;
    float m[NQ], ls[NQ];
    float4 o[NQ];
    for (uint qi = 0; qi < NQ; ++qi) { m[qi] = -INFINITY; ls[qi] = 0.0f; o[qi] = 0.0f; }
    const int j0 = int(ch * CK + sg * KPS);
    for (int jb = j0; jb < min(j0 + int(KPS), S); jb += 32) {
        const int j = jb + int(lane);
        float s[NQ];
        if (j < S) {
            for (uint qi = 0; qi < NQ; ++qi) s[qi] = 0.0f;
            const device bfloat4* kr = (const device bfloat4*)(kb + (size_t)j * k_strides[2]);
            for (uint e = 0; e < ((SKIP & 1) ? 1u : D / 4); ++e) {
                const float4 kk = float4(kr[e]);
                for (uint qi = 0; qi < NQ; ++qi) s[qi] += dot(qs[qi][e], kk);
            }
            for (uint qi = 0; qi < NQ; ++qi) s[qi] += float(mb[(size_t)qi * S + j]);
        } else {
            for (uint qi = 0; qi < NQ; ++qi) s[qi] = -INFINITY;
        }
        for (uint qi = 0; qi < NQ; ++qi) {
            const float bm = simd_max(s[qi]);
            const float mn = max(m[qi], bm);
            const float p = (s[qi] == -INFINITY) ? 0.0f : metal::exp(s[qi] - mn);
            const float corr = (m[qi] == -INFINITY) ? 0.0f : metal::exp(m[qi] - mn);
            ls[qi] = ls[qi] * corr + simd_sum(p);
            o[qi] *= corr;
            m[qi] = mn;
            pt[sg][qi][lane] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int nk = min(32, S - jb);
        for (int t = 0; t < ((SKIP & 2) ? 1 : nk); ++t) {
            const float4 vv = float4(*((const device bfloat4*)(vb + (size_t)(jb + t) * v_strides[2]) + lane));
            for (uint qi = 0; qi < NQ; ++qi) o[qi] += pt[sg][qi][t] * vv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (EXIT == 2) { if (lane == 0) pm[tg] = m[0] + ls[0] + o[0].x; return; }
    // merge this threadgroup's simdgroups
    threadgroup float tm[NSG][NQ], tl[NSG][NQ];
    threadgroup float4 to[NSG][NQ][D / 4];
    for (uint qi = 0; qi < NQ; ++qi) {
        if (lane == 0) { tm[sg][qi] = m[qi]; tl[sg][qi] = ls[qi]; }
        to[sg][qi][lane] = o[qi];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t pbase = ((size_t)kvh * nch + ch) * NQ;
    for (uint i = tid; i < NQ * D / 4; i += NT) {
        const uint qi = i / (D / 4), e = i % (D / 4);
        float M = -INFINITY;
        for (uint t = 0; t < NSG; ++t) M = max(M, tm[t][qi]);
        float lsum = 0.0f;
        float4 osum = 0.0f;
        if (M > -INFINITY) {
            for (uint t = 0; t < NSG; ++t) {
                const float w = metal::exp(tm[t][qi] - M);
                lsum += w * tl[t][qi];
                osum += w * to[t][qi][e];
            }
        }
        if (e == 0) { pm[pbase + qi] = M; pl[pbase + qi] = lsum; }
        ((device float4*)po)[(pbase + qi) * (D / 4) + e] = osum;
    }
"""

_P2 = """
    const uint i = thread_position_in_grid.x;
    const int nch = prm[0];
    const uint d = i % D, row = i / D;               // row = kvh * NQ + qi
    const uint kvh = row / NQ, qi = row % NQ;
    const float sk = float(sinks[row]);
    const size_t b0 = (size_t)kvh * nch * NQ + qi;
    float M = sk;
    for (int c = 0; c < nch; ++c) M = max(M, pm[b0 + c * NQ]);
    float den = metal::exp(sk - M), num = 0.0f;
    for (int c = 0; c < nch; ++c) {
        const float mc = pm[b0 + c * NQ];
        if (mc == -INFINITY) continue;
        const float w = metal::exp(mc - M);
        den += w * pl[b0 + c * NQ];
        num += w * po[(b0 + c * NQ) * D + d];
    }
    out[i] = OUT_T(num / den);
"""

_P1_NOMERGE = """
    constexpr uint NT = NSG * 32;
    constexpr uint CK = NSG * KPS;                 // keys per threadgroup
    const int S = int(k_shape[2]);
    const int nch = (S + int(CK) - 1) / int(CK);
    const uint tg = threadgroup_position_in_grid.x;
    const uint kvh = tg / uint(nch), ch = tg % uint(nch);
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const float scale = sc[0];

    threadgroup float4 qs[NQ][D / 4];
    threadgroup float pt[NSG][NQ][32];
    for (uint i = tid; i < NQ * D / 4; i += NT) {
        const uint qi = i / (D / 4), e = i % (D / 4);
        const device bfloat* qr = q + (size_t)(kvh * NQ + qi) * D + e * 4;
        qs[qi][e] = float4(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])) * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (EXIT == 1) return;

    const device bfloat* kb = k + kvh * k_strides[1];
    const device bfloat* vb = v + kvh * v_strides[1];
    const device bfloat* mb = mask + (size_t)kvh * NQ * S;
    float m[NQ], ls[NQ];
    float4 o[NQ];
    for (uint qi = 0; qi < NQ; ++qi) { m[qi] = -INFINITY; ls[qi] = 0.0f; o[qi] = 0.0f; }
    const int j0 = int(ch * CK + sg * KPS);
    for (int jb = j0; jb < min(j0 + int(KPS), S); jb += 32) {
        const int j = jb + int(lane);
        float s[NQ];
        if (j < S) {
            for (uint qi = 0; qi < NQ; ++qi) s[qi] = 0.0f;
            const device bfloat4* kr = (const device bfloat4*)(kb + (size_t)j * k_strides[2]);
            for (uint e = 0; e < ((SKIP & 1) ? 1u : D / 4); ++e) {
                const float4 kk = float4(kr[e]);
                for (uint qi = 0; qi < NQ; ++qi) s[qi] += dot(qs[qi][e], kk);
            }
            for (uint qi = 0; qi < NQ; ++qi) s[qi] += float(mb[(size_t)qi * S + j]);
        } else {
            for (uint qi = 0; qi < NQ; ++qi) s[qi] = -INFINITY;
        }
        for (uint qi = 0; qi < NQ; ++qi) {
            const float bm = simd_max(s[qi]);
            const float mn = max(m[qi], bm);
            const float p = (s[qi] == -INFINITY) ? 0.0f : metal::exp(s[qi] - mn);
            const float corr = (m[qi] == -INFINITY) ? 0.0f : metal::exp(m[qi] - mn);
            ls[qi] = ls[qi] * corr + simd_sum(p);
            o[qi] *= corr;
            m[qi] = mn;
            pt[sg][qi][lane] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int nk = min(32, S - jb);
        for (int t = 0; t < ((SKIP & 2) ? 1 : nk); ++t) {
            const float4 vv = float4(*((const device bfloat4*)(vb + (size_t)(jb + t) * v_strides[2]) + lane));
            for (uint qi = 0; qi < NQ; ++qi) o[qi] += pt[sg][qi][t] * vv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t pidx = (((size_t)kvh * nch + ch) * NSG + sg) * NQ;
    for (uint qi = 0; qi < NQ; ++qi) {
        if (lane == 0) { pm[pidx + qi] = m[qi]; pl[pidx + qi] = ls[qi]; }
        ((device float4*)po)[(pidx + qi) * (D / 4) + lane] = o[qi];
    }
"""

_K = {}


def _kernels():
    if not _K:
        _K["p1"] = mx.fast.metal_kernel(name="ik_gqa_p1", input_names=["q", "k", "v", "mask", "sc"],
                                        output_names=["pm", "pl", "po"], source=_P1, ensure_row_contiguous=False)
        _K["p1n"] = mx.fast.metal_kernel(name="ik_gqa_p1n", input_names=["q", "k", "v", "mask", "sc"],
                                         output_names=["pm", "pl", "po"], source=_P1_NOMERGE,
                                         ensure_row_contiguous=False)
        _K["p2"] = mx.fast.metal_kernel(name="ik_gqa_p2", input_names=["pm", "pl", "po", "sinks", "prm"],
                                        output_names=["out"], source=_P2)
    return (_K["p1"] if MERGE else _K["p1n"]), _K["p2"]


def attention(q, k, v, mask, sinks, scale, kps=None, nsg=None, skip=0):
    kps = kps or KPS
    nsg = nsg or NSG
    _, nqh, _, d = q.shape
    hkv, S = int(k.shape[1]), int(k.shape[2])
    nq = nqh // hkv
    ck = nsg * kps
    nch = -(-S // ck)
    p1, p2 = _kernels()
    npart = nch if MERGE else nch * nsg
    pm, pl, po = p1(inputs=[q, k, v, mask, mx.array([scale], dtype=mx.float32)],
                    template=[("NQ", nq), ("D", d), ("KPS", kps), ("NSG", nsg), ("SKIP", skip), ("EXIT", 0)],
                    grid=(hkv * nch * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
                    output_shapes=[(hkv * npart * nq,), (hkv * npart * nq,), (hkv * npart * nq * d,)],
                    output_dtypes=[mx.float32] * 3)
    out, = p2(inputs=[pm, pl, po, sinks, mx.array([npart], dtype=mx.int32)],
              template=[("NQ", nq), ("D", d), ("OUT_T", q.dtype)],
              grid=(nqh * d, 1, 1), threadgroup=(min(256, nqh * d), 1, 1),
              output_shapes=[(1, nqh, 1, d)], output_dtypes=[q.dtype])
    return out
