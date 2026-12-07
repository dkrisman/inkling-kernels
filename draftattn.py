"""Batched DSpark drafter attention without the ring copy for attention (INKLING_DRAFT_ATTN=1, with draftvec.py).

oMLX's batched draft attends each drafter layer's block queries over the request's ring (capacity 1,031 slots,
keys of the newest committed context rows) plus the block's own keys: it concatenates ring and block keys and values
(a copy of every ring) and calls MLX's SDPA with a boolean mask and the layer's attention sinks. At 32 requests that
was 1.3 ms of concatenation and 3.4 ms of SDPA per draft for 3 layers (section profile; MLX's kernel reads K/V
once per query row, and a block has 3 heads x 8 rows per KV head).

Here one partial kernel per (key chunk, KV head, request) stages each K/V tile once (half, as oMLX's decode kernels
do) for all G x L query vectors of the KV head, reading the ring and the block keys in place (slot k < C from the
ring if ring_valid[b, k], k >= C block key k - C), with an online softmax in base 2; oMLX 0.8.4's decode fold kernel
then merges the chunks starting from the sink logit. Not bit-identical to SDPA (another summation order, half
staging); drafts only change slightly, and their q stays exact.
"""
from __future__ import annotations

import functools
import os

import mlx.core as mx

ON = os.environ.get("INKLING_DRAFT_ATTN", "") not in ("", "0")
CHUNK = int(os.environ.get("INKLING_DRAFT_ATTN_CHUNK", "256") or 256)
NSG = int(os.environ.get("INKLING_DRAFT_ATTN_NSG", "4") or 4)

_PART = """
    constexpr int BK = 32;
    constexpr int R = G * L;
    constexpr int NT = NSG * 32;
    constexpr int LDK = BK + 8;
    constexpr int LDV = D + 8;
    constexpr float LOG2E = 1.4426950408889634f;
    const int ch = int(threadgroup_position_in_grid.x);
    const int hk = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const uint lane = thread_index_in_simdgroup;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = sg * 32 + int(lane);
    const int NS = dims[0];
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int r = sg * 8 + fm;
    const bool row_sg = sg * 8 < R;
    const bool rv = r < R;
    const int h = hk * G + (rv ? r / L : 0);
    const int pos = rv ? r % L : 0;
    const float qscale = scale[0] * LOG2E;
    threadgroup half Ks[D * LDK];
    threadgroup half Vs[BK * LDV];
    threadgroup bool ok[BK];

    simdgroup_half8x8 Qf[D / 8];
    const device T* qp = q + ((ulong(b) * HQ + h) * L + pos) * D;
    for (int db = 0; db < D / 8; ++db) {
        float2 qv = rv ? float2(float(qp[db * 8 + fn]), float(qp[db * 8 + fn + 1])) : float2(0.0f);
        Qf[db].thread_elements()[0] = half(qv.x);
        Qf[db].thread_elements()[1] = half(qv.y);
    }
    simdgroup_float8x8 Of[D / 8];
    for (int db = 0; db < D / 8; ++db) {
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = 0.0f;
    float l = 0.0f;
    bool started = false;
    const device T* rkb = rk + (ulong(b) * HKV + hk) * C * D;
    const device T* rvb = rvv + (ulong(b) * HKV + hk) * C * D;
    const device T* pkb = pk + (ulong(b) * HKV + hk) * L * D;
    const device T* okb = ok_k + (ulong(b) * HKV + hk) * W * D;
    const device T* ovb = ok_v + (ulong(b) * HKV + hk) * W * D;
    const device T* pvb = pv + (ulong(b) * HKV + hk) * L * D;
    const int kbeg = ch * CHUNK;
    const int kend = min(kbeg + CHUNK, C + W + L);
    for (int k0 = kbeg; k0 < kend; k0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < BK) {
            const int key = k0 + tid;
            ok[tid] = key < kend && (key < C ? valid[ulong(b) * C + key] != 0
                                     : (key < C + W ? ovalid[ulong(b) * (W > 0 ? W : 1) + key - C] != 0 : true));
        }
        for (int c = tid; c < BK * D / 8; c += NT) {
            const int rr = c / (D / 8);
            const int col = (c % (D / 8)) * 8;
            const int key = k0 + rr;
            uint4 kw = uint4(0);
            uint4 vw = uint4(0);
            if (key < kend) {
                const device T* kp = key < C ? rkb + ulong(key) * D
                                   : (key < C + W ? okb + ulong(key - C) * D : pkb + ulong(key - C - W) * D);
                const device T* vp = key < C ? rvb + ulong(key) * D
                                   : (key < C + W ? ovb + ulong(key - C) * D : pvb + ulong(key - C - W) * D);
                kw = *(const device uint4*)(kp + col);
                vw = *(const device uint4*)(vp + col);
            }
            threadgroup half* kd = Ks + col * LDK + rr;
            threadgroup half* vd = Vs + rr * LDV + col;
            for (int j = 0; j < 4; ++j) {
                kd[(2 * j) * LDK] = half(as_type<float>(kw[j] << 16));
                kd[(2 * j + 1) * LDK] = half(as_type<float>(kw[j] & 0xFFFF0000u));
                vd[2 * j] = half(as_type<float>(vw[j] << 16));
                vd[2 * j + 1] = half(as_type<float>(vw[j] & 0xFFFF0000u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!row_sg) {
            continue;
        }
        bool any = false;
        for (int j = 0; j < BK; ++j) {
            any = any || ok[j];
        }
        if (!any) {
            continue;
        }
        simdgroup_float8x8 Sf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (int db = 0; db < D / 8; ++db) {
                simdgroup_half8x8 Kt;
                simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }
        float sc[BK / 4];
        float rmax = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int col = kb * 8 + fn + e;
                const float s = ok[col] ? Sf[kb].thread_elements()[e] * qscale : -INFINITY;
                sc[kb * 2 + e] = s;
                rmax = max(rmax, s);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8));
        const float m_new = started ? max(m, rmax) : rmax;
        const float factor = started ? precise::exp2(m - m_new) : 0.0f;
        float rsum = 0.0f;
        simdgroup_half8x8 Pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float s = sc[kb * 2 + e];
                const float p = s > -INFINITY ? precise::exp2(s - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = half(p);
                rsum += p;
            }
        }
        rsum += simd_shuffle_xor(rsum, 1);
        rsum += simd_shuffle_xor(rsum, 8);
        l = l * factor + rsum;
        m = m_new;
        started = true;
        for (int db = 0; db < D / 8; ++db) {
            Of[db].thread_elements()[0] *= factor;
            Of[db].thread_elements()[1] *= factor;
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_half8x8 Vm;
                simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
    }
    if (row_sg && rv) {
        const ulong slot = ((ulong(b) * HQ + h) * L + pos) * NS + ch;
        if (fn == 0) {
            part_m[slot] = started ? m : 0.0f;
            part_l[slot] = started ? l : 0.0f;
        }
        device float* op = part_o + slot * D;
        for (int db = 0; db < D / 8; ++db) {
            op[db * 8 + fn] = started ? Of[db].thread_elements()[0] : 0.0f;
            op[db * 8 + fn + 1] = started ? Of[db].thread_elements()[1] : 0.0f;
        }
    }
"""


@functools.cache
def _kernels():
    from omlx.patches.inkling2 import kernels as KN
    part = mx.fast.metal_kernel(name="ik_draftattn_part",
                                input_names=["q", "rk", "rvv", "pk", "pv", "valid", "ok_k", "ok_v", "ovalid", "dims", "scale"],
                                output_names=["part_o", "part_m", "part_l"], source=_PART)
    fold = mx.fast.metal_kernel(name="ik_draftattn_fold", input_names=["part_o", "part_m", "part_l", "sink", "fdims"],
                                output_names=["out"], source=KN._DECODE_FOLD_SOURCE, ensure_row_contiguous=False)
    return part, fold


def attend(q, rk, rv, pk, pv, scale, valid, sinks=None, chunk=None, nsg=None, ok=None, ov=None, ovalid=None):
    """SDPA of q [B, HQ, L, D] over concat(ring [B, HKV, C, D] where valid [B, C], block [B, HKV, L, D]) with sinks
    [HQ] (natural-log logits) or None; non-causal. Returns [B, HQ, L, D] in q's dtype. ok / ov [B, HKV, W, D] with
    ovalid [B, W]: W more keys (a predraft's new context rows, read in place of the ring slots they will fill)."""
    part, fold = _kernels()
    b, hq, length, d = (int(v) for v in q.shape)
    hkv, cap = int(rk.shape[1]), int(rk.shape[2])
    chunk = chunk or CHUNK
    nsg = max(nsg or NSG, -(-(hq // hkv) * length // 8))
    if ok is None:
        w, ok, ov, ovalid = 0, q[:1, :1, :1], q[:1, :1, :1], mx.zeros((1,), dtype=mx.bool_)
    else:
        w = int(ok.shape[2])
    ns = -(-(cap + w + length) // chunk)
    po, pm, pl = part(
        inputs=[q, rk, rv, pk, pv, valid.astype(mx.uint8), ok, ov, ovalid.astype(mx.uint8), mx.array([ns], dtype=mx.int32),
                mx.array([scale], dtype=mx.float32)],
        template=[("T", q.dtype), ("D", d), ("G", hq // hkv), ("L", length), ("HQ", hq), ("HKV", hkv), ("C", cap), ("W", w),
                  ("CHUNK", chunk), ("NSG", nsg)],
        grid=(ns * nsg * 32, hkv, b), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(b, hq, length, ns, d), (b, hq, length, ns), (b, hq, length, ns)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    if sinks is None:
        sink = mx.full((1, 1, 1), -float("inf"), dtype=mx.float32)
        sink = mx.broadcast_to(sink, (b, length, hq))
    else:
        sink = mx.broadcast_to(sinks.astype(mx.float32)[None, None, :], (b, length, hq))
    return fold(inputs=[po, pm, pl, sink, mx.array([length, ns], dtype=mx.int32)],
                template=[("T", q.dtype), ("D", d), ("HQ", hq)],
                grid=(b * hq * length * 32, 1, 1), threadgroup=(32, 1, 1),
                output_shapes=[(b, hq, length, d)], output_dtypes=[q.dtype])[0]
