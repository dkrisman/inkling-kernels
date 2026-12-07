#!/usr/bin/env python3
"""Prototype & benchmark Split-K M5 NAX verify attention (Question B & H):
  - 1 simdgroup (32 threads) per (kvh, split) -> 0 bytes TG memory, 0 barriers in key loop!
  - All NQ = G * L (6, 9, 12 <= 16) queries share every K/V load via 16x32x32 NAX matmul2d!
  - ZERO dense mask buffer! Applies causal/window mask + inline rel[r, h, dist] in registers!
  - Also tests inline rq @ rel_proj (0 rel buffer too!) and existing gqattn.py at 11k!
"""
import os, sys, time, math, statistics as st
import mlx.core as mx
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import gqattn
from omlx.custom_kernels.attention.fast import sdpa_decode

_NAX_HDR = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

# Pass 1: 1 simdgroup (32 threads) per (kvh, split). ZERO threadgroup memory, ZERO barriers!
# Inputs:
#   q:   [1, HQ, L, 128] or [1, HQ*L, 1, 128] (ordered kvh, gh, r -> row qi = gh*L + r)
#   k,v: [1, HKV, S, 128] (strided OK, last dim contiguous)
#   rel: [1, L, HQ, R] (strided OK, last dim contiguous)
#   prm: [S, k_splits, W, R] int32
#   sc:  [scale] float32
# Outputs:
#   po:  [HKV, k_splits, NQ, 128] float32 (unnormalized partial O)
#   pm:  [HKV, k_splits, NQ] float32 (log2 max_s)
#   pl:  [HKV, k_splits, NQ] float32 (sum_exp in base 2)
_P1_REL_SRC = r"""
    constexpr int D = 128;
    constexpr int TDH = 8;      // 8 x 16-wide head-dim fragments = 128 dims!
    constexpr int NQ = G * L;   // 6, 9, 12, 15 <= 16
    constexpr float LOG2E = 1.44269504089f;

    const int tg = int(threadgroup_position_in_grid.x);
    const int k_splits = prm[1];
    const int kvh = tg / k_splits;
    const int sp = tg % k_splits;
    const int S = prm[0];
    const int W = prm[2];
    const int R = prm[3];
    const float scale = sc[0];

    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);       // 0..7
    const short fn = ((qid & 2) | (lane & 1)) * 4;        // 0, 4, 8, 12
    const short fcol = 2 * fn;                            // 0, 8, 16, 24

    // Active key range for this split (aligned to 32-key steps, clipped to [valid_lo, S))
    // For sliding window W > 0, keys older than S - L - W + 1 are completely masked for ALL rows!
    const int valid_lo = (W > 0) ? max(0, S - L - W + 1) : 0;
    const int total_keys = S - valid_lo;
    const int blocks32 = (total_keys + 31) >> 5;
    const int b_start = (blocks32 * sp) / k_splits;
    const int b_end = (blocks32 * (sp + 1)) / k_splits;
    const int ks = valid_lo + b_start * 32;
    const int ke = min(S, valid_lo + b_end * 32);

    const bool r0_ok = fm < NQ;
    const bool r1_ok = (fm + 8) < NQ;
    const int q0_idx = r0_ok ? fm : 0;
    const int q1_idx = r1_ok ? (fm + 8) : 0;
    const int gh0 = q0_idx / L, rr0 = q0_idx % L;
    const int gh1 = q1_idx / L, rr1 = q1_idx % L;
    const int h0 = kvh * G + gh0;
    const int h1 = kvh * G + gh1;

    // q is [1, HQ*L, 1, D] contiguous (from attnfuse/vattn) OR [1, HQ, L, D] via strides!
    const device bfloat* qp0 = (const device bfloat*)q + size_t(kvh * NQ + q0_idx) * D + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + size_t(kvh * NQ + q1_idx) * D + fcol;
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + fcol;
    const device bfloat* rel0 = (const device bfloat*)rel + rr0 * rel_strides[1] + h0 * rel_strides[2];
    const device bfloat* rel1 = (const device bfloat*)rel + rr1 * rel_strides[1] + h1 * rel_strides[2];

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
    using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
    auto pa_ct = pv_op.template get_left_input_cooperative_tensor<half, bfloat, float>();
    auto vb_ct = pv_op.template get_right_input_cooperative_tensor<half, bfloat, float>();
    using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
    using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;

    auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) { of0[i] = 0.0f; of1[i] = 0.0f; of2[i] = 0.0f; of3[i] = 0.0f; }

    // Preload Q into registers? At D=128, Q is 4 x vec<bfloat,8> x 2 = 32 bfloat16 = 16 u32 regs!
    // Try keeping Q in registers vs L1 (let's preload Q0/Q1 for 0 L1 reloads of Q!).
    vec<bfloat, 8> qv0[4], qv1[4];
    UNROLL for (short jj = 0; jj < 4; ++jj) {
        qv0[jj] = r0_ok ? *(const device vec<bfloat, 8>*)(qp0 + 32 * jj) : vec<bfloat, 8>(0);
        qv1[jj] = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
    }

    float max_s[2] = {-INFINITY, -INFINITY};
    float sum_s[2] = {0.0f, 0.0f};

    for (int k0 = ks; k0 < ke; k0 += 32) {
        const uint krow0 = uint(min(k0 + fm, S - 1));
        const uint krow1 = uint(min(k0 + fm + 8, S - 1));
        const uint krow2 = uint(min(k0 + 16 + fm, S - 1));
        const uint krow3 = uint(min(k0 + 16 + fm + 8, S - 1));

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        UNROLL for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;

        UNROLL for (short jj = 0; jj < 4; ++jj) {
            const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow0 * skl + 32 * jj));
            const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow1 * skl + 32 * jj));
            const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow2 * skl + 32 * jj));
            const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow3 * skl + 32 * jj));
            UNROLL for (short j = 0; j < 4; ++j) {
                qa_ct[j]      = qv0[jj][j];
                qa_ct[4 + j]  = qv1[jj][j];
                qa_ct[8 + j]  = qv0[jj][4 + j];
                qa_ct[12 + j] = qv1[jj][4 + j];
                kb_ct[j]      = a0[j];
                kb_ct[4 + j]  = a1[j];
                kb_ct[8 + j]  = a2[j];
                kb_ct[12 + j] = a3[j];
                kb_ct[16 + j] = a0[4 + j];
                kb_ct[20 + j] = a1[4 + j];
                kb_ct[24 + j] = a2[4 + j];
                kb_ct[28 + j] = a3[4 + j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
        }

        vec<float, 8> s[2];
        UNROLL for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }

        // Inline causal + window + relative bias!
        // Fast path when entire 32-key block has dist >= R (true for ~91% of 11k full-attention blocks!):
        const bool all_far = (S - L - (k0 + 31)) >= R && (W == 0) && (k0 + 32 <= ke);
        if (all_far) {
            const float scale2 = scale * LOG2E;
            UNROLL for (short f = 0; f < 2; ++f) {
                UNROLL for (short i = 0; i < 8; ++i) s[f][i] *= scale2;
            }
        } else {
            UNROLL for (short f = 0; f < 2; ++f) {
                const int jbase = k0 + 16 * f + fn;
                UNROLL for (short j = 0; j < 4; ++j) {
                    const int kj = jbase + j;
                    const int d0 = S - L + rr0 - kj;
                    const bool ok0 = r0_ok && (kj < ke) && (d0 >= 0) && (W == 0 || d0 < W);
                    float v0 = ok0 ? (s[f][j] * scale + (d0 < R ? float(rel0[d0]) : 0.0f)) * LOG2E : -INFINITY;
                    s[f][j] = v0;

                    const int d1 = S - L + rr1 - kj;
                    const bool ok1 = r1_ok && (kj < ke) && (d1 >= 0) && (W == 0 || d1 < W);
                    float v1 = ok1 ? (s[f][4 + j] * scale + (d1 < R ? float(rel1[d1]) : 0.0f)) * LOG2E : -INFINITY;
                    s[f][4 + j] = v1;
                }
            }
        }

        // Online softmax per row (fm and fm + 8)
        float factor[2];
        UNROLL for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            UNROLL for (short f = 0; f < 2; ++f) {
                m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float new_max = max(max_s[i], m);
            float rs = 0.0f;
            if (new_max > -INFINITY) {
                UNROLL for (short f = 0; f < 2; ++f) {
                    UNROLL for (short j = 0; j < 4; ++j) {
                        const float sv = s[f][4 * i + j];
                        const float pv = (sv == -INFINITY) ? 0.0f : fast::exp2(sv - new_max);
                        s[f][4 * i + j] = pv;
                        rs += pv;
                    }
                }
            } else {
                UNROLL for (short f = 0; f < 2; ++f) {
                    UNROLL for (short j = 0; j < 4; ++j) s[f][4 * i + j] = 0.0f;
                }
            }
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            factor[i] = (max_s[i] == -INFINITY || max_s[i] == new_max) ? 1.0f : fast::exp2(max_s[i] - new_max);
            max_s[i] = new_max;
            sum_s[i] = sum_s[i] * factor[i] + rs;
        }
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            UNROLL for (short h = 0; h < 2; ++h) {
                UNROLL for (short j = 0; j < 4; ++j) {
                    of0[8 * h + j] *= factor[0]; of0[8 * h + 4 + j] *= factor[1];
                    of1[8 * h + j] *= factor[0]; of1[8 * h + 4 + j] *= factor[1];
                    of2[8 * h + j] *= factor[0]; of2[8 * h + 4 + j] *= factor[1];
                    of3[8 * h + j] *= factor[0]; of3[8 * h + 4 + j] *= factor[1];
                }
            }
        }

        // O += P @ V via half2 hi+lo split (exact to 2^-24)
        UNROLL for (short f = 0; f < 2; ++f) {
            const uint vr0 = (f == 0) ? krow0 : krow2;
            const uint vr1 = (f == 0) ? krow1 : krow3;
            UNROLL for (short i = 0; i < 8; ++i) {
                const half hi = half(s[f][i]);
                const half lo = half(s[f][i] - float(hi));
                pa_ct[i] = hi;
                pa_ct[8 + i] = lo;
            }
            UNROLL for (short id = 0; id < 8; id += 2) {
                const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (vr0 * svl + 16 * id));
                const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (vr1 * svl + 16 * id));
                UNROLL for (short j = 0; j < 4; ++j) {
                    vb_ct[j]      = ra[j];     vb_ct[4 + j]  = rb[j];
                    vb_ct[8 + j]  = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
                    vb_ct[16 + j] = ra[j];     vb_ct[20 + j] = rb[j];
                    vb_ct[24 + j] = ra[4 + j]; vb_ct[28 + j] = rb[4 + j];
                }
                if (id == 0) pv_op.run(pa_ct, vb_ct, of0);
                else if (id == 2) pv_op.run(pa_ct, vb_ct, of1);
                else if (id == 4) pv_op.run(pa_ct, vb_ct, of2);
                else pv_op.run(pa_ct, vb_ct, of3);
            }
        }
    }

    // Store partials for this split (unpermuting head dim back to contiguous 0..127)
    const size_t pbase = (size_t(kvh) * k_splits + sp) * NQ;
    UNROLL for (short i = 0; i < 2; ++i) {
        const int qi = fm + 8 * i;
        if (qi >= NQ) continue;
        if (fn == 0) {
            pm[pbase + qi] = max_s[i];
            pl[pbase + qi] = sum_s[i];
        }
        device float* o = po + (pbase + qi) * D + fcol;
        UNROLL for (short jj = 0; jj < 4; ++jj) {
            vec<float, 8> w;
            UNROLL for (short j = 0; j < 4; ++j) {
                if (jj == 0)      { w[j] = of0[4 * i + j]; w[4 + j] = of0[8 + 4 * i + j]; }
                else if (jj == 1) { w[j] = of1[4 * i + j]; w[4 + j] = of1[8 + 4 * i + j]; }
                else if (jj == 2) { w[j] = of2[4 * i + j]; w[4 + j] = of2[8 + 4 * i + j]; }
                else              { w[j] = of3[4 * i + j]; w[4 + j] = of3[8 + 4 * i + j]; }
            }
            *(device vec<float, 8>*)(o + 32 * jj) = w;
        }
    }
"""

# Pass 2: merge splits + apply per-query sink (base-2 exp2!) -> out [1, HKV*NQ, 1, 128]
_P2_SRC = r"""
    constexpr float LOG2E = 1.44269504089f;
    const uint row = threadgroup_position_in_grid.x;   // 0 .. HKV*NQ - 1
    const uint d4 = thread_position_in_threadgroup.x;  // 0 .. 31 (1 float4 = 4 dims per lane!)
    const int k_splits = prm[1];
    const uint kvh = row / NQ, qi = row % NQ;
    const float sk2 = float(sinks[row]) * LOG2E;
    const size_t b0 = size_t(kvh) * k_splits * NQ + qi;

    float M = sk2;
    for (int c = 0; c < k_splits; ++c) M = max(M, pm[b0 + c * NQ]);
    float den = fast::exp2(sk2 - M);
    float4 num = float4(0.0f);
    for (int c = 0; c < k_splits; ++c) {
        const float mc = pm[b0 + c * NQ];
        if (mc == -INFINITY) continue;
        const float w = fast::exp2(mc - M);
        den += w * pl[b0 + c * NQ];
        num += w * ((const device float4*)po)[(b0 + c * NQ) * 32 + d4];
    }
    ((device bfloat4*)out)[size_t(row) * 32 + d4] = bfloat4(num / den);
"""

k_p1 = mx.fast.metal_kernel(name="ik_nax_vattn_p1", input_names=["q","k","v","rel","prm","sc"], output_names=["po","pm","pl"], header=_NAX_HDR, source=_P1_REL_SRC, ensure_row_contiguous=False)
k_p2 = mx.fast.metal_kernel(name="ik_nax_vattn_p2", input_names=["po","pm","pl","sinks","prm"], output_names=["out"], source=_P2_SRC)

def nax_vattn(qo, k, v, rel, sinks, scale, window, k_splits):
    # qo: [1, HQ*L, 1, 128], k/v: [1, 8, S, 128], rel: [1, L, 24, R], sinks: [HQ*L]
    hkv = int(k.shape[1]); S = int(k.shape[2]); R = int(rel.shape[-1])
    L = int(rel.shape[1]); G = int(rel.shape[2]) // hkv; nq = G * L
    prm = mx.array([S, k_splits, int(window or 0), R], dtype=mx.int32)
    sc = mx.array([float(scale)], dtype=mx.float32)
    po, pm, pl = k_p1(
        inputs=[qo, k, v, rel, prm, sc],
        template=[("G", G), ("L", L)],
        grid=(hkv * k_splits * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(hkv, k_splits, nq, 128), (hkv, k_splits, nq), (hkv, k_splits, nq)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = k_p2(
        inputs=[po, pm, pl, sinks, prm],
        template=[("NQ", nq)],
        grid=(hkv * nq * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, hkv * nq, 1, 128)], output_dtypes=[qo.dtype],
    )
    return out

# Reference: build mask + omlx sdpa_decode (exact live path!)
def ref_sdpa(qo, k, v, rel, sinks, scale, window):
    hkv = int(k.shape[1]); S = int(k.shape[2]); R = int(rel.shape[-1])
    L = int(rel.shape[1]); HQ = int(rel.shape[2])
    # Build dense mask matching vattn.py
    import vattn
    q_hld = qo.reshape(1, HQ, L, 128)
    s_lhq = sinks.reshape(HQ, L).T[None]
    return vattn.verify_attention_sdpa(q_hld, k, v, rel, s_lhq, scale, window).reshape(1, HQ * L, 1, 128)

print("=== 1. EXACTNESS CHECKS vs live vattn+sdpa_decode ===", flush=True)
scale = 128.0 ** -0.5
for S, W, label in [(1027, 1024, "sliding 1k"), (1027, 0, "full 1k"), (11000, 0, "full 11k")]:
    for L in (2, 3, 4):
        qo = mx.random.normal((1, 24 * L, 1, 128)).astype(mx.bfloat16) * 0.5
        k = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16) * 0.5
        v = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16) * 0.5
        rel = mx.random.normal((1, L, 24, 1024)).astype(mx.bfloat16) * 0.2
        sinks = mx.random.normal((24 * L,)).astype(mx.bfloat16) * 0.5
        mx.eval(qo, k, v, rel, sinks)
        ref = ref_sdpa(qo, k, v, rel, sinks, scale, W)
        ks = 8 if S < 2000 else 32
        got = nax_vattn(qo, k, v, rel, sinks, scale, W, ks)
        mx.eval(ref, got)
        diff = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))
        print(f"  {label:<10} L={L} sp={ks:2d}: max_diff={diff.max().item():.5f} mean_diff={diff.mean().item():.6f} eq={(got==ref).mean().item()*100:.1f}%", flush=True)

# === 2. COLD MULTI-VISIT BENCHMARK ===
def bench(name, fn, n_calls, rounds=25):
    for _ in range(4): mx.eval(*fn())
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter(); mx.eval(*fn()); ts.append(1000 * (time.perf_counter() - t0))
    med = st.median(ts)
    print(f"  {name:<30} {med:6.3f} ms ({med*1000/n_calls:5.1f} us/call, x{n_calls})", flush=True)

import vattn
print("\n=== 2. COLD SLIDING ATTENTION (S=1027, W=1024, 39 distinct KV caches = 1 block!) ===", flush=True)
N_SL = 39
ks_sl = [mx.random.normal((1, 8, 1027, 128)).astype(mx.bfloat16) * 0.5 for _ in range(N_SL)]
vs_sl = [mx.random.normal((1, 8, 1027, 128)).astype(mx.bfloat16) * 0.5 for _ in range(N_SL)]
mx.eval(*ks_sl, *vs_sl)
for L in (2, 3, 4):
    print(f"--- SLIDING ROWS = {L} ---", flush=True)
    qo = mx.random.normal((1, 24 * L, 1, 128)).astype(mx.bfloat16) * 0.5
    rel = mx.random.normal((1, L, 24, 1024)).astype(mx.bfloat16) * 0.2
    sinks = mx.random.normal((24 * L,)).astype(mx.bfloat16) * 0.5
    mask = mx.random.normal((1, 24 * L, 1, 1027)).astype(mx.bfloat16) * 0.2
    mx.eval(qo, rel, sinks, mask)
    bench("live sdpa_decode (w/ mask)", lambda: [sdpa_decode(qo, ks_sl[i], vs_sl[i], scale, mask=mask, sinks=sinks) for i in range(N_SL)], N_SL)
    bench("gqattn.py (w/ mask)", lambda: [gqattn.attention(qo, ks_sl[i], vs_sl[i], mask, sinks, scale) for i in range(N_SL)], N_SL)
    for sp in (4, 8, 16, 32):
        bench(f"NAX-vattn splits={sp:2d} (no mask)", lambda sp=sp: [nax_vattn(qo, ks_sl[i], vs_sl[i], rel, sinks, scale, 1024, sp) for i in range(N_SL)], N_SL)

print("\n=== 3. COLD FULL ATTENTION AT 11k (S=11000, W=0, 8 distinct KV caches = 1 block!) ===", flush=True)
N_FL = 8
ks_fl = [mx.random.normal((1, 8, 11000, 128)).astype(mx.bfloat16) * 0.5 for _ in range(N_FL)]
vs_fl = [mx.random.normal((1, 8, 11000, 128)).astype(mx.bfloat16) * 0.5 for _ in range(N_FL)]
mx.eval(*ks_fl, *vs_fl)
for L in (2, 3, 4):
    print(f"--- FULL 11k ROWS = {L} ---", flush=True)
    qo = mx.random.normal((1, 24 * L, 1, 128)).astype(mx.bfloat16) * 0.5
    q_hld = qo.reshape(1, 24, L, 128)
    rel = mx.random.normal((1, L, 24, 1024)).astype(mx.bfloat16) * 0.2
    sinks = mx.random.normal((24 * L,)).astype(mx.bfloat16) * 0.5
    s_lhq = sinks.reshape(24, L).T[None]
    mask = mx.random.normal((1, 24 * L, 1, 11000)).astype(mx.bfloat16) * 0.2
    mx.eval(qo, q_hld, rel, sinks, s_lhq, mask)
    bench("live vattn_prep+sdpa_decode", lambda: [vattn.verify_attention_sdpa(q_hld, ks_fl[i], vs_fl[i], rel, s_lhq, scale, 0) for i in range(N_FL)], N_FL)
    bench("live sdpa_decode only", lambda: [sdpa_decode(qo, ks_fl[i], vs_fl[i], scale, mask=mask, sinks=sinks) for i in range(N_FL)], N_FL)
    bench("gqattn.py (w/ mask, KPS=32)", lambda: [gqattn.attention(qo, ks_fl[i], vs_fl[i], mask, sinks, scale) for i in range(N_FL)], N_FL)
    for sp in (16, 32, 48, 64, 96):
        bench(f"NAX-vattn splits={sp:2d} (no mask)", lambda sp=sp: [nax_vattn(qo, ks_fl[i], vs_fl[i], rel, sinks, scale, 0, sp) for i in range(N_FL)], N_FL)
