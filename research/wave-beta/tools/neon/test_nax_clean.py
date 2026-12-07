#!/usr/bin/env python3
"""Clean, coalesced Split-K M5 NAX verify attention in-model (zero-drift, ctx=1024 & ctx=11000):
  - Sliding (attnfuse): coalesced bfloat4 load of mask[qi, kj..kj+3], ZERO branches!
  - Full (vattn): reads rel[r, h, d] directly, ZERO vattn_prep, ZERO 2.1 MB dense mask, all_far fast path!
  - Stacked with op_fast uchar4 TG1024!
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
import weakref
from omlx.patches.inkling2 import model as M

_NAX_HDR = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
"""

# P1 for SLIDING (reads coalesced bfloat4 mask [1, HQ*L, 1, S]; q is [1, HQ*L, 1, 128] contiguous)
_P1_MASK_SRC = r"""
    constexpr int D = 128;
    constexpr int NQ = G * L;
    constexpr float LOG2E = 1.44269504089f;

    const int tg = int(threadgroup_position_in_grid.x);
    const int k_splits = prm[1];
    const int kvh = tg / k_splits;
    const int sp = tg % k_splits;
    const int S = prm[0];
    const float scale = sc[0];

    const ushort lane = thread_index_in_simdgroup;
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const short fcol = 2 * fn;

    const int blocks32 = (S + 31) >> 5;
    const int b_start = (blocks32 * sp) / k_splits;
    const int b_end = (blocks32 * (sp + 1)) / k_splits;
    const int ks = b_start * 32;
    const int ke = min(S, b_end * 32);

    const bool r0_ok = fm < NQ;
    const bool r1_ok = (fm + 8) < NQ;
    const int q0_idx = r0_ok ? fm : 0;
    const int q1_idx = r1_ok ? (fm + 8) : 0;

    const device bfloat* qp0 = (const device bfloat*)q + size_t(kvh * NQ + q0_idx) * D + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + size_t(kvh * NQ + q1_idx) * D + fcol;
    const device bfloat* m0 = (const device bfloat*)mask + size_t(kvh * NQ + q0_idx) * S;
    const device bfloat* m1 = (const device bfloat*)mask + size_t(kvh * NQ + q1_idx) * S;
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + fcol;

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
            const vec<bfloat, 8> qa = r0_ok ? *(const device vec<bfloat, 8>*)(qp0 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow0 * skl + 32 * jj));
            const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow1 * skl + 32 * jj));
            const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow2 * skl + 32 * jj));
            const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow3 * skl + 32 * jj));
            UNROLL for (short j = 0; j < 4; ++j) {
                qa_ct[j]      = qa[j];      qa_ct[4 + j]  = qb[j];
                qa_ct[8 + j]  = qa[4 + j];  qa_ct[12 + j] = qb[4 + j];
                kb_ct[j]      = a0[j];      kb_ct[4 + j]  = a1[j];
                kb_ct[8 + j]  = a2[j];      kb_ct[12 + j] = a3[j];
                kb_ct[16 + j] = a0[4 + j];  kb_ct[20 + j] = a1[4 + j];
                kb_ct[24 + j] = a2[4 + j];  kb_ct[28 + j] = a3[4 + j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
        }

        vec<float, 8> s[2];
        UNROLL for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }

        if (k0 + 32 <= ke) {
            // Fast path: full 32-key block -> 1 coalesced bfloat4 mask load per fragment!
            UNROLL for (short f = 0; f < 2; ++f) {
                const int jbase = k0 + 16 * f + fn;
                const float4 mv0 = r0_ok ? float4(*(const device bfloat4*)(m0 + jbase)) : float4(-INFINITY);
                const float4 mv1 = r1_ok ? float4(*(const device bfloat4*)(m1 + jbase)) : float4(-INFINITY);
                UNROLL for (short j = 0; j < 4; ++j) {
                    s[f][j]     = (mv0[j] == -INFINITY) ? -INFINITY : (s[f][j] * scale + mv0[j]) * LOG2E;
                    s[f][4 + j] = (mv1[j] == -INFINITY) ? -INFINITY : (s[f][4 + j] * scale + mv1[j]) * LOG2E;
                }
            }
        } else {
            UNROLL for (short f = 0; f < 2; ++f) {
                const int jbase = k0 + 16 * f + fn;
                UNROLL for (short j = 0; j < 4; ++j) {
                    const int kj = jbase + j;
                    if (kj < ke) {
                        const float mv0 = r0_ok ? float(m0[kj]) : -INFINITY;
                        const float mv1 = r1_ok ? float(m1[kj]) : -INFINITY;
                        s[f][j]     = (mv0 == -INFINITY) ? -INFINITY : (s[f][j] * scale + mv0) * LOG2E;
                        s[f][4 + j] = (mv1 == -INFINITY) ? -INFINITY : (s[f][4 + j] * scale + mv1) * LOG2E;
                    } else {
                        s[f][j] = -INFINITY; s[f][4 + j] = -INFINITY;
                    }
                }
            }
        }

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

    const size_t pbase = (size_t(kvh) * k_splits + sp) * NQ;
    UNROLL for (short i = 0; i < 2; ++i) {
        const int qi = fm + 8 * i;
        if (qi >= NQ) continue;
        if (fn == 0) { pm[pbase + qi] = max_s[i]; pl[pbase + qi] = sum_s[i]; }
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

# P1 for FULL / vattn (reads rel [1, L, 24, R] directly, ZERO dense mask! q is [1, 24, L, 128] strided!)
_P1_REL_SRC = r"""
    constexpr int D = 128;
    constexpr int NQ = G * L;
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
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 4;
    const short fcol = 2 * fn;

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

    const device bfloat* qp0 = (const device bfloat*)q + h0 * q_strides[1] + rr0 * q_strides[2] + fcol;
    const device bfloat* qp1 = (const device bfloat*)q + h1 * q_strides[1] + rr1 * q_strides[2] + fcol;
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
            const vec<bfloat, 8> qa = r0_ok ? *(const device vec<bfloat, 8>*)(qp0 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow0 * skl + 32 * jj));
            const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow1 * skl + 32 * jj));
            const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow2 * skl + 32 * jj));
            const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow3 * skl + 32 * jj));
            UNROLL for (short j = 0; j < 4; ++j) {
                qa_ct[j]      = qa[j];      qa_ct[4 + j]  = qb[j];
                qa_ct[8 + j]  = qa[4 + j];  qa_ct[12 + j] = qb[4 + j];
                kb_ct[j]      = a0[j];      kb_ct[4 + j]  = a1[j];
                kb_ct[8 + j]  = a2[j];      kb_ct[12 + j] = a3[j];
                kb_ct[16 + j] = a0[4 + j];  kb_ct[20 + j] = a1[4 + j];
                kb_ct[24 + j] = a2[4 + j];  kb_ct[28 + j] = a3[4 + j];
            }
            qk_op.run(qa_ct, kb_ct, s_ct);
        }

        vec<float, 8> s[2];
        UNROLL for (short i = 0; i < 8; ++i) { s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }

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
                    const int c0 = clamp(d0, 0, R - 1);
                    s[f][j] = ok0 ? (s[f][j] * scale + (d0 < R ? float(rel0[c0]) : 0.0f)) * LOG2E : -INFINITY;

                    const int d1 = S - L + rr1 - kj;
                    const bool ok1 = r1_ok && (kj < ke) && (d1 >= 0) && (W == 0 || d1 < W);
                    const int c1 = clamp(d1, 0, R - 1);
                    s[f][4 + j] = ok1 ? (s[f][4 + j] * scale + (d1 < R ? float(rel1[c1]) : 0.0f)) * LOG2E : -INFINITY;
                }
            }
        }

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

    const size_t pbase = (size_t(kvh) * k_splits + sp) * NQ;
    UNROLL for (short i = 0; i < 2; ++i) {
        const int qi = fm + 8 * i;
        if (qi >= NQ) continue;
        if (fn == 0) { pm[pbase + qi] = max_s[i]; pl[pbase + qi] = sum_s[i]; }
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

_P2_1D_SRC = r"""
    constexpr float LOG2E = 1.44269504089f;
    const uint row = threadgroup_position_in_grid.x;
    const uint d4 = thread_position_in_threadgroup.x;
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

_P2_3D_SRC = r"""
    constexpr float LOG2E = 1.44269504089f;
    const uint row = threadgroup_position_in_grid.x;
    const uint d4 = thread_position_in_threadgroup.x;
    const int k_splits = prm[1];
    const uint kvh = row / NQ, qi = row % NQ;
    const uint h = row / L, r = row % L;
    const float sk2 = float(sinks[r * sinks_strides[1] + h * sinks_strides[2]]) * LOG2E;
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

_OP_FAST_SRC = r"""
    constexpr uint NSG = 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    threadgroup bfloat xs[L][IN];
    for (uint l = 0; l < L; ++l) {
        for (uint i4 = tid; i4 < IN / 4; i4 += 1024) {
            const uint c = i4 * 4;
            const uint h = c >> 7, d = c & 127;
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

K_P1_MASK = mx.fast.metal_kernel(name="ik_nax_p1_m", input_names=["q","k","v","mask","prm","sc"], output_names=["po","pm","pl"], header=_NAX_HDR, source=_P1_MASK_SRC, ensure_row_contiguous=False)
K_P1_REL  = mx.fast.metal_kernel(name="ik_nax_p1_r", input_names=["q","k","v","rel","prm","sc"], output_names=["po","pm","pl"], header=_NAX_HDR, source=_P1_REL_SRC, ensure_row_contiguous=False)
K_P2_1D   = mx.fast.metal_kernel(name="ik_nax_p2_1d", input_names=["po","pm","pl","sinks","prm"], output_names=["out"], source=_P2_1D_SRC)
K_P2_3D   = mx.fast.metal_kernel(name="ik_nax_p2_3d", input_names=["po","pm","pl","sinks","prm"], output_names=["out"], source=_P2_3D_SRC, ensure_row_contiguous=False)
K_OP_FAST = mx.fast.metal_kernel(name="ik_op_f1024", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_OP_FAST_SRC, ensure_row_contiguous=False)

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import attnfuse, vattn, postmix, gqattn

CFG = {"sl_nax": False, "fl_nax": False, "sp_sl": 16, "sp_fl": 32, "op_fast": False}

# Hook attnfuse via _ATTN == "gqa" -> gqattn.attention! Look how clean attnfuse.py:220 is!!
# Wait: attnfuse._ATTN == "gqa" calls gqattn.attention(qo, kview, vview, mask, so, a.scale)!
# That replaces ONLY the SDPA call on the 39 sliding visits cleanly with ZERO duplicate Python!
_orig_gqa = gqattn.attention
_orig_vattn_sdpa = vattn.verify_attention_sdpa
_orig_postmix_op = postmix.gated_oproj

def _nax_mask_attn(qo, k, v, mask, sinks, scale):
    hkv = int(k.shape[1]); S = int(k.shape[2]); nqh = int(qo.shape[1])
    L = nqh // 24; G = 3; nq = G * L
    sp = CFG["sp_sl"]
    prm = mx.array([S, sp, 0, 0], dtype=mx.int32)
    sc = mx.array([float(scale)], dtype=mx.float32)
    po, pm, pl = K_P1_MASK(inputs=[qo, k, v, mask, prm, sc], template=[("G", G), ("L", L)],
                           grid=(hkv * sp * 32, 1, 1), threadgroup=(32, 1, 1),
                           output_shapes=[(hkv, sp, nq, 128), (hkv, sp, nq), (hkv, sp, nq)],
                           output_dtypes=[mx.float32]*3)
    (out,) = K_P2_1D(inputs=[po, pm, pl, sinks, prm], template=[("NQ", nq)],
                     grid=(hkv * nq * 32, 1, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(1, hkv * nq, 1, 128)], output_dtypes=[qo.dtype])
    return out

def _hook_gqa(qo, k, v, mask, sinks, scale):
    if CFG["sl_nax"] and 2 <= int(qo.shape[1]) // 24 <= 5:
        return _nax_mask_attn(qo, k, v, mask, sinks, scale)
    return _orig_gqa(qo, k, v, mask, sinks, scale)

def _hook_vattn_sdpa(q, k, v, rel, sink, scale, window):
    L = int(q.shape[2])
    if CFG["fl_nax"] and 2 <= L <= 5:
        hkv = int(k.shape[1]); S = int(k.shape[2]); R = int(rel.shape[-1])
        G = 3; nq = G * L
        sp = CFG["sp_sl"] if (window and window > 0) or S <= 2048 else CFG["sp_fl"]
        prm = mx.array([S, sp, int(window or 0), R], dtype=mx.int32)
        sc = mx.array([float(scale)], dtype=mx.float32)
        po, pm, pl = K_P1_REL(inputs=[q, k, v, rel, prm, sc], template=[("G", G), ("L", L)],
                              grid=(hkv * sp * 32, 1, 1), threadgroup=(32, 1, 1),
                              output_shapes=[(hkv, sp, nq, 128), (hkv, sp, nq), (hkv, sp, nq)],
                              output_dtypes=[mx.float32]*3)
        (out,) = K_P2_3D(inputs=[po, pm, pl, sink, prm], template=[("NQ", nq), ("L", L)],
                         grid=(hkv * nq * 32, 1, 1), threadgroup=(32, 1, 1),
                         output_shapes=[(1, hkv * nq, 1, 128)], output_dtypes=[q.dtype])
        return out.reshape(1, 24, L, 128)
    return _orig_vattn_sdpa(q, k, v, rel, sink, scale, window)

def _hook_postmix_op(layer, out, gate):
    if CFG["op_fast"]:
        p = layer.attn.o_proj; _, hq, L, d = out.shape; c = p.weight.shape[0]
        return K_OP_FAST(inputs=[out, gate, p.weight, p.scales, p.biases],
                         template=[("L",L),("IN",hq*d),("C",c)],
                         grid=(c//32*1024, 1, 1), threadgroup=(1024, 1, 1),
                         output_shapes=[(1,L,c)], output_dtypes=[mx.bfloat16])[0]
    return _orig_postmix_op(layer, out, gate)

gqattn.attention = _hook_gqa
vattn.verify_attention_sdpa = _hook_vattn_sdpa
postmix.gated_oproj = _hook_postmix_op

def rebuild():
    for layer in model.model.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 16

print("=== 1. FULL-MODEL LOGIT EXACTNESS (ctx=1024 & ctx=11000, 3 rows, 10 steps) ===", flush=True)
def get_logits(sl_nax, fl_nax, op_fast, ctx=1024):
    CFG.update(sl_nax=sl_nax, fl_nax=fl_nax, sp_sl=16, sp_fl=32, op_fast=op_fast)
    attnfuse._ATTN = "gqa" if sl_nax else "omlx"
    postmix.OPROJ = op_fast
    rebuild()
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:ctx]]), cache=c), [x.state for x in c if hasattr(x, "state")])
    outs = []
    pos = ctx
    for _ in range(10):
        lg = bg._call_backbone_captured(model, mx.array([toks[pos:pos+3]]), c, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(lg); outs.append(lg)
        model.mtp_partial_rollback(c, 0, 2); pos += 1
    return mx.concatenate(outs, axis=1)

for ctx in (1024, 11000):
    ref_lg = get_logits(False, False, False, ctx=ctx)
    for name, sn, fn, op in [
        ("NAX-attn (sl+fl)", True, True, False),
        ("NAX-attn + op_fast1024", True, True, True),
    ]:
        got_lg = get_logits(sn, fn, op, ctx=ctx)
        p = mx.softmax(ref_lg.astype(mx.float32), axis=-1)
        logp = mx.log(mx.maximum(p, 1e-30))
        logq = got_lg.astype(mx.float32) - mx.logsumexp(got_lg.astype(mx.float32), axis=-1, keepdims=True)
        kl = mx.sum(p * (logp - logq), axis=-1).mean().item()
        top1 = (mx.argmax(ref_lg, axis=-1) == mx.argmax(got_lg, axis=-1)).mean().item() * 100
        maxd = mx.abs(ref_lg - got_lg).max().item()
        print(f"  ctx={ctx:5d} {name:<26} KL={kl:.2e} top1={top1:5.1f}% max_diff={maxd:.4f}", flush=True)

def run_ctx(ctx, arms, rows_list=(3, 4, 2), steps=40):
    print(f"\n=== ZERO-DRIFT IN-MODEL BENCHMARK AT CTX={ctx} ({steps} exact tokens/arm) ===", flush=True)
    for rows in rows_list:
        print(f"\n--- CTX={ctx} ROWS={rows} ---", flush=True)
        for label, cfg_d in arms:
            CFG.update(sl_nax=False, fl_nax=False, sp_sl=16, sp_fl=32, op_fast=False)
            CFG.update(cfg_d)
            attnfuse._ATTN = "gqa" if CFG["sl_nax"] else "omlx"
            postmix.OPROJ = CFG["op_fast"]
            rebuild()
            c = make_prompt_cache(model)
            mx.eval(model(mx.array([toks[:ctx]]), cache=c), [x.state for x in c if hasattr(x, "state")])
            pos = ctx
            for _ in range(5):
                mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), c, n_confirmed=1, capture_layer_ids=None)[0])
                model.mtp_partial_rollback(c, 0, rows - 1); pos += 1
            ts = []
            for _ in range(steps):
                t0 = time.perf_counter()
                mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), c, n_confirmed=1, capture_layer_ids=None)[0])
                ts.append(1000 * (time.perf_counter() - t0))
                model.mtp_partial_rollback(c, 0, rows - 1); pos += 1
            print(f"  {label:<32} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)

arms_1k = [
    ("live baseline (start)",       dict()),
    ("NAX-all sp=8",                dict(sl_nax=True, fl_nax=True, sp_sl=8)),
    ("NAX-all sp=16",               dict(sl_nax=True, fl_nax=True, sp_sl=16)),
    ("NAX-all sp=24",               dict(sl_nax=True, fl_nax=True, sp_sl=24)),
    ("NAX-all sp=32",               dict(sl_nax=True, fl_nax=True, sp_sl=32)),
    ("NAX-all sp=16 + op_fast1024", dict(sl_nax=True, fl_nax=True, sp_sl=16, op_fast=True)),
    ("NAX-all sp=24 + op_fast1024", dict(sl_nax=True, fl_nax=True, sp_sl=24, op_fast=True)),
    ("live baseline (end)",         dict()),
]

arms_11k = [
    ("live baseline (start)",          dict()),
    ("NAX-fl only sp_fl=16",           dict(sl_nax=False, fl_nax=True, sp_fl=16)),
    ("NAX-fl only sp_fl=32",           dict(sl_nax=False, fl_nax=True, sp_fl=32)),
    ("NAX-fl only sp_fl=48",           dict(sl_nax=False, fl_nax=True, sp_fl=48)),
    ("NAX-all sp_sl=16 sp_fl=32",      dict(sl_nax=True, fl_nax=True, sp_sl=16, sp_fl=32)),
    ("NAX-all sp_sl=16 sp_fl=32+op",   dict(sl_nax=True, fl_nax=True, sp_sl=16, sp_fl=32, op_fast=True)),
    ("live baseline (end)",            dict()),
]

run_ctx(1024, arms_1k, (3, 4, 2), steps=40)
run_ctx(11000, arms_11k, (3, 4, 2), steps=30)
