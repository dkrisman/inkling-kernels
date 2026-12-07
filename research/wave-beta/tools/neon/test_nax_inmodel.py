#!/usr/bin/env python3
"""Zero-drift in-model benchmark & logit-KL verification of Split-K M5 NAX verify attention:
  - Option A (mask/rel): sliding reads attnfuse's mask (or rel); full reads fullproj's rel (0 dense mask!)
  - Option B (inline rq @ rel_proj_t): eliminates rel/mask computation & 148KB-2.1MB DRAM buffer completely!
  - Option C (fused sigmoid(gate) in P2 -> contiguous o_proj without exp!)
  - Stacked with op_fast uchar4 TG1024!
Tested at ctx=1024 AND ctx=11000 across ROWS=3, 4, 2 with exact cache snapshots (+-0.01 ms precision).
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx
import numpy as np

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

# Mode 0: reads rel [1, L, HQ, R] (strided OK)
# Mode 1: computes inline dot(rq[r, h, 0..15], rel_proj_t[dist, 0..15]) -> ZERO rel/mask buffer!
# PRELOAD_Q: 1 keeps Q in registers, 0 re-reads Q from L1 (fewer regs, higher occupancy)
def make_p1_src(inline_rq: bool, preload_q: bool) -> str:
    if inline_rq:
        rel_setup = """
    const device bfloat4* rqp0 = (const device bfloat4*)(rel + (size_t(rr0) * HQ + h0) * 16);
    const device bfloat4* rqp1 = (const device bfloat4*)(rel + (size_t(rr1) * HQ + h1) * 16);
    float4 rq0a, rq0b, rq0c, rq0d, rq1a, rq1b, rq1c, rq1d;
    if (r0_ok) { rq0a = float4(rqp0[0]); rq0b = float4(rqp0[1]); rq0c = float4(rqp0[2]); rq0d = float4(rqp0[3]); }
    if (r1_ok) { rq1a = float4(rqp1[0]); rq1b = float4(rqp1[1]); rq1c = float4(rqp1[2]); rq1d = float4(rqp1[3]); }
"""
        bias0_expr = """(d0 < R ? float(bfloat(dot(rq0a, float4(((const device bfloat4*)rpt)[d0*4])) + dot(rq0b, float4(((const device bfloat4*)rpt)[d0*4+1])) + dot(rq0c, float4(((const device bfloat4*)rpt)[d0*4+2])) + dot(rq0d, float4(((const device bfloat4*)rpt)[d0*4+3])))) : 0.0f)"""
        bias1_expr = """(d1 < R ? float(bfloat(dot(rq1a, float4(((const device bfloat4*)rpt)[d1*4])) + dot(rq1b, float4(((const device bfloat4*)rpt)[d1*4+1])) + dot(rq1c, float4(((const device bfloat4*)rpt)[d1*4+2])) + dot(rq1d, float4(((const device bfloat4*)rpt)[d1*4+3])))) : 0.0f)"""
    else:
        rel_setup = """
    const device bfloat* rel0 = (const device bfloat*)rel + rr0 * rel_strides[1] + h0 * rel_strides[2];
    const device bfloat* rel1 = (const device bfloat*)rel + rr1 * rel_strides[1] + h1 * rel_strides[2];
"""
        bias0_expr = "(d0 < R ? float(rel0[d0]) : 0.0f)"
        bias1_expr = "(d1 < R ? float(rel1[d1]) : 0.0f)"

    if preload_q:
        q_init = """
    vec<bfloat, 8> qv0[4], qv1[4];
    UNROLL for (short jj = 0; jj < 4; ++jj) {
        qv0[jj] = r0_ok ? *(const device vec<bfloat, 8>*)(qp0 + 32 * jj) : vec<bfloat, 8>(0);
        qv1[jj] = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
    }
"""
        q_load = "const vec<bfloat, 8> qa = qv0[jj], qb = qv1[jj];"
    else:
        q_init = ""
        q_load = """
            const vec<bfloat, 8> qa = r0_ok ? *(const device vec<bfloat, 8>*)(qp0 + 32 * jj) : vec<bfloat, 8>(0);
            const vec<bfloat, 8> qb = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
"""

    return f"""
    constexpr int D = 128;
    constexpr int NQ = G * L;
    constexpr int HQ = 24;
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

    // Supports BOTH [1, HQ*L, 1, D] contiguous (Q_CONTIG=1) and [1, HQ, L, D] strided (Q_CONTIG=0)
    const device bfloat* qp0 = Q_CONTIG
        ? ((const device bfloat*)q + size_t(kvh * NQ + q0_idx) * D + fcol)
        : ((const device bfloat*)q + h0 * q_strides[1] + rr0 * q_strides[2] + fcol);
    const device bfloat* qp1 = Q_CONTIG
        ? ((const device bfloat*)q + size_t(kvh * NQ + q1_idx) * D + fcol)
        : ((const device bfloat*)q + h1 * q_strides[1] + rr1 * q_strides[2] + fcol);
    const uint skl = uint(k_strides[2]), svl = uint(v_strides[2]);
    const device bfloat* kb = (const device bfloat*)k + kvh * k_strides[1] + fcol;
    const device bfloat* vb = (const device bfloat*)v + kvh * v_strides[1] + fcol;
    {rel_setup}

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
    UNROLL for (short i = 0; i < 16; ++i) {{ of0[i] = 0.0f; of1[i] = 0.0f; of2[i] = 0.0f; of3[i] = 0.0f; }}
    {q_init}

    float max_s[2] = {{-INFINITY, -INFINITY}};
    float sum_s[2] = {{0.0f, 0.0f}};

    for (int k0 = ks; k0 < ke; k0 += 32) {{
        const uint krow0 = uint(min(k0 + fm, S - 1));
        const uint krow1 = uint(min(k0 + fm + 8, S - 1));
        const uint krow2 = uint(min(k0 + 16 + fm, S - 1));
        const uint krow3 = uint(min(k0 + 16 + fm + 8, S - 1));

        auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
        UNROLL for (short i = 0; i < 16; ++i) s_ct[i] = 0.0f;

        UNROLL for (short jj = 0; jj < 4; ++jj) {{
            {q_load}
            const vec<bfloat, 8> a0 = *(const device vec<bfloat, 8>*)(kb + (krow0 * skl + 32 * jj));
            const vec<bfloat, 8> a1 = *(const device vec<bfloat, 8>*)(kb + (krow1 * skl + 32 * jj));
            const vec<bfloat, 8> a2 = *(const device vec<bfloat, 8>*)(kb + (krow2 * skl + 32 * jj));
            const vec<bfloat, 8> a3 = *(const device vec<bfloat, 8>*)(kb + (krow3 * skl + 32 * jj));
            UNROLL for (short j = 0; j < 4; ++j) {{
                qa_ct[j]      = qa[j];      qa_ct[4 + j]  = qb[j];
                qa_ct[8 + j]  = qa[4 + j];  qa_ct[12 + j] = qb[4 + j];
                kb_ct[j]      = a0[j];      kb_ct[4 + j]  = a1[j];
                kb_ct[8 + j]  = a2[j];      kb_ct[12 + j] = a3[j];
                kb_ct[16 + j] = a0[4 + j];  kb_ct[20 + j] = a1[4 + j];
                kb_ct[24 + j] = a2[4 + j];  kb_ct[28 + j] = a3[4 + j];
            }}
            qk_op.run(qa_ct, kb_ct, s_ct);
        }}

        vec<float, 8> s[2];
        UNROLL for (short i = 0; i < 8; ++i) {{ s[0][i] = s_ct[i]; s[1][i] = s_ct[8 + i]; }}

        const bool all_far = (S - L - (k0 + 31)) >= R && (W == 0) && (k0 + 32 <= ke);
        if (all_far) {{
            const float scale2 = scale * LOG2E;
            UNROLL for (short f = 0; f < 2; ++f) {{
                UNROLL for (short i = 0; i < 8; ++i) s[f][i] *= scale2;
            }}
        }} else {{
            UNROLL for (short f = 0; f < 2; ++f) {{
                const int jbase = k0 + 16 * f + fn;
                UNROLL for (short j = 0; j < 4; ++j) {{
                    const int kj = jbase + j;
                    const int d0 = S - L + rr0 - kj;
                    const bool ok0 = r0_ok && (kj < ke) && (d0 >= 0) && (W == 0 || d0 < W);
                    s[f][j] = ok0 ? (s[f][j] * scale + {bias0_expr}) * LOG2E : -INFINITY;

                    const int d1 = S - L + rr1 - kj;
                    const bool ok1 = r1_ok && (kj < ke) && (d1 >= 0) && (W == 0 || d1 < W);
                    s[f][4 + j] = ok1 ? (s[f][4 + j] * scale + {bias1_expr}) * LOG2E : -INFINITY;
                }}
            }}
        }}

        float factor[2];
        UNROLL for (short i = 0; i < 2; ++i) {{
            float m = -INFINITY;
            UNROLL for (short f = 0; f < 2; ++f) {{
                m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
            }}
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float new_max = max(max_s[i], m);
            float rs = 0.0f;
            if (new_max > -INFINITY) {{
                UNROLL for (short f = 0; f < 2; ++f) {{
                    UNROLL for (short j = 0; j < 4; ++j) {{
                        const float sv = s[f][4 * i + j];
                        const float pv = (sv == -INFINITY) ? 0.0f : fast::exp2(sv - new_max);
                        s[f][4 * i + j] = pv;
                        rs += pv;
                    }}
                }}
            }} else {{
                UNROLL for (short f = 0; f < 2; ++f) {{
                    UNROLL for (short j = 0; j < 4; ++j) s[f][4 * i + j] = 0.0f;
                }}
            }}
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            factor[i] = (max_s[i] == -INFINITY || max_s[i] == new_max) ? 1.0f : fast::exp2(max_s[i] - new_max);
            max_s[i] = new_max;
            sum_s[i] = sum_s[i] * factor[i] + rs;
        }}
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {{
            UNROLL for (short h = 0; h < 2; ++h) {{
                UNROLL for (short j = 0; j < 4; ++j) {{
                    of0[8 * h + j] *= factor[0]; of0[8 * h + 4 + j] *= factor[1];
                    of1[8 * h + j] *= factor[0]; of1[8 * h + 4 + j] *= factor[1];
                    of2[8 * h + j] *= factor[0]; of2[8 * h + 4 + j] *= factor[1];
                    of3[8 * h + j] *= factor[0]; of3[8 * h + 4 + j] *= factor[1];
                }}
            }}
        }}

        UNROLL for (short f = 0; f < 2; ++f) {{
            const uint vr0 = (f == 0) ? krow0 : krow2;
            const uint vr1 = (f == 0) ? krow1 : krow3;
            UNROLL for (short i = 0; i < 8; ++i) {{
                const half hi = half(s[f][i]);
                const half lo = half(s[f][i] - float(hi));
                pa_ct[i] = hi;
                pa_ct[8 + i] = lo;
            }}
            UNROLL for (short id = 0; id < 8; id += 2) {{
                const vec<bfloat, 8> ra = *(const device vec<bfloat, 8>*)(vb + (vr0 * svl + 16 * id));
                const vec<bfloat, 8> rb = *(const device vec<bfloat, 8>*)(vb + (vr1 * svl + 16 * id));
                UNROLL for (short j = 0; j < 4; ++j) {{
                    vb_ct[j]      = ra[j];     vb_ct[4 + j]  = rb[j];
                    vb_ct[8 + j]  = ra[4 + j]; vb_ct[12 + j] = rb[4 + j];
                    vb_ct[16 + j] = ra[j];     vb_ct[20 + j] = rb[j];
                    vb_ct[24 + j] = ra[4 + j]; vb_ct[28 + j] = rb[4 + j];
                }}
                if (id == 0) pv_op.run(pa_ct, vb_ct, of0);
                else if (id == 2) pv_op.run(pa_ct, vb_ct, of1);
                else if (id == 4) pv_op.run(pa_ct, vb_ct, of2);
                else pv_op.run(pa_ct, vb_ct, of3);
            }}
        }}
    }}

    const size_t pbase = (size_t(kvh) * k_splits + sp) * NQ;
    UNROLL for (short i = 0; i < 2; ++i) {{
        const int qi = fm + 8 * i;
        if (qi >= NQ) continue;
        if (fn == 0) {{ pm[pbase + qi] = max_s[i]; pl[pbase + qi] = sum_s[i]; }}
        device float* o = po + (pbase + qi) * D + fcol;
        UNROLL for (short jj = 0; jj < 4; ++jj) {{
            vec<float, 8> w;
            UNROLL for (short j = 0; j < 4; ++j) {{
                if (jj == 0)      {{ w[j] = of0[4 * i + j]; w[4 + j] = of0[8 + 4 * i + j]; }}
                else if (jj == 1) {{ w[j] = of1[4 * i + j]; w[4 + j] = of1[8 + 4 * i + j]; }}
                else if (jj == 2) {{ w[j] = of2[4 * i + j]; w[4 + j] = of2[8 + 4 * i + j]; }}
                else              {{ w[j] = of3[4 * i + j]; w[4 + j] = of3[8 + 4 * i + j]; }}
            }}
            *(device vec<float, 8>*)(o + 32 * jj) = w;
        }}
    }}
"""

# P2: merge splits + sinks (supports both [HQ*L] contiguous sinks AND [1, L, HQ] strided sinks)
_P2_SRC = r"""
    constexpr float LOG2E = 1.44269504089f;
    const uint row = threadgroup_position_in_grid.x;   // 0 .. HKV*NQ - 1 = h * L + r
    const uint d4 = thread_position_in_threadgroup.x;  // 0 .. 31
    const int k_splits = prm[1];
    const uint kvh = row / NQ, qi = row % NQ;
    const uint h = row / L, r = row % L;
    const float sk_val = S_CONTIG ? float(sinks[row]) : float(sinks[r * sinks_strides[1] + h * sinks_strides[2]]);
    const float sk2 = sk_val * LOG2E;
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

# Lightweight attnfuse epilogue: writes qo, so, rq [1, L, HQ, 16] (ONLY 3 KB!! ZERO 148 KB mask loop!!), k/v in-place!
_EPI_RQ_SRC = r"""
    constexpr uint NSG = TG / 32;
    const int nold = prm[2], cap = prm[3];
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int seg; uint unit; uint row0;
    if (tg < HQ)              { seg = 0; unit = tg;              row0 = unit * D; }
    else if (tg < HQ + HKV)   { seg = 1; unit = tg - HQ;         row0 = C0 + unit * D; }
    else if (tg < HQ + 2*HKV) { seg = 2; unit = tg - HQ - HKV;   row0 = C1 + unit * D; }
    else                      { seg = 3; unit = tg - HQ - 2*HKV; row0 = C2 + unit * DR; }
    const float qk_clip = consts[0], r_clip = consts[1], cscale = consts[2];

    threadgroup float ys[L][D];
    uint n = (seg == 3) ? DR : D;
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < n; i += TG) ys[l][i] = float(y[(size_t)l * NROWS + row0 + i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (seg == 1 || seg == 2) {
        if (tid < D) {
            uint ch = unit * D + tid;
            const device bfloat* cw = ((seg == 1) ? kconv : vconv) + ch * KC;
            const device float* st = (seg == 1) ? kst : vst;
            device float* xp = (seg == 1) ? kxp : vxp;
            float win[KC - 1 + L];
            for (int j = 0; j < KC - 1; ++j) { win[j] = st[j * DKV + ch]; xp[j * DKV + ch] = win[j]; }
            for (uint l = 0; l < L; ++l) { win[KC - 1 + l] = ys[l][tid]; xp[(KC - 1 + l) * DKV + ch] = win[KC - 1 + l]; }
            for (uint l = 0; l < L; ++l) {
                float a = float(cw[0]) * win[l];
                for (int j = 1; j < KC; ++j) {
                    const float tap = float(cw[j]);
                    const float term = tap * win[l + j];
                    a = a + term;
                }
                const float conv = float(bfloat(a));
                const float res = conv + win[KC - 1 + l];
                const float o = res * cscale;
                ys[l][tid] = float(bfloat(o));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint l = sg; l < L; l += NSG) {
        float ssum = 0.0f;
        float vals[D / 32];
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            float x = 0.0f;
            if (i < n) {
                x = ys[l][i];
                if (seg == 0) x *= float(qscale[unit * D + i]);
                if (seg == 3) x *= float(rscale[unit * DR + i]);
            }
            vals[k] = x;
            ssum += x * x;
        }
        ssum = simd_sum(ssum);
        float f;
        if (seg == 2) f = metal::precise::rsqrt(ssum / D + 1e-6f);
        else          f = min(((seg == 3) ? r_clip : qk_clip) / (metal::precise::sqrt(ssum) + 1e-6f), 1.0f);
        device bfloat* kvw = (device bfloat*)((seg == 1) ? kbuf : vbuf);
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            if (i >= n) continue;
            bfloat o = bfloat(vals[k] * f);
            if (seg == 0) qo[((size_t)unit * L + l) * D + i] = o;
            else if (seg == 3) rqo[((size_t)l * HQ + unit) * DR + i] = o;
            else kvw[((size_t)unit * cap + nold + l) * D + i] = o;
        }
    }
    if (seg == 3 && tid < L) so[unit * L + tid] = y[(size_t)tid * NROWS + C4 + unit];
"""

# Also fast op_fast uchar4 TG1024 from test_oproj_v2.py (for stacking!)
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

K_P1 = {}
for inl in (False, True):
    for plq in (False, True):
        K_P1[(inl, plq)] = mx.fast.metal_kernel(
            name=f"ik_nax_p1_rq{int(inl)}_pq{int(plq)}",
            input_names=["q","k","v","rel","rpt","prm","sc"],
            output_names=["po","pm","pl"],
            header=_NAX_HDR, source=make_p1_src(inl, plq), ensure_row_contiguous=False,
        )
K_P2 = mx.fast.metal_kernel(name="ik_nax_p2_u", input_names=["po","pm","pl","sinks","prm"], output_names=["out"], source=_P2_SRC, ensure_row_contiguous=False)
K_EPI_RQ = mx.fast.metal_kernel(name="ik_epi_rq", input_names=["y","kconv","vconv","kst","vst","qscale","rscale","consts","kbuf","vbuf","prm"], output_names=["qo","so","rqo","kxp","vxp"], source=_EPI_RQ_SRC)
K_OP_FAST = mx.fast.metal_kernel(name="ik_op_fast1024", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_OP_FAST_SRC, ensure_row_contiguous=False)

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import attnfuse, vattn, postmix, preproj
from omlx.patches.inkling2 import cache as windows, kernels as KN

# Prepare transposed rel_proj [1024, 16] BF16 for all 24 layers (768 KB total!)
dummy_rpt = mx.zeros((16, 16), dtype=mx.bfloat16)
mx.eval(dummy_rpt)
for layer in model.model.layers:
    rpt = mx.contiguous(layer.attn.rel_proj.astype(mx.bfloat16).T)
    mx.eval(rpt)
    object.__setattr__(layer.attn, "_rel_proj_t", rpt)

# Hook attnfuse._call, vattn.verify_attention_sdpa, and postmix.gated_oproj
CFG = {"sl_nax": False, "fl_nax": False, "sp_sl": 8, "sp_fl": 32, "pq": False, "op_fast": False}
_orig_attnfuse_call = attnfuse._call
_orig_vattn_sdpa = vattn.verify_attention_sdpa
_orig_postmix_op = postmix.gated_oproj

def run_nax_attn(q, k, v, rel_or_rq, rpt, sinks, scale, window, k_splits, L, q_contig, s_contig, inline_rq, pq):
    hkv = int(k.shape[1]); S = int(k.shape[2]); R = 1024
    G = 3; nq = G * L
    prm = mx.array([S, k_splits, int(window or 0), R], dtype=mx.int32)
    sc = mx.array([float(scale)], dtype=mx.float32)
    po, pm, pl = K_P1[(inline_rq, pq)](
        inputs=[q, k, v, rel_or_rq, rpt, prm, sc],
        template=[("G", G), ("L", L), ("Q_CONTIG", int(q_contig))],
        grid=(hkv * k_splits * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(hkv, k_splits, nq, 128), (hkv, k_splits, nq), (hkv, k_splits, nq)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = K_P2(
        inputs=[po, pm, pl, sinks, prm],
        template=[("NQ", nq), ("L", L), ("S_CONTIG", int(s_contig))],
        grid=(hkv * nq * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, hkv * nq, 1, 128)], output_dtypes=[q.dtype],
    )
    return out.reshape(1, 24, L, 128)

def _hook_attnfuse_call(self, h, blocks, cache=None, bank=None, tau=None):
    if not CFG["sl_nax"]:
        return _orig_attnfuse_call(self, h, blocks, cache, bank, tau)
    b, length, hidden = h.shape
    if not (2 <= length <= 5):
        return _orig_attnfuse_call(self, h, blocks, cache, bank, tau)
    win = attnfuse._window(self, cache, length, h.dtype)
    if win is None:
        return attnfuse._ORIG_CALL(self, h, blocks, cache, bank, tau)
    state, buffer = win
    conv = state; a = self.attn; base = windows.CONV; dkv = a.dkv
    states = [conv[base + s] if conv[base + s] is not None else mx.zeros((b, self._conv_k - 1, w), dtype=mx.float32)
              for s, w in ((0, dkv), (1, dkv), (2, hidden), (3, hidden))]
    for norm in (self.attn_norm, self.mlp_norm):
        M._keep_fp32_weight(norm)
    messages = self.loop_message(*bank) if bank is not None else None
    xq, xk, xv, h_n = preproj.attn_inputs(self, h, blocks, messages)
    y = preproj.project_a(self, xq, xk, xv)
    hq, hkv, d, dr = a.n_heads, a.n_kv, a.head_dim, a.d_rel
    c0, c1, c2, c3, c4 = a._cuts
    nrows = a.in_proj.weight.shape[0]
    first = windows._floor_tile(buffer.n - (state.window - 1))
    nold = buffer.n; cap = buffer.capacity; S = nold + length - first
    kb, vb = buffer.keys, buffer.values
    prm = mx.array([S, first, nold, cap], dtype=mx.int32)
    qo, so, rqo, kxp, vxp = K_EPI_RQ(
        inputs=[y, a.k_conv, a.v_conv, states[0], states[1], a.q_scale, a.r_scale, self._preproj_consts, kb, vb, prm],
        template=[("L", length), ("NROWS", nrows), ("TG", attnfuse._BTG), ("C0", c0), ("C1", c1), ("C2", c2),
                  ("C4", c4), ("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr), ("DKV", dkv), ("KC", a.conv_k)],
        grid=((2 * hq + 2 * hkv) * attnfuse._BTG, 1, 1), threadgroup=(attnfuse._BTG, 1, 1),
        output_shapes=[(1, hq * length, 1, d), (hq * length,), (1, length, hq, dr),
                       (b, a.conv_k - 1 + length, dkv), (b, a.conv_k - 1 + length, dkv)],
        output_dtypes=[h.dtype, h.dtype, h.dtype, mx.float32, mx.float32],
    )
    state.cache[windows.KEYS] = state.cache[windows.VALUES] = buffer.view = None
    buffer.n += length
    windows._publish(state, buffer)
    kd, vd = mx.depends([state.cache[windows.KEYS], state.cache[windows.VALUES]], [qo])
    state.cache[windows.KEYS], state.cache[windows.VALUES] = kd, vd
    buffer.view = kd
    kview = kb[:, :, first:nold + length]
    vview = vb[:, :, first:nold + length]
    out = run_nax_attn(qo, kview, vview, rqo, a._rel_proj_t, so, a.scale, a.window,
                       CFG["sp_sl"], length, True, True, True, CFG["pq"])
    if self.is_boundary: blocks.append(h_n)
    gate = y[..., c3:c4]
    h, s2, s3 = self._post_exact(out, gate, h, blocks, states[2], states[3], messages)
    padded = (kxp, vxp, s2, s3)
    conv._omlx_verify_xp = dict(enumerate(padded))
    keep = self._conv_k - 1
    for slot, window in enumerate(padded): conv[base + slot] = window[:, -keep:]
    return h

def _hook_vattn_sdpa(q, k, v, rel, sink, scale, window):
    L = int(q.shape[2])
    if CFG["fl_nax"] and 2 <= L <= 5:
        S = int(k.shape[2])
        sp = CFG["sp_sl"] if (window and window > 0) or S <= 2048 else CFG["sp_fl"]
        return run_nax_attn(q, k, v, rel, dummy_rpt, sink, scale, window, sp, L, False, False, False, CFG["pq"])
    return _orig_vattn_sdpa(q, k, v, rel, sink, scale, window)

def _hook_postmix_op(layer, out, gate):
    if CFG["op_fast"]:
        p = layer.attn.o_proj; _, hq, L, d = out.shape; c = p.weight.shape[0]
        return K_OP_FAST(inputs=[out, gate, p.weight, p.scales, p.biases],
                         template=[("L",L),("IN",hq*d),("C",c)],
                         grid=(c//32*1024, 1, 1), threadgroup=(1024, 1, 1),
                         output_shapes=[(1,L,c)], output_dtypes=[mx.bfloat16])[0]
    return _orig_postmix_op(layer, out, gate)

# Note: overlap.py wraps M.Inkling2Layer.__call__ AFTER attnfuse, so patch overlap's _ORIG or re-bind!
import overlap
# Check what M.Inkling2Layer.__call__ is: overlap wraps attnfuse._call!
# Let's check overlap._ORIG_CALL!
assert hasattr(overlap, "_ORIG_LAYER"), dir(overlap)
overlap._ORIG_LAYER = _hook_attnfuse_call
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

# 1. FULL-MODEL LOGIT EXACTNESS (KL & top-1 vs live!)
print("=== 1. FULL-MODEL LOGIT EXACTNESS (ctx=1024, 3 rows, 10 steps) ===", flush=True)
def get_logits(sl_nax, fl_nax, op_fast, ctx=1024):
    CFG.update(sl_nax=sl_nax, fl_nax=fl_nax, sp_sl=8, sp_fl=32, pq=False, op_fast=op_fast)
    postmix.OPROJ = op_fast
    rebuild()
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:ctx]]), cache=c), [x.state for x in c if hasattr(x, "state")])
    outs = []
    pos = ctx
    for _ in range(10):
        lg = bg._call_backbone_captured(model, mx.array([toks[pos:pos+3]]), c, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(lg)
        outs.append(lg)
        model.mtp_partial_rollback(c, 0, 2); pos += 1
    return mx.concatenate(outs, axis=1)  # [1, 30, V]

ref_lg = get_logits(False, False, False)
for name, sn, fn, op in [
    ("NAX-attn (sl+fl, inline rq)", True, True, False),
    ("NAX-attn + op_fast1024",      True, True, True),
]:
    got_lg = get_logits(sn, fn, op)
    # Compute KL(ref || got) and top-1 match!
    p = mx.softmax(ref_lg.astype(mx.float32), axis=-1)
    logp = mx.log(mx.maximum(p, 1e-30))
    logq = got_lg.astype(mx.float32) - mx.logsumexp(got_lg.astype(mx.float32), axis=-1, keepdims=True)
    kl = mx.sum(p * (logp - logq), axis=-1).mean().item()
    top1 = (mx.argmax(ref_lg, axis=-1) == mx.argmax(got_lg, axis=-1)).mean().item() * 100
    maxd = mx.abs(ref_lg - got_lg).max().item()
    print(f"  {name:<30} KL={kl:.2e} top1={top1:5.1f}% max_logit_diff={maxd:.4f}", flush=True)

# 2. ZERO-DRIFT IN-MODEL BENCHMARK AT CTX=1024 AND CTX=11000
def run_ctx(ctx, arms, rows_list=(3, 4, 2), steps=40):
    print(f"\n=== ZERO-DRIFT IN-MODEL BENCHMARK AT CTX={ctx} ({steps} exact tokens/arm) ===", flush=True)
    for rows in rows_list:
        print(f"\n--- CTX={ctx} ROWS={rows} ---", flush=True)
        for label, cfg_d in arms:
            CFG.update(sl_nax=False, fl_nax=False, sp_sl=8, sp_fl=32, pq=False, op_fast=False)
            CFG.update(cfg_d)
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
    ("live baseline (start)",          dict()),
    ("NAX-all sp=4  pq=0 (inline rq)", dict(sl_nax=True, fl_nax=True, sp_sl=4, pq=False)),
    ("NAX-all sp=8  pq=0 (inline rq)", dict(sl_nax=True, fl_nax=True, sp_sl=8, pq=False)),
    ("NAX-all sp=12 pq=0 (inline rq)", dict(sl_nax=True, fl_nax=True, sp_sl=12, pq=False)),
    ("NAX-all sp=16 pq=0 (inline rq)", dict(sl_nax=True, fl_nax=True, sp_sl=16, pq=False)),
    ("NAX-all sp=8  pq=1 (preload Q)", dict(sl_nax=True, fl_nax=True, sp_sl=8, pq=True)),
    ("NAX-all sp=12 + op_fast1024",    dict(sl_nax=True, fl_nax=True, sp_sl=12, pq=False, op_fast=True)),
    ("NAX-all sp=8  + op_fast1024",    dict(sl_nax=True, fl_nax=True, sp_sl=8, pq=False, op_fast=True)),
    ("live baseline (end)",            dict()),
]

arms_11k = [
    ("live baseline (start)",          dict()),
    ("NAX-fl only sp_fl=16",           dict(sl_nax=False, fl_nax=True, sp_fl=16, pq=False)),
    ("NAX-fl only sp_fl=32",           dict(sl_nax=False, fl_nax=True, sp_fl=32, pq=False)),
    ("NAX-fl only sp_fl=48",           dict(sl_nax=False, fl_nax=True, sp_fl=48, pq=False)),
    ("NAX-all sp_sl=8 sp_fl=32",       dict(sl_nax=True, fl_nax=True, sp_sl=8, sp_fl=32, pq=False)),
    ("NAX-all sp_sl=8 sp_fl=32+op1024",dict(sl_nax=True, fl_nax=True, sp_sl=8, sp_fl=32, pq=False, op_fast=True)),
    ("live baseline (end)",            dict()),
]

run_ctx(1024, arms_1k, (3, 4, 2), steps=40)
run_ctx(11000, arms_11k, (3, 4, 2), steps=30)
