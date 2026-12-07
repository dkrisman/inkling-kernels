#!/usr/bin/env python3
"""Cold multi-layer benchmark & exactness check of M5 NAX vs A2-288 vs live on all 8-bit projections:
  1. in_proj   [8704, 2304] (39 calls/block, 21.3 MB, live projA2 = 35.3 us cold)
  2. o_proj    [2304, 3072] (48 calls/block,  7.5 MB, live attn.output = 16.1 us cold)
  3. lm_head [200064, 2304] ( 1 call/block, 490 MB, live = 464-489 us cold)
All timed COLD by cycling across real model layers (evicting SLC/L2) on M = 2, 3, 4 rows.
"""
import os, sys, time, statistics as st
import mlx.core as mx
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from omlx.custom_kernels import nax_skinny_qmm as nsq

# ---------------- 1. NAX-QMM-8 with fused RMSNorm (for in_proj / fullproj) ----------------
_NAX_INPROJ_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = H / 64;
    constexpr int NT = S * 32;
    const int tg = int(threadgroup_position_in_grid.x);
    const int tid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int n0 = tg * 32;

    const device float* src = (n0 >= C0 && n0 < C1) ? xk : ((n0 >= C1 && n0 < C2) ? xv : xq);
    // Compute inv_rms[L] only (ZERO xs[L][H] TG memory -> tiny TG footprint, high occupancy!)
    threadgroup float red_n[S];
    float inv_rms[L];
    for (int l = 0; l < L; ++l) {
        const device float4* s4 = (const device float4*)(src + size_t(l) * H);
        float ss = 0.0f;
        for (int i = tid; i < H / 4; i += NT) {
            const float4 v = s4[i];
            ss += dot(v, v);
        }
        ss = simd_sum(ss);
        if (lane == 0) red_n[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int j = 0; j < S; ++j) tot += red_n[j];
        inv_rms[l] = metal::precise::rsqrt(tot / float(H) + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device uchar* wrow[2][2];
    const device bfloat* srow[2][2];
    const device bfloat* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int n = min(n0 + 16 * f + fm + 8 * i, NROWS - 1);
            wrow[f][i] = (const device uchar*)w + ulong(n) * H + 16 * q4;
            srow[f][i] = ws + ulong(n) * GROUPS;
            brow[f][i] = wb + ulong(n) * GROUPS;
        }
    }

    const int r0 = min(fm, L - 1);
    const float inv0 = inv_rms[r0];
    const device float* sr0 = src + size_t(r0) * H + 16 * q4;
    const device float* nwp = nw + 16 * q4;

    Frag::dtype_frag_t<float> acc0 = Frag::dtype_frag_t<float>(0);
    Frag::dtype_frag_t<float> acc1 = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        uint4 wv[2][2];
        float sc[2][2], bi[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + g * 64);
                sc[f][i] = float(srow[f][i][g]);
                bi[f][i] = float(brow[f][i][g]);
            }
        }
        const device float4* sp0 = (const device float4*)(sr0 + 64 * g);
        const device float4* np0 = (const device float4*)(nwp + 64 * g);
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            const bfloat4 v0 = bfloat4((sp0[j] * inv0) * np0[j]);
            Frag::dtype_frag_t<bfloat> A;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) { A[c] = v0[c]; A[4 + c] = bfloat(0); }

            Frag::dtype_frag_t<bfloat> B0, B1;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uchar4 b0 = as_type<uchar4>(wv[0][i][j]);
                const uchar4 b1 = as_type<uchar4>(wv[1][i][j]);
                const float4 f0 = fma(float4(b0), sc[0][i], bi[0][i]);
                const float4 f1 = fma(float4(b1), sc[1][i], bi[1][i]);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    B0[4 * i + c] = bfloat(f0[c]);
                    B1[4 * i + c] = bfloat(f1[c]);
                }
            }
            Frag::mma(acc0, acc1, A, metal::false_type{}, B0, B1, metal::true_type{});
        }
    }

    // Reduce S simdgroups over K (reuse threadgroup memory after barrier!)
    threadgroup float red_k[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    if (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int e = 0; e < 8; ++e) {
                red_k[(((sg - 1) * 2 + 0) * 8 + e) * 32 + lane] = acc0[e];
                red_k[(((sg - 1) * 2 + 1) * 8 + e) * 32 + lane] = acc1[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    acc0[e] += red_k[((o * 2 + 0) * 8 + e) * 32 + lane];
                    acc1[e] += red_k[((o * 2 + 1) * 8 + e) * 32 + lane];
                }
            }
        }
    }
    if (sg == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = fm + 8 * i;
            if (r < L) {
                device bfloat* yp = y + ulong(r) * NROWS + n0 + fn;
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    if (n0 + fn + c < NROWS) yp[c] = bfloat(acc0[4 * i + c]);
                    if (n0 + 16 + fn + c < NROWS) yp[16 + c] = bfloat(acc1[4 * i + c]);
                }
            }
        }
    }
"""

# ---------------- 2. NAX-gated-oproj (ZERO xs TG memory! Reads strided att & gate directly into NAX A!) ----------------
_NAX_OPROJ_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = IN / 64;   // 48 groups (2 groups per 128-dim head!)
    const int tg = int(threadgroup_position_in_grid.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int n0 = tg * 32;

    const device uchar* wrow[2][2];
    const device bfloat* srow[2][2];
    const device bfloat* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + 16 * f + fm + 8 * i;
            wrow[f][i] = (const device uchar*)w + ulong(n) * IN + 16 * q4;
            srow[f][i] = ws + ulong(n) * GROUPS;
            brow[f][i] = wb + ulong(n) * GROUPS;
        }
    }

    const int r0 = min(fm, L - 1);
    const int r1 = min(fm + 8, L - 1);
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];

    Frag::dtype_frag_t<float> acc0 = Frag::dtype_frag_t<float>(0);
    Frag::dtype_frag_t<float> acc1 = Frag::dtype_frag_t<float>(0);

    for (int g = sg; g < GROUPS; g += S) {
        uint4 wv[2][2];
        float sc[2][2], bi[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + g * 64);
                sc[f][i] = float(srow[f][i][g]);
                bi[f][i] = float(brow[f][i][g]);
            }
        }
        const int h = g >> 1;
        const int d_base = (g & 1) * 64 + 16 * q4;
        const int c_base = g * 64 + 16 * q4;
        // Load all 16 activations for r0 (and r1 if r1 != r0? L<=4 -> r1 is clamped, unused!)
        const device bfloat4* ap0 = (const device bfloat4*)(att + h * ash + r0 * asl + d_base);
        const device bfloat4* gp0 = (const device bfloat4*)(gate + r0 * gsl + c_base);
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float4 av = float4(ap0[j]);
            const float4 gv = float4(gp0[j]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            const bfloat4 xv = bfloat4(av * sgv);
            Frag::dtype_frag_t<bfloat> A;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) { A[c] = xv[c]; A[4 + c] = bfloat(0); }

            Frag::dtype_frag_t<bfloat> B0, B1;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uchar4 b0 = as_type<uchar4>(wv[0][i][j]);
                const uchar4 b1 = as_type<uchar4>(wv[1][i][j]);
                const float4 f0 = fma(float4(b0), sc[0][i], bi[0][i]);
                const float4 f1 = fma(float4(b1), sc[1][i], bi[1][i]);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    B0[4 * i + c] = bfloat(f0[c]);
                    B1[4 * i + c] = bfloat(f1[c]);
                }
            }
            Frag::mma(acc0, acc1, A, metal::false_type{}, B0, B1, metal::true_type{});
        }
    }

    threadgroup float red_k[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    if (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int e = 0; e < 8; ++e) {
                red_k[(((sg - 1) * 2 + 0) * 8 + e) * 32 + lane] = acc0[e];
                red_k[(((sg - 1) * 2 + 1) * 8 + e) * 32 + lane] = acc1[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    acc0[e] += red_k[((o * 2 + 0) * 8 + e) * 32 + lane];
                    acc1[e] += red_k[((o * 2 + 1) * 8 + e) * 32 + lane];
                }
            }
        }
    }
    if (sg == 0 && fm < L) {
        device bfloat* yp = out + ulong(fm) * C + n0 + fn;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 4; ++c) {
            yp[c] = bfloat(acc0[c]);
            yp[16 + c] = bfloat(acc1[c]);
        }
    }
"""

# ---------------- 3. A2-288 (8 ch/thread, ZERO idle lanes, uchar4 unpack, tiny TG part!) ----------------
_A2_288_INPROJ_SRC = r"""
    // H = 2304 -> 288 threads (9 simdgroups, 8 channels per thread, ZERO idle lanes!)
    constexpr uint NSG = 9;
    constexpr uint TG = 288;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const device float* src = (row0 >= C0 && row0 < C1) ? xk : ((row0 >= C1 && row0 < C2) ? xv : xq);
    const uint c0 = tid * 8;
    threadgroup float red[L][NSG];
    threadgroup float part[L][NSG];
    for (uint l = 0; l < L; ++l) {
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        const float4 v0 = s4[0], v1 = s4[1];
        float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0) red[l][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 xa[L], xb[L];
    float xsum[L];
    const device float4* n4 = (const device float4*)(nw + c0);
    const float4 g0 = n4[0], g1 = n4[1];
    for (uint l = 0; l < L; ++l) {
        float tot = 0.0f;
        for (uint j = 0; j < NSG; ++j) tot += red[l][j];
        const float inv = metal::precise::rsqrt(tot / float(H) + 1e-6f);
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        const bfloat4 b0 = bfloat4((s4[0] * inv) * g0);
        const bfloat4 b1 = bfloat4((s4[1] * inv) * g1);
        xa[l] = float4(b0); xb[l] = float4(b1);
        xsum[l] = (xa[l].x + xa[l].y + xa[l].z + xa[l].w) + (xb[l].x + xb[l].y + xb[l].z + xb[l].w);
    }
    for (uint j = 0; j < RPT; ++j) {
        const uint row = row0 + j;
        if (row >= NROWS) break;
        const uint2 q2 = ((const device uint2*)(w + (size_t)row * (H / 4)))[tid];
        const float sc = float(ws[(size_t)row * (H / 64) + (tid >> 3)]);
        const float bi = float(wb[(size_t)row * (H / 64) + (tid >> 3)]);
        const float4 w0 = float4(as_type<uchar4>(q2.x));
        const float4 w1 = float4(as_type<uchar4>(q2.y));
        for (uint l = 0; l < L; ++l) {
            const float d = dot(xa[l], w0) + dot(xb[l], w1);
            const float v = simd_sum(fma(sc, d, bi * xsum[l]));
            if (lane == 0) part[l][sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < L) {
            float t = 0.0f;
            for (uint s = 0; s < NSG; ++s) t += part[tid][s];
            y[(size_t)tid * NROWS + row] = bfloat(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# ---------------- 4. A2-style gated_oproj (TG=192: 16 ch/thread OR TG=384: 8 ch/thread, ZERO xs TG!) ----------------
_A2_OPROJ_192_SRC = r"""
    // IN = 3072 -> 192 threads (6 simdgroups, 16 ch/thread, ZERO idle lanes!)
    constexpr uint NSG = 6;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const uint c0 = tid * 16;
    const uint h = c0 / 128;
    const uint d0 = c0 % 128;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];

    float4 x0[L], x1[L], x2[L], x3[L];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        const device bfloat4* ap = (const device bfloat4*)(att + h * ash + l * asl + d0);
        const device bfloat4* gp = (const device bfloat4*)(gate + l * gsl + c0);
        float4 xv[4];
        float s = 0.0f;
        for (uint u = 0; u < 4; ++u) {
            const float4 av = float4(ap[u]), gv = float4(gp[u]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            const bfloat4 bv = bfloat4(av * sgv);
            xv[u] = float4(bv);
            s += xv[u].x + xv[u].y + xv[u].z + xv[u].w;
        }
        x0[l] = xv[0]; x1[l] = xv[1]; x2[l] = xv[2]; x3[l] = xv[3];
        xsum[l] = s;
    }
    threadgroup float part[RPT][L][NSG];
    for (uint j = 0; j < RPT; j += 2) {
        const uint4 q0 = ((const device uint4*)(w + (size_t)(row0 + j) * (IN / 4)))[tid];
        const uint4 q1 = ((const device uint4*)(w + (size_t)(row0 + j + 1) * (IN / 4)))[tid];
        const float sc0 = float(ws[(size_t)(row0 + j) * (IN / 64) + (tid >> 2)]);
        const float bi0 = float(wb[(size_t)(row0 + j) * (IN / 64) + (tid >> 2)]);
        const float sc1 = float(ws[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 2)]);
        const float bi1 = float(wb[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 2)]);
        const float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
        const float4 w0c = float4(as_type<uchar4>(q0.z)), w0d = float4(as_type<uchar4>(q0.w));
        const float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
        const float4 w1c = float4(as_type<uchar4>(q1.z)), w1d = float4(as_type<uchar4>(q1.w));
        for (uint l = 0; l < L; ++l) {
            float d0v = dot(x0[l], w0a) + dot(x1[l], w0b) + dot(x2[l], w0c) + dot(x3[l], w0d);
            float d1v = dot(x0[l], w1a) + dot(x1[l], w1b) + dot(x2[l], w1c) + dot(x3[l], w1d);
            float v0 = simd_sum(fma(sc0, d0v, bi0 * xsum[l]));
            float v1 = simd_sum(fma(sc1, d1v, bi1 * xsum[l]));
            if (lane == 0) { part[j][l][sg] = v0; part[j + 1][l][sg] = v1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < RPT * L; i += 192) {
        const uint j = i / L, l = i % L;
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
        out[(size_t)l * C + row0 + j] = bfloat(t);
    }
"""

_A2_OPROJ_384_SRC = r"""
    // IN = 3072 -> 384 threads (12 simdgroups, 8 ch/thread, ZERO idle lanes, HALF registers!)
    constexpr uint NSG = 12;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const uint c0 = tid * 8;
    const uint h = c0 / 128;
    const uint d0 = c0 % 128;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];

    float4 x0[L], x1[L];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        const device bfloat4* ap = (const device bfloat4*)(att + h * ash + l * asl + d0);
        const device bfloat4* gp = (const device bfloat4*)(gate + l * gsl + c0);
        float4 xv[2];
        float s = 0.0f;
        for (uint u = 0; u < 2; ++u) {
            const float4 av = float4(ap[u]), gv = float4(gp[u]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            const bfloat4 bv = bfloat4(av * sgv);
            xv[u] = float4(bv);
            s += xv[u].x + xv[u].y + xv[u].z + xv[u].w;
        }
        x0[l] = xv[0]; x1[l] = xv[1];
        xsum[l] = s;
    }
    threadgroup float part[RPT][L][NSG];
    for (uint j = 0; j < RPT; j += 2) {
        const uint2 q0 = ((const device uint2*)(w + (size_t)(row0 + j) * (IN / 4)))[tid];
        const uint2 q1 = ((const device uint2*)(w + (size_t)(row0 + j + 1) * (IN / 4)))[tid];
        const float sc0 = float(ws[(size_t)(row0 + j) * (IN / 64) + (tid >> 3)]);
        const float bi0 = float(wb[(size_t)(row0 + j) * (IN / 64) + (tid >> 3)]);
        const float sc1 = float(ws[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 3)]);
        const float bi1 = float(wb[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 3)]);
        const float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
        const float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
        for (uint l = 0; l < L; ++l) {
            float d0v = dot(x0[l], w0a) + dot(x1[l], w0b);
            float d1v = dot(x0[l], w1a) + dot(x1[l], w1b);
            float v0 = simd_sum(fma(sc0, d0v, bi0 * xsum[l]));
            float v1 = simd_sum(fma(sc1, d1v, bi1 * xsum[l]));
            if (lane == 0) { part[j][l][sg] = v0; part[j + 1][l][sg] = v1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < RPT * L; i += 384) {
        const uint j = i / L, l = i % L;
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
        out[(size_t)l * C + row0 + j] = bfloat(t);
    }
"""

# ---------------- 5. NAX lm_head + fused _logit_tail (tanh softcap + bias!) ----------------
_NAX_LMHEAD_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32;

    const device uchar* wrow[2][2];
    const device bfloat* srow[2][2];
    const device bfloat* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int n = min(n0 + 16 * f + fm + 8 * i, N - 1);
            wrow[f][i] = (const device uchar*)w + ulong(n) * K + 16 * q4;
            srow[f][i] = ws + ulong(n) * GROUPS;
            brow[f][i] = wb + ulong(n) * GROUPS;
        }
    }
    const device bfloat* xrow0 = x + ulong(min(fm, M - 1)) * K + 16 * q4;
    Frag::dtype_frag_t<float> acc0 = Frag::dtype_frag_t<float>(0);
    Frag::dtype_frag_t<float> acc1 = Frag::dtype_frag_t<float>(0);
    for (int g = sg; g < GROUPS; g += S) {
        uint4 wv[2][2];
        float sc[2][2], bi[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + g * 64);
                sc[f][i] = float(srow[f][i][g]);
                bi[f][i] = float(brow[f][i][g]);
            }
        }
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            const bfloat4 xv = *(const device bfloat4*)(xrow0 + 64 * g + 4 * j);
            Frag::dtype_frag_t<bfloat> A;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) { A[c] = xv[c]; A[4 + c] = bfloat(0); }
            Frag::dtype_frag_t<bfloat> B0, B1;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uchar4 b0 = as_type<uchar4>(wv[0][i][j]);
                const uchar4 b1 = as_type<uchar4>(wv[1][i][j]);
                const float4 f0 = fma(float4(b0), sc[0][i], bi[0][i]);
                const float4 f1 = fma(float4(b1), sc[1][i], bi[1][i]);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) { B0[4 * i + c] = bfloat(f0[c]); B1[4 * i + c] = bfloat(f1[c]); }
            }
            Frag::mma(acc0, acc1, A, metal::false_type{}, B0, B1, metal::true_type{});
        }
    }
    threadgroup float red_k[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    if (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int e = 0; e < 8; ++e) {
                red_k[(((sg - 1) * 2 + 0) * 8 + e) * 32 + lane] = acc0[e];
                red_k[(((sg - 1) * 2 + 1) * 8 + e) * 32 + lane] = acc1[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    acc0[e] += red_k[((o * 2 + 0) * 8 + e) * 32 + lane];
                    acc1[e] += red_k[((o * 2 + 1) * 8 + e) * 32 + lane];
                }
            }
        }
    }
    if (sg == 0 && fm < M) {
        const float cap = ccap[0];
        const float inv_cap = 1.0f / cap;
        device float* yp = out + ulong(fm) * N + n0 + fn;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 4; ++c) {
            const int idx0 = n0 + fn + c;
            if (idx0 < N) {
                float v = float(bfloat(acc0[c]));
                v = metal::precise::tanh(v * inv_cap) * cap;
                if (HAS_BIAS) v += float(vbias[idx0]);
                yp[c] = v;
            }
            const int idx1 = n0 + 16 + fn + c;
            if (idx1 < N) {
                float v = float(bfloat(acc1[c]));
                v = metal::precise::tanh(v * inv_cap) * cap;
                if (HAS_BIAS) v += float(vbias[idx1]);
                yp[16 + c] = v;
            }
        }
    }
"""

k_nax_in = mx.fast.metal_kernel(name="ik_nax_inproj", input_names=["xq","xk","xv","nw","w","ws","wb"], output_names=["y"], header=NAX_TILE_HEADER, source=_NAX_INPROJ_SRC)
k_nax_op = mx.fast.metal_kernel(name="ik_nax_oproj", input_names=["att","gate","w","ws","wb"], output_names=["out"], header=NAX_TILE_HEADER, source=_NAX_OPROJ_SRC, ensure_row_contiguous=False)
k_a2_288 = mx.fast.metal_kernel(name="ik_a2_288_inproj", input_names=["xq","xk","xv","nw","w","ws","wb"], output_names=["y"], source=_A2_288_INPROJ_SRC)
k_a2_op192 = mx.fast.metal_kernel(name="ik_a2_op192", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_A2_OPROJ_192_SRC, ensure_row_contiguous=False)
k_a2_op384 = mx.fast.metal_kernel(name="ik_a2_op384", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_A2_OPROJ_384_SRC, ensure_row_contiguous=False)
k_nax_lm = mx.fast.metal_kernel(name="ik_nax_lmhead", input_names=["x","w","ws","wb","vbias","ccap"], output_names=["out"], header=NAX_TILE_HEADER, source=_NAX_LMHEAD_SRC)

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import preproj, postmix
from omlx.patches.inkling2 import model as M

sl_layers = [l for l in model.model.layers if l.attn.sliding and l.layer_idx > 0]  # 19 sliding layers!
all_layers = list(model.model.layers)  # 24 layers!

# Pre-dequantize o_proj BF16 for all 24 layers (0.34 GB RAM) to test RAM-rich BF16 NAX too
op_bf16 = [mx.dequantize(l.attn.o_proj.weight, l.attn.o_proj.scales, l.attn.o_proj.biases, group_size=64, bits=8).astype(mx.bfloat16) for l in all_layers]
mx.eval(*op_bf16)

print("=== 1. EXACTNESS CHECKS (layer 1, M=3,4) ===", flush=True)
L1 = sl_layers[0]
c0, c1, c2 = L1.attn._cuts[:3]
nrows = L1.attn.in_proj.weight.shape[0]
for rows in (3, 4):
    xq = mx.random.normal((1, rows, 2304)).astype(mx.float32) * 0.5
    xk = mx.random.normal((1, rows, 2304)).astype(mx.float32) * 0.5
    xv = mx.random.normal((1, rows, 2304)).astype(mx.float32) * 0.5
    att = mx.random.normal((1, 24, rows, 128)).astype(mx.bfloat16) * 0.5
    gate = mx.random.normal((1, rows, 3072)).astype(mx.bfloat16) * 0.5
    mx.eval(xq, xk, xv, att, gate)
    # in_proj ref
    ref_in = preproj.project_a(L1, xq, xk, xv); mx.eval(ref_in)
    p = L1.attn.in_proj
    nax_in = k_nax_in(inputs=[xq, xk, xv, L1._preproj_nw32, p.weight, p.scales, p.biases],
                      template=[("L", rows), ("H", 2304), ("NROWS", nrows), ("S", 4), ("C0", c0), ("C1", c1), ("C2", c2)],
                      grid=(-(-nrows // 32) * 4 * 32, 1, 1), threadgroup=(4 * 32, 1, 1),
                      output_shapes=[(1, rows, nrows)], output_dtypes=[mx.bfloat16])[0]
    a288_in = k_a2_288(inputs=[xq, xk, xv, L1._preproj_nw32, p.weight, p.scales, p.biases],
                       template=[("L", rows), ("H", 2304), ("NROWS", nrows), ("RPT", 32), ("C0", c0), ("C1", c1), ("C2", c2)],
                       grid=(-(-nrows // 32) * 288, 1, 1), threadgroup=(288, 1, 1),
                       output_shapes=[(1, rows, nrows)], output_dtypes=[mx.bfloat16])[0]
    mx.eval(nax_in, a288_in)
    print(f"  in_proj r={rows}: NAX max_diff={mx.abs(nax_in.astype(mx.float32)-ref_in.astype(mx.float32)).max().item():.5f} eq={(nax_in==ref_in).mean().item()*100:.1f}% | "
          f"A2-288 max_diff={mx.abs(a288_in.astype(mx.float32)-ref_in.astype(mx.float32)).max().item():.5f} eq={(a288_in==ref_in).mean().item()*100:.1f}%", flush=True)
    # o_proj ref
    ref_op = L1.attn.output(att, gate); mx.eval(ref_op)
    op = L1.attn.o_proj
    nax_op = k_nax_op(inputs=[att, gate, op.weight, op.scales, op.biases],
                      template=[("L", rows), ("IN", 3072), ("C", 2304), ("S", 4)],
                      grid=(2304 // 32 * 4 * 32, 1, 1), threadgroup=(4 * 32, 1, 1),
                      output_shapes=[(1, rows, 2304)], output_dtypes=[mx.bfloat16])[0]
    a192_op = k_a2_op192(inputs=[att, gate, op.weight, op.scales, op.biases],
                         template=[("L", rows), ("IN", 3072), ("C", 2304), ("RPT", 32)],
                         grid=(2304 // 32 * 192, 1, 1), threadgroup=(192, 1, 1),
                         output_shapes=[(1, rows, 2304)], output_dtypes=[mx.bfloat16])[0]
    a384_op = k_a2_op384(inputs=[att, gate, op.weight, op.scales, op.biases],
                         template=[("L", rows), ("IN", 3072), ("C", 2304), ("RPT", 32)],
                         grid=(2304 // 32 * 384, 1, 1), threadgroup=(384, 1, 1),
                         output_shapes=[(1, rows, 2304)], output_dtypes=[mx.bfloat16])[0]
    mx.eval(nax_op, a192_op, a384_op)
    print(f"  o_proj  r={rows}: NAX max_diff={mx.abs(nax_op.astype(mx.float32)-ref_op.astype(mx.float32)).max().item():.5f} eq={(nax_op==ref_op).mean().item()*100:.1f}% | "
          f"A2-192 max_diff={mx.abs(a192_op.astype(mx.float32)-ref_op.astype(mx.float32)).max().item():.5f} | "
          f"A2-384 max_diff={mx.abs(a384_op.astype(mx.float32)-ref_op.astype(mx.float32)).max().item():.5f}", flush=True)

# lm_head exactness
lm = model.lm_head
cap_val = float(model.model.args.final_logit_softcapping)
vbias = getattr(model.model, "vocab_bias", None)
has_bias = vbias is not None
vb_in = vbias if has_bias else mx.zeros((4096,), dtype=mx.float32)
ccap = mx.array([cap_val], dtype=mx.float32)
x_lm = mx.random.normal((3, 2304)).astype(mx.bfloat16) * 0.5
mx.eval(x_lm, ccap, vb_in)
ref_lm = M._logit_tail_compiled(lm(x_lm), cap_val, vbias); mx.eval(ref_lm)
N_lm = lm.weight.shape[0]
nax_lm = k_nax_lm(inputs=[x_lm, lm.weight, lm.scales, lm.biases, vb_in, ccap],
                  template=[("M", 3), ("K", 2304), ("N", N_lm), ("S", 4), ("HAS_BIAS", has_bias)],
                  grid=(-(-N_lm // 32) * 4 * 32, 1, 1), threadgroup=(4 * 32, 1, 1),
                  output_shapes=[(3, N_lm)], output_dtypes=[mx.float32])[0]
mx.eval(nax_lm)
print(f"  lm_head r=3: NAX+tail max_diff={mx.abs(nax_lm-ref_lm).max().item():.5f} eq={(nax_lm==ref_lm).mean().item()*100:.1f}%", flush=True)

def bench_cold(name, fn, n_calls, rounds=25):
    for _ in range(4):
        mx.eval(*fn())
    ts = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        mx.eval(*fn())
        ts.append(1000 * (time.perf_counter() - t0))
    med = st.median(ts)
    print(f"  {name:<30} {med:6.3f} ms ({med*1000/n_calls:5.1f} us/call, x{n_calls})", flush=True)

# === 2. COLD IN_PROJ BENCHMARK (19 distinct layers x 2 = 38 cold calls, scaled to x39 = 1 block!) ===
print("\n=== 2. COLD in_proj (19 layers x 2 = 38 calls, 810 MB streamed) ===", flush=True)
for rows in (2, 3, 4):
    print(f"--- ROWS = {rows} ---", flush=True)
    xq = mx.random.normal((1, rows, 2304)).astype(mx.float32) * 0.5
    xk = mx.random.normal((1, rows, 2304)).astype(mx.float32) * 0.5
    xv = mx.random.normal((1, rows, 2304)).astype(mx.float32) * 0.5
    mx.eval(xq, xk, xv)
    seq = sl_layers + sl_layers  # 38 calls, always >=19 layers apart -> 100% DRAM cold!
    bench_cold("live projA2 (TG160)", lambda: [preproj.project_a(l, xq, xk, xv) for l in seq], 38)
    for S in (2, 4, 6, 8):
        def run_nax(S=S):
            outs = []
            for l in seq:
                p = l.attn.in_proj; nr = p.weight.shape[0]; cc = l.attn._cuts[:3]
                outs.append(k_nax_in(inputs=[xq, xk, xv, l._preproj_nw32, p.weight, p.scales, p.biases],
                    template=[("L", rows), ("H", 2304), ("NROWS", nr), ("S", S), ("C0", cc[0]), ("C1", cc[1]), ("C2", cc[2])],
                    grid=(-(-nr // 32) * S * 32, 1, 1), threadgroup=(S * 32, 1, 1),
                    output_shapes=[(1, rows, nr)], output_dtypes=[mx.bfloat16])[0])
            return outs
        bench_cold(f"NAX-inproj S={S}", run_nax, 38)
    for rpt in (16, 32):
        def run_288(rpt=rpt):
            outs = []
            for l in seq:
                p = l.attn.in_proj; nr = p.weight.shape[0]; cc = l.attn._cuts[:3]
                outs.append(k_a2_288(inputs=[xq, xk, xv, l._preproj_nw32, p.weight, p.scales, p.biases],
                    template=[("L", rows), ("H", 2304), ("NROWS", nr), ("RPT", rpt), ("C0", cc[0]), ("C1", cc[1]), ("C2", cc[2])],
                    grid=(-(-nr // rpt) * 288, 1, 1), threadgroup=(288, 1, 1),
                    output_shapes=[(1, rows, nr)], output_dtypes=[mx.bfloat16])[0])
            return outs
        bench_cold(f"A2-288 RPT={rpt}", run_288, 38)

# === 3. COLD O_PROJ BENCHMARK (24 distinct layers x 2 = 48 calls = EXACT 1 block!) ===
print("\n=== 3. COLD attn.output (gate + o_proj, 24 layers x 2 = 48 calls = 1 full block!) ===", flush=True)
for rows in (2, 3, 4):
    print(f"--- ROWS = {rows} ---", flush=True)
    att = mx.random.normal((1, 24, rows, 128)).astype(mx.bfloat16) * 0.5
    gate = mx.random.normal((1, rows, 3072)).astype(mx.bfloat16) * 0.5
    mx.eval(att, gate)
    seq = all_layers + all_layers  # 48 calls = exact 1 block!
    seq_bf = op_bf16 + op_bf16
    bench_cold("live stock attn.output", lambda: [l.attn.output(att, gate) for l in seq], 48)
    bench_cold("postmix.gated_oproj (TG1024)", lambda: [postmix.gated_oproj(l, att, gate) for l in seq], 48)
    for S in (2, 4, 8):
        def run_nop(S=S):
            return [k_nax_op(inputs=[att, gate, l.attn.o_proj.weight, l.attn.o_proj.scales, l.attn.o_proj.biases],
                    template=[("L", rows), ("IN", 3072), ("C", 2304), ("S", S)],
                    grid=(2304 // 32 * S * 32, 1, 1), threadgroup=(S * 32, 1, 1),
                    output_shapes=[(1, rows, 2304)], output_dtypes=[mx.bfloat16])[0] for l in seq]
        bench_cold(f"NAX-gated-oproj S={S}", run_nop, 48)
    for rpt in (16, 32):
        bench_cold(f"A2-oproj-192 RPT={rpt}", lambda rpt=rpt: [k_a2_op192(inputs=[att, gate, l.attn.o_proj.weight, l.attn.o_proj.scales, l.attn.o_proj.biases],
            template=[("L", rows), ("IN", 3072), ("C", 2304), ("RPT", rpt)],
            grid=(2304 // rpt * 192, 1, 1), threadgroup=(192, 1, 1),
            output_shapes=[(1, rows, 2304)], output_dtypes=[mx.bfloat16])[0] for l in seq], 48)
        bench_cold(f"A2-oproj-384 RPT={rpt}", lambda rpt=rpt: [k_a2_op384(inputs=[att, gate, l.attn.o_proj.weight, l.attn.o_proj.scales, l.attn.o_proj.biases],
            template=[("L", rows), ("IN", 3072), ("C", 2304), ("RPT", rpt)],
            grid=(2304 // rpt * 384, 1, 1), threadgroup=(384, 1, 1),
            output_shapes=[(1, rows, 2304)], output_dtypes=[mx.bfloat16])[0] for l in seq], 48)
    # BF16 pre-dequantized (RAM-rich test)
    @mx.compile
    def bf16_op(a, g, w):
        x = a.transpose(0, 2, 1, 3).reshape(1, rows, -1)
        x = (x.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32))).astype(mx.bfloat16)
        return x @ w.T
    bench_cold("BF16 pre-dequant o_proj", lambda: [bf16_op(att, gate, w) for w in seq_bf], 48)

# === 4. COLD LM_HEAD + LOGIT_TAIL BENCHMARK (490 MB -> 100% DRAM cold every call!) ===
print("\n=== 4. COLD lm_head + _logit_tail (490 MB, 1 call/block) ===", flush=True)
for rows in (2, 3, 4):
    x_lm = mx.random.normal((rows, 2304)).astype(mx.bfloat16) * 0.5
    mx.eval(x_lm)
    bench_cold(f"live lm_head+tail r={rows}", lambda: [M._logit_tail_compiled(lm(x_lm), cap_val, vbias)], 1, rounds=30)
    for S in (2, 4, 6):
        bench_cold(f"NAX lm_head+tail S={S} r={rows}", lambda S=S: [k_nax_lm(
            inputs=[x_lm, lm.weight, lm.scales, lm.biases, vb_in, ccap],
            template=[("M", rows), ("K", 2304), ("N", N_lm), ("S", S), ("HAS_BIAS", has_bias)],
            grid=(-(-N_lm // 32) * S * 32, 1, 1), threadgroup=(S * 32, 1, 1),
            output_shapes=[(rows, N_lm)], output_dtypes=[mx.float32])[0]], 1, rounds=30)
