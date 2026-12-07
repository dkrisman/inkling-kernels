#!/usr/bin/env python3
"""Benchmark next-gen K2 (high-occupancy K2D-s8 & K2E-s8 G2) and K1G (16/8-lane uint2 + uint4 gate/up pairing).
All timed on real 2/3/4-row verify blocks with exactness checks and baseline drift checks.
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db

_HDR = """
inline void decode_fp4_u32(uint32_t qw, thread uint32_t hq[4]) {
    hq[0] = ((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12);
    hq[1] = ((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8);
    hq[2] = ((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4);
    hq[3] = ((qw & 0x70007000u) >> 3) | (qw & 0x80008000u);
}
inline void decode_fp4_h2(uint32_t qw, thread half2 hq[4]) {
    const half2 s = half2(16384.0h);
    hq[0] = as_type<half2>(((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12)) * s;
    hq[1] = as_type<half2>(((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8)) * s;
    hq[2] = as_type<half2>(((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4)) * s;
    hq[3] = as_type<half2>(((qw & 0x70007000u) >> 3) | (qw & 0x80008000u)) * s;
}
inline float dot16_with_x(float4 x0, float4 x1, float4 x2, float4 x3, uint2 qw, float sc) {
    uint32_t h0[4], h1[4];
    decode_fp4_u32(qw.x, h0);
    decode_fp4_u32(qw.y, h1);
    float2 v;
    v = float2(as_type<half2>(h0[0])); float a = x0.x * v.x + x1.x * v.y;
    v = float2(as_type<half2>(h0[1])); a += x0.y * v.x + x1.y * v.y;
    v = float2(as_type<half2>(h0[2])); a += x0.z * v.x + x1.z * v.y;
    v = float2(as_type<half2>(h0[3])); a += x0.w * v.x + x1.w * v.y;
    v = float2(as_type<half2>(h1[0])); a += x2.x * v.x + x3.x * v.y;
    v = float2(as_type<half2>(h1[1])); a += x2.y * v.x + x3.y * v.y;
    v = float2(as_type<half2>(h1[2])); a += x2.z * v.x + x3.z * v.y;
    v = float2(as_type<half2>(h1[3])); a += x2.w * v.x + x3.w * v.y;
    return (a * 16384.0f) * sc;
}
inline float2 dot16_int4_with_x(float4 x0, float4 x1, float4 x2, float4 x3, uint2 qw) {
    float a = 0.0f;
    float s = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
            + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
    uint32_t h0[4], h1[4];
    for (int j = 0; j < 4; ++j) {
        h0[j] = ((qw.x >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
        h1[j] = ((qw.y >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
    }
    float2 v;
    v = float2(as_type<half2>(h0[0])) - 1024.0f; a += x0.x * v.x + x1.x * v.y;
    v = float2(as_type<half2>(h0[1])) - 1024.0f; a += x0.y * v.x + x1.y * v.y;
    v = float2(as_type<half2>(h0[2])) - 1024.0f; a += x0.z * v.x + x1.z * v.y;
    v = float2(as_type<half2>(h0[3])) - 1024.0f; a += x0.w * v.x + x1.w * v.y;
    v = float2(as_type<half2>(h1[0])) - 1024.0f; a += x2.x * v.x + x3.x * v.y;
    v = float2(as_type<half2>(h1[1])) - 1024.0f; a += x2.y * v.x + x3.y * v.y;
    v = float2(as_type<half2>(h1[2])) - 1024.0f; a += x2.z * v.x + x3.z * v.y;
    v = float2(as_type<half2>(h1[3])) - 1024.0f; a += x2.w * v.x + x3.w * v.y;
    return float2(a, s);
}
"""

# ---------------- K2E-s8 (G=1 or G=2, supports BOTH MODE=0 NVFP4 and MODE=1 affine!) ----------------
def make_k2e_s8_src(G: int) -> str:
    if G == 1:
        loop = """
    for (uint oi = 0; oi < O; oi += 4) {
        const size_t row = (size_t)e * H + o0 + oi + sub;
        const device uint2* wr = (const device uint2*)(w + row * (I / 8));
        float acc = 0.0f;
        for (uint g = sl; g < I / 16; g += 8) {
            const device bfloat4* xp4 = (const device bfloat4*)(a + g * 16);
            const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
            const uint2 qw = wr[g];
            if (MODE == 0) {
                const float sc = float(as_type<half>(ushort((uint(s8[row * (I / 16) + g]) << 7) + 0x2000u)));
                acc += dot16_with_x(x0, x1, x2, x3, qw, sc);
            } else {
                const float2 d = dot16_int4_with_x(x0, x1, x2, x3, qw);
                const size_t gi = row * (I / 64) + (g >> 2);
                acc += float(sb[gi]) * d.x + float(bb[gi]) * d.y;
            }
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (sl == 0) zk[r][k][oi + sub] = float(T(acc));
    }
"""
    else: # G == 2: each 8-lane sub-sg interleaves 2 output rows (oi + sub and oi + 4 + sub) sharing x0..x3!
        loop = """
    for (uint oi = 0; oi < O; oi += 8) {
        const size_t row0 = (size_t)e * H + o0 + oi + sub;
        const size_t row1 = row0 + 4;
        const device uint2* wr0 = (const device uint2*)(w + row0 * (I / 8));
        const device uint2* wr1 = (const device uint2*)(w + row1 * (I / 8));
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = sl; g < I / 16; g += 8) {
            const device bfloat4* xp4 = (const device bfloat4*)(a + g * 16);
            const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
            const uint2 qw0 = wr0[g], qw1 = wr1[g];
            if (MODE == 0) {
                const float sc0 = float(as_type<half>(ushort((uint(s8[row0 * (I / 16) + g]) << 7) + 0x2000u)));
                const float sc1 = float(as_type<half>(ushort((uint(s8[row1 * (I / 16) + g]) << 7) + 0x2000u)));
                acc0 += dot16_with_x(x0, x1, x2, x3, qw0, sc0);
                acc1 += dot16_with_x(x0, x1, x2, x3, qw1, sc1);
            } else {
                const float2 d0 = dot16_int4_with_x(x0, x1, x2, x3, qw0);
                const float2 d1 = dot16_int4_with_x(x0, x1, x2, x3, qw1);
                const size_t g0 = row0 * (I / 64) + (g >> 2);
                const size_t g1 = row1 * (I / 64) + (g >> 2);
                acc0 += float(sb[g0]) * d0.x + float(bb[g0]) * d0.y;
                acc1 += float(sb[g1]) * d1.x + float(bb[g1]) * d1.y;
            }
        }
        acc0 += simd_shuffle_xor(acc0, 4); acc0 += simd_shuffle_xor(acc0, 2); acc0 += simd_shuffle_xor(acc0, 1);
        acc1 += simd_shuffle_xor(acc1, 4); acc1 += simd_shuffle_xor(acc1, 2); acc1 += simd_shuffle_xor(acc1, 1);
        if (sl == 0) { zk[r][k][oi + sub] = float(T(acc0)); zk[r][k][oi + 4 + sub] = float(T(acc1)); }
    }
"""
    return """
    constexpr uint NT = ROWS * K * 32;
    constexpr int P = KC - 1;
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint sl = lane & 7;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r = sg / K;
    const uint k = sg % K;
    const uint o0 = threadgroup_position_in_grid.x * O;
    const uint rk = r * K + k;
    const uint e = inds[rk];
    const device T* a = act + (size_t)rk * I;
    if (lane == 0) {
        float coef = rw[rk];
        if (MODE == 0) coef *= gscale[e] * (1.0f / 2688.0f);
        cf[r][k] = coef;
    }
""" + loop + """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ROWS * O) {
        const uint rr = tid / O, oo = tid % O;
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) total += zk[rr][kk][oo] * cf[rr][kk];
        zs[rr][oo] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= (uint)(P + ROWS) * O) return;
    const int y = int(tid / O);
    const uint ci = tid % O;
    const uint c = o0 + ci;
    #define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + c]) : float(T(zs[(i) - P][ci])))
    const float own = PADDED(y);
    xp[(size_t)y * H + c] = own;
    if (y < P) return;
    const int t = y - P;
    const device CW* wrow = cw + (size_t)c * KC;
    float acc = float(wrow[0]) * PADDED(t);
    for (int j = 1; j < KC; ++j) {
        const float tap = float(wrow[j]);
        const float term = tap * PADDED(t + j);
        acc = acc + term;
    }
    const float conv = float(CW(acc));
    const float res = conv + own;
    const float ov = res * cscale[0];
    float v = float(T(ov));
    v = float(residual[(size_t)t * H + c]) + v;
    out[(size_t)t * H + c] = T(v);
    #undef PADDED
"""

# ---------------- K2D-s8 high-occupancy (G=1 or G=2, NSG=12/16/20/24, O=4/8) ----------------
def make_k2d_s8_src(G: int) -> str:
    if G == 1:
        body = """
    constexpr uint O4 = O / 4;
    const uint ntasks = u_cnt * O4;
    for (uint task = sg; task < ntasks; task += NSG) {
        const uint u = task / O4;
        const uint oi = (task % O4) * 4 + sub;
        const uint e = u_exp[u];
        uint16_t srow[ROWS];
        for (uint q = 0; q < ROWS; ++q) srow[q] = u_slot[u][q];
        const size_t row = (size_t)e * H + o0 + oi;
        const device uint2* wr = (const device uint2*)(w + row * (I / 8));
        float acc[ROWS];
        for (uint q = 0; q < ROWS; ++q) acc[q] = 0.0f;
        for (uint g = sl; g < I / 16; g += 8) {
            const uint2 qw = wr[g];
            const float sc = float(as_type<half>(ushort((uint(s8[row * (I / 16) + g]) << 7) + 0x2000u)));
            uint32_t h0[4], h1[4];
            decode_fp4_u32(qw.x, h0);
            decode_fp4_u32(qw.y, h1);
            for (uint q = 0; q < ROWS; ++q) {
                if (srow[q] != 0xFFFFu) {
                    const device bfloat4* xp4 = (const device bfloat4*)(act + (size_t)srow[q] * I + g * 16);
                    const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
                    float2 v;
                    v = float2(as_type<half2>(h0[0])); float a = x0.x * v.x + x1.x * v.y;
                    v = float2(as_type<half2>(h0[1])); a += x0.y * v.x + x1.y * v.y;
                    v = float2(as_type<half2>(h0[2])); a += x0.z * v.x + x1.z * v.y;
                    v = float2(as_type<half2>(h0[3])); a += x0.w * v.x + x1.w * v.y;
                    v = float2(as_type<half2>(h1[0])); a += x2.x * v.x + x3.x * v.y;
                    v = float2(as_type<half2>(h1[1])); a += x2.y * v.x + x3.y * v.y;
                    v = float2(as_type<half2>(h1[2])); a += x2.z * v.x + x3.z * v.y;
                    v = float2(as_type<half2>(h1[3])); a += x2.w * v.x + x3.w * v.y;
                    acc[q] += (a * 16384.0f) * sc;
                }
            }
        }
        for (uint q = 0; q < ROWS; ++q) {
            if (srow[q] != 0xFFFFu) {
                float z = acc[q];
                z += simd_shuffle_xor(z, 4); z += simd_shuffle_xor(z, 2); z += simd_shuffle_xor(z, 1);
                if (sl == 0) zk[q][srow[q] % K][oi] = float(T(z));
            }
        }
    }
"""
    else: # G == 2: O == 8 -> 1 sg does 1 unique expert across all 8 rows (2 rows per 8-lane sub-sg)
        body = """
    for (uint u = sg; u < u_cnt; u += NSG) {
        const uint e = u_exp[u];
        uint16_t srow[ROWS];
        for (uint q = 0; q < ROWS; ++q) srow[q] = u_slot[u][q];
        const size_t row0 = (size_t)e * H + o0 + sub;
        const size_t row1 = row0 + 4;
        const device uint2* wr0 = (const device uint2*)(w + row0 * (I / 8));
        const device uint2* wr1 = (const device uint2*)(w + row1 * (I / 8));
        float acc0[ROWS], acc1[ROWS];
        for (uint q = 0; q < ROWS; ++q) { acc0[q] = 0.0f; acc1[q] = 0.0f; }
        for (uint g = sl; g < I / 16; g += 8) {
            const uint2 qw0 = wr0[g], qw1 = wr1[g];
            const float sc0 = float(as_type<half>(ushort((uint(s8[row0 * (I / 16) + g]) << 7) + 0x2000u)));
            const float sc1 = float(as_type<half>(ushort((uint(s8[row1 * (I / 16) + g]) << 7) + 0x2000u)));
            uint32_t h0a[4], h0b[4], h1a[4], h1b[4];
            decode_fp4_u32(qw0.x, h0a); decode_fp4_u32(qw0.y, h0b);
            decode_fp4_u32(qw1.x, h1a); decode_fp4_u32(qw1.y, h1b);
            for (uint q = 0; q < ROWS; ++q) {
                if (srow[q] != 0xFFFFu) {
                    const device bfloat4* xp4 = (const device bfloat4*)(act + (size_t)srow[q] * I + g * 16);
                    const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
                    float2 v;
                    v = float2(as_type<half2>(h0a[0])); float a0 = x0.x * v.x + x1.x * v.y;
                    v = float2(as_type<half2>(h0a[1])); a0 += x0.y * v.x + x1.y * v.y;
                    v = float2(as_type<half2>(h0a[2])); a0 += x0.z * v.x + x1.z * v.y;
                    v = float2(as_type<half2>(h0a[3])); a0 += x0.w * v.x + x1.w * v.y;
                    v = float2(as_type<half2>(h0b[0])); a0 += x2.x * v.x + x3.x * v.y;
                    v = float2(as_type<half2>(h0b[1])); a0 += x2.y * v.x + x3.y * v.y;
                    v = float2(as_type<half2>(h0b[2])); a0 += x2.z * v.x + x3.z * v.y;
                    v = float2(as_type<half2>(h0b[3])); a0 += x2.w * v.x + x3.w * v.y;
                    acc0[q] += (a0 * 16384.0f) * sc0;

                    v = float2(as_type<half2>(h1a[0])); float a1 = x0.x * v.x + x1.x * v.y;
                    v = float2(as_type<half2>(h1a[1])); a1 += x0.y * v.x + x1.y * v.y;
                    v = float2(as_type<half2>(h1a[2])); a1 += x0.z * v.x + x1.z * v.y;
                    v = float2(as_type<half2>(h1a[3])); a1 += x0.w * v.x + x1.w * v.y;
                    v = float2(as_type<half2>(h1b[0])); a1 += x2.x * v.x + x3.x * v.y;
                    v = float2(as_type<half2>(h1b[1])); a1 += x2.y * v.x + x3.y * v.y;
                    v = float2(as_type<half2>(h1b[2])); a1 += x2.z * v.x + x3.z * v.y;
                    v = float2(as_type<half2>(h1b[3])); a1 += x2.w * v.x + x3.w * v.y;
                    acc1[q] += (a1 * 16384.0f) * sc1;
                }
            }
        }
        for (uint q = 0; q < ROWS; ++q) {
            if (srow[q] != 0xFFFFu) {
                float z0 = acc0[q], z1 = acc1[q];
                z0 += simd_shuffle_xor(z0, 4); z0 += simd_shuffle_xor(z0, 2); z0 += simd_shuffle_xor(z0, 1);
                z1 += simd_shuffle_xor(z1, 4); z1 += simd_shuffle_xor(z1, 2); z1 += simd_shuffle_xor(z1, 1);
                if (sl == 0) {
                    const uint kk = srow[q] % K;
                    zk[q][kk][sub] = float(T(z0));
                    zk[q][kk][4 + sub] = float(T(z1));
                }
            }
        }
    }
"""
    return """
    constexpr uint S = ROWS * K;
    constexpr uint NT = NSG * 32;
    constexpr int P = KC - 1;
    threadgroup uint u_exp[S];
    threadgroup uint16_t u_slot[S][ROWS];
    threadgroup uint u_cnt;
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint sl = lane & 7;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint o0 = threadgroup_position_in_grid.x * O;
    if (sg == 0) {
        const uint my_e = (lane < S) ? inds[lane] : 0xFFFFFFFFu;
        if (lane < S) cf[lane / K][lane % K] = rw[lane] * gscale[my_e] * (1.0f / 2688.0f);
        bool is_first = (lane < S);
        uint16_t my_slots[ROWS];
        for (uint q = 0; q < ROWS; ++q) my_slots[q] = 0xFFFFu;
        for (uint j = 0; j < S; ++j) {
            const uint ej = simd_shuffle(my_e, ushort(j));
            if (ej == my_e) { if (j < lane) is_first = false; my_slots[j / K] = uint16_t(j); }
        }
        const uint uid = simd_prefix_exclusive_sum(is_first ? 1u : 0u);
        const uint tot = simd_sum(is_first ? 1u : 0u);
        if (lane == 0) u_cnt = tot;
        if (is_first) { u_exp[uid] = my_e; for (uint q = 0; q < ROWS; ++q) u_slot[uid][q] = my_slots[q]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + body + """
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < ROWS * O; idx += NT) {
        const uint rr = idx / O, oo = idx % O;
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) total += zk[rr][kk][oo] * cf[rr][kk];
        zs[rr][oo] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < (uint)(P + ROWS) * O; idx += NT) {
        const int y = int(idx / O);
        const uint ci = idx % O;
        const uint c = o0 + ci;
        #define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + c]) : float(T(zs[(i) - P][ci])))
        const float own = PADDED(y);
        xp[(size_t)y * H + c] = own;
        if (y >= P) {
            const int t = y - P;
            const device CW* wrow = cw + (size_t)c * KC;
            float acc = float(wrow[0]) * PADDED(t);
            for (int j = 1; j < KC; ++j) {
                const float tap = float(wrow[j]);
                const float term = tap * PADDED(t + j);
                acc = acc + term;
            }
            const float conv = float(CW(acc));
            const float res = conv + own;
            const float ov = res * cscale[0];
            float v = float(T(ov));
            v = float(residual[(size_t)t * H + c]) + v;
            out[(size_t)t * H + c] = T(v);
        }
        #undef PADDED
    }
"""

# ---------------- K1G next-gen: 16-lane or 8-lane sub-simdgroups, uint2 (1 scale/16w), bfloat4, optional uint4 gate+up pairing ----------------
def make_k1g_src(sub_lanes: int, paired_u4: bool, use_h2: bool) -> str:
    # sub_lanes in {16, 8}; each 32-lane simdgroup runs (32/sub_lanes) units i of the SAME rk!
    # So all sub-simdgroups in the simdgroup have IDENTICAL leader/slot[ROWS] (ZERO warp divergence!)
    # and read IDENTICAL x activations in L1!
    n_sub = 32 // sub_lanes
    sub_shift = 4 if sub_lanes == 16 else 3
    sub_mask = sub_lanes - 1
    if paired_u4:
        load_w = """
        const uint4 qgu = wgu[g];
        const uint2 qg = qgu.xy, qu = qgu.zw;
        const uchar2 s2 = sgu[g];
        const float sgv = float(as_type<half>(ushort((uint(s2.x) << 7) + 0x2000u)));
        const float suv = float(as_type<half>(ushort((uint(s2.y) << 7) + 0x2000u)));
"""
    else:
        load_w = """
        const uint2 qg = wg2[g], qu = wu2[g];
        const float sgv = float(as_type<half>(ushort((uint(sg8[g]) << 7) + 0x2000u)));
        const float suv = float(as_type<half>(ushort((uint(su8[g]) << 7) + 0x2000u)));
"""
    if use_h2:
        inner = """
        half2 hga[4], hgb[4], hua[4], hub[4];
        decode_fp4_h2(qg.x, hga); decode_fp4_h2(qg.y, hgb);
        decode_fp4_h2(qu.x, hua); decode_fp4_h2(qu.y, hub);
        for (uint q = 0; q < ROWS; ++q) {
            if (slot[q] != NONE) {
                const device bfloat4* xp4 = (const device bfloat4*)(x + (size_t)q * H + g * 16);
                const half4 x0 = half4(float4(xp4[0])), x1 = half4(float4(xp4[1]));
                const half4 x2 = half4(float4(xp4[2])), x3 = half4(float4(xp4[3]));
                const half2 p0 = half2(x0.x, x1.x), p1 = half2(x0.y, x1.y);
                const half2 p2 = half2(x0.z, x1.z), p3 = half2(x0.w, x1.w);
                const half2 p4 = half2(x2.x, x3.x), p5 = half2(x2.y, x3.y);
                const half2 p6 = half2(x2.z, x3.z), p7 = half2(x2.w, x3.w);
                half2 ag = p0 * hga[0]; ag = fma(p1, hga[1], ag); ag = fma(p2, hga[2], ag); ag = fma(p3, hga[3], ag);
                ag = fma(p4, hgb[0], ag); ag = fma(p5, hgb[1], ag); ag = fma(p6, hgb[2], ag); ag = fma(p7, hgb[3], ag);
                half2 au = p0 * hua[0]; au = fma(p1, hua[1], au); au = fma(p2, hua[2], au); au = fma(p3, hua[3], au);
                au = fma(p4, hub[0], au); au = fma(p5, hub[1], au); au = fma(p6, hub[2], au); au = fma(p7, hub[3], au);
                cg[q] += float(ag.x + ag.y) * sgv;
                cu[q] += float(au.x + au.y) * suv;
            }
        }
"""
    else:
        inner = """
        uint32_t hga[4], hgb[4], hua[4], hub[4];
        decode_fp4_u32(qg.x, hga); decode_fp4_u32(qg.y, hgb);
        decode_fp4_u32(qu.x, hua); decode_fp4_u32(qu.y, hub);
        for (uint q = 0; q < ROWS; ++q) {
            if (slot[q] != NONE) {
                const device bfloat4* xp4 = (const device bfloat4*)(x + (size_t)q * H + g * 16);
                const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
                float2 vg, vu;
                vg = float2(as_type<half2>(hga[0])); vu = float2(as_type<half2>(hua[0]));
                float ag = x0.x * vg.x + x1.x * vg.y, au = x0.x * vu.x + x1.x * vu.y;
                vg = float2(as_type<half2>(hga[1])); vu = float2(as_type<half2>(hua[1]));
                ag += x0.y * vg.x + x1.y * vg.y; au += x0.y * vu.x + x1.y * vu.y;
                vg = float2(as_type<half2>(hga[2])); vu = float2(as_type<half2>(hua[2]));
                ag += x0.z * vg.x + x1.z * vg.y; au += x0.z * vu.x + x1.z * vu.y;
                vg = float2(as_type<half2>(hga[3])); vu = float2(as_type<half2>(hua[3]));
                ag += x0.w * vg.x + x1.w * vg.y; au += x0.w * vu.x + x1.w * vu.y;
                vg = float2(as_type<half2>(hgb[0])); vu = float2(as_type<half2>(hub[0]));
                ag += x2.x * vg.x + x3.x * vg.y; au += x2.x * vu.x + x3.x * vu.y;
                vg = float2(as_type<half2>(hgb[1])); vu = float2(as_type<half2>(hub[1]));
                ag += x2.y * vg.x + x3.y * vg.y; au += x2.y * vu.x + x3.y * vu.y;
                vg = float2(as_type<half2>(hgb[2])); vu = float2(as_type<half2>(hub[2]));
                ag += x2.z * vg.x + x3.z * vg.y; au += x2.z * vu.x + x3.z * vu.y;
                vg = float2(as_type<half2>(hgb[3])); vu = float2(as_type<half2>(hub[3]));
                ag += x2.w * vg.x + x3.w * vg.y; au += x2.w * vu.x + x3.w * vu.y;
                cg[q] += (ag * 16384.0f) * sgv;
                cu[q] += (au * 16384.0f) * suv;
            }
        }
"""
    shuf = "g += simd_shuffle_xor(g, 8); u += simd_shuffle_xor(u, 8); " if sub_lanes == 16 else ""
    ptr_setup = (
        """
    const size_t ui = (size_t)e * I + i;
    const device uint4* wgu = ((const device uint4*)w) + ui * (H / 16);
    const device uchar2* sgu = ((const device uchar2*)s8) + ui * (H / 16);
""" if paired_u4 else """
    const size_t rg = (size_t)e * 2 * I + 2 * i;
    const device uint2* wg2 = (const device uint2*)(w + rg * (H / 8));
    const device uint2* wu2 = wg2 + (H / 16);
    const device uint8_t* sg8 = s8 + rg * (H / 16);
    const device uint8_t* su8 = sg8 + (H / 16);
"""
    )
    return f"""
    constexpr uint S = ROWS * K;
    constexpr uint NONE = 0xFFFFu;
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> {sub_shift};
    const uint sl = lane & {sub_mask};
    const uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    constexpr uint NSG_PER_RK = I / {n_sub};
    if (gsg >= S * NSG_PER_RK) return;
    const uint rk = gsg / NSG_PER_RK;
    const uint i = (gsg % NSG_PER_RK) * {n_sub} + sub;
    const uint e = inds[rk];
    const bool hit = lane < S && inds[min(lane, S - 1)] == e;
    uint slot[ROWS];
    uint leader = NONE;
    for (uint q = 0; q < ROWS; ++q) {{
        slot[q] = simd_min((hit && lane / K == q) ? lane : NONE);
        leader = min(leader, slot[q]);
    }}
    if (leader != rk) return;
    {ptr_setup}
    float cg[ROWS], cu[ROWS];
    for (uint q = 0; q < ROWS; ++q) {{ cg[q] = 0.0f; cu[q] = 0.0f; }}
    for (uint g = sl; g < H / 16; g += {sub_lanes}) {{
        {load_w}
        {inner}
    }}
    float gk = 0.0f, uk = 0.0f;
    uint sk = NONE;
    for (uint q = 0; q < ROWS; ++q) {{
        if (slot[q] != NONE) {{
            float g = cg[q], u = cu[q];
            {shuf}
            g += simd_shuffle_xor(g, 4); u += simd_shuffle_xor(u, 4);
            g += simd_shuffle_xor(g, 2); u += simd_shuffle_xor(u, 2);
            g += simd_shuffle_xor(g, 1); u += simd_shuffle_xor(u, 1);
            if (sl == q) {{ gk = g; uk = u; sk = slot[q]; }}
        }}
    }}
    if (sk != NONE) {{
        float gb = float(T(gk)), ub = float(T(uk));
        float s = float(T(gscale[e] * (1.0f / 2688.0f)));
        gb = float(T(gb * s)); ub = float(T(ub * s));
        float gcap = caps[0], ucap = caps[1];
        float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
        act[(size_t)sk * I + i] = T(o);
    }}
"""

K2E_S8 = {g: mx.fast.metal_kernel(name=f"ik_k2e_s8_g{g}",
          input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
          output_names=["out", "xp"], source=make_k2e_s8_src(g), header=_HDR) for g in (1, 2)}
K2D_S8 = {g: mx.fast.metal_kernel(name=f"ik_k2d_s8_g{g}",
          input_names=["act", "inds", "w", "s8", "gscale", "rw", "cw", "state", "residual", "cscale"],
          output_names=["out", "xp"], source=make_k2d_s8_src(g), header=_HDR) for g in (1, 2)}
K1G_K = {}
for sl in (16, 8):
    for pu in (False, True):
        for h2 in (False, True):
            if h2 and sl == 8 and pu: continue
            K1G_K[(sl, pu, h2)] = mx.fast.metal_kernel(
                name=f"ik_k1g_s{sl}_p{int(pu)}_h{int(h2)}",
                input_names=["x", "inds", "w", "s8", "gscale", "caps"],
                output_names=["act"], source=make_k1g_src(sl, pu, h2), header=_HDR)

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import moe

# Pack uint4-paired gate+up for all 20 NVFP4 layers (0% extra bytes! 7.64 GB)
t0 = time.perf_counter()
for layer in model.model.layers:
    ex = layer.mlp.experts
    if ex.w13.mode == "nvfp4" and ex.__dict__.get("_plain_scales"):
        # w13.weight: [128, 2304, 288] uint32 -> [128, 1152, 2, 144, 2] -> [128, 1152, 144, 4]
        w = ex.w13.weight.reshape(128, 1152, 2, 144, 2).transpose(0, 1, 3, 2, 4).reshape(128, 1152, 144, 4)
        s = ex.w13.scales.reshape(128, 1152, 2, 144).transpose(0, 1, 3, 2)
        wp, sp = mx.contiguous(w), mx.contiguous(s)
        mx.eval(wp, sp)
        object.__setattr__(ex, "_w13_u4", wp)
        object.__setattr__(ex, "_s13_u2", sp)
print(f"Packed 20 NVFP4 layers' w13 uint4-paired gate+up in {time.perf_counter()-t0:.2f}s (7.64 GB)", flush=True)

# 1. Exactness checks on layer 0
print("\n=== 1. Exactness checks (layer 0, NVFP4) ===", flush=True)
layer0 = model.model.layers[0]; ex0 = layer0.mlp.experts
H, I, K = 2304, 1152, 8
dummies, caps = moe._prepare(ex0)
for rows in (3, 4):
    x = mx.random.normal((rows, H)).astype(mx.bfloat16) * 0.5
    base_e = np.array([1, 5, 12, 23, 44, 67, 89, 102], dtype=np.uint32)
    inds = mx.array(np.stack([np.where(np.arange(K) < 4, base_e, (base_e + r * 7) % 128) for r in range(rows)]), dtype=mx.uint32)
    rw = mx.abs(mx.random.normal((rows, K))).astype(mx.float32) * 0.1
    mx.eval(x, inds, rw)
    # K1G ref
    ref_act = moe.fused_experts(ex0, x, inds, rw, stage="k1")
    mx.eval(ref_act)
    for sl, pu, h2 in [(16, False, False), (16, True, False), (8, False, False), (8, True, False), (16, True, True)]:
        n_sub = 32 // sl
        nsg = rows * K * (I // n_sub)
        tg = 256
        act = K1G_K[(sl, pu, h2)](
            inputs=[x, inds, ex0._w13_u4 if pu else ex0.w13.weight, ex0._s13_u2 if pu else ex0.w13.scales, ex0.w13.global_scale, caps],
            template=[("T", mx.bfloat16), ("H", H), ("I", I), ("K", K), ("ROWS", rows), ("TG", tg)],
            grid=(-(-nsg * 32 // tg) * tg, 1, 1), threadgroup=(tg, 1, 1),
            output_shapes=[(rows, K, I)], output_dtypes=[mx.bfloat16],
        )[0]
        mx.eval(act)
        eq = (act == ref_act).mean().item() * 100
        md = mx.abs(act.astype(mx.float32) - ref_act.astype(mx.float32)).max().item()
        print(f"  K1G r={rows} sl={sl:2d} u4={int(pu)} h2={int(h2)}: eq={eq:6.2f}% max_diff={md:.6f}", flush=True)
    # K2E/K2D G=2 check
    state = mx.random.normal((1, 3, H)).astype(mx.float32) * 0.2
    res = mx.random.normal((1, rows, H)).astype(mx.bfloat16) * 0.2
    cw = layer0.mlp_conv; cscale_arr = mx.array([layer0._conv_scale], dtype=mx.float32)
    _, s8, sb, bb, gs = moe._proj_args(ex0.w2, mx.bfloat16, dummies)
    mx.eval(state, res, cscale_arr)
    ref_o, _ = moe.fused_experts_conv(ex0, x, inds, rw, cw, state, layer0._conv_scale, res)
    mx.eval(ref_o)
    for label, fn, nsg, O in [
        ("K2E-s8 G2", K2E_S8[2], rows*K, 8),
        ("K2D-s8 G1 nsg24 O4", K2D_S8[1], 24, 4),
        ("K2D-s8 G2 nsg24 O8", K2D_S8[2], 24, 8),
    ]:
        if "K2E" in label:
            ins = [ref_act, inds, ex0.w2.weight, s8, sb, bb, gs, rw, cw, state, res, cscale_arr]
            tpl = [("T", mx.bfloat16), ("MODE", 0), ("H", H), ("I", I), ("K", K), ("ROWS", rows), ("O", O), ("KC", 4), ("CW", cw.dtype)]
        else:
            ins = [ref_act, inds, ex0.w2.weight, s8, gs, rw, cw, state, res, cscale_arr]
            tpl = [("T", mx.bfloat16), ("H", H), ("I", I), ("K", K), ("ROWS", rows), ("O", O), ("NSG", nsg), ("KC", 4), ("CW", cw.dtype)]
        o, _ = fn(inputs=ins, template=tpl, grid=(H // O * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
                  output_shapes=[(1, rows, H), (1, 3 + rows, H)], output_dtypes=[mx.bfloat16, mx.float32])
        mx.eval(o)
        eq = (o == ref_o).mean().item() * 100
        md = mx.abs(o.astype(mx.float32) - ref_o.astype(mx.float32)).max().item()
        print(f"  {label:<18} r={rows}: eq={eq:6.2f}% max_diff={md:.6f}", flush=True)

# Hook both K1 and K2
CFG = {"k1": None, "k2": None}
_orig_fe = moe.fused_experts
_orig_fec = moe.fused_experts_conv

def _hook_fe(experts, x, inds, weights, stage=None):
    c = CFG["k1"]
    rows, h = x.shape
    k = inds.shape[-1]
    if c is not None and stage == "k1" and 2 <= rows <= 4 and experts.w13.mode == "nvfp4" and experts.__dict__.get("_plain_scales"):
        i = experts.w2.weight.shape[-1] * 8
        inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
        _, caps = moe._prepare(experts)
        sl, pu, h2, tg = c["sl"], c["pu"], c["h2"], c["tg"]
        n_sub = 32 // sl
        nsg = rows * k * (i // n_sub)
        return K1G_K[(sl, pu, h2)](
            inputs=[x, inds, experts._w13_u4 if pu else experts.w13.weight, experts._s13_u2 if pu else experts.w13.scales, experts.w13.global_scale, caps],
            template=[("T", x.dtype), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", tg)],
            grid=(-(-nsg * 32 // tg) * tg, 1, 1), threadgroup=(tg, 1, 1),
            output_shapes=[(rows, k, i)], output_dtypes=[x.dtype],
        )[0]
    return _orig_fe(experts, x, inds, weights, stage=stage)

def _hook_fec(experts, x, inds, weights, cw, state, cscale, residual):
    c = CFG["k2"]
    rows, h = x.shape
    k = inds.shape[-1]
    if c is None or not (2 <= rows <= 4):
        return _orig_fec(experts, x, inds, weights, cw, state, cscale, residual)
    mode2 = 0 if experts.w2.mode == "nvfp4" else 1
    if c["kind"] == "k2d" and (mode2 != 0 or not experts.__dict__.get("_plain_scales")):
        return _orig_fec(experts, x, inds, weights, cw, state, cscale, residual)
    if c["kind"] == "k2e" and not c.get("all_modes", False) and (mode2 != 0 or not experts.__dict__.get("_plain_scales")):
        return _orig_fec(experts, x, inds, weights, cw, state, cscale, residual)
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    act = _hook_fe(experts, x, inds, weights, stage="k1")
    dummies, _ = moe._prepare(experts)
    m2, s8, sb, bb, gs = moe._proj_args(experts.w2, dtype, dummies)
    kc = cw.shape[-1]
    consts = experts.__dict__.get("_k2c_scale")
    if consts is None or consts[0] != cscale:
        arr = mx.array([cscale], dtype=mx.float32); mx.eval(arr)
        consts = (cscale, arr); object.__setattr__(experts, "_k2c_scale", consts)
    rwf = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    O, G = c["O"], c["G"]
    if c["kind"] == "k2e":
        nsg = rows * k
        return K2E_S8[G](
            inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, rwf, cw, state, residual, consts[1]],
            template=[("T", dtype), ("MODE", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("O", O), ("KC", kc), ("CW", cw.dtype)],
            grid=(h // O * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)], output_dtypes=[dtype, mx.float32],
        )
    else:
        nsg = c["nsg"]
        return K2D_S8[G](
            inputs=[act, inds, experts.w2.weight, s8, gs, rwf, cw, state, residual, consts[1]],
            template=[("T", dtype), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("O", O), ("NSG", nsg), ("KC", kc), ("CW", cw.dtype)],
            grid=(h // O * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)], output_dtypes=[dtype, mx.float32],
        )

moe.fused_experts = _hook_fe
moe.fused_experts_conv = _hook_fec

from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
import weakref
from omlx.patches.inkling2 import model as M
def rebuild():
    for layer in model.model.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 16
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache), [c.state for c in cache if hasattr(c, "state")])

k2_variants = [
    ("live baseline",        None, None),
    ("K2E-s8 G1 O8 (nvfp4)", None, dict(kind="k2e", G=1, O=8, all_modes=False)),
    ("K2E-s8 G1 O8 (all48)", None, dict(kind="k2e", G=1, O=8, all_modes=True)),
    ("K2E-s8 G2 O8 (all48)", None, dict(kind="k2e", G=2, O=8, all_modes=True)),
    ("K2E-s8 G2 O16(all48)", None, dict(kind="k2e", G=2, O=16, all_modes=True)),
    ("K2E-s8 G1 O4 (all48)", None, dict(kind="k2e", G=1, O=4, all_modes=True)),
    ("K2D-s8 G1 nsg12 O4",   None, dict(kind="k2d", G=1, O=4, nsg=12)),
    ("K2D-s8 G1 nsg16 O4",   None, dict(kind="k2d", G=1, O=4, nsg=16)),
    ("K2D-s8 G1 nsg24 O4",   None, dict(kind="k2d", G=1, O=4, nsg=24)),
    ("K2D-s8 G1 nsg16 O8",   None, dict(kind="k2d", G=1, O=8, nsg=16)),
    ("K2D-s8 G1 nsg24 O8",   None, dict(kind="k2d", G=1, O=8, nsg=24)),
    ("K2D-s8 G2 nsg16 O8",   None, dict(kind="k2d", G=2, O=8, nsg=16)),
    ("K2D-s8 G2 nsg24 O8",   None, dict(kind="k2d", G=2, O=8, nsg=24)),
    ("live baseline (end)",  None, None),
]

k1_variants = [
    ("live baseline",        None, None),
    ("K1G-s16 raw  TG256",   dict(sl=16, pu=False, h2=False, tg=256), None),
    ("K1G-s16 u4   TG256",   dict(sl=16, pu=True,  h2=False, tg=256), None),
    ("K1G-s16 u4   TG128",   dict(sl=16, pu=True,  h2=False, tg=128), None),
    ("K1G-s16 u4   TG512",   dict(sl=16, pu=True,  h2=False, tg=512), None),
    ("K1G-s16 u4h2 TG256",   dict(sl=16, pu=True,  h2=True,  tg=256), None),
    ("K1G-s8  raw  TG256",   dict(sl=8,  pu=False, h2=False, tg=256), None),
    ("K1G-s8  u4   TG256",   dict(sl=8,  pu=True,  h2=False, tg=256), None),
    ("K1G-s8  u4   TG128",   dict(sl=8,  pu=True,  h2=False, tg=128), None),
    ("live baseline (end)",  None, None),
]

pos = [1024]
def run_sweep(title, variants, rows_list=(3, 4, 2)):
    print(f"\n=== {title} (synced median of 45 blocks) ===", flush=True)
    for rows in rows_list:
        print(f"\n--- ROWS = {rows} ---", flush=True)
        for label, c1, c2 in variants:
            CFG["k1"] = c1; CFG["k2"] = c2
            rebuild()
            for _ in range(4):
                p = pos[0]
                mx.eval(bg._call_backbone_captured(model, mx.array([toks[p:p+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
                model.mtp_partial_rollback(cache, 0, rows - 1); pos[0] = p + 1
            ts = []
            for _ in range(30):
                p = pos[0]
                t0 = time.perf_counter()
                mx.eval(bg._call_backbone_captured(model, mx.array([toks[p:p+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
                ts.append(1000 * (time.perf_counter() - t0))
                model.mtp_partial_rollback(cache, 0, rows - 1); pos[0] = p + 1
            print(f"  {label:<24} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)

run_sweep("2. K2 High-Occupancy Sweep", k2_variants, (3, 4, 2))
run_sweep("3. K1G Sub-Simdgroup + uint4 Gate/Up Pairing Sweep", k1_variants, (3, 4, 2))
