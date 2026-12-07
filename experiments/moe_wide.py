"""Experimental expert-kernel layouts for Inkling 2 Mini (NOT used live; see NOTES.md).

Tried against the live pair-major kernels in moe.py at real MTP-verify routing
(moe_bench.py). None is faster where it matters (serial visits, 3-row verify blocks):

- fused_experts_w: wide (uint4) weight loads, activations in registers, ALU E2M1 decode,
  optional per-distinct-expert dedup (DEDUP), lanes per row / rows per lane knobs, MEMONLY
  ablation (loads only).
- fused_experts_s: each weight row split over P simdgroups (3 load steps per lane), lean
  8-code dot products, partial sums in threadgroup memory.

All are row-exact (a row's output does not depend on the other rows of the block). They are
not bit-identical to stock/moe.py (different summation order; ~1 BF16 ulp flips).
"""

from __future__ import annotations

import os

import mlx.core as mx

from moe import _TG, _e4m3_table, _prepare, _proj_args  # noqa: F401

# ---- wide-load variants for decode / MTP verify (ROWS <= W_MAX_ROWS) -----------------
# The pair-major kernels issue ~18 loads per 4-byte weight word (8 scalar activation loads,
# repeated for gate and up, 8 threadgroup LUT reads, a scale byte). These load 16 bytes of
# weights per lane per step, keep the 32 matching activations in registers, decode E2M1 with
# ALU (exact: the codes become FP16 values * 2^-14, folded into the scale), and K1 processes
# each distinct expert of the block once for every row routed to it. Per-row arithmetic does
# not depend on the other rows (row-exact for verify); the summation order differs from the
# pair-major kernels (not bit-identical to them).

_W_HEADER = r"""
constant float E4M3W[256] = { """ + _e4m3_table() + r""" };

template <typename T> inline void load32(const device T* p, thread float* o);
template <> inline void load32<bfloat>(const device bfloat* p, thread float* o) {
    const device uint4* q = (const device uint4*)p;
    for (int i = 0; i < 4; ++i) {
        uint4 u = q[i];
        uint uu[4] = {u.x, u.y, u.z, u.w};
        for (int j = 0; j < 4; ++j) {
            o[8 * i + 2 * j] = as_type<float>(uu[j] << 16);
            o[8 * i + 2 * j + 1] = as_type<float>(uu[j] & 0xFFFF0000u);
        }
    }
}
template <> inline void load32<half>(const device half* p, thread float* o) {
    const device uint4* q = (const device uint4*)p;
    for (int i = 0; i < 4; ++i) {
        uint4 u = q[i];
        uint uu[4] = {u.x, u.y, u.z, u.w};
        for (int j = 0; j < 4; ++j) {
            float2 f = float2(as_type<half2>(uu[j]));
            o[8 * i + 2 * j] = f.x;
            o[8 * i + 2 * j + 1] = f.y;
        }
    }
}
// 32 E2M1 codes (low nibble first) -> value * 2^-14 (FP16 bit trick, exact)
inline void dec32_fp4(uint4 q, thread float* v) {
    uint qq[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {          // nibbles j and j+4 share a half2
            uint t = (qq[i] >> (4 * j)) & 0x000F000Fu;
            uint hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
            float2 f = float2(as_type<half2>(hb));
            v[8 * i + j] = f.x;
            v[8 * i + j + 4] = f.y;
        }
    }
}
// 32 unsigned 4-bit codes -> exact floats
inline void dec32_int4(uint4 q, thread float* v) {
    uint qq[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            uint t = ((qq[i] >> (4 * j)) & 0x000F000Fu) | 0x64006400u;   // 1024 + q
            float2 f = float2(as_type<half2>(t)) - 1024.0f;
            v[8 * i + j] = f.x;
            v[8 * i + j + 4] = f.y;
        }
    }
}
template <int ROWS, int K>
inline bool w_owner(const device uint32_t* inds, uint p) {     // first pair routed to inds[p]
    uint e = inds[p];
    for (uint q = 0; q < p; ++q) if (inds[q] == e) return false;
    return true;
}
"""

_K1W_SOURCE = r"""
    // simdgroup = (pair p = row*K + slot, block ib of RB = G*IPL intermediate indices);
    // G = 32/LPR lane groups of LPR lanes; each lane handles IPL intermediate indices, i.e.
    // 2*IPL weight rows (gate, up) at the same columns: 2*IPL uint4 loads in flight per step.
    // With DEDUP only the pair that first routes to an expert works, for every row routed to it.
    threadgroup float lut8[256];
    for (uint j = thread_position_in_threadgroup.x; j < 256; j += TG) lut8[j] = E4M3W[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint G = 32 / LPR;
    constexpr uint RB = G * IPL;
    constexpr uint NB = I / RB;
    constexpr uint NQ = H / 32;                      // uint4 per weight row
    constexpr uint NR = 2 * IPL;                     // weight rows per lane
    uint lane = thread_index_in_simdgroup;
    uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    if (gsg >= ROWS * K * NB) return;
    uint p = gsg / NB, ib = gsg % NB;
    if (DEDUP && !w_owner<ROWS, K>(inds, p)) return;
    uint e = inds[p];
    int slot[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        slot[r] = -1;
        if (DEDUP) {
            for (int k = 0; k < K; ++k) if (inds[r * K + k] == e) slot[r] = k;
        } else if (uint(r) == p / K) {
            slot[r] = p % K;                         // pair-major: only this pair's row
        }
    }
    uint g = lane / LPR, sl = lane % LPR;
    uint i0 = ib * RB + g * IPL;                     // first intermediate index of this lane
    size_t wrow0 = (size_t)e * 2 * I + 2 * i0;       // NR consecutive rows: gate, up, gate, up...
    const device uint4* wq = (const device uint4*)(w + wrow0 * (H / 8));
    float acc[ROWS][NR];
    for (int r = 0; r < ROWS; ++r) for (uint n = 0; n < NR; ++n) acc[r][n] = 0.0f;
    for (uint c = sl; c < NQ; c += LPR) {
        uint4 q[NR];
        float sc0[NR], sc1[NR];
        for (uint n = 0; n < NR; ++n) {
            q[n] = wq[n * NQ + c];
            if (MODE == 0) {
                ushort s2 = ((const device ushort*)(s8 + (wrow0 + n) * (H / 16)))[c];
                sc0[n] = lut8[s2 & 0xFF] * 16384.0f;
                sc1[n] = lut8[s2 >> 8] * 16384.0f;
            } else {
                sc0[n] = float(sb[(wrow0 + n) * (H / 64) + c / 2]);
                sc1[n] = float(bb[(wrow0 + n) * (H / 64) + c / 2]);
            }
        }
        if (MEMONLY) {
            for (uint n = 0; n < NR; ++n) acc[0][n] += as_type<float>((q[n].x ^ q[n].y ^ q[n].z ^ q[n].w) & 0x007FFFFFu) + sc0[n];
            continue;
        }
        for (uint n = 0; n < NR; ++n) {
            float v[32];
            if (MODE == 0) dec32_fp4(q[n], v); else dec32_int4(q[n], v);
            for (int r = 0; r < ROWS; ++r) {
                if (slot[r] < 0) continue;           // uniform across the simdgroup
                float xv[32];
                load32<T>(x + (size_t)r * H + c * 32, xv);
                if (MODE == 0) {
                    float d0 = 0.0f, d1 = 0.0f;
                    for (int t = 0; t < 16; ++t) d0 += xv[t] * v[t];
                    for (int t = 16; t < 32; ++t) d1 += xv[t] * v[t];
                    acc[r][n] += d0 * sc0[n] + d1 * sc1[n];
                } else {
                    float a = 0.0f, sx = 0.0f;
                    for (int t = 0; t < 32; ++t) { a += xv[t] * v[t]; sx += xv[t]; }
                    acc[r][n] += sc0[n] * a + sc1[n] * sx;
                }
            }
        }
    }
    float s = 1.0f;
    if (MODE == 0) s = float(T(gscale[e] * (1.0f / 2688.0f)));     // post_scale cast to T
    float gcap = caps[0], ucap = caps[1];
    for (int r = 0; r < ROWS; ++r) {
        if (slot[r] < 0) continue;
        for (uint m = 0; m < IPL; ++m) {
            float gs_ = acc[r][2 * m], us_ = acc[r][2 * m + 1];
            for (uint off = LPR / 2; off > 0; off /= 2) {
                gs_ += simd_shuffle_xor(gs_, off);
                us_ += simd_shuffle_xor(us_, off);
            }
            if (sl == 0) {
                float gb = float(T(gs_)), ub = float(T(us_));      // gather_qmm output dtype
                if (MODE == 0) { gb = float(T(gb * s)); ub = float(T(ub * s)); }
                float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                act[((size_t)r * K + slot[r]) * I + i0 + m] = T(o);
            }
        }
    }
"""

_K2W_SOURCE = r"""
    // threadgroup = (row r, block of NC output columns); simdgroup = slot k (TG/32 == K);
    // LPC lanes per column group, each lane CPL consecutive columns (CPL uint4 loads in flight).
    // Slot results are summed in slot order.
    constexpr uint NC = (32 / LPC) * CPL;
    threadgroup float lut8[256];
    threadgroup float zt[K][NC];
    for (uint j = thread_position_in_threadgroup.x; j < 256; j += TG) lut8[j] = E4M3W[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NQ = I / 32;
    uint tgi = threadgroup_position_in_grid.x;
    uint r = tgi / (H / NC), cb = tgi % (H / NC);
    uint k = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint jc = lane / LPC, sl = lane % LPC;
    uint rk = r * K + k;
    uint e = inds[rk];
    uint col0 = cb * NC + jc * CPL;
    size_t wrow0 = (size_t)e * H + col0;
    const device uint4* wq = (const device uint4*)(w + wrow0 * (I / 8));
    const device T* a = act + (size_t)rk * I;
    float acc[CPL];
    for (uint n = 0; n < CPL; ++n) acc[n] = 0.0f;
    for (uint c = sl; c < NQ; c += LPC) {
        uint4 q[CPL];
        ushort s2[CPL];
        T sbv[CPL], bbv[CPL];
        for (uint n = 0; n < CPL; ++n) {
            q[n] = wq[n * NQ + c];
            if (MODE == 0) s2[n] = ((const device ushort*)(s8 + (wrow0 + n) * (I / 16)))[c];
            else { sbv[n] = sb[(wrow0 + n) * (I / 64) + c / 2]; bbv[n] = bb[(wrow0 + n) * (I / 64) + c / 2]; }
        }
        if (MEMONLY) {
            for (uint n = 0; n < CPL; ++n) acc[n] += as_type<float>((q[n].x ^ q[n].y ^ q[n].z ^ q[n].w) & 0x007FFFFFu);
            continue;
        }
        float xv[32];
        load32<T>(a + c * 32, xv);
        for (uint n = 0; n < CPL; ++n) {
            float v[32];
            if (MODE == 0) {
                dec32_fp4(q[n], v);
                float d0 = 0.0f, d1 = 0.0f;
                for (int t = 0; t < 16; ++t) d0 += xv[t] * v[t];
                for (int t = 16; t < 32; ++t) d1 += xv[t] * v[t];
                acc[n] += d0 * (lut8[s2[n] & 0xFF] * 16384.0f) + d1 * (lut8[s2[n] >> 8] * 16384.0f);
            } else {
                dec32_int4(q[n], v);
                float aa = 0.0f, sx = 0.0f;
                for (int t = 0; t < 32; ++t) { aa += xv[t] * v[t]; sx += xv[t]; }
                acc[n] += float(sbv[n]) * aa + float(bbv[n]) * sx;
            }
        }
    }
    float coef = rw[rk];
    if (MODE == 0) coef *= gscale[e] * (1.0f / 2688.0f);
    for (uint n = 0; n < CPL; ++n) {
        float z = acc[n];
        for (uint off = LPC / 2; off > 0; off /= 2) z += simd_shuffle_xor(z, off);
        if (sl == 0) zt[k][jc * CPL + n] = float(T(z)) * coef;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = thread_position_in_threadgroup.x;
    if (tid < NC) {
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) total += zt[kk][tid];
        out[(size_t)r * H + cb * NC + tid] = total;
    }
"""

# ---- split variants: short per-lane chains for in-chain latency ----------------------
# In the model the expert kernels run serially (each visit depends on the previous one), so
# a kernel's time is set by its longest per-lane chain of loads, not by throughput. Each weight
# row is split over P simdgroups of a threadgroup (3 load steps per lane for this model), the
# P partial sums are added in a fixed order in threadgroup memory, and the dot products decode
# 8 codes at a time (few registers, high occupancy). Pair-major (no dedup): a row's result does
# not depend on the other rows (row-exact for verify).

_S_HEADER = _W_HEADER + r"""
// 8 codes (one uint32) . 8 activations (one uint4 of bf16/half), E2M1 values * 2^-14
template <typename T> inline float dot8w_fp4(uint32_t w, uint4 xq);
template <typename T> inline float2 dot8w_int4(uint32_t w, uint4 xq);
inline float2 x2(uint u, bfloat) { return float2(as_type<float>(u << 16), as_type<float>(u & 0xFFFF0000u)); }
inline float2 x2(uint u, half) { return float2(as_type<half2>(u)); }
template <typename T> inline float dot8w_fp4(uint32_t w, uint4 xq) {
    uint xx[4] = {xq.x, xq.y, xq.z, xq.w};              // activations 2k, 2k+1 in xx[k]
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {                       // nibbles j and j+4 share a half2
        uint t = (w >> (4 * j)) & 0x000F000Fu;
        uint hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
        float2 f = float2(as_type<half2>(hb));
        float2 xa = x2(xx[j / 2], T());                 // activations j (and j^1)
        float2 xb = x2(xx[2 + j / 2], T());             // activations j+4 (and (j+4)^1)
        acc += ((j & 1) ? xa.y : xa.x) * f.x + ((j & 1) ? xb.y : xb.x) * f.y;
    }
    return acc;
}
template <typename T> inline float2 dot8w_int4(uint32_t w, uint4 xq) {
    uint xx[4] = {xq.x, xq.y, xq.z, xq.w};
    float a = 0.0f, sx = 0.0f;
    for (int j = 0; j < 4; ++j) {
        uint t = ((w >> (4 * j)) & 0x000F000Fu) | 0x64006400u;   // 1024 + q
        float2 f = float2(as_type<half2>(t)) - 1024.0f;
        float2 xa = x2(xx[j / 2], T());
        float2 xb = x2(xx[2 + j / 2], T());
        float x0 = (j & 1) ? xa.y : xa.x, x1 = (j & 1) ? xb.y : xb.x;
        a += x0 * f.x + x1 * f.y;
        sx += x0 + x1;
    }
    return float2(a, sx);
}
"""

_K1S_SOURCE = r"""
    // threadgroup = (pair p, block of RB = 2*S intermediate indices); simdgroup = (part, sub);
    // sub covers 2 indices = 4 weight rows (gate, up, gate, up), 8 lanes per row; part covers
    // NQ/P uint4 of each row. Partial sums meet in threadgroup memory (part order).
    constexpr uint S = (TG / 32) / P;                // sub-blocks per threadgroup
    constexpr uint RB = 2 * S;
    constexpr uint NB = I / RB;
    constexpr uint NQ = H / 32;
    constexpr uint QP = NQ / P;                      // uint4 per row per part
    threadgroup float lut8[256];
    threadgroup float part_sum[P][4 * S];
    for (uint j = thread_position_in_threadgroup.x; j < 256; j += TG) lut8[j] = E4M3W[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tgi = threadgroup_position_in_grid.x;
    uint p = tgi / NB, ib = tgi % NB;
    uint r = p / K;
    uint e = inds[p];
    uint sgi = simdgroup_index_in_threadgroup;
    uint part = sgi / S, sub = sgi % S;
    uint lane = thread_index_in_simdgroup;
    uint j = lane / 8, sl = lane % 8;
    uint rloc = sub * 4 + j;                         // row within the threadgroup's 4*S rows
    size_t wrow = (size_t)e * 2 * I + 2 * ib * RB + rloc;
    const device uint32_t* wr = w + wrow * (H / 8);
    const device T* xr = x + (size_t)r * H;
    float acc = 0.0f;
    for (uint c = part * QP + sl; c < (part + 1) * QP; c += 8) {
        uint4 q = ((const device uint4*)wr)[c];
        const device uint4* xq = (const device uint4*)(xr + c * 32);
        if (MODE == 0) {
            ushort s2 = ((const device ushort*)(s8 + wrow * (H / 16)))[c];
            float d0 = dot8w_fp4<T>(q.x, xq[0]) + dot8w_fp4<T>(q.y, xq[1]);
            float d1 = dot8w_fp4<T>(q.z, xq[2]) + dot8w_fp4<T>(q.w, xq[3]);
            acc += d0 * (lut8[s2 & 0xFF] * 16384.0f) + d1 * (lut8[s2 >> 8] * 16384.0f);
        } else {
            float2 d = dot8w_int4<T>(q.x, xq[0]) + dot8w_int4<T>(q.y, xq[1])
                     + dot8w_int4<T>(q.z, xq[2]) + dot8w_int4<T>(q.w, xq[3]);
            acc += float(sb[wrow * (H / 64) + c / 2]) * d.x + float(bb[wrow * (H / 64) + c / 2]) * d.y;
        }
    }
    for (uint off = 4; off > 0; off /= 2) acc += simd_shuffle_xor(acc, off);
    if (sl == 0) part_sum[part][rloc] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = thread_position_in_threadgroup.x;
    if (tid < RB) {
        float gs_ = 0.0f, us_ = 0.0f;
        for (uint pp = 0; pp < P; ++pp) { gs_ += part_sum[pp][2 * tid]; us_ += part_sum[pp][2 * tid + 1]; }
        float gb = float(T(gs_)), ub = float(T(us_));            // gather_qmm output dtype
        if (MODE == 0) {
            float s = float(T(gscale[e] * (1.0f / 2688.0f)));     // post_scale cast to T
            gb = float(T(gb * s)); ub = float(T(ub * s));
        }
        float gcap = caps[0], ucap = caps[1];
        float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
        act[(size_t)p * I + ib * RB + tid] = T(o);
    }
"""

_K2S_SOURCE = r"""
    // threadgroup = (row r, block of 8 output columns); simdgroup = (slot k, part);
    // 4 lanes per column, part covers NQ/P uint4 of each weight row. Parts then slots are
    // summed in fixed order.
    constexpr uint NQ = I / 32;
    constexpr uint QP = NQ / P;
    threadgroup float lut8[256];
    threadgroup float zt[K][P][8];
    for (uint j = thread_position_in_threadgroup.x; j < 256; j += TG) lut8[j] = E4M3W[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tgi = threadgroup_position_in_grid.x;
    uint r = tgi / (H / 8), cb = tgi % (H / 8);
    uint sgi = simdgroup_index_in_threadgroup;
    uint k = sgi / P, part = sgi % P;
    uint lane = thread_index_in_simdgroup;
    uint jc = lane / 4, sl = lane % 4;
    uint rk = r * K + k;
    uint e = inds[rk];
    size_t wrow = (size_t)e * H + cb * 8 + jc;
    const device uint32_t* wr = w + wrow * (I / 8);
    const device T* a = act + (size_t)rk * I;
    float acc = 0.0f;
    for (uint c = part * QP + sl; c < (part + 1) * QP; c += 4) {
        uint4 q = ((const device uint4*)wr)[c];
        const device uint4* aq = (const device uint4*)(a + c * 32);
        if (MODE == 0) {
            ushort s2 = ((const device ushort*)(s8 + wrow * (I / 16)))[c];
            float d0 = dot8w_fp4<T>(q.x, aq[0]) + dot8w_fp4<T>(q.y, aq[1]);
            float d1 = dot8w_fp4<T>(q.z, aq[2]) + dot8w_fp4<T>(q.w, aq[3]);
            acc += d0 * (lut8[s2 & 0xFF] * 16384.0f) + d1 * (lut8[s2 >> 8] * 16384.0f);
        } else {
            float2 d = dot8w_int4<T>(q.x, aq[0]) + dot8w_int4<T>(q.y, aq[1])
                     + dot8w_int4<T>(q.z, aq[2]) + dot8w_int4<T>(q.w, aq[3]);
            acc += float(sb[wrow * (I / 64) + c / 2]) * d.x + float(bb[wrow * (I / 64) + c / 2]) * d.y;
        }
    }
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0) zt[k][part][jc] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = thread_position_in_threadgroup.x;
    if (tid < 8) {
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) {
            float z = 0.0f;
            for (uint pp = 0; pp < P; ++pp) z += zt[kk][pp][tid];
            uint rkk = r * K + kk;
            float coef = rw[rkk];
            if (MODE == 0) coef *= gscale[inds[rkk]] * (1.0f / 2688.0f);
            total += float(T(z)) * coef;
        }
        out[(size_t)r * H + cb * 8 + tid] = total;
    }
"""

_k1s = mx.fast.metal_kernel(
    name="inkling_moe_split_w13_swiglu",
    input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
    output_names=["act"],
    source=_K1S_SOURCE,
    header=_S_HEADER,
)
_k2s = mx.fast.metal_kernel(
    name="inkling_moe_split_w2_sum",
    input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw"],
    output_names=["out"],
    source=_K2S_SOURCE,
    header=_S_HEADER,
)


def fused_experts_s(experts, x, inds, weights, stage=None, p1=3, tg1=768, p2=3):
    """Split K1/K2 (rows <= W_MAX_ROWS, top-k == 8); same contract as fused_experts."""
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    weights = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    dummies, caps = _prepare(experts)
    mode1, s8, sb, bb, gs = _proj_args(experts.w13, dtype, dummies)
    rb = 2 * ((tg1 // 32) // p1)
    act = _k1s(
        inputs=[x, inds, experts.w13.weight, s8, sb, bb, gs, caps],
        template=[("T", dtype), ("H", h), ("I", i), ("K", k), ("TG", tg1), ("P", p1), ("MODE", mode1)],
        grid=(rows * k * (i // rb) * tg1, 1, 1),
        threadgroup=(tg1, 1, 1),
        output_shapes=[(rows, k, i)],
        output_dtypes=[dtype],
    )[0]
    if stage == "k1":
        return act
    mode2, s8, sb, bb, gs = _proj_args(experts.w2, dtype, dummies)
    tg2 = 32 * k * p2
    return _k2s(
        inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, weights],
        template=[("T", dtype), ("H", h), ("I", i), ("K", k), ("TG", tg2), ("P", p2), ("MODE", mode2)],
        grid=(rows * (h // 8) * tg2, 1, 1),
        threadgroup=(tg2, 1, 1),
        output_shapes=[(rows, h)],
        output_dtypes=[mx.float32],
    )[0]


W = int(os.environ.get("INKLING_MOE_W", "1"))
W_MAX_ROWS = 4
W_LPR = int(os.environ.get("INKLING_MOE_LPR", "8"))     # K1 lanes per weight row
W_IPL = int(os.environ.get("INKLING_MOE_IPL", "1"))     # K1 intermediate indices per lane (2*IPL rows)
W_LPC = int(os.environ.get("INKLING_MOE_LPC", "4"))     # K2 lanes per output column
W_CPL = int(os.environ.get("INKLING_MOE_CPL", "1"))     # K2 columns per lane
W_DEDUP = int(os.environ.get("INKLING_MOE_DEDUP", "1"))  # K1: one simdgroup per distinct expert

_k1w = mx.fast.metal_kernel(
    name="inkling_moe_wide_w13_swiglu",
    input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
    output_names=["act"],
    source=_K1W_SOURCE,
    header=_W_HEADER,
)
_k2w = mx.fast.metal_kernel(
    name="inkling_moe_wide_w2_sum",
    input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw"],
    output_names=["out"],
    source=_K2W_SOURCE,
    header=_W_HEADER,
)

def w_supported(experts, x, k) -> bool:
    h = x.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    return (W and x.shape[0] <= W_MAX_ROWS and k * 32 == _TG and h % 256 == 0 and i % 128 == 0 and (h // 32) % W_LPR == 0 and (i // 32) % W_LPC == 0
            and i % ((32 // W_LPR) * W_IPL) == 0 and h % ((32 // W_LPC) * W_CPL) == 0
            and h % 64 == 0 and i % 64 == 0)


def fused_experts_w(experts, x, inds, weights, stage=None, lpr=None, ipl=None, lpc=None, cpl=None,
                    dedup=None, memonly=0):
    """Wide-load K1/K2 (rows <= W_MAX_ROWS, top-k == 8); same contract as fused_experts."""
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    weights = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    lpr, ipl, lpc, cpl = lpr or W_LPR, ipl or W_IPL, lpc or W_LPC, cpl or W_CPL
    dedup = W_DEDUP if dedup is None else dedup
    dummies, caps = _prepare(experts)
    tmpl = [("T", dtype), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", _TG), ("MEMONLY", bool(memonly))]
    mode1, s8, sb, bb, gs = _proj_args(experts.w13, dtype, dummies)
    sg = rows * k * (i // ((32 // lpr) * ipl))
    act = _k1w(
        inputs=[x, inds, experts.w13.weight, s8, sb, bb, gs, caps],
        template=tmpl + [("MODE", mode1), ("LPR", lpr), ("IPL", ipl), ("DEDUP", bool(dedup))],
        grid=(-(-sg * 32 // _TG) * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(rows, k, i)],
        output_dtypes=[dtype],
    )[0]
    if stage == "k1":
        return act
    mode2, s8, sb, bb, gs = _proj_args(experts.w2, dtype, dummies)
    return _k2w(
        inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, weights],
        template=tmpl + [("MODE", mode2), ("LPC", lpc), ("CPL", cpl)],
        grid=(rows * (h // ((32 // lpc) * cpl)) * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(rows, h)],
        output_dtypes=[mx.float32],
    )[0]


