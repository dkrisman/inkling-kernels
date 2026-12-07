"""Fused routed-expert kernels for Inkling 2 decode and speculative verify rows.

Replaces the expert part of ``Inkling2MoE.__call__`` for up to 16 rows (routing
stays stock). Stock per layer visit: gather_qmm(w13), global-scale gather and
cast, strided gate/up slices, compiled softcapped SwiGLU, gather_qmm(w2),
second scale gather, casts, multiply and sum: ~13 dispatches. Here it is two:

  K1  act[r, k, i] = bf16(swiglu(bf16(bf16(x . W13[e][2i]) * s13[e]),
                                 bf16(bf16(x . W13[e][2i+1]) * s13[e])))
  K2  z[r, o]      = sum_k  float(bf16(act[r, k] . W2[e][o])) * w[r, k] * s2[e]

following the stock rounding points exactly (the gather_qmm outputs are BF16,
the NVFP4 tensor scale multiplies in BF16, SwiGLU runs in FP32). Weights are
decoded in-kernel: NVFP4 (E2M1 codes, low nibble first, E4M3 scale per 16,
per-expert global scale applied after) or affine 4-bit with group 64.
"""

from __future__ import annotations

import struct

import mlx.core as mx
import numpy as np

import os
_TG = int(__import__("os").environ.get("INKLING_MOE_TG", "256"))   # threads per threadgroup (K1, K2)
V1 = int(os.environ.get('INKLING_MOE_V1', '1'))
FP4_FAST = int(os.environ.get('INKLING_MOE_FAST', '0'))
V2 = int(os.environ.get('INKLING_MOE_V2', '1'))
_NVFP4_DEN = 448.0 * 6.0
MAX_ROWS = int(os.environ.get("INKLING_MOE_ROWS", "16"))   # moe-only blocks (postmix off); rows above go to oMLX
# optional callables applied to K1's activations / K2's output (prefetch.py)
DD = os.environ.get("INKLING_MOE_DD", "0")   # wide blocks: dedup expert kernels (moe_dd.py)
K1_HOOK = None
K2_HOOK = None


def _e4m3_table() -> str:
    vals = []
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0xF and m == 7:
            v = 0.0  # NaN code; never produced by the quantizer
        elif e == 0:
            v = s * (m / 8.0) * 2.0 ** -6
        else:
            v = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
        vals.append(f"{float(v)!r}f")
    return ", ".join(vals)


K1_PROBE = int(os.environ.get("INKLING_MOE_K1_PROBE", "0"))
_HEADER = f"""
#define FP4_FAST {FP4_FAST}
constant float E4M3[256] = {{ {_e4m3_table()} }};
constant float E2M1[16] = {{ 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                             -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f }};

// dot of 8 activations with 8 packed 4-bit codes (low nibble first).
// FAST: E2M1 -> FP16 bits ((mag << 9) | (sign << 12)) is the value * 2^-14 exactly (normals and
// the 0.5 subnormal), two codes per half2; the caller folds 2^14 into the group scale.
// Nibble pairs (j, j+4) share a half2. Otherwise a threadgroup LUT.
template <typename T>
inline float dot8_fp4(const device T* x, uint32_t w, threadgroup const float* lut2) {{
#if FP4_FAST
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) {{
        uint32_t t = (w >> (4 * j)) & 0x000F000Fu;
        uint32_t hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
        float2 v = float2(as_type<half2>(hb));
        acc += float(x[j]) * v.x + float(x[j + 4]) * v.y;
    }}
    return acc * 16384.0f;
#else
    float acc = 0.0f;
    for (int j = 0; j < 8; ++j) acc += float(x[j]) * lut2[(w >> (4 * j)) & 0xF];
    return acc;
#endif
}}
// The same dot from an 8-bit copy of the codes (INKLING_MOE_K2E_W8): bytes hold 2 * E2M1 exactly,
// values 0-3 in w.x, 4-7 in w.y; summed in dot8_fp4's (j, j+4) order and scaled by a power of
// two, so the result is bit-identical to dot8_fp4 (FAST).
template <typename T>
inline float dot8_i8(const device T* x, uint2 w) {{
    const char4 a = as_type<char4>(w.x), b = as_type<char4>(w.y);
    float acc = 0.0f;
    for (int j = 0; j < 4; ++j) acc += float(x[j]) * float(a[j]) + float(x[j + 4]) * float(b[j]);
    return acc * 0.5f;
}}
template <typename T>
inline float2 dot8_int4(const device T* x, uint32_t w) {{   // (sum x*q, sum x)
#if FP4_FAST
    float a = 0.0f, s = 0.0f;
    for (int j = 0; j < 4; ++j) {{
        uint32_t t = ((w >> (4 * j)) & 0x000F000Fu) | 0x64006400u;   // 1024 + q, exactly
        float2 v = float2(as_type<half2>(t)) - 1024.0f;
        float x0 = float(x[j]), x1 = float(x[j + 4]);
        a += x0 * v.x + x1 * v.y;
        s += x0 + x1;
    }}
    return float2(a, s);
#else
    float a = 0.0f, s = 0.0f;
    for (int j = 0; j < 8; ++j) {{ float xv = float(x[j]); a += xv * float((w >> (4 * j)) & 0xF); s += xv; }}
    return float2(a, s);
#endif
}}

// one output row of a [*, IN] projection: W row of IN/8 uint32, MODE 0 = nvfp4 (g16), 1 = affine (g64).
// VEC uint32 per lane per load (vector loads; activations stay in device memory / L1).
// Cost probes for K1 (INKLING_MOE_K1_PROBE bits; values unchanged): 1 a second FP4 decode per word,
// 2 eight more activation loads per word, 4 the multiply-adds twice, 8 the probe path alone.
#define K1_PROBE {K1_PROBE}
template <typename T>
inline float row_dot_probe(const device T* x, const device uint32_t* w, const device uint8_t* s8, uint nw,
                           uint lane, threadgroup const float* lut8, thread float& dz) {{
    float acc = 0.0f;
    for (uint v = lane; v < nw; v += 32) {{
        const uint32_t wv = w[v];
        const device T* xp = x + v * 8;
        float a = 0.0f;
        for (int j = 0; j < 4; ++j) {{
            uint32_t t = (wv >> (4 * j)) & 0x000F000Fu;
            uint32_t hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
            float2 vv = float2(as_type<half2>(hb));
            a += float(xp[j]) * vv.x + float(xp[j + 4]) * vv.y;
#if (K1_PROBE & 4)
            dz += float(xp[j]) * vv.y + float(xp[j + 4]) * vv.x;
#endif
        }}
#if (K1_PROBE & 1)
        {{
            const uint32_t w2 = (wv >> 1) | (wv << 31);
            for (int j = 0; j < 4; ++j) {{
                uint32_t t = (w2 >> (4 * j)) & 0x000F000Fu;
                uint32_t hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
                float2 vv = float2(as_type<half2>(hb));
                dz += vv.x + vv.y;
            }}
        }}
#endif
#if (K1_PROBE & 2)
        {{
            const device T* x2 = x + ((v * 8 + nw * 4) % (nw * 8));
            for (int j = 0; j < 8; ++j) dz += float(x2[j]);
        }}
#endif
#if (K1_PROBE & 16)
        dz += lut8[s8[(v / 2 + nw / 4) % (nw / 2)]];          // a second scale lookup (device byte + LUT)
#endif
#if (K1_PROBE & 64)
        {{ const uint32_t w3 = w[(v + 32) % nw]; dz += float(w3 & 1u); }}   // a second weight-word load (next step's word)
#endif
        acc += (a * 16384.0f) * lut8[s8[v / 2]];
    }}
#if (K1_PROBE & 128)
    dz += simd_sum(acc * 0.5f);                                // a second simd_sum
#endif
    return simd_sum(acc);
}}

template <int VEC> struct wvec;
template <> struct wvec<1> {{ typedef uint32_t type; }};
template <> struct wvec<2> {{ typedef uint2 type; }};
template <> struct wvec<4> {{ typedef uint4 type; }};
template <int VEC> inline uint32_t wget(typename wvec<VEC>::type v, int u) {{ return v[u]; }}
template <> inline uint32_t wget<1>(uint32_t v, int u) {{ return v; }}

template <int MODE, int IN, typename T, int VEC = 1>
inline float row_dot(const device T* x, const device uint32_t* w,
                     const device uint8_t* s8, const device T* sb, const device T* bb, uint lane,
                     threadgroup const float* lut2, threadgroup const float* lut8) {{
    typedef typename wvec<VEC>::type V;
    float acc = 0.0f;
    for (uint v = lane; v < IN / (8 * VEC); v += 32) {{
        V q = ((const device V*)w)[v];
        for (int u = 0; u < VEC; ++u) {{
            uint idx = v * VEC + u;
            uint32_t wv = wget<VEC>(q, u);
            const device T* xp = x + idx * 8;
            if (MODE == 0) {{
                acc += dot8_fp4(xp, wv, lut2) * lut8[s8[idx / 2]];
            }} else {{
                float2 d = dot8_int4(xp, wv);
                uint g = idx / 8;
                acc += float(sb[g]) * d.x + float(bb[g]) * d.y;
            }}
        }}
    }}
    return simd_sum(acc);
}}
"""

_K1_SOURCE = """
#define K1_PAIR @K1PAIR@
    // one simdgroup per (row, slot, i); grid = ROWS*K*I simdgroups
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    {
        uint t = thread_position_in_threadgroup.x;
        for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
        if (t < 16) lut2[t] = E2M1[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = thread_index_in_simdgroup;
    uint gsg = (threadgroup_position_in_grid.x * (TG / 32)) + simdgroup_index_in_threadgroup;
    if (gsg >= ROWS * K * I) return;
    uint i = gsg % I;
    uint rk = gsg / I;               // row * K + slot
    uint r = rk / K;
    uint e = inds[rk];
    const device T* xr = x + (size_t)r * H;
    size_t rg = ((size_t)e * 2 * I + 2 * i);      // gate row; up row = rg + 1
    const device uint32_t* wg = w + rg * (H / 8);
    const device uint32_t* wu = wg + H / 8;
    float g, u;
#if K1_PAIR
    // gate and up dots interleaved; each per-lane sum keeps row_dot's order (same results)
    {
        float cg = 0.0f, cu = 0.0f;
        for (uint v = lane; v < H / 8; v += 32) {
            const uint32_t qg = wg[v], qu = wu[v];
            const device T* xp = xr + v * 8;
            if (MODE == 0) {
                cg += dot8_fp4(xp, qg, lut2) * lut8[s8[rg * (H / 16) + v / 2]];
                cu += dot8_fp4(xp, qu, lut2) * lut8[s8[(rg + 1) * (H / 16) + v / 2]];
            } else {
                const uint gi = v / 8;
                const float2 dg = dot8_int4(xp, qg), du = dot8_int4(xp, qu);
                cg += float(sb[rg * (H / 64) + gi]) * dg.x + float(bb[rg * (H / 64) + gi]) * dg.y;
                cu += float(sb[(rg + 1) * (H / 64) + gi]) * du.x + float(bb[(rg + 1) * (H / 64) + gi]) * du.y;
            }
        }
        g = simd_sum(cg);
        u = simd_sum(cu);
    }
#else
#if K1_PROBE
    {
        float dz = 0.0f;
        g = row_dot_probe<T>(xr, wg, s8 + rg * (H / 16), H / 8, lane, lut8, dz);
        u = row_dot_probe<T>(xr, wu, s8 + (rg + 1) * (H / 16), H / 8, lane, lut8, dz);
#if (K1_PROBE & 32)
        if (lane == 0) {   // the SwiGLU epilogue a second time (gate and up swapped)
            float gb = float(T(u)), ub = float(T(g));
            float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
            dz += metal::precise::tanh(gb / caps[0]) * caps[0] * sig * (metal::precise::tanh(ub / caps[1]) * caps[1]);
        }
#endif
        dz = simd_sum(dz);
        if (lane == 0 && dz == 123456.0f) act[0] = T(0);
    }
#else
    if (MODE == 0) {
        g = row_dot<0, H, T, V1>(xr, wg, s8 + rg * (H / 16), xr, xr, lane, lut2, lut8);
        u = row_dot<0, H, T, V1>(xr, wu, s8 + (rg + 1) * (H / 16), xr, xr, lane, lut2, lut8);
    } else {
        g = row_dot<1, H, T, V1>(xr, wg, s8, sb + rg * (H / 64), bb + rg * (H / 64), lane, lut2, lut8);
        u = row_dot<1, H, T, V1>(xr, wu, s8, sb + (rg + 1) * (H / 64), bb + (rg + 1) * (H / 64), lane, lut2, lut8);
    }
#endif
#endif
    if (lane == 0) {
        float gb = float(T(g)), ub = float(T(u));          // gather_qmm output dtype
        if (MODE == 0) {
            float s = float(T(gscale[e] * (1.0f / 2688.0f)));  // post_scale cast to T
            gb = float(T(gb * s)); ub = float(T(ub * s));
        }
        float gcap = caps[0], ucap = caps[1];
        float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
        act[(size_t)rk * I + i] = T(o);
    }
"""

# K1N (INKLING_MOE_K1N=UPS): K1 without the scale LUT and its threadgroup barrier. NVFP4 scale bytes
# with sign 0 and exponent >= 1 (checked per model in _prepare) decode as FP16 bits (b << 7) + 0x2000,
# the same values as the E4M3 table. A simdgroup walks UPS units of one (row, slot); lane k keeps unit
# k's two sums and the SwiGLU tail runs once across the lanes instead of once per simdgroup with one
# lane active. Gate and up words load together. Per-lane sums keep K1's order: bit-identical.
_K1N_SOURCE = """
    constexpr uint TOTAL = ROWS * K * I;
    threadgroup float lut2[16];          // unused (FP4_FAST); dot8_fp4's signature
    const uint lane = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    const uint unit0 = gsg * UPS;
    if (unit0 >= TOTAL) return;
    const uint rk = unit0 / I;
    const uint e = inds[rk];
    const device T* xr = x + (size_t)(rk / K) * H;
    float gk = 0.0f, uk = 0.0f;
    for (uint k = 0; k < UPS; ++k) {
        const uint i = (unit0 + k) % I;
        const size_t rg = (size_t)e * 2 * I + 2 * i;
        const device uint32_t* wg = w + rg * (H / 8);
        const device uint32_t* wu = wg + H / 8;
        const device uint8_t* sg8 = s8 + rg * (H / 16);
        const device uint8_t* su8 = sg8 + H / 16;
        float cg = 0.0f, cu = 0.0f;
        for (uint v = lane; v < H / 8; v += 32) {
            const uint32_t qg = wg[v], qu = wu[v];
            const device T* xp = xr + v * 8;
            if (MODE == 0) {
                const float sgv = float(as_type<half>(ushort((uint(sg8[v / 2]) << 7) + 0x2000u)));
                const float suv = float(as_type<half>(ushort((uint(su8[v / 2]) << 7) + 0x2000u)));
                cg += dot8_fp4(xp, qg, lut2) * sgv;
                cu += dot8_fp4(xp, qu, lut2) * suv;
            } else {            // affine 4-bit, group 64: K1's statements, no table at all
                const size_t gi = rg * (H / 64) + v / 8;
                const float2 dg = dot8_int4(xp, qg), du = dot8_int4(xp, qu);
                cg += float(sb[gi]) * dg.x + float(bb[gi]) * dg.y;
                cu += float(sb[gi + H / 64]) * du.x + float(bb[gi + H / 64]) * du.y;
            }
        }
        const float g = simd_sum(cg), u = simd_sum(cu);
        if (lane == k) { gk = g; uk = u; }
    }
    if (lane < UPS && unit0 + lane < TOTAL) {
        float gb = float(T(gk)), ub = float(T(uk));          // gather_qmm output dtype
        if (MODE == 0) {
            float s = float(T(gscale[e] * (1.0f / 2688.0f)));  // post_scale cast to T
            gb = float(T(gb * s)); ub = float(T(ub * s));
        }
        float gcap = caps[0], ucap = caps[1];
        float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
        act[unit0 + lane] = T(o);
    }
"""
K1N = int(os.environ.get("INKLING_MOE_K1N", "0"))            # units per simdgroup (0: K1)
K1N_TG = int(os.environ.get("INKLING_MOE_K1N_TG", "256"))

# K1G (INKLING_MOE_K1G=N: blocks of N..4 rows): K1N with each expert's words decoded once for all the
# rows routed to it. No plan kernel and no prologue: every simdgroup finds its expert's group itself
# (lane l loads inds[l]; an expert is in a row's top-k at most once, so one simd_min per row gives
# that row's slot), and only the group's first (row, slot) works; the others leave. The decoded
# codes stay packed as FP16 pairs in 4 + 4 registers and are converted at use, so the footprint
# stays small. Per-row, per-lane sums keep K1's statements and order: bit-identical.
_K1G_SOURCE = """
    constexpr uint TOTAL = ROWS * K * I;
    constexpr uint S = ROWS * K;
    constexpr uint NONE = 0xFFFFu;
    const uint lane = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    if (gsg >= TOTAL) return;
    const uint i = gsg % I;
    const uint rk = gsg / I;
    const uint e = inds[rk];
    const bool hit = lane < S && inds[min(lane, S - 1)] == e;
    uint slot[ROWS];
    uint leader = NONE;
    for (uint q = 0; q < ROWS; ++q) {
        slot[q] = simd_min((hit && lane / K == q) ? lane : NONE);
        leader = min(leader, slot[q]);
    }
    if (leader != rk) return;
    const size_t rg = (size_t)e * 2 * I + 2 * i;
    const device uint32_t* wg = w + rg * (H / 8);
    const device uint32_t* wu = wg + H / 8;
    const device uint8_t* sg8 = s8 + rg * (H / 16);
    const device uint8_t* su8 = sg8 + H / 16;
    float cg[ROWS], cu[ROWS];
    for (uint q = 0; q < ROWS; ++q) { cg[q] = 0.0f; cu[q] = 0.0f; }
    float dz = 0.0f;
    for (uint v = lane; v < H / 8; v += 32) {
        const uint32_t qg = wg[v], qu = wu[v];
        float sgv, suv, bgv = 0.0f, buv = 0.0f;
        if (MODE == 0) {
            sgv = float(as_type<half>(ushort((uint(sg8[v / 2]) << 7) + 0x2000u)));
            suv = float(as_type<half>(ushort((uint(su8[v / 2]) << 7) + 0x2000u)));
#if K1G_PROBE
            dz += float(as_type<half>(ushort((uint(sg8[(v / 2 + 7) % (H / 16)]) << 7) + 0x2000u)))
                + float(as_type<half>(ushort((uint(su8[(v / 2 + 7) % (H / 16)]) << 7) + 0x2000u)));
#endif
        } else {
            const size_t gi = rg * (H / 64) + v / 8;
            sgv = float(sb[gi]); bgv = float(bb[gi]);
            suv = float(sb[gi + H / 64]); buv = float(bb[gi + H / 64]);
        }
        uint32_t hg[4], hu[4];
        for (int j = 0; j < 4; ++j) {
            const uint32_t tg = (qg >> (4 * j)) & 0x000F000Fu, tu = (qu >> (4 * j)) & 0x000F000Fu;
            if (MODE == 0) {
                hg[j] = ((tg & 0x00070007u) << 9) | ((tg & 0x00080008u) << 12);
                hu[j] = ((tu & 0x00070007u) << 9) | ((tu & 0x00080008u) << 12);
            } else {            // 1024 + q as FP16, exactly (dot8_int4)
                hg[j] = tg | 0x64006400u;
                hu[j] = tu | 0x64006400u;
            }
        }
        for (uint q = 0; q < ROWS; ++q) {
            if (slot[q] != NONE) {
                const device T* xp = x + (size_t)q * H + v * 8;
                float ag = 0.0f, au = 0.0f, sx = 0.0f;
                for (int j = 0; j < 4; ++j) {
                    const float xa = float(xp[j]), xb = float(xp[j + 4]);
                    float2 vg = float2(as_type<half2>(hg[j])), vu = float2(as_type<half2>(hu[j]));
                    if (MODE != 0) { vg = vg - 1024.0f; vu = vu - 1024.0f; }
                    ag += xa * vg.x + xb * vg.y;
                    au += xa * vu.x + xb * vu.y;
                    sx += xa + xb;
                }
                if (MODE == 0) {
                    cg[q] += (ag * 16384.0f) * sgv;
                    cu[q] += (au * 16384.0f) * suv;
                } else {
                    cg[q] += sgv * ag + bgv * sx;
                    cu[q] += suv * au + buv * sx;
                }
            }
        }
    }
#if K1G_PROBE
    dz = simd_sum(dz);
    if (lane == 0 && dz == 123456.0f) act[0] = T(0);
#endif
    float gk = 0.0f, uk = 0.0f;
    uint sk = NONE;
    for (uint q = 0; q < ROWS; ++q) {
        if (slot[q] != NONE) {
            const float g = simd_sum(cg[q]), u = simd_sum(cu[q]);
            if (lane == q) { gk = g; uk = u; sk = slot[q]; }
        }
    }
    if (sk != NONE) {
        float gb = float(T(gk)), ub = float(T(uk));          // gather_qmm output dtype
        if (MODE == 0) {
            float s = float(T(gscale[e] * (1.0f / 2688.0f)));  // post_scale cast to T
            gb = float(T(gb * s)); ub = float(T(ub * s));
        }
        float gcap = caps[0], ucap = caps[1];
        float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
        act[(size_t)sk * I + i] = T(o);
    }
"""
K1G = int(os.environ.get("INKLING_MOE_K1G", "0"))            # smallest block on K1G (0: off)
K1_AFFINE = os.environ.get("INKLING_MOE_K1_AFFINE", "1") != "0"   # K1N / K1G on affine 4-bit experts too

_K1R_SOURCE = """
    // one simdgroup per (row, slot, i); grid = ROWS*K*I simdgroups
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    {
        uint t = thread_position_in_threadgroup.x;
        for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
        if (t < 16) lut2[t] = E2M1[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    uint gsg = (threadgroup_position_in_grid.x * (TG / 32)) + sgi;
    uint rk0 = (threadgroup_position_in_grid.x * (TG / 32)) / I;   // (row, slot) of this threadgroup
    uint r = rk0 / K;
    threadgroup uint tg_inds[K];
    if (sgi == 0) {
        constexpr uint PER = E / 32;
        float sc[PER];
        float key[PER];
        for (uint j = 0; j < PER; ++j) {
            uint ee = lane + 32 * j;
            float s = 1.0f / (1.0f + metal::exp(-logits[r * E + ee]));
            sc[j] = s;
            key[j] = s + bias[ee];
        }
        float picked[K];
        uint chosen[K];
        float total = 0.0f;
        for (uint k = 0; k < K; ++k) {
            float best = -INFINITY;
            uint bj = 0;
            for (uint j = 0; j < PER; ++j) {
                if (key[j] > best) { best = key[j]; bj = j; }
            }
            float top = simd_max(best);
            uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
            uint win = simd_min(mine);
            float s = (lane == win % 32) ? sc[win / 32] : 0.0f;
            s = simd_sum(s);
            if (lane == win % 32) key[win / 32] = -INFINITY;
            picked[k] = s;
            chosen[k] = win;
            total += s;
        }
        if (lane == 0) {
            for (uint k = 0; k < K; ++k) tg_inds[k] = chosen[k];
            if (rk0 % K == 0 && (threadgroup_position_in_grid.x * (TG / 32)) % I == 0) {
                // the first threadgroup of each row publishes the routing for K2
                float norm = consts[0] / (total + 1e-20f);
                for (uint k = 0; k < K; ++k) {
                    inds_out[r * K + k] = chosen[k];
                    w_out[r * K + k] = picked[k] * norm;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gsg >= ROWS * K * I) return;
    uint i = gsg % I;
    uint rk = gsg / I;               // row * K + slot
    uint e = tg_inds[rk % K];
    const device T* xr = x + (size_t)r * H;
    size_t rg = ((size_t)e * 2 * I + 2 * i);      // gate row; up row = rg + 1
    const device uint32_t* wg = w + rg * (H / 8);
    const device uint32_t* wu = wg + H / 8;
    float g, u;
    if (MODE == 0) {
        g = row_dot<0, H, T, V1>(xr, wg, s8 + rg * (H / 16), xr, xr, lane, lut2, lut8);
        u = row_dot<0, H, T, V1>(xr, wu, s8 + (rg + 1) * (H / 16), xr, xr, lane, lut2, lut8);
    } else {
        g = row_dot<1, H, T, V1>(xr, wg, s8, sb + rg * (H / 64), bb + rg * (H / 64), lane, lut2, lut8);
        u = row_dot<1, H, T, V1>(xr, wu, s8, sb + (rg + 1) * (H / 64), bb + (rg + 1) * (H / 64), lane, lut2, lut8);
    }
    if (lane == 0) {
        float gb = float(T(g)), ub = float(T(u));          // gather_qmm output dtype
        if (MODE == 0) {
            float s = float(T(gscale[e] * (1.0f / 2688.0f)));  // post_scale cast to T
            gb = float(T(gb * s)); ub = float(T(ub * s));
        }
        float gcap = caps[0], ucap = caps[1];
        float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
        act[(size_t)rk * I + i] = T(o);
    }
"""

_K2_SOURCE = """
    // one simdgroup per (row, o); grid = ROWS*H simdgroups
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    {
        uint t = thread_position_in_threadgroup.x;
        for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
        if (t < 16) lut2[t] = E2M1[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = thread_index_in_simdgroup;
    uint gsg = (threadgroup_position_in_grid.x * (TG / 32)) + simdgroup_index_in_threadgroup;
    if (gsg >= ROWS * H) return;
    uint o = gsg % H;
    uint r = gsg / H;
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        uint rk = r * K + k;
        uint e = inds[rk];
        const device T* a = act + (size_t)rk * I;
        size_t row = (size_t)e * H + o;
        float z;
        if (MODE == 0) {
            z = row_dot<0, I, T, V2>(a, w + row * (I / 8), s8 + row * (I / 16), a, a, lane, lut2, lut8);
        } else {
            z = row_dot<1, I, T, V2>(a, w + row * (I / 8), s8, sb + row * (I / 64), bb + row * (I / 64), lane, lut2, lut8);
        }
        float coef = rw[rk];
        if (MODE == 0) coef *= gscale[e] * (1.0f / 2688.0f);
        total += float(T(z)) * coef;
    }
    if (lane == 0) out[(size_t)r * H + o] = total;
"""

# K2C: K2 + the MLP short conv and residual (KN.short_conv(z, w, state, scale, residual) with the
# expert sum read as T), for rows <= 4. Threadgroup = ROWS x OPT simdgroups: simdgroup (r, oi)
# computes z[r, o0 + oi] exactly as K2; then threads do the conv per (padded row, channel) in the
# statement order of the stock short_conv kernel (no fused multiply-adds), writing h and the FP32
# padded window [state, T(z)].
_K2C_SOURCE = """
#define K2C_PAIR @PAIR@
    constexpr uint NT = ROWS * OPT * 32;
    constexpr int P = KC - 1;
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup float zs[ROWS][OPT];
    uint tid = thread_position_in_threadgroup.x;
    for (uint j = tid; j < 256; j += NT) lut8[j] = E4M3[j];
    if (tid < 16) lut2[tid] = E2M1[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint r = sg / OPT;
    uint oi = sg % OPT;
    uint o0 = threadgroup_position_in_grid.x * OPT;
    uint o = o0 + oi;
    float total = 0.0f;
#if K2C_PAIR
@GROUPED@
#else
    for (uint k = 0; k < K; ++k) {
        uint rk = r * K + k;
        uint e = inds[rk];
        const device T* a = act + (size_t)rk * I;
        size_t row = (size_t)e * H + o;
        float z;
        if (MODE == 0) {
            z = row_dot<0, I, T, V2>(a, w + row * (I / 8), s8 + row * (I / 16), a, a, lane, lut2, lut8);
        } else {
            z = row_dot<1, I, T, V2>(a, w + row * (I / 8), s8, sb + row * (I / 64), bb + row * (I / 64), lane, lut2, lut8);
        }
        float coef = rw[rk];
        if (MODE == 0) coef *= gscale[e] * (1.0f / 2688.0f);
        total += float(T(z)) * coef;
    }
#endif
    if (lane == 0) zs[r][oi] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= (uint)(P + ROWS) * OPT) return;
    const int y = int(tid / OPT);
    const uint ci = tid % OPT;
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
def _k2c_grouped(g: int) -> str:
    """K2C's slot loop with g slots' dots interleaved (scalar accumulators, so nothing spills).
    Each per-lane sum runs over the same words in the same order as row_dot, so z and the
    slot-order total are unchanged."""
    J = range(g)
    L = []
    L.append(f"    for (uint k = 0; k < K; k += {g}) {{")
    for j in J:
        L.append(f"        const uint rk{j} = r * K + k + {j}; const uint e{j} = inds[rk{j}];")
        L.append(f"        const size_t row{j} = (size_t)e{j} * H + o;")
        L.append(f"        const device uint32_t* w{j} = w + row{j} * (I / 8);")
        L.append(f"        const device T* a{j} = act + (size_t)rk{j} * I;")
        L.append(f"        float c{j} = 0.0f;")
    L.append("        for (uint v = lane; v < I / 8; v += 32) {")
    L.append("            " + " ".join(f"const uint32_t q{j} = w{j}[v];" for j in J))
    L.append("            if (MODE == 0) {")
    for j in J:
        L.append(f"                c{j} += dot8_fp4(a{j} + v * 8, q{j}, lut2) * lut8[s8[row{j} * (I / 16) + v / 2]];")
    L.append("            } else {")
    L.append("                const uint g = v / 8;")
    for j in J:
        L.append(f"                const float2 d{j} = dot8_int4(a{j} + v * 8, q{j});")
        L.append(f"                c{j} += float(sb[row{j} * (I / 64) + g]) * d{j}.x + float(bb[row{j} * (I / 64) + g]) * d{j}.y;")
    L.append("            }")
    L.append("        }")
    for j in J:
        L.append(f"        {{ const float z = simd_sum(c{j}); float coef = rw[rk{j}];")
        L.append(f"          if (MODE == 0) coef *= gscale[e{j}] * (1.0f / 2688.0f);")
        L.append(f"          total += float(T(z)) * coef; }}")
    L.append("    }")
    return "\n".join(L)


K2C_GROUP = int(os.environ.get("INKLING_MOE_K2C_GROUP", "2"))   # slots interleaved (0 = row_dot loop)


_k2c = mx.fast.metal_kernel(
    name="inkling_moe_w2_sum_conv",
    input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
    output_names=["out", "xp"],
    source=_K2C_SOURCE.replace("@PAIR@", "1" if K2C_GROUP else "0").replace("@GROUPED@", _k2c_grouped(K2C_GROUP) if K2C_GROUP else ""),
    header=_HEADER,
)
K2C_OPT = int(os.environ.get("INKLING_MOE_K2C_OPT", "2"))
K2C_ROWS = min(16, int(__import__("os").environ.get("INKLING_WIDE_ROWS", "16")))   # threadgroup = rows x OPT simdgroups (<= 1024 threads)


_k1 = mx.fast.metal_kernel(
    name="inkling_moe_w13_swiglu",
    input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
    output_names=["act"],
    source=_K1_SOURCE.replace("@K1PAIR@", os.environ.get("INKLING_MOE_K1_PAIR", "0")),
    header=_HEADER,
)
_k1n = mx.fast.metal_kernel(
    name="inkling_moe_w13_swiglu_n",
    input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
    output_names=["act"],
    source=_K1N_SOURCE,
    header=_HEADER,
)
_k1g = mx.fast.metal_kernel(
    name="inkling_moe_w13_swiglu_g",
    input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
    output_names=["act"],
    source=_K1G_SOURCE,
    header=_HEADER + "#define K1G_PROBE %d\n" % int(os.environ.get("INKLING_MOE_K1G_PROBE", "0")),
)

# K1G_V2 (INKLING_MOE_K1G_V2=1, wave gamma NEON): bit-identical K1G with simd_ballot leader election,
# direct FP32 E4M3*16384 scale bit-trick, 19-op masked-shift FP4 decode, inlined single-row (nr==1)
# fast path (zero hg[4]/hu[4] register array on the 4th row's new experts), and adaptive TG (64 at
# ROWS >= 4, 128 below). Optional INKLING_MOE_K1G_FASTMATH=1 swaps precise::exp/tanh for fast::.
_V2_HDR = """
inline void dec_fp4_19(uint32_t qw, thread uint32_t h[4]) {
    h[0] = ((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12);
    h[1] = ((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8);
    h[2] = ((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4);
    h[3] = ((qw & 0x70007000u) >> 3) | (qw & 0x80008000u);
}
inline float2 dec_pair(uint32_t qw, int j) {
    if (j == 0) return float2(as_type<half2>(((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12)));
    if (j == 1) return float2(as_type<half2>(((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8)));
    if (j == 2) return float2(as_type<half2>(((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4)));
    return float2(as_type<half2>(((qw & 0x70007000u) >> 3) | (qw & 0x80008000u)));
}
inline float sc_fp32_16384(uint8_t b) {
    return as_type<float>((uint(b) << 20) + 0x43000000u);
}
"""
K1G_V2 = os.environ.get("INKLING_MOE_K1G_V2", "0") == "1"
K1G_FASTMATH = os.environ.get("INKLING_MOE_K1G_FASTMATH", "0") == "1"
K1G_V2_TG = int(os.environ.get("INKLING_MOE_K1G_TG", "128"))
K1G_V2_TG4 = int(os.environ.get("INKLING_MOE_K1G_TG4", "64"))
_k1g_v2 = None
if K1G_V2:
    _swi = (
        "            float gcap = caps[0], ucap = caps[1];\n"
        "            float sig = 1.0f / (1.0f + metal::fast::exp(-gb));\n"
        "            float o = metal::fast::tanh(gb * (1.0f / gcap)) * gcap * sig * (metal::fast::tanh(ub * (1.0f / ucap)) * ucap);\n"
    ) if K1G_FASTMATH else (
        "            float gcap = caps[0], ucap = caps[1];\n"
        "            float sig = 1.0f / (1.0f + metal::precise::exp(-gb));\n"
        "            float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);\n"
    )
    _K1G_V2_SRC = f"""
    constexpr uint TOTAL = ROWS * K * I;
    constexpr uint S = ROWS * K;
    constexpr uint NONE = 0xFFFFu;
    const uint lane = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    if (gsg >= TOTAL) return;
    const uint i = gsg % I;
    const uint rk = gsg / I;
    const uint e = inds[rk];
    const bool hit = lane < S && inds[min(lane, S - 1)] == e;
    const uint mask = uint(simd_vote::vote_t(simd_ballot(hit)));
    if (ctz(mask) != rk) return;
    const size_t rg = (size_t)e * 2 * I + 2 * i;
    const device uint32_t* wg = w + rg * (H / 8);
    const device uint32_t* wu = wg + H / 8;
    const device uint8_t* sg8 = s8 + rg * (H / 16);
    const device uint8_t* su8 = sg8 + H / 16;
    if ((mask & (mask - 1u)) == 0u) {{
        const uint q0 = rk >> 3;
        float cg0 = 0.0f, cu0 = 0.0f;
        const device T* xbase = x + (size_t)q0 * H;
        for (uint v = lane; v < H / 8; v += 32) {{
            const uint32_t qg = wg[v], qu = wu[v];
            const device T* xp = xbase + v * 8;
            if (MODE == 0) {{
                const float sgv = sc_fp32_16384(sg8[v >> 1]);
                const float suv = sc_fp32_16384(su8[v >> 1]);
                float ag = 0.0f, au = 0.0f;
                for (int j = 0; j < 4; ++j) {{
                    const float xa = float(xp[j]), xb = float(xp[j + 4]);
                    const float2 vg = dec_pair(qg, j);
                    const float2 vu = dec_pair(qu, j);
                    ag += xa * vg.x + xb * vg.y;
                    au += xa * vu.x + xb * vu.y;
                }}
                cg0 += ag * sgv;
                cu0 += au * suv;
            }} else {{
                const size_t gi = rg * (H / 64) + (v >> 3);
                const float sgv = float(sb[gi]), bgv = float(bb[gi]);
                const float suv = float(sb[gi + H / 64]), buv = float(bb[gi + H / 64]);
                float ag = 0.0f, au = 0.0f, sx = 0.0f;
                for (int j = 0; j < 4; ++j) {{
                    const float xa = float(xp[j]), xb = float(xp[j + 4]);
                    const float2 vg = float2(as_type<half2>(((qg >> (4 * j)) & 0x000F000Fu) | 0x64006400u)) - 1024.0f;
                    const float2 vu = float2(as_type<half2>(((qu >> (4 * j)) & 0x000F000Fu) | 0x64006400u)) - 1024.0f;
                    ag += xa * vg.x + xb * vg.y; au += xa * vu.x + xb * vu.y; sx += xa + xb;
                }}
                cg0 += sgv * ag + bgv * sx; cu0 += suv * au + buv * sx;
            }}
        }}
        const float g = simd_sum(cg0), u = simd_sum(cu0);
        if (lane == 0) {{
            float gb = float(T(g)), ub = float(T(u));
            if (MODE == 0) {{
                float s = float(T(gscale[e] * (1.0f / 2688.0f)));
                gb = float(T(gb * s)); ub = float(T(ub * s));
            }}
{_swi}
            act[(size_t)rk * I + i] = T(o);
        }}
        return;
    }}
    float cg[ROWS], cu[ROWS];
    for (uint q = 0; q < ROWS; ++q) {{ cg[q] = 0.0f; cu[q] = 0.0f; }}
    for (uint v = lane; v < H / 8; v += 32) {{
        const uint32_t qg = wg[v], qu = wu[v];
        float sgv, suv, bgv = 0.0f, buv = 0.0f;
        uint32_t hg[4], hu[4];
        if (MODE == 0) {{
            sgv = sc_fp32_16384(sg8[v >> 1]);
            suv = sc_fp32_16384(su8[v >> 1]);
            dec_fp4_19(qg, hg); dec_fp4_19(qu, hu);
        }} else {{
            const size_t gi = rg * (H / 64) + (v >> 3);
            sgv = float(sb[gi]); bgv = float(bb[gi]);
            suv = float(sb[gi + H / 64]); buv = float(bb[gi + H / 64]);
            for (int j = 0; j < 4; ++j) {{
                hg[j] = ((qg >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
                hu[j] = ((qu >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
            }}
        }}
        for (uint q = 0; q < ROWS; ++q) {{
            if ((mask >> (q * 8)) & 0xFFu) {{
                const device T* xp = x + (size_t)q * H + v * 8;
                float ag = 0.0f, au = 0.0f, sx = 0.0f;
                for (int j = 0; j < 4; ++j) {{
                    const float xa = float(xp[j]), xb = float(xp[j + 4]);
                    float2 vg = float2(as_type<half2>(hg[j])), vu = float2(as_type<half2>(hu[j]));
                    if (MODE != 0) {{ vg = vg - 1024.0f; vu = vu - 1024.0f; }}
                    ag += xa * vg.x + xb * vg.y;
                    au += xa * vu.x + xb * vu.y;
                    if (MODE != 0) sx += xa + xb;
                }}
                if (MODE == 0) {{ cg[q] += ag * sgv; cu[q] += au * suv; }}
                else {{ cg[q] += sgv * ag + bgv * sx; cu[q] += suv * au + buv * sx; }}
            }}
        }}
    }}
    float gk = 0.0f, uk = 0.0f;
    uint sk = NONE;
    for (uint q = 0; q < ROWS; ++q) {{
        const uint mb = (mask >> (q * 8)) & 0xFFu;
        if (mb) {{
            const float g = simd_sum(cg[q]), u = simd_sum(cu[q]);
            if (lane == q) {{ gk = g; uk = u; sk = q * 8 + ctz(mb); }}
        }}
    }}
    if (sk != NONE) {{
        float gb = float(T(gk)), ub = float(T(uk));
        if (MODE == 0) {{
            float s = float(T(gscale[e] * (1.0f / 2688.0f)));
            gb = float(T(gb * s)); ub = float(T(ub * s));
        }}
{_swi}
        act[(size_t)sk * I + i] = T(o);
    }}
"""
    _k1g_v2 = mx.fast.metal_kernel(
        name="inkling_moe_w13_swiglu_gv2" + ("_fm" if K1G_FASTMATH else ""),
        input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
        output_names=["act"],
        source=_K1G_V2_SRC,
        header=_HEADER + _V2_HDR,
    )
# INKLING_MOE_SCH=1: NVFP4 scales pre-decoded once to FP16 (the same half the bit trick makes,
# so bit-identical) for K1G and K2E: no decode in the loop, twice the scale bytes. Off unless set.
SCH = os.environ.get("INKLING_MOE_SCH", "0") == "1"
_k1g_sch = None
if SCH:
    _src = (_K1G_SOURCE.replace("const device uint8_t* sg8", "const device half* sg8")
            .replace("const device uint8_t* su8", "const device half* su8")
            .replace("sgv = float(as_type<half>(ushort((uint(sg8[v / 2]) << 7) + 0x2000u)));", "sgv = float(sg8[v / 2]);")
            .replace("suv = float(as_type<half>(ushort((uint(su8[v / 2]) << 7) + 0x2000u)));", "suv = float(su8[v / 2]);"))
    assert _src.count("float(sg8[v / 2])") == 1 and _src.count("float(su8[v / 2])") == 1
    _k1g_sch = mx.fast.metal_kernel(
        name="inkling_moe_w13_swiglu_g_sch",
        input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
        output_names=["act"],
        source=_src,
        header=_HEADER + "#define K1G_PROBE 0\n",
    )


def _scales_h(p, key):
    """FP16 copy of an NVFP4 projection's scale bytes, decoded as the kernels' bit trick does."""
    held = p.__dict__.get(key)
    if held is None:
        held = mx.view(((p.scales.astype(mx.uint16) << 7) + 0x2000).astype(mx.uint16), mx.float16)
        mx.eval(held)
        object.__setattr__(p, key, held)
    return held


_k1r = mx.fast.metal_kernel(
    name="inkling_moe_route_w13_swiglu",
    input_names=["x", "logits", "bias", "consts", "w", "s8", "sb", "bb", "gscale", "caps"],
    output_names=["act", "inds_out", "w_out"],
    source=_K1R_SOURCE,
    header=_HEADER,
)
_k2 = mx.fast.metal_kernel(
    name="inkling_moe_w2_sum",
    input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw"],
    output_names=["out"],
    source=_K2_SOURCE,
    header=_HEADER,
)

def _prepare(experts):
    """Per-model constants: placeholder buffers for unused kernel inputs and the
    SwiGLU caps. Built and evaluated on the thread that runs the model: MLX
    arrays remember their stream, and oMLX reloads a model (new thread, new
    stream) when its settings change, so nothing may be cached module-wide."""
    held = experts.__dict__.get("_fused_consts")
    if held is None:
        dummies = {dt: mx.zeros((4096,), dtype=dt)  # small inputs would become `constant`
                   for dt in (mx.bfloat16, mx.float16, mx.uint8, mx.float32)}
        caps = mx.concatenate([experts._gcap.reshape(1), experts._ucap.reshape(1)]).astype(mx.float32)
        mx.eval(caps, *dummies.values())
        held = (dummies, caps)
        object.__setattr__(experts, "_fused_consts", held)
        # scale bytes that the LUT-free decode covers: sign 0, exponent 1..15, not the NaN code
        plain = all(p.mode == "nvfp4" and mx.min(p.scales).item() >= 8 and mx.max(p.scales).item() <= 126
                    for p in (experts.w13, experts.w2))
        object.__setattr__(experts, "_plain_scales", plain)
    return held


def _proj_args(p, dtype, dummies):
    """(MODE, s8, sb, bb, gscale) for an ExpertProj."""
    if p.mode == "nvfp4":
        return 0, p.scales, dummies[dtype], dummies[dtype], p.global_scale
    return 1, dummies[mx.uint8], p.scales, p.biases, dummies[mx.float32]


def supported(experts, dtype) -> bool:
    for p in (experts.w13, experts.w2):
        ok = (p.mode == "nvfp4" and p.group_size == 16) or (p.mode == "affine" and p.bits == 4 and p.group_size == 64)
        if not ok:
            return False
    return dtype in (mx.bfloat16, mx.float16) and not experts.w13.scales_in_kernel(dtype)


def fused_experts(experts, x, inds, weights, stage=None):
    """x: [rows, H] (activation dtype); inds: [rows, K] uint32; weights: [rows, K] fp32.
    Returns the FP32 weighted sum [rows, H] (same contract as Inkling2Experts.__call__).
    stage="k1" returns the SwiGLU activations after K1 (profiling)."""
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8  # intermediate size
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    xr = x
    dummies, caps = _prepare(experts)
    mode1, s8, sb, bb, gs = _proj_args(experts.w13, dtype, dummies)
    sg = rows * k * i
    # the LUT-free kernels: NVFP4 with plain scale bytes, or affine 4-bit (INKLING_MOE_K1_AFFINE=0: K1)
    plain = FP4_FAST and (experts.__dict__.get("_plain_scales") if mode1 == 0 else K1_AFFINE)
    if K1G and plain and K1G <= rows and rows * k <= 32:
        k1g_fn = _k1g
        k1g_tg = K1N_TG
        if _k1g_sch is not None and mode1 == 0:
            k1g_fn, s8 = _k1g_sch, _scales_h(experts.w13, "_s16")
        elif _k1g_v2 is not None and k == 8:
            k1g_fn = _k1g_v2
            k1g_tg = K1G_V2_TG4 if rows >= 4 else K1G_V2_TG
        act = k1g_fn(
            inputs=[xr, inds, experts.w13.weight, s8, sb, bb, gs, caps],
            template=[("T", dtype), ("MODE", mode1), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", k1g_tg)],
            grid=(-(-sg * 32 // k1g_tg) * k1g_tg, 1, 1),
            threadgroup=(k1g_tg, 1, 1),
            output_shapes=[(rows, k, i)],
            output_dtypes=[dtype],
        )[0]
    elif K1N and plain and i % K1N == 0 and K1N <= 32:
        act = _k1n(
            inputs=[xr, inds, experts.w13.weight, s8, sb, bb, gs, caps],
            template=[("T", dtype), ("MODE", mode1), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", K1N_TG), ("UPS", K1N)],
            grid=(-(-(sg // K1N) * 32 // K1N_TG) * K1N_TG, 1, 1),
            threadgroup=(K1N_TG, 1, 1),
            output_shapes=[(rows, k, i)],
            output_dtypes=[dtype],
        )[0]
    else:
        act = _k1(
            inputs=[xr, inds, experts.w13.weight, s8, sb, bb, gs, caps],
            template=[("T", dtype), ("MODE", mode1), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", _TG), ("V1", V1), ("V2", V2)],
            grid=(-(-sg * 32 // _TG) * _TG, 1, 1),
            threadgroup=(_TG, 1, 1),
            output_shapes=[(rows, k, i)],
            output_dtypes=[dtype],
        )[0]
    if stage == "k1":
        return act
    if K1_HOOK is not None:
        act = K1_HOOK(act)
    mode2, s8, sb, bb, gs = _proj_args(experts.w2, dtype, dummies)
    sg = rows * h
    out = _k2(
        inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, weights if weights.dtype == mx.float32 else weights.astype(mx.float32)],
        template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", _TG), ("V1", V1), ("V2", V2)],
        grid=(-(-sg * 32 // _TG) * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(rows, h)],
        output_dtypes=[mx.float32],
    )[0]
    if K2_HOOK is not None:
        out = K2_HOOK(out)
    return out


K2E_PROBE = int(os.environ.get("INKLING_MOE_K2E_PROBE", "0"))


def _k2e_source(g: int, half: bool = False, w8: bool = False, sch: bool = False) -> str:
    """K2E: K2C with the work turned expert-major. Threadgroup = ROWS x K simdgroups for O
    consecutive output channels; simdgroup (r, k) runs row_dot over the O rows of expert
    inds[r, k] (g rows interleaved, sharing the activation loads), so each simdgroup reads one
    contiguous run of the expert's w2. z and the slot-order weighted sum are the same as K2's,
    then the short conv as in K2C.
    w8: NVFP4 only; w is an 8-bit copy of the codes (I / 4 words per row, dot8_i8), bit-identical."""
    J = range(g)
    L = []
    # half: each 16-lane half of the simdgroup takes its own g rows, so an I / 8 = 144-word row
    # runs 9 full 16-lane steps instead of 4.5 32-lane ones; the row sum is a 16-lane shuffle tree.
    step, lanev, base = (2 * g, "hl", "hs * %d + " % g) if half else (g, "lane", "")
    L.append("    for (uint oi = 0; oi < O; oi += %d) {" % step)
    for j in J:
        L.append(f"        const size_t row{j} = (size_t)e * H + o0 + oi + {base}{j};")
        L.append(f"        const device uint32_t* w{j} = w + row{j} * (I / {4 if w8 else 8});")
        L.append(f"        float c{j} = 0.0f;")
    L.append(f"        for (uint v = {lanev}; v < I / 8; v += {16 if half else 32}) {{")
    L.append("            const device T* xp = a + v * 8;")
    if w8:
        L.append("            " + " ".join(f"const uint2 q{j} = ((const device uint2*)w{j})[v];" for j in J))
        for j in J:
            L.append(f"            c{j} += dot8_i8(xp, q{j}) * SC8(s8[row{j} * (I / 16) + v / 2]);")
        L.append("        }")
        return _k2e_tail(g, half, L, sch)
    L.append("            " + " ".join(f"const uint32_t q{j} = w{j}[v];" for j in J))
    L.append("            if (MODE == 0) {")
    for j in J:
        L.append(f"                c{j} += dot8_fp4(xp, q{j}, lut2) * SC8(s8[row{j} * (I / 16) + v / 2]);")
    L.append("            } else {")
    L.append("                const uint gi = v / 8;")
    for j in J:
        L.append(f"                const float2 d{j} = dot8_int4(xp, q{j});")
        L.append(f"                c{j} += float(sb[row{j} * (I / 64) + gi]) * d{j}.x + float(bb[row{j} * (I / 64) + gi]) * d{j}.y;")
    L.append("            }")
    if K2E_PROBE & 1:    # cost probes (values unchanged): a second decode of q0
        L.append("            { const uint32_t w2 = (q0 >> 1) | (q0 << 31); for (int jj = 0; jj < 4; ++jj) {"
                 " uint32_t t = (w2 >> (4 * jj)) & 0x000F000Fu; uint32_t hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);"
                 " float2 vv = float2(as_type<half2>(hb)); dz += vv.x + vv.y; } }")
    if K2E_PROBE & 2:    # eight more activation loads
        L.append("            { const device T* x2 = a + ((v * 8 + I / 2) % I); for (int jj = 0; jj < 8; ++jj) dz += float(x2[jj]); }")
    if K2E_PROBE & 4:    # a second scale lookup
        L.append("            dz += SC8(s8[row0 * (I / 16) + ((v / 2 + I / 32) % (I / 16))]);")
    if K2E_PROBE & 8:    # a second weight-word load
        L.append("            { const uint32_t w3 = w0[(v + 32) % (I / 8)]; dz += float(w3 & 1u); }")
    if K2E_PROBE & 16:   # the multiply-adds of q0 twice
        L.append("            dz += dot8_fp4(xp, (q0 >> 4) | (q0 << 28), lut2);")
    L.append("        }")
    return _k2e_tail(g, half, L, sch)


def _k2e_tail(g: int, half: bool, L: list, sch: bool = False) -> str:
    J = range(g)
    for j in J:
        if half:
            L.append(f"        {{ float z = c{j}; z += simd_shuffle_xor(z, 8); z += simd_shuffle_xor(z, 4); "
                     f"z += simd_shuffle_xor(z, 2); z += simd_shuffle_xor(z, 1); "
                     f"if (hl == 0) zk[r][k][oi + hs * {g} + {j}] = float(T(z)); }}")
        else:
            L.append(f"        {{ const float z = simd_sum(c{j}); if (lane == 0) zk[r][k][oi + {j}] = float(T(z)); }}")
    L.append("    }")
    loop = "\n".join(L)
    src = _K2E_BODY.replace("@LOOP@", loop)
    if sch:   # s8 holds pre-decoded FP16 scales (call with PLAIN = true: no LUT fill)
        src = src.replace("#define SC8(b) (PLAIN ? float(as_type<half>(ushort((uint(b) << 7) + 0x2000u))) : lut8[b])",
                          "#define SC8(b) float(b)")
        assert "#define SC8(b) float(b)" in src
    return src


_K2E_BODY = """
    constexpr uint NT = ROWS * K * 32;
    constexpr int P = KC - 1;
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];
    uint tid = thread_position_in_threadgroup.x;
    // PLAIN: scale bytes decode as FP16 bits (see K1N): no LUT fill and no barrier ahead of the stream
    #define SC8(b) (PLAIN ? float(as_type<half>(ushort((uint(b) << 7) + 0x2000u))) : lut8[b])
    if (!PLAIN) {
        for (uint j = tid; j < 256; j += NT) lut8[j] = E4M3[j];
        if (tid < 16) lut2[tid] = E2M1[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint lane = thread_index_in_simdgroup;
    const uint hl = lane & 15, hs = lane >> 4;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r = sg / K;
    const uint k = sg % K;
    const uint o0 = threadgroup_position_in_grid.x * O;
    const uint rk = r * K + k;
    const uint e = inds[rk];
    const device T* a = act + (size_t)rk * I;
    float coef = rw[rk];
    if (MODE == 0) coef *= gscale[e] * (1.0f / 2688.0f);
    if (lane == 0) cf[r][k] = coef;
    float dz = 0.0f;
@LOOP@
    if (PROBE) { dz = simd_sum(dz); if (lane == 0 && dz == 123456.0f) cf[r][k] = 0.0f; }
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
    #undef SC8
"""


# K2F (INKLING_MOE_K2F=N: blocks of N..4 rows): the w2 dots as a barrier-free kernel in K1G's shape,
# followed by moe_dd's sum / conv kernel (KS). One simdgroup per (row, slot) and OB output rows; it
# finds its expert's group as K1G does, the group's first pair decodes each word once (G output
# rows interleaved, codes packed as FP16 pairs) and runs every row of the group, writing T(z) to
# a [rows * K, H] buffer. Per-row, per-lane sums keep K2E's statements and order: bit-identical.
_K2F_SOURCE = """
    constexpr uint S = ROWS * K;
    constexpr uint NB = H / OB;
    constexpr uint NONE = 0xFFFFu;
    const uint lane = thread_index_in_simdgroup;
    const uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    if (gsg >= S * NB) return;
    const uint rk = gsg / NB;
    const uint o0 = (gsg % NB) * OB;
    const uint e = inds[rk];
    const bool hit = lane < S && inds[min(lane, S - 1)] == e;
    uint slot[ROWS];
    uint leader = NONE;
    for (uint q = 0; q < ROWS; ++q) {
        slot[q] = simd_min((hit && lane / K == q) ? lane : NONE);
        leader = min(leader, slot[q]);
    }
    if (leader != rk) return;
    for (uint oi = 0; oi < OB; oi += G) {
        const size_t row0 = (size_t)e * H + o0 + oi;
        float c[G][ROWS];
        for (uint j = 0; j < G; ++j) for (uint q = 0; q < ROWS; ++q) c[j][q] = 0.0f;
        for (uint v = lane; v < I / 8; v += 32) {
            uint32_t hq[G][4];
            float sc[G];
            for (uint j = 0; j < G; ++j) {
                const uint32_t qw = w[(row0 + j) * (I / 8) + v];
                sc[j] = float(as_type<half>(ushort((uint(s8[(row0 + j) * (I / 16) + v / 2]) << 7) + 0x2000u)));
                for (int jj = 0; jj < 4; ++jj) {
                    const uint32_t t = (qw >> (4 * jj)) & 0x000F000Fu;
                    hq[j][jj] = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
                }
            }
            for (uint q = 0; q < ROWS; ++q) {
                if (slot[q] != NONE) {
                    const device T* xp = act + (size_t)slot[q] * I + v * 8;
                    float a[G];
                    for (uint j = 0; j < G; ++j) a[j] = 0.0f;
                    for (int jj = 0; jj < 4; ++jj) {
                        const float xa = float(xp[jj]), xb = float(xp[jj + 4]);
                        for (uint j = 0; j < G; ++j) {
                            const float2 vv = float2(as_type<half2>(hq[j][jj]));
                            a[j] += xa * vv.x + xb * vv.y;
                        }
                    }
                    for (uint j = 0; j < G; ++j) c[j][q] += (a[j] * 16384.0f) * sc[j];
                }
            }
        }
        for (uint q = 0; q < ROWS; ++q) {
            if (slot[q] != NONE) {
                for (uint j = 0; j < G; ++j) {
                    const float z = simd_sum(c[j][q]);
                    if (lane == 0) zb[(size_t)slot[q] * H + o0 + oi + j] = T(z);
                }
            }
        }
    }
"""
K2F = int(os.environ.get("INKLING_MOE_K2F", "0"))           # smallest block on K2F + KS (0: off)
K2F_OB = int(os.environ.get("INKLING_MOE_K2F_OB", "2"))     # output rows per simdgroup
K2F_G = int(os.environ.get("INKLING_MOE_K2F_G", "2"))       # of them interleaved
_k2f = mx.fast.metal_kernel(
    name="inkling_moe_w2_g",
    input_names=["act", "inds", "w", "s8"],
    output_names=["zb"],
    source=_K2F_SOURCE,
    header=_HEADER,
)


def _k2f_conv(experts, act, inds, rwf, cw, state, cscale_arr, residual, dtype, s8, gs):
    """K2F + KS: (h [1, rows, H], padded window [1, KC-1+rows, H] FP32), as K2E."""
    import moe_dd

    rows, k = inds.shape
    h = experts.w2.weight.shape[1]
    i = experts.w2.weight.shape[-1] * 8
    nsg = rows * k * (h // K2F_OB)
    zb = _k2f(inputs=[act, inds, experts.w2.weight, s8],
              template=[("T", dtype), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", K1N_TG),
                        ("OB", K2F_OB), ("G", K2F_G)],
              grid=(-(-nsg * 32 // K1N_TG) * K1N_TG, 1, 1), threadgroup=(K1N_TG, 1, 1),
              output_shapes=[(rows * k, h)], output_dtypes=[dtype])[0]
    kc = cw.shape[-1]
    ob = moe_dd.KS_OB
    nt = max(-(-(kc - 1 + rows) * ob // 32) * 32, -(-rows * ob // 32) * 32)
    out, xp = moe_dd._ks(inputs=[zb, inds, gs, rwf, cw, state, residual, cscale_arr],
                         template=[("T", dtype), ("MODE", 0), ("H", h), ("K", k), ("ROWS", rows), ("OB", ob),
                                   ("KC", kc), ("CW", cw.dtype)],
                         grid=(h // ob * nt, 1, 1), threadgroup=(nt, 1, 1),
                         output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)],
                         output_dtypes=[dtype, mx.float32])
    return out, xp


DD_ROWS = int(os.environ.get("INKLING_MOE_DD_ROWS", "5"))   # smallest block on the moe_dd path (with INKLING_MOE_DD)
DD_K1 = os.environ.get("INKLING_MOE_DD_K1", "1") != "0"     # 0: live K1 in front of moe_dd's K2
K2E_O = int(os.environ.get("INKLING_MOE_K2E_O", "8"))      # >0: expert-major K2C with O channels per TG (0: K2C)
K2E_G = int(os.environ.get("INKLING_MOE_K2E_G", "2"))
K2E_HALF = int(os.environ.get("INKLING_MOE_K2E_HALF", "0"))   # >0: 16-lane rows for blocks with rows >= K2E_HALF (1 = all, 4 = 4+ rows)
K2E_PLAIN = os.environ.get("INKLING_MOE_K2E_PLAIN", "0") == "1"   # LUT-free scale decode (plain NVFP4 scales)
_k2e = None
_k2e_half = None
if K2E_O:
    _k2e = mx.fast.metal_kernel(
        name="inkling_moe_w2_sum_conv_em",
        input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
        output_names=["out", "xp"],
        source=_k2e_source(K2E_G, False),
        header=_HEADER,
    )
    if K2E_HALF:
        _k2e_half = mx.fast.metal_kernel(
            name="inkling_moe_w2_sum_conv_em_h",
            input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
            output_names=["out", "xp"],
            source=_k2e_source(K2E_G, True),
            header=_HEADER,
        )

# INKLING_MOE_K2E_W8=1 (a cost test): K2E reads an 8-bit copy of the NVFP4 w2 codes (2 * E2M1 per
# byte, built once per layer: +0.34 GB per NVFP4 layer) instead of decoding nibbles. Bit-identical;
# it trades the FP4 decode for twice the weight bytes. Off unless set.
K2E_W8 = os.environ.get("INKLING_MOE_K2E_W8", "0") == "1"
_k2e_w8 = _k2e_half_w8 = None
if K2E_O and K2E_W8:
    _names = ["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"]
    _k2e_w8 = mx.fast.metal_kernel(name="inkling_moe_w2_sum_conv_em_w8", input_names=_names,
                                   output_names=["out", "xp"], source=_k2e_source(K2E_G, False, True),
                                   header=_HEADER)
    if K2E_HALF:
        _k2e_half_w8 = mx.fast.metal_kernel(name="inkling_moe_w2_sum_conv_em_h_w8", input_names=_names,
                                            output_names=["out", "xp"], source=_k2e_source(K2E_G, True, True),
                                            header=_HEADER)


_k2e_sch = _k2e_half_sch = None
if K2E_O and SCH:
    _names = ["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"]
    _k2e_sch = mx.fast.metal_kernel(name="inkling_moe_w2_sum_conv_em_sch", input_names=_names,
                                    output_names=["out", "xp"], source=_k2e_source(K2E_G, False, sch=True),
                                    header=_HEADER)
    if K2E_HALF:
        _k2e_half_sch = mx.fast.metal_kernel(name="inkling_moe_w2_sum_conv_em_h_sch", input_names=_names,
                                             output_names=["out", "xp"], source=_k2e_source(K2E_G, True, sch=True),
                                             header=_HEADER)

# K2E_V3 (INKLING_MOE_K2E_V3=1, wave gamma NEON): bit-identical 16-lane K2EH at ROWS >= 4 without
# the LUT fill / initial 1024-thread barrier, direct FP32 E4M3*16384 scale bit-trick, inlined 19-op
# dec_pair, shared xp loads across G=2 rows, and hoisted scale pointers.
K2E_V3 = os.environ.get("INKLING_MOE_K2E_V3", "0") == "1"
_k2e_half_v3 = None
if K2E_O and K2E_HALF and K2E_V3 and K2E_G == 2:
    _K2E_HALF_V3_SRC = """
    constexpr uint NT = ROWS * K * 32;
    constexpr int P = KC - 1;
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint hl = lane & 15, hs = lane >> 4;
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
    for (uint oi = 0; oi < O; oi += 4) {
        const size_t row0 = (size_t)e * H + o0 + oi + hs * 2;
        const size_t row1 = row0 + 1;
        const device uint32_t* w0 = w + row0 * (I / 8);
        const device uint32_t* w1 = w + row1 * (I / 8);
        const device uint8_t* sp0 = s8 + row0 * (I / 16);
        const device uint8_t* sp1 = s8 + row1 * (I / 16);
        float c0 = 0.0f, c1 = 0.0f;
        for (uint v = hl; v < I / 8; v += 16) {
            const uint32_t q0 = w0[v], q1 = w1[v];
            const device T* xp = a + v * 8;
            if (MODE == 0) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int jj = 0; jj < 4; ++jj) {
                    const float xa = float(xp[jj]), xb = float(xp[jj + 4]);
                    const float2 v0 = dec_pair(q0, jj), v1 = dec_pair(q1, jj);
                    a0 += xa * v0.x + xb * v0.y;
                    a1 += xa * v1.x + xb * v1.y;
                }
                c0 += a0 * sc_fp32_16384(sp0[v >> 1]);
                c1 += a1 * sc_fp32_16384(sp1[v >> 1]);
            } else {
                const uint gi = v >> 3;
                const float2 d0 = dot8_int4(xp, q0), d1 = dot8_int4(xp, q1);
                c0 += float(sb[row0 * (I / 64) + gi]) * d0.x + float(bb[row0 * (I / 64) + gi]) * d0.y;
                c1 += float(sb[row1 * (I / 64) + gi]) * d1.x + float(bb[row1 * (I / 64) + gi]) * d1.y;
            }
        }
        { float z = c0; z += simd_shuffle_xor(z, 8); z += simd_shuffle_xor(z, 4);
          z += simd_shuffle_xor(z, 2); z += simd_shuffle_xor(z, 1);
          if (hl == 0) zk[r][k][oi + hs * 2] = float(T(z)); }
        { float z = c1; z += simd_shuffle_xor(z, 8); z += simd_shuffle_xor(z, 4);
          z += simd_shuffle_xor(z, 2); z += simd_shuffle_xor(z, 1);
          if (hl == 0) zk[r][k][oi + hs * 2 + 1] = float(T(z)); }
    }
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
    _k2e_half_v3 = mx.fast.metal_kernel(
        name="inkling_moe_w2_sum_conv_em_hv3",
        input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
        output_names=["out", "xp"],
        source=_K2E_HALF_V3_SRC,
        header=_HEADER + _V2_HDR,
    )


def _w2_i8(experts):
    """The 8-bit copy of an NVFP4 w2 ([E, H, I / 4] uint32 words, 2 * E2M1 per byte in code order)."""
    held = experts.__dict__.get("_w2_i8")
    if held is None:
        w = experts.w2.weight                    # [E, H, I / 8] uint32
        e, h, i8 = w.shape
        lut = mx.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=mx.int8)
        parts = []
        for e0 in range(0, e, 16):
            ww = w[e0:e0 + 16]
            codes = mx.stack([(ww >> (4 * j)) & 0xF for j in range(8)], axis=-1)
            vals = lut[codes.astype(mx.uint32)].reshape(ww.shape[0], h, i8 * 8)
            parts.append(mx.view(vals, mx.uint32))
            mx.eval(parts[-1])
        held = mx.concatenate(parts, axis=0)
        mx.eval(held)
        object.__setattr__(experts, "_w2_i8", held)
    return held


def conv_seq_ok(experts, rows: int, k: int, kc: int, seqs: int, ragged: bool = False) -> bool:
    """fused_experts_conv with seqs > 1 runs moe_dd's K1W + sequence-aware K2X: is that path available?"""
    if DD == "0" or rows < DD_ROWS or not DD_K1:
        return False
    import moe_dd
    h = experts.w2.weight.shape[1]
    i = experts.w2.weight.shape[-1] * 8
    e = experts.w13.weight.shape[0]
    return (moe_dd.ok(rows, k, e, h, i) and moe_dd.MODE_DD == "x"
            and (moe_dd.k2x_rag_ok(rows, k, experts.w2.weight.shape[0], h, kc, seqs) if ragged
                 else moe_dd.k2x_seq_ok(rows, k, experts.w2.weight.shape[0], h, kc, seqs)))


def fused_experts_conv(experts, x, inds, weights, cw, state, cscale, residual, seqs: int = 1, rag=None):
    """fused_experts followed by KN.short_conv(z, cw, state, scale, residual=residual,
    dtype=x.dtype), as K1 + K2C. x: [rows, H]; state: [1, KC-1, H] FP32; residual: [1, rows, H].
    Returns (h [1, rows, H] in x.dtype, padded window [1, KC-1+rows, H] FP32)."""
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    dd = None
    if DD != "0" and rows >= DD_ROWS:
        import moe_dd
        if moe_dd.ok(rows, k, experts.w13.weight.shape[0], h, i):
            dd = moe_dd
            moe_dd.STATS["dd"] += 1
    act = dd.k1(experts, x, inds) if dd and DD_K1 else fused_experts(experts, x, inds, weights, stage="k1")
    if K1_HOOK is not None:
        act = K1_HOOK(act)
    dummies, caps = _prepare(experts)
    mode2, s8, sb, bb, gs = _proj_args(experts.w2, dtype, dummies)
    kc = cw.shape[-1]
    consts = experts.__dict__.get("_k2c_scale")
    if consts is None or consts[0] != cscale:
        arr = mx.array([cscale], dtype=mx.float32)
        mx.eval(arr)
        consts = (cscale, arr)
        object.__setattr__(experts, "_k2c_scale", consts)
    rwf = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    if rag is not None:   # ragged shared forward: (xmap, sequences); conv_seq_ok(..., ragged=True) checked it
        return dd.k2x_conv_rag(experts, act, inds, rwf, cw, state, consts[1], residual, dtype, rag[0], rag[1])
    if seqs > 1:   # shared forward: one conv state per sequence (moe_dd K2X only; conv_seq_ok checked it)
        return dd.k2x_conv_seq(experts, act, inds, rwf, cw, state, consts[1], residual, dtype, seqs)
    if dd is not None and dd.MODE_DD == "x" and dd.k2x_ok(rows, k, experts.w2.weight.shape[0], h, kc):
        return dd.k2x_conv(experts, act, inds, rwf, cw, state, consts[1], residual, dtype)
    if dd is not None and dd.MODE_DD == "all":
        return dd.k2_conv(experts, act, inds, rwf, cw, state, consts[1], residual, dtype)
    if (K2F and K2F <= rows and rows * k <= 32 and FP4_FAST and mode2 == 0 and experts.__dict__.get("_plain_scales")
            and h % K2F_OB == 0 and K2F_OB % K2F_G == 0 and h % 32 == 0):
        return _k2f_conv(experts, act, inds, rwf, cw, state, consts[1], residual, dtype, s8, gs)
    ins = [act, inds, experts.w2.weight, s8, sb, bb, gs, rwf, cw, state, residual, consts[1]]
    use_half = bool(K2E_HALF and rows >= K2E_HALF and _k2e_half is not None
                    and not experts.__dict__.get("_k2e_no_half"))
    if (_k2e is not None and h % K2E_O == 0 and K2E_O % (K2E_G * (2 if use_half else 1)) == 0
            and (not use_half or (i // 8) % 16 == 0) and rows * k * 32 <= 1024
            and (kc - 1 + rows) * K2E_O <= rows * k * 32):
        nt = rows * k * 32
        k2e_fn = _k2e_half if use_half else _k2e
        if (use_half and _k2e_half_v3 is not None and FP4_FAST
                and (mode2 != 0 or experts.__dict__.get("_plain_scales"))):
            k2e_fn = _k2e_half_v3
        if K2E_W8 and _k2e_w8 is not None and mode2 == 0 and FP4_FAST:
            k2e_fn = _k2e_half_w8 if use_half else _k2e_w8
            ins[2] = _w2_i8(experts)
        plain = bool(K2E_PLAIN and FP4_FAST and mode2 == 0 and experts.__dict__.get("_plain_scales"))
        if _k2e_sch is not None and mode2 == 0 and FP4_FAST and experts.__dict__.get("_plain_scales") \
                and k2e_fn in (_k2e, _k2e_half, _k2e_half_v3):
            k2e_fn = _k2e_half_sch if use_half else _k2e_sch
            ins[3], plain = _scales_h(experts.w2, "_s16"), True
        out, xp = k2e_fn(
            inputs=ins,
            template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                      ("O", K2E_O), ("KC", kc), ("CW", cw.dtype),
                      ("PLAIN", plain),
                      ("PROBE", K2E_PROBE)],
            grid=(h // K2E_O * nt, 1, 1), threadgroup=(nt, 1, 1),
            output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)],
            output_dtypes=[dtype, mx.float32],
        )
        return out, xp
    out, xp = _k2c(
        inputs=ins,
        template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                  ("OPT", K2C_OPT), ("V1", V1), ("V2", V2), ("KC", kc), ("CW", cw.dtype),
                  ("TG", rows * K2C_OPT * 32)],
        grid=(h // K2C_OPT * rows * K2C_OPT * 32, 1, 1),
        threadgroup=(rows * K2C_OPT * 32, 1, 1),
        output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)],
        output_dtypes=[dtype, mx.float32],
    )
    return out, xp


def conv_ok(rows, h, cw, state, residual, dtype) -> bool:
    kc = cw.shape[-1]
    return (os.environ.get("INKLING_MOE_K2C", "1") != "0" and 1 <= rows <= K2C_ROWS and h % K2C_OPT == 0
            and cw.ndim == 2 and cw.shape[0] == h and state.dtype == mx.float32
            and state.shape == (1, kc - 1, h) and residual is not None and residual.size == rows * h
            and (kc - 1 + rows) * K2C_OPT <= rows * K2C_OPT * 32 and rows * K2C_OPT * 32 <= 1024
            and dtype in (mx.bfloat16, mx.float16))


_PATCHED = False


def fused_experts_routed(experts, x, logits, bias, consts, k):
    """Like fused_experts, but the top-k (stock route_topk semantics) runs inside K1."""
    rows, h = x.shape
    e_count = logits.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    dummies, caps = _prepare(experts)
    mode1, s8, sb, bb, gs = _proj_args(experts.w13, dtype, dummies)
    sg = rows * k * i
    act, inds, w = _k1r(
        inputs=[x, logits, bias, consts, experts.w13.weight, s8, sb, bb, gs, caps],
        template=[("T", dtype), ("MODE", mode1), ("H", h), ("I", i), ("K", k), ("E", e_count),
                  ("ROWS", rows), ("TG", _TG), ("V1", V1), ("V2", V2)],
        grid=(-(-sg * 32 // _TG) * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(rows, k, i), (rows, k), (rows, k)],
        output_dtypes=[dtype, mx.uint32, mx.float32],
    )
    mode2, s8, sb, bb, gs = _proj_args(experts.w2, dtype, dummies)
    sg = rows * h
    return _k2(
        inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, w],
        template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("TG", _TG), ("V1", V1), ("V2", V2)],
        grid=(-(-sg * 32 // _TG) * _TG, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(rows, h)],
        output_dtypes=[mx.float32],
    )[0]


def install_text_model(text_model) -> int:
    """Enable the fused experts on this model's MoE layers. Only looped
    checkpoints (Inkling 2 Mini) are opted in: the kernels are validated there
    (test_moe.py); other Inkling 2 models keep the stock path."""
    global _PATCHED
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None):
        return 0
    min_half_layer = max(2, min(5, int(os.environ.get("INKLING_GATE_VISIT", "2"))))
    n = 0
    for layer in text_model.layers:
        if supported(layer.mlp.experts, mx.bfloat16):
            _prepare(layer.mlp.experts)
            object.__setattr__(layer.mlp, "_inkling_fused", True)
            if K2E_HALF > 1 and layer.layer_idx < min_half_layer:
                object.__setattr__(layer.mlp.experts, "_k2e_no_half", True)
            n += 1
    if not _PATCHED:
        orig = M.Inkling2MoE.__call__

        def call(self, x):
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            if (not self.__dict__.get("_inkling_fused") or flat.shape[0] > MAX_ROWS
                    or not supported(self.experts, x.dtype)):
                return orig(self, x)
            inds, w = self.route(flat)
            return fused_experts(self.experts, flat, inds, w).reshape(shape)

        M.Inkling2MoE.__call__ = call
        _PATCHED = True
    return n


def install(model) -> int:
    return install_text_model(model.model)
