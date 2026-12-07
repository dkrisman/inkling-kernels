"""Routed experts for Inkling 2 Mini MTP verify blocks, deduplicated per distinct expert.

NOT enabled: equal to the live pair on real-text verify blocks and in chat (NOTES.md, "Expert
kernels, round 2"). `install` (INKLING_KERNELS=...,moe,moe_fused) uses `fused_experts_dd` = K1D + K2D for blocks of
2-4 rows (rows x top-k <= 32). A 3-row verify block routes 24 (row, slot) pairs to ~16 distinct
experts; the live pair in moe.py has one simdgroup per (row, slot, unit), so a shared expert is
loaded, decoded and multiplied once per row. Here a threadgroup owns one distinct expert and a
block of outputs, stages the x / activation rows routed to it in threadgroup memory, decodes each
weight word once (exact ALU E2M1 / int4 decode) and applies it to every routed row:

  K1D  (distinct expert, 16 intermediate units): w13 gate/up rows + softcapped SwiGLU, 8 lanes per
       weight row, interleaved uint4 loads; rounding points as stock.
  K2D  (distinct expert, 32 output columns): w2 rows, 4 lanes per row; each expert's sum is
       rounded to BF16 (stock gather_qmm rounding), weighted and added with FP32 atomics.

K2D's atomics make the order of the 8 slot terms per output nondeterministic (FP32 rounding of
an 8-term sum; outputs vary run to run at ~1e-7 relative). Single rows and larger blocks keep
the live pair. The rest of this file is the experiments that led here (see NOTES.md): one-kernel
fused w13+w2 (F/G/D/E), a pipelined single launch with ticketed roles (P), qmv-style K2 (K2Q).
"""

from __future__ import annotations

import os

import mlx.core as mx

import moe as _moe
from moe import _HEADER, _prepare, _proj_args, supported  # noqa: F401

_LIVE = _moe.fused_experts   # the live pair, kept before install() swaps the module attribute

_FHEADER = _HEADER + r"""
// 32 codes (one uint4) against 32 activations in threadgroup memory
inline float dot32_fp4_tg(threadgroup const float* a, uint4 q, threadgroup const float* lut2,
                          threadgroup const float* lut8, float s0, float s1) {
    uint qq[4] = {q.x, q.y, q.z, q.w};
    float lo = 0.0f, hi = 0.0f;
    for (int j = 0; j < 2; ++j)
        for (int b = 0; b < 8; ++b) lo += a[8 * j + b] * lut2[(qq[j] >> (4 * b)) & 0xF];
    for (int j = 2; j < 4; ++j)
        for (int b = 0; b < 8; ++b) hi += a[8 * j + b] * lut2[(qq[j] >> (4 * b)) & 0xF];
    return lo * s0 + hi * s1;
}
inline float2 dot32_int4_tg(threadgroup const float* a, uint4 q) {   // (sum a*q, sum a)
    uint qq[4] = {q.x, q.y, q.z, q.w};
    float s = 0.0f, t = 0.0f;
    for (int j = 0; j < 4; ++j)
        for (int b = 0; b < 8; ++b) { float av = a[8 * j + b]; s += av * float((qq[j] >> (4 * b)) & 0xF); t += av; }
    return float2(s, t);
}
"""

_F_SOURCE = r"""
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup float acts[IC];
    uint t = thread_position_in_threadgroup.x;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    if (t < 16) lut2[t] = E2M1[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NC = I / IC;
    uint tg = threadgroup_position_in_grid.x;
    uint c = tg % NC;
    uint rk = tg / NC;
    uint r = rk / K;
    uint e = inds[rk];
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    const device T* xr = x + (size_t)r * H;
    // phase 1: IC SwiGLU activations (K1's math and rounding)
    for (uint il = sgi; il < IC; il += TG / 32) {
        uint i = c * IC + il;
        size_t rg = ((size_t)e * 2 * I + 2 * i);
        const device uint32_t* wg = w1 + rg * (H / 8);
        const device uint32_t* wu = wg + H / 8;
        float g, u;
        if (MODE1 == 0) {
            g = row_dot<0, H, T, 1>(xr, wg, s81 + rg * (H / 16), xr, xr, lane, lut2, lut8);
            u = row_dot<0, H, T, 1>(xr, wu, s81 + (rg + 1) * (H / 16), xr, xr, lane, lut2, lut8);
        } else {
            g = row_dot<1, H, T, 1>(xr, wg, s81, sb1 + rg * (H / 64), bb1 + rg * (H / 64), lane, lut2, lut8);
            u = row_dot<1, H, T, 1>(xr, wu, s81, sb1 + (rg + 1) * (H / 64), bb1 + (rg + 1) * (H / 64), lane, lut2, lut8);
        }
        if (lane == 0) {
            float gb = float(T(g)), ub = float(T(u));
            if (MODE1 == 0) {
                float s = float(T(gs1[e] * (1.0f / 2688.0f)));
                gb = float(T(gb * s)); ub = float(T(ub * s));
            }
            float gcap = caps[0], ucap = caps[1];
            float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
            float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
            acts[il] = float(T(o));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase 2: IC columns of w2 for every output o; LPR lanes per row, U uint4 per lane
    constexpr uint RPS = 32 / LPR;            // rows per simdgroup step
    uint sub = lane % LPR;
    uint rsub = lane / LPR;
    float coef = 1.0f;
    if (RED == 1) { coef = rw[rk]; if (MODE2 == 0) coef *= gs2[e] * (1.0f / 2688.0f); }
    for (uint o0 = sgi * RPS; o0 < H; o0 += (TG / 32) * RPS) {
        uint o = o0 + rsub;
        float acc = 0.0f;
        if (o < H) {
            size_t row = (size_t)e * H + o;
            const device uint4* wr = (const device uint4*)(w2 + row * (I / 8) + c * (IC / 8));
            for (uint uu = 0; uu < U; ++uu) {
                uint q4 = sub * U + uu;                 // uint4 index within the chunk
                uint4 q = wr[q4];
                uint col = c * IC + q4 * 32;            // first code of this uint4 in the row
                threadgroup const float* a = acts + q4 * 32;
                if (MODE2 == 0) {
                    const device uint8_t* sp = s82 + row * (I / 16) + col / 16;
                    acc += dot32_fp4_tg(a, q, lut2, lut8, lut8[sp[0]], lut8[sp[1]]);
                } else {
                    float2 d = dot32_int4_tg(a, q);
                    uint gidx = col / 64;
                    acc += float(sb2[row * (I / 64) + gidx]) * d.x + float(bb2[row * (I / 64) + gidx]) * d.y;
                }
            }
        }
        for (uint m = 1; m < LPR; m <<= 1) acc += simd_shuffle_xor(acc, m);
        if (o < H && sub == 0) {
            STORE_OUT
        }
    }
"""

_R_SOURCE = r"""
    uint gid = thread_position_in_grid.x;
    if (gid >= ROWS * H) return;
    uint o = gid % H;
    uint r = gid / H;
    constexpr uint NC = I / IC;
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        uint rk = r * K + k;
        float z = 0.0f;
        for (uint c = 0; c < NC; ++c) z += part[((size_t)rk * NC + c) * H + o];
        float coef = rw[rk];
        if (MODE2 == 0) coef *= gs2[inds[rk]] * (1.0f / 2688.0f);
        total += float(T(z)) * coef;
    }
    out[gid] = total;
"""

_IN = ["x", "inds", "w1", "s81", "sb1", "bb1", "gs1", "w2", "s82", "sb2", "bb2", "gs2", "caps", "rw"]
_kf = mx.fast.metal_kernel(name="inkling_moe_fused", input_names=_IN, output_names=["out"],
                           source=_F_SOURCE.replace("STORE_OUT", "out[((size_t)rk * NC + c) * H + o] = acc;"),
                           header=_FHEADER)
_kfa = mx.fast.metal_kernel(
    name="inkling_moe_fused_atomic", input_names=_IN, output_names=["out"],
    source=_F_SOURCE.replace("STORE_OUT", "atomic_fetch_add_explicit(&out[(size_t)r * H + o], acc * coef, memory_order_relaxed);"),
    header=_FHEADER, atomic_outputs=True)
_kr = mx.fast.metal_kernel(name="inkling_moe_fused_reduce", input_names=["part", "inds", "gs2", "rw"],
                           output_names=["out"], source=_R_SOURCE)


def fused_experts_f(experts, x, inds, weights, stage=None, ic=128, lpr=4, tg=256, red=0):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    assert ic % (32 * lpr) == 0 and i % ic == 0, (ic, lpr)
    u = ic // (32 * lpr)
    nc = i // ic
    dummies, caps = _prepare(experts)
    m1, s81, sb1, bb1, gs1 = _proj_args(experts.w13, dtype, dummies)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    tmpl = [("T", dtype), ("MODE1", m1), ("MODE2", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
            ("TG", tg), ("IC", ic), ("LPR", lpr), ("U", u), ("RED", red)]
    args = [x, inds, experts.w13.weight, s81, sb1, bb1, gs1, experts.w2.weight, s82, sb2, bb2, gs2, caps, rw]
    ntg = rows * k * nc
    if red == 1:
        return _kfa(inputs=args, template=tmpl, grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
                    output_shapes=[(rows, h)], output_dtypes=[mx.float32], init_value=0.0)[0]
    part = _kf(inputs=args, template=tmpl, grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
               output_shapes=[(rows * k * nc, h)], output_dtypes=[mx.float32])[0]
    if stage == "f":
        return part
    n = rows * h
    return _kr(inputs=[part, inds, gs2, rw],
               template=[("T", dtype), ("MODE2", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("IC", ic)],
               grid=(-(-n // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
               output_shapes=[(rows, h)], output_dtypes=[mx.float32])[0]


# ---- dedup variant: one threadgroup per (distinct expert, chunk), all rows routed to it -----
# Each weight word is loaded and decoded once and applied to every row that picked the expert,
# so a 3-row block reads each distinct expert once and launches ~as many threadgroups as the
# block has distinct experts (x NC). Phase 1 per row is K1's exact arithmetic (same lane split
# and summation order), so the activations equal the live kernels'.

_DHEADER = _FHEADER + r"""
template <int MODE, int IN, typename T, int R>
inline void row_dot_m(const device T* x, uint nr, threadgroup const uint* rl, const device uint32_t* w,
                      const device uint8_t* s8, const device T* sb, const device T* bb, uint lane,
                      threadgroup const float* lut2, threadgroup const float* lut8, thread float* res) {
    float acc[R];
    for (int ri = 0; ri < R; ++ri) acc[ri] = 0.0f;
    for (uint v = lane; v < IN / 8; v += 32) {
        uint32_t wv = w[v];
        float q[8];
        float sc = 0.0f, sbv = 0.0f, bbv = 0.0f;
        if (MODE == 0) {
            for (int j = 0; j < 8; ++j) q[j] = lut2[(wv >> (4 * j)) & 0xF];
            sc = lut8[s8[v / 2]];
        } else {
            for (int j = 0; j < 8; ++j) q[j] = float((wv >> (4 * j)) & 0xF);
            sbv = float(sb[v / 8]); bbv = float(bb[v / 8]);
        }
        for (int ri = 0; ri < R; ++ri) {
            if ((uint)ri < nr) {
                const device T* xp = x + rl[ri] * IN + v * 8;
                float d = 0.0f, s = 0.0f;
                for (int j = 0; j < 8; ++j) { float xv = float(xp[j]); d += xv * q[j]; s += xv; }
                if (MODE == 0) acc[ri] += d * sc;
                else acc[ri] += sbv * d + bbv * s;
            }
        }
    }
    for (int ri = 0; ri < R; ++ri) res[ri] = simd_sum(acc[ri]);
}
"""

_D_SOURCE = r"""
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup float acts[ROWS * IC];
    threadgroup uint d_info[2];            // expert, distinct count
    threadgroup uint d_rows[ROWS];
    threadgroup float d_coef[ROWS];
    threadgroup uint d_nr[1];
    uint t = thread_position_in_threadgroup.x;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    if (t < 16) lut2[t] = E2M1[t];
    constexpr uint NC = I / IC;
    uint tg = threadgroup_position_in_grid.x;
    uint c = tg % NC;
    uint ud = tg / NC;
    if (t == 0) {
        uint nd = 0, me = 0xFFFFFFFFu;
        for (uint j = 0; j < ROWS * K; ++j) {
            uint e = inds[j];
            bool seen = false;
            for (uint q = 0; q < j; ++q) seen = seen || (inds[q] == e);
            if (!seen) { if (nd == ud) me = e; nd++; }
        }
        uint nr = 0;
        if (me != 0xFFFFFFFFu) {
            for (uint r = 0; r < ROWS; ++r)
                for (uint k = 0; k < K; ++k)
                    if (inds[r * K + k] == me) { d_rows[nr] = r; d_coef[nr] = rw[r * K + k]; nr++; }
        }
        d_info[0] = me; d_info[1] = nd; d_nr[0] = nr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ud >= d_info[1]) return;
    uint e = d_info[0];
    uint nr = d_nr[0];
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    // phase 1
    for (uint il = sgi; il < IC; il += TG / 32) {
        uint i = c * IC + il;
        size_t rg = ((size_t)e * 2 * I + 2 * i);
        const device uint32_t* wg = w1 + rg * (H / 8);
        const device uint32_t* wu = wg + H / 8;
        float g[ROWS], u[ROWS];
        if (MODE1 == 0) {
            row_dot_m<0, H, T, ROWS>(x, nr, d_rows, wg, s81 + rg * (H / 16), x, x, lane, lut2, lut8, g);
            row_dot_m<0, H, T, ROWS>(x, nr, d_rows, wu, s81 + (rg + 1) * (H / 16), x, x, lane, lut2, lut8, u);
        } else {
            row_dot_m<1, H, T, ROWS>(x, nr, d_rows, wg, s81, sb1 + rg * (H / 64), bb1 + rg * (H / 64), lane, lut2, lut8, g);
            row_dot_m<1, H, T, ROWS>(x, nr, d_rows, wu, s81, sb1 + (rg + 1) * (H / 64), bb1 + (rg + 1) * (H / 64), lane, lut2, lut8, u);
        }
        if (lane == 0) {
            float gcap = caps[0], ucap = caps[1];
            float s = (MODE1 == 0) ? float(T(gs1[e] * (1.0f / 2688.0f))) : 1.0f;
            for (uint ri = 0; ri < nr; ++ri) {
                float gb = float(T(g[ri])), ub = float(T(u[ri]));
                if (MODE1 == 0) { gb = float(T(gb * s)); ub = float(T(ub * s)); }
                float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                acts[ri * IC + il] = float(T(o));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase 2
    constexpr uint RPS = 32 / LPR;
    uint sub = lane % LPR;
    uint rsub = lane / LPR;
    float gsc = (MODE2 == 0) ? gs2[e] * (1.0f / 2688.0f) : 1.0f;
    for (uint o0 = sgi * RPS; o0 < H; o0 += (TG / 32) * RPS) {
        uint o = o0 + rsub;
        float acc[ROWS];
        for (int ri = 0; ri < ROWS; ++ri) acc[ri] = 0.0f;
        if (o < H) {
            size_t row = (size_t)e * H + o;
            const device uint4* wr = (const device uint4*)(w2 + row * (I / 8) + c * (IC / 8));
            for (uint uu = 0; uu < U; ++uu) {
                uint q4 = sub * U + uu;
                uint4 qv = wr[q4];
                uint qq[4] = {qv.x, qv.y, qv.z, qv.w};
                uint col = c * IC + q4 * 32;
                float dq[32];
                for (int j = 0; j < 4; ++j)
                    for (int b = 0; b < 8; ++b)
                        dq[8 * j + b] = (MODE2 == 0) ? lut2[(qq[j] >> (4 * b)) & 0xF] : float((qq[j] >> (4 * b)) & 0xF);
                float s0 = 0.0f, s1 = 0.0f, gsb = 0.0f, gbb = 0.0f;
                if (MODE2 == 0) {
                    const device uint8_t* sp = s82 + row * (I / 16) + col / 16;
                    s0 = lut8[sp[0]]; s1 = lut8[sp[1]];
                } else {
                    gsb = float(sb2[row * (I / 64) + col / 64]); gbb = float(bb2[row * (I / 64) + col / 64]);
                }
                for (int ri = 0; ri < ROWS; ++ri) {
                    if ((uint)ri < nr) {
                        threadgroup const float* a = acts + ri * IC + q4 * 32;
                        if (MODE2 == 0) {
                            float lo = 0.0f, hi = 0.0f;
                            for (int j = 0; j < 16; ++j) lo += a[j] * dq[j];
                            for (int j = 16; j < 32; ++j) hi += a[j] * dq[j];
                            acc[ri] += lo * s0 + hi * s1;
                        } else {
                            float d = 0.0f, s = 0.0f;
                            for (int j = 0; j < 32; ++j) { d += a[j] * dq[j]; s += a[j]; }
                            acc[ri] += gsb * d + gbb * s;
                        }
                    }
                }
            }
        }
        for (int ri = 0; ri < ROWS; ++ri)
            for (uint m = 1; m < LPR; m <<= 1) acc[ri] += simd_shuffle_xor(acc[ri], m);
        if (o < H && sub == 0) {
            for (uint ri = 0; ri < nr; ++ri)
                atomic_fetch_add_explicit(&out[(size_t)d_rows[ri] * H + o], acc[ri] * d_coef[ri] * gsc,
                                          memory_order_relaxed);
        }
    }
"""

_kd = mx.fast.metal_kernel(name="inkling_moe_fused_dedup", input_names=_IN, output_names=["out"],
                           source=_D_SOURCE, header=_DHEADER, atomic_outputs=True)


def fused_experts_d(experts, x, inds, weights, stage=None, ic=64, lpr=2, tg=1024):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    assert ic % (32 * lpr) == 0 and i % ic == 0, (ic, lpr)
    u = ic // (32 * lpr)
    nc = i // ic
    dummies, caps = _prepare(experts)
    m1, s81, sb1, bb1, gs1 = _proj_args(experts.w13, dtype, dummies)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    tmpl = [("T", dtype), ("MODE1", m1), ("MODE2", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
            ("TG", tg), ("IC", ic), ("LPR", lpr), ("U", u)]
    args = [x, inds, experts.w13.weight, s81, sb1, bb1, gs1, experts.w2.weight, s82, sb2, bb2, gs2, caps, rw]
    ntg = rows * k * nc
    return _kd(inputs=args, template=tmpl, grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
               output_shapes=[(rows, h)], output_dtypes=[mx.float32], init_value=0.0)[0]


# ---- dedup + preload: every lane issues all its weight loads before any math -------------
_E_SOURCE = r"""
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup float acts[ROWS * IC];
    threadgroup uint d_info[3];            // expert, distinct count, rows
    threadgroup uint d_rows[ROWS];
    threadgroup float d_coef[ROWS];
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    if (t < 16) lut2[t] = E2M1[t];
    constexpr uint NC = I / IC;
    constexpr uint NSG = TG / 32;
    uint tg = threadgroup_position_in_grid.x;
    uint c = tg % NC;
    uint ud = tg / NC;
    if (sgi == 0) {
        // distinct experts in order of first appearance (ROWS*K <= 32 slots, one per lane)
        uint e = (lane < ROWS * K) ? inds[lane] : 0xFFFFFFFFu;
        bool first = lane < ROWS * K;
        for (uint q = 0; q < ROWS * K; ++q) {
            uint eq = simd_shuffle(e, (ushort)q);
            if (q < lane && eq == e) first = false;
        }
        uint rank = simd_prefix_exclusive_sum(first ? 1u : 0u);
        uint nd = simd_sum(first ? 1u : 0u);
        uint mine = (first && rank == ud) ? e : 0xFFFFFFFFu;
        uint me = simd_min(mine);
        bool hit = lane < ROWS * K && e == me;
        uint hr = simd_prefix_exclusive_sum(hit ? 1u : 0u);
        if (hit) { d_rows[hr] = lane / K; d_coef[hr] = rw[lane]; }
        uint nr = simd_sum(hit ? 1u : 0u);
        if (lane == 0) { d_info[0] = me; d_info[1] = nd; d_info[2] = nr; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ud >= d_info[1]) return;
    uint e = d_info[0];
    uint nr = d_info[2];
    // phase 1: PP gate/up pairs per simdgroup; NW words per lane per weight row
    constexpr uint PP = IC / NSG;
    constexpr uint NW = H / 256;
    {
        uint32_t wv[PP][2][NW];
        float sc[PP][2][NW];
        float sbv[PP][2][NW], bbv[PP][2][NW];
        for (uint p = 0; p < PP; ++p) {
            uint i = c * IC + sgi + p * NSG;
            size_t rg = ((size_t)e * 2 * I + 2 * i);
            for (uint h2 = 0; h2 < 2; ++h2) {
                const device uint32_t* wrow = w1 + (rg + h2) * (H / 8);
                for (uint j = 0; j < NW; ++j) wv[p][h2][j] = wrow[lane + 32 * j];
            }
        }
        for (uint p = 0; p < PP; ++p) {
            uint i = c * IC + sgi + p * NSG;
            size_t rg = ((size_t)e * 2 * I + 2 * i);
            for (uint h2 = 0; h2 < 2; ++h2)
                for (uint j = 0; j < NW; ++j) {
                    uint v = lane + 32 * j;
                    if (MODE1 == 0) { sc[p][h2][j] = lut8[s81[(rg + h2) * (H / 16) + v / 2]]; }
                    else { sbv[p][h2][j] = float(sb1[(rg + h2) * (H / 64) + v / 8]);
                           bbv[p][h2][j] = float(bb1[(rg + h2) * (H / 64) + v / 8]); }
                }
        }
        for (uint p = 0; p < PP; ++p) {
            uint il = sgi + p * NSG;
            float acc[2][ROWS];
            for (uint h2 = 0; h2 < 2; ++h2) for (uint ri = 0; ri < ROWS; ++ri) acc[h2][ri] = 0.0f;
            for (uint j = 0; j < NW; ++j) {
                uint v = lane + 32 * j;
                for (uint h2 = 0; h2 < 2; ++h2) {
                    uint32_t w = wv[p][h2][j];
                    float q[8];
                    for (int b = 0; b < 8; ++b)
                        q[b] = (MODE1 == 0) ? lut2[(w >> (4 * b)) & 0xF] : float((w >> (4 * b)) & 0xF);
                    for (uint ri = 0; ri < ROWS; ++ri) {
                        if (ri < nr) {
                            const device T* xp = x + d_rows[ri] * H + v * 8;
                            float d = 0.0f, s = 0.0f;
                            for (int b = 0; b < 8; ++b) { float xv = float(xp[b]); d += xv * q[b]; s += xv; }
                            if (MODE1 == 0) acc[h2][ri] += d * sc[p][h2][j];
                            else acc[h2][ri] += sbv[p][h2][j] * d + bbv[p][h2][j] * s;
                        }
                    }
                }
            }
            float g[ROWS], u[ROWS];
            for (uint ri = 0; ri < ROWS; ++ri) { g[ri] = simd_sum(acc[0][ri]); u[ri] = simd_sum(acc[1][ri]); }
            if (lane == 0) {
                float gcap = caps[0], ucap = caps[1];
                float s = (MODE1 == 0) ? float(T(gs1[e] * (1.0f / 2688.0f))) : 1.0f;
                for (uint ri = 0; ri < nr; ++ri) {
                    float gb = float(T(g[ri])), ub = float(T(u[ri]));
                    if (MODE1 == 0) { gb = float(T(gb * s)); ub = float(T(ub * s)); }
                    float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                    float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                    acts[ri * IC + il] = float(T(o));
                }
            }
        }
    }
    // phase 2 loads are issued before the barrier (they do not depend on the activations)
    constexpr uint RPS = 32 / LPR;
    constexpr uint STEP = NSG * RPS;
    constexpr uint S = (H + STEP - 1) / STEP;
    uint sub = lane % LPR;
    uint rsub = lane / LPR;
    uint4 qv[S][U];
    float s0v[S][U], s1v[S][U];
    for (uint st = 0; st < S; ++st) {
        uint o = st * STEP + sgi * RPS + rsub;
        uint oc = o < H ? o : H - 1;
        size_t row = (size_t)e * H + oc;
        const device uint4* wr = (const device uint4*)(w2 + row * (I / 8) + c * (IC / 8));
        for (uint uu = 0; uu < U; ++uu) qv[st][uu] = wr[sub * U + uu];
    }
    for (uint st = 0; st < S; ++st) {
        uint o = st * STEP + sgi * RPS + rsub;
        uint oc = o < H ? o : H - 1;
        size_t row = (size_t)e * H + oc;
        for (uint uu = 0; uu < U; ++uu) {
            uint col = c * IC + (sub * U + uu) * 32;
            if (MODE2 == 0) {
                const device uint8_t* sp = s82 + row * (I / 16) + col / 16;
                s0v[st][uu] = lut8[sp[0]]; s1v[st][uu] = lut8[sp[1]];
            } else {
                s0v[st][uu] = float(sb2[row * (I / 64) + col / 64]);
                s1v[st][uu] = float(bb2[row * (I / 64) + col / 64]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gsc = (MODE2 == 0) ? gs2[e] * (1.0f / 2688.0f) : 1.0f;
    float res[S][ROWS];
    for (uint st = 0; st < S; ++st) {
        float acc[ROWS];
        for (uint ri = 0; ri < ROWS; ++ri) acc[ri] = 0.0f;
        for (uint uu = 0; uu < U; ++uu) {
            uint4 q4 = qv[st][uu];
            uint qq[4] = {q4.x, q4.y, q4.z, q4.w};
            float dq[32];
            for (int j = 0; j < 4; ++j)
                for (int b = 0; b < 8; ++b)
                    dq[8 * j + b] = (MODE2 == 0) ? lut2[(qq[j] >> (4 * b)) & 0xF] : float((qq[j] >> (4 * b)) & 0xF);
            uint base = (sub * U + uu) * 32;
            for (uint ri = 0; ri < ROWS; ++ri) {
                if (ri < nr) {
                    threadgroup const float* a = acts + ri * IC + base;
                    if (MODE2 == 0) {
                        float lo = 0.0f, hi = 0.0f;
                        for (int j = 0; j < 16; ++j) lo += a[j] * dq[j];
                        for (int j = 16; j < 32; ++j) hi += a[j] * dq[j];
                        acc[ri] += lo * s0v[st][uu] + hi * s1v[st][uu];
                    } else {
                        float d = 0.0f, s = 0.0f;
                        for (int j = 0; j < 32; ++j) { d += a[j] * dq[j]; s += a[j]; }
                        acc[ri] += s0v[st][uu] * d + s1v[st][uu] * s;
                    }
                }
            }
        }
        for (uint ri = 0; ri < ROWS; ++ri) {
            for (uint m = 1; m < LPR; m <<= 1) acc[ri] += simd_shuffle_xor(acc[ri], m);
            res[st][ri] = acc[ri];
        }
    }
    if (sub == 0) {
        for (uint st = 0; st < S; ++st) {
            uint o = st * STEP + sgi * RPS + rsub;
            if (o < H)
                for (uint ri = 0; ri < nr; ++ri)
                    atomic_fetch_add_explicit(&out[(size_t)d_rows[ri] * H + o], res[st][ri] * d_coef[ri] * gsc,
                                              memory_order_relaxed);
        }
    }
"""

_ke = mx.fast.metal_kernel(name="inkling_moe_fused_dp", input_names=_IN, output_names=["out"],
                           source=_E_SOURCE, header=_FHEADER, atomic_outputs=True)


def fused_experts_e(experts, x, inds, weights, stage=None, ic=64, lpr=2, tg=1024):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    nsg = tg // 32
    assert ic % (32 * lpr) == 0 and i % ic == 0 and ic % nsg == 0 and h % 256 == 0 and rows * k <= 32
    u = ic // (32 * lpr)
    nc = i // ic
    dummies, caps = _prepare(experts)
    m1, s81, sb1, bb1, gs1 = _proj_args(experts.w13, dtype, dummies)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    tmpl = [("T", dtype), ("MODE1", m1), ("MODE2", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
            ("TG", tg), ("IC", ic), ("LPR", lpr), ("U", u)]
    args = [x, inds, experts.w13.weight, s81, sb1, bb1, gs1, experts.w2.weight, s82, sb2, bb2, gs2, caps, rw]
    ntg = rows * k * nc
    return _ke(inputs=args, template=tmpl, grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
               output_shapes=[(rows, h)], output_dtypes=[mx.float32], init_value=0.0)[0]


# ---- G: per-(row, slot, chunk) threadgroups; a simdgroup's PP gate/up pairs share one
# activation load per step (2*PP independent weight words in flight), atomics after the loop.
_GHEADER = _FHEADER + r"""
template <typename T> inline void load8(const device T* p, thread float* o);
template <> inline void load8<bfloat>(const device bfloat* p, thread float* o) {
    uint4 u = *(const device uint4*)p;
    uint uu[4] = {u.x, u.y, u.z, u.w};
    for (int j = 0; j < 4; ++j) { o[2 * j] = as_type<float>(uu[j] << 16); o[2 * j + 1] = as_type<float>(uu[j] & 0xFFFF0000u); }
}
template <> inline void load8<half>(const device half* p, thread float* o) {
    uint4 u = *(const device uint4*)p;
    uint uu[4] = {u.x, u.y, u.z, u.w};
    for (int j = 0; j < 4; ++j) { float2 f = float2(as_type<half2>(uu[j])); o[2 * j] = f.x; o[2 * j + 1] = f.y; }
}
"""

_G_SOURCE = r"""
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup float acts[IC];
    uint t = thread_position_in_threadgroup.x;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    if (t < 16) lut2[t] = E2M1[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NC = I / IC;
    constexpr uint NSG = TG / 32;
    constexpr uint PP = IC / NSG;
    constexpr uint NW = H / 256;
    uint tg = threadgroup_position_in_grid.x;
    uint c = tg % NC;
    uint rk = tg / NC;
    uint r = rk / K;
    uint e = inds[rk];
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    const device T* xr = x + (size_t)r * H;
    {
        float acc[PP][2];
        for (uint p = 0; p < PP; ++p) { acc[p][0] = 0.0f; acc[p][1] = 0.0f; }
        for (uint j = 0; j < NW; ++j) {
            uint v = lane + 32 * j;
            uint32_t wv[PP][2];
            for (uint p = 0; p < PP; ++p) {
                size_t rg = (size_t)e * 2 * I + 2 * (c * IC + sgi + p * NSG);
                wv[p][0] = w1[rg * (H / 8) + v];
                wv[p][1] = w1[(rg + 1) * (H / 8) + v];
            }
            float xv[8];
            load8<T>(xr + v * 8, xv);
            float xs = 0.0f;
            if (MODE1 == 1) for (int b = 0; b < 8; ++b) xs += xv[b];
            for (uint p = 0; p < PP; ++p) {
                size_t rg = (size_t)e * 2 * I + 2 * (c * IC + sgi + p * NSG);
                for (uint h2 = 0; h2 < 2; ++h2) {
                    uint32_t w = wv[p][h2];
                    float d = 0.0f;
                    for (int b = 0; b < 8; ++b)
                        d += xv[b] * ((MODE1 == 0) ? lut2[(w >> (4 * b)) & 0xF] : float((w >> (4 * b)) & 0xF));
                    if (MODE1 == 0) acc[p][h2] += d * lut8[s81[(rg + h2) * (H / 16) + v / 2]];
                    else acc[p][h2] += float(sb1[(rg + h2) * (H / 64) + v / 8]) * d + float(bb1[(rg + h2) * (H / 64) + v / 8]) * xs;
                }
            }
        }
        for (uint p = 0; p < PP; ++p) {
            float g = simd_sum(acc[p][0]), u = simd_sum(acc[p][1]);
            if (lane == 0) {
                float gb = float(T(g)), ub = float(T(u));
                if (MODE1 == 0) {
                    float s = float(T(gs1[e] * (1.0f / 2688.0f)));
                    gb = float(T(gb * s)); ub = float(T(ub * s));
                }
                float gcap = caps[0], ucap = caps[1];
                float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                acts[sgi + p * NSG] = float(T(o));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint RPS = 32 / LPR;
    constexpr uint STEP = NSG * RPS;
    constexpr uint S = (H + STEP - 1) / STEP;
    uint sub = lane % LPR;
    uint rsub = lane / LPR;
    float coef = rw[rk];
    if (MODE2 == 0) coef *= gs2[e] * (1.0f / 2688.0f);
    float res[S];
    for (uint st = 0; st < S; ++st) {
        uint o = st * STEP + sgi * RPS + rsub;
        float acc = 0.0f;
        if (o < H) {
            size_t row = (size_t)e * H + o;
            const device uint4* wr = (const device uint4*)(w2 + row * (I / 8) + c * (IC / 8));
            for (uint uu = 0; uu < U; ++uu) {
                uint q4 = sub * U + uu;
                uint4 q = wr[q4];
                uint col = c * IC + q4 * 32;
                threadgroup const float* a = acts + q4 * 32;
                if (MODE2 == 0) {
                    const device uint8_t* sp = s82 + row * (I / 16) + col / 16;
                    acc += dot32_fp4_tg(a, q, lut2, lut8, lut8[sp[0]], lut8[sp[1]]);
                } else {
                    float2 d = dot32_int4_tg(a, q);
                    uint gidx = col / 64;
                    acc += float(sb2[row * (I / 64) + gidx]) * d.x + float(bb2[row * (I / 64) + gidx]) * d.y;
                }
            }
        }
        for (uint m = 1; m < LPR; m <<= 1) acc += simd_shuffle_xor(acc, m);
        res[st] = acc;
    }
    if (sub == 0)
        for (uint st = 0; st < S; ++st) {
            uint o = st * STEP + sgi * RPS + rsub;
            if (o < H) atomic_fetch_add_explicit(&out[(size_t)r * H + o], res[st] * coef, memory_order_relaxed);
        }
"""

_kg = mx.fast.metal_kernel(name="inkling_moe_fused_g", input_names=_IN, output_names=["out"],
                           source=_G_SOURCE, header=_GHEADER, atomic_outputs=True)


def fused_experts_g(experts, x, inds, weights, stage=None, ic=64, lpr=2, tg=1024):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    nsg = tg // 32
    assert ic % (32 * lpr) == 0 and i % ic == 0 and ic % nsg == 0 and h % 256 == 0
    u = ic // (32 * lpr)
    nc = i // ic
    dummies, caps = _prepare(experts)
    m1, s81, sb1, bb1, gs1 = _proj_args(experts.w13, dtype, dummies)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    tmpl = [("T", dtype), ("MODE1", m1), ("MODE2", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
            ("TG", tg), ("IC", ic), ("LPR", lpr), ("U", u)]
    args = [x, inds, experts.w13.weight, s81, sb1, bb1, gs1, experts.w2.weight, s82, sb2, bb2, gs2, caps, rw]
    ntg = rows * k * nc
    return _kg(inputs=args, template=tmpl, grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
               output_shapes=[(rows, h)], output_dtypes=[mx.float32], init_value=0.0)[0]


# ---- K2D: live K1, then w2 deduplicated per distinct expert ------------------------------
# threadgroup = (distinct expert u, block of OB output rows). The activations of the rows routed
# to u are staged in threadgroup memory (FP32); each w2 row is read once (LPR lanes per row,
# interleaved uint4 so the lanes of a row read contiguous bytes), applied to every routed row,
# rounded to BF16 per expert (stock gather_qmm rounding), weighted and atomically summed.
_K2D_HEADER = _HEADER + r"""
inline void dec32_fp4_alu(uint4 q, thread float* v) {   // value * 2^-14, exact
    uint qq[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            uint t = (qq[i] >> (4 * j)) & 0x000F000Fu;
            uint hb = ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12);
            float2 f = float2(as_type<half2>(hb));
            v[8 * i + j] = f.x; v[8 * i + j + 4] = f.y;
        }
}
inline void dec32_int4_alu(uint4 q, thread float* v) {
    uint qq[4] = {q.x, q.y, q.z, q.w};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            uint t = ((qq[i] >> (4 * j)) & 0x000F000Fu) | 0x64006400u;
            float2 f = float2(as_type<half2>(t)) - 1024.0f;
            v[8 * i + j] = f.x; v[8 * i + j + 4] = f.y;
        }
}
"""

_K2D_SOURCE = r"""
    threadgroup float lut8[256];
    threadgroup float4 xa[ROWS * (I / 4)];
    threadgroup uint d_info[3];
    threadgroup uint d_rows[ROWS];
    threadgroup uint d_slot[ROWS];
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    constexpr uint NOB = H / OB;
    uint tg = threadgroup_position_in_grid.x;
    uint ob = tg % NOB;
    uint ud = tg / NOB;
    if (sgi == 0) {
        uint e = (lane < ROWS * K) ? inds[lane] : 0xFFFFFFFFu;
        bool first = lane < ROWS * K;
        for (uint q = 0; q < ROWS * K; ++q) {
            uint eq = simd_shuffle(e, (ushort)q);
            if (q < lane && eq == e) first = false;
        }
        uint rank = simd_prefix_exclusive_sum(first ? 1u : 0u);
        uint nd = simd_sum(first ? 1u : 0u);
        uint me = simd_min((first && rank == ud) ? e : 0xFFFFFFFFu);
        bool hit = lane < ROWS * K && e == me;
        uint hr = simd_prefix_exclusive_sum(hit ? 1u : 0u);
        if (hit) { d_rows[hr] = lane / K; d_slot[hr] = lane % K; }
        uint nr = simd_sum(hit ? 1u : 0u);
        if (lane == 0) { d_info[0] = me; d_info[1] = nd; d_info[2] = nr; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ud >= d_info[1]) return;
    uint e = d_info[0];
    uint nr = d_info[2];
    // stage the routed rows' activations (bf16/half -> float)
    for (uint ri = 0; ri < nr; ++ri) {
        const device T* a = act + ((size_t)d_rows[ri] * K + d_slot[ri]) * I;
        for (uint j = t; j < I / 4; j += TG)
            xa[ri * (I / 4) + j] = float4(float(a[4 * j]), float(a[4 * j + 1]), float(a[4 * j + 2]), float(a[4 * j + 3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint RPS = 32 / LPR;           // output rows per simdgroup step
    constexpr uint NQ = I / 32;              // uint4 per w2 row
    constexpr uint QPL = NQ / LPR;           // uint4 per lane per row
    uint sub = lane % LPR, rsub = lane / LPR;
    float gsc = (MODE == 0) ? gs2[e] * (1.0f / 2688.0f) * 16384.0f : 1.0f;
    float gpost = (MODE == 0) ? gs2[e] * (1.0f / 2688.0f) : 1.0f;
    for (uint o0 = ob * OB + sgi * RPS; o0 < (ob + 1) * OB; o0 += (TG / 32) * RPS) {
        uint o = o0 + rsub;
        size_t row = (size_t)e * H + o;
        const device uint4* wr = (const device uint4*)(w + row * (I / 8));
        float acc[ROWS];
        for (uint ri = 0; ri < ROWS; ++ri) acc[ri] = 0.0f;
        for (uint qi = 0; qi < QPL; ++qi) {
            uint q4 = sub + qi * LPR;
            uint4 q = wr[q4];
            float s0, s1;
            if (MODE == 0) {
                ushort s2 = ((const device ushort*)(s8 + row * (I / 16)))[q4];
                s0 = lut8[s2 & 0xFF]; s1 = lut8[s2 >> 8];
            } else {
                s0 = float(sb[row * (I / 64) + q4 / 2]); s1 = float(bb[row * (I / 64) + q4 / 2]);
            }
            float v[32];
            if (MODE == 0) dec32_fp4_alu(q, v); else dec32_int4_alu(q, v);
            for (uint ri = 0; ri < ROWS; ++ri) {
                if (ri < nr) {
                    threadgroup const float4* a4 = xa + ri * (I / 4) + q4 * 8;
                    if (MODE == 0) {
                        float d0 = 0.0f, d1 = 0.0f;
                        for (int j = 0; j < 4; ++j) { float4 a = a4[j]; d0 += a.x * v[4*j] + a.y * v[4*j+1] + a.z * v[4*j+2] + a.w * v[4*j+3]; }
                        for (int j = 4; j < 8; ++j) { float4 a = a4[j]; d1 += a.x * v[4*j] + a.y * v[4*j+1] + a.z * v[4*j+2] + a.w * v[4*j+3]; }
                        acc[ri] += (d0 * s0 + d1 * s1) * 16384.0f;
                    } else {
                        float d = 0.0f, sx = 0.0f;
                        for (int j = 0; j < 8; ++j) { float4 a = a4[j]; d += a.x * v[4*j] + a.y * v[4*j+1] + a.z * v[4*j+2] + a.w * v[4*j+3]; sx += a.x + a.y + a.z + a.w; }
                        acc[ri] += s0 * d + s1 * sx;
                    }
                }
            }
        }
        for (uint ri = 0; ri < ROWS; ++ri)
            for (uint m = 1; m < LPR; m <<= 1) acc[ri] += simd_shuffle_xor(acc[ri], m);
        if (sub == 0)
            for (uint ri = 0; ri < nr; ++ri) {
                uint r = d_rows[ri];
                float coef = rw[r * K + d_slot[ri]] * gpost;
                atomic_fetch_add_explicit(&out[(size_t)r * H + o], float(T(acc[ri])) * coef, memory_order_relaxed);
            }
    }
"""

_k2d = mx.fast.metal_kernel(name="inkling_moe_w2_dedup", input_names=["act", "inds", "w", "s8", "sb", "bb", "gs2", "rw"],
                            output_names=["out"], source=_K2D_SOURCE, header=_K2D_HEADER, atomic_outputs=True)


def fused_experts_k2d(experts, x, inds, weights, stage=None, ob=32, lpr=4, tg=128, k1w=-1):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    assert h % ob == 0 and (i // 32) % lpr == 0 and rows * k <= 32
    if k1w >= 0:      # moe_wide's wide-load K1 (dedup = k1w)
        import moe_wide
        act = moe_wide.fused_experts_w(experts, x, inds, rw, stage="k1", dedup=k1w)
    else:
        act = _LIVE(experts, x, inds, rw, stage="k1")
    if stage == "k1":
        return act
    dummies, _ = _prepare(experts)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    ntg = rows * k * (h // ob)
    return _k2d(inputs=[act, inds, experts.w2.weight, s82, sb2, bb2, gs2, rw],
                template=[("T", dtype), ("MODE", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                          ("TG", tg), ("OB", ob), ("LPR", lpr)],
                grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
                output_shapes=[(rows, h)], output_dtypes=[mx.float32], init_value=0.0)[0]


# ---- P: K1 and K2 in one launch, pipelined per row ---------------------------------------
# Threadgroups take a ticket (atomic counter) and get their role from it: a schedule of
# segments [K1 row r] and [K2 row r]. K1 threadgroups are exactly the live K1 (8 simdgroups =
# 8 intermediate units of one (row, slot)); when done they bump a per-row counter. K2 threadgroups
# (8 output columns of one row, live K2 math) wait for their row's counter, stage that row's
# activations in threadgroup memory, then run. Because roles follow ticket order, a K2
# threadgroup exists only after every K1 threadgroup it waits on has started, so the wait cannot
# deadlock on residency. Cross-threadgroup data goes through coherent(device) pointers. A capped
# spin sets ctr[7] instead of hanging. The K2 schedule lag (LAG rows) sets how far K2 trails.
_P_SOURCE = r"""
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup T xs[I];
    threadgroup uint role[2];
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    device atomic_uint* cnt = (device atomic_uint*)ctr;
    coherent(device) device T* actc = (coherent(device) device T*)act;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    if (t < 16) lut2[t] = E2M1[t];
    constexpr uint N1R = K * I / (TG / 32);
    constexpr uint N2R = H / (TG / 32);
    if (t == 0) {
        uint tk = TICKET ? atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) : threadgroup_position_in_grid.x;
        uint base = 0, rl = 0, li = 0;
        for (uint s = 0; s < 2 * ROWS; ++s) {
            uint code = sched[s];
            uint n = (code >> 4) ? N2R : N1R;
            if (tk >= base && tk < base + n) { rl = code; li = tk - base; }
            base += n;
        }
        role[0] = rl; role[1] = li;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint code = role[0], li = role[1];
    uint r = code & 15;
    if ((code >> 4) == 0) {
        // ---- K1 role (live K1, one (row, slot), 8 intermediate units) ----
        uint gsg = (r * N1R + li) * (TG / 32) + sgi;      // global simdgroup in live K1 numbering
        uint i = gsg % I;
        uint rk = gsg / I;
        uint e = inds[rk];
        const device T* xr = x + (size_t)r * H;
        size_t rg = ((size_t)e * 2 * I + 2 * i);
        const device uint32_t* wg = w1 + rg * (H / 8);
        const device uint32_t* wu = wg + H / 8;
        float g, u;
        if (MODE1 == 0) {
            g = row_dot<0, H, T, 1>(xr, wg, s81 + rg * (H / 16), xr, xr, lane, lut2, lut8);
            u = row_dot<0, H, T, 1>(xr, wu, s81 + (rg + 1) * (H / 16), xr, xr, lane, lut2, lut8);
        } else {
            g = row_dot<1, H, T, 1>(xr, wg, s81, sb1 + rg * (H / 64), bb1 + rg * (H / 64), lane, lut2, lut8);
            u = row_dot<1, H, T, 1>(xr, wu, s81, sb1 + (rg + 1) * (H / 64), bb1 + (rg + 1) * (H / 64), lane, lut2, lut8);
        }
        if (lane == 0) {
            float gb = float(T(g)), ub = float(T(u));
            if (MODE1 == 0) {
                float s = float(T(gs1[e] * (1.0f / 2688.0f)));
                gb = float(T(gb * s)); ub = float(T(ub * s));
            }
            float gcap = caps[0], ucap = caps[1];
            float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
            float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
            actc[(size_t)rk * I + i] = T(o);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (t == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_fetch_add_explicit(cnt + CS * (1 + r) + (li % CS), 1u, memory_order_relaxed);
        }
        return;
    }
    // ---- K2 role: wait for row r, stage its activations, live K2 math ----
    if (NOK2) return;
    if (t == 0) {
        uint spins = 0;
        for (uint q = 0; q < CS; ++q) {
            uint need = N1R / CS + (q < N1R % CS ? 1u : 0u);
            while (atomic_load_explicit(cnt + CS * (1 + r) + q, memory_order_relaxed) < need) {
                if (++spins > SPIN_CAP) { atomic_store_explicit(cnt + 1, 1u, memory_order_relaxed); break; }
            }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint o = li * (TG / 32) + sgi;
    float total = 0.0f;
    for (uint k = 0; k < K; ++k) {
        if (k) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = t; j < I; j += TG) xs[j] = actc[((size_t)r * K + k) * I + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rk = r * K + k;
        uint e = inds[rk];
        threadgroup const T* a = xs;
        size_t row = (size_t)e * H + o;
        const device uint32_t* wr = w2 + row * (I / 8);
        float acc = 0.0f;
        for (uint v = lane; v < I / 8; v += 32) {
            uint32_t wv = wr[v];
            threadgroup const T* xp = a + v * 8;
            if (MODE2 == 0) {
                float d = 0.0f;
                for (int j = 0; j < 8; ++j) d += float(xp[j]) * lut2[(wv >> (4 * j)) & 0xF];
                acc += d * lut8[s82[row * (I / 16) + v / 2]];
            } else {
                float d = 0.0f, s = 0.0f;
                for (int j = 0; j < 8; ++j) { float xv = float(xp[j]); d += xv * float((wv >> (4 * j)) & 0xF); s += xv; }
                uint g = v / 8;
                acc += float(sb2[row * (I / 64) + g]) * d + float(bb2[row * (I / 64) + g]) * s;
            }
        }
        float z = simd_sum(acc);
        float coef = rw[rk];
        if (MODE2 == 0) coef *= gs2[e] * (1.0f / 2688.0f);
        total += float(T(z)) * coef;
    }
    if (lane == 0) out[(size_t)r * H + o] = total;
"""

_kp = mx.fast.metal_kernel(
    name="inkling_moe_pipelined",
    input_names=["x", "inds", "w1", "s81", "sb1", "bb1", "gs1", "w2", "s82", "sb2", "bb2", "gs2", "caps", "rw", "sched"],
    output_names=["out", "act", "ctr"], source=_P_SOURCE, header=_HEADER)


def _schedule(rows, lag):
    order = []
    k2 = 0
    for r in range(rows):
        order.append(r)                      # K1 row r
        while k2 < rows and k2 <= r - lag:
            order.append(16 + k2); k2 += 1
    order += [16 + j for j in range(k2, rows)]
    return order


def fused_experts_p(experts, x, inds, weights, stage=None, lag=None, spin=1 << 22, check=0, ticket=1, cs=32, nok2=0):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    tg = 256
    assert rows <= 6 and (k * i) % 8 == 0 and h % 8 == 0
    lag = rows if lag is None else lag
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    dummies, caps = _prepare(experts)
    key = f"_p_sched_{rows}_{lag}"
    sched = experts.__dict__.get(key)
    if sched is None:
        s = _schedule(rows, lag)
        sched = mx.array(s + [0] * (4096 - len(s)), dtype=mx.uint32)   # big enough to stay `device`
        mx.eval(sched)
        object.__setattr__(experts, key, sched)
    m1, s81, sb1, bb1, gs1 = _proj_args(experts.w13, dtype, dummies)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    ntg = rows * (k * i // 8 + h // 8)
    out, act, ctr = _kp(
        inputs=[x, inds, experts.w13.weight, s81, sb1, bb1, gs1, experts.w2.weight, s82, sb2, bb2, gs2, caps, rw, sched],
        template=[("T", dtype), ("MODE1", m1), ("MODE2", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                  ("TG", tg), ("SPIN_CAP", spin), ("TICKET", bool(ticket)), ("CS", cs), ("NOK2", bool(nok2))],
        grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(rows, h), (rows * k * i,), (cs * (rows + 1),)], output_dtypes=[mx.float32, dtype, mx.uint32],
        init_value=0)
    if check:
        return out, ctr
    return out


# ---- K2Q: live K1, then w2 with RPS output rows per lane group sharing the activation loads
# (MLX qmv style). A simdgroup = 32/L lane groups of L lanes; each group owns RPS consecutive
# output columns of one row and walks the I/8 weight words of each slot in steps of L, loading
# the 8 activations once per word for all RPS rows. Slot results are rounded to BF16 and summed in
# slot order (stock rounding points; FP32 summation order inside a dot differs from live K2).
_K2Q_SOURCE = r"""
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    uint t = thread_position_in_threadgroup.x;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    if (t < 16) lut2[t] = E2M1[t];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint G = 32 / L;                      // lane groups per simdgroup
    constexpr uint OPS = G * RPS;                   // output columns per simdgroup
    uint lane = thread_index_in_simdgroup;
    uint gsg = threadgroup_position_in_grid.x * (TG / 32) + simdgroup_index_in_threadgroup;
    if (gsg >= ROWS * (H / OPS)) return;
    uint r = gsg / (H / OPS);
    uint grp = lane / L, sl = lane % L;
    uint o0 = (gsg % (H / OPS)) * OPS + grp * RPS;
    float total[RPS];
    for (uint q = 0; q < RPS; ++q) total[q] = 0.0f;
    for (uint k = 0; k < K; ++k) {
        uint rk = r * K + k;
        uint e = inds[rk];
        const device T* a = act + (size_t)rk * I;
        float acc[RPS];
        for (uint q = 0; q < RPS; ++q) acc[q] = 0.0f;
        for (uint v = sl; v < I / 8; v += L) {
            uint32_t wv[RPS];
            for (uint q = 0; q < RPS; ++q) wv[q] = w[((size_t)e * H + o0 + q) * (I / 8) + v];
            float xv[8];
            load8<T>(a + v * 8, xv);
            float xs = 0.0f;
            if (MODE == 1) for (int b = 0; b < 8; ++b) xs += xv[b];
            for (uint q = 0; q < RPS; ++q) {
                size_t row = (size_t)e * H + o0 + q;
                float d = 0.0f;
                for (int b = 0; b < 8; ++b)
                    d += xv[b] * ((MODE == 0) ? lut2[(wv[q] >> (4 * b)) & 0xF] : float((wv[q] >> (4 * b)) & 0xF));
                if (MODE == 0) acc[q] += d * lut8[s8[row * (I / 16) + v / 2]];
                else acc[q] += float(sb[row * (I / 64) + v / 8]) * d + float(bb[row * (I / 64) + v / 8]) * xs;
            }
        }
        float coef = rw[rk];
        if (MODE == 0) coef *= gscale[e] * (1.0f / 2688.0f);
        for (uint q = 0; q < RPS; ++q) {
            float z = acc[q];
            for (uint m = L / 2; m > 0; m >>= 1) z += simd_shuffle_xor(z, m);
            total[q] += float(T(z)) * coef;
        }
    }
    if (sl == 0)
        for (uint q = 0; q < RPS; ++q) out[(size_t)r * H + o0 + q] = total[q];
"""

_k2q = mx.fast.metal_kernel(name="inkling_moe_w2_q", input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw"],
                            output_names=["out"], source=_K2Q_SOURCE, header=_GHEADER)


def fused_experts_k2q(experts, x, inds, weights, stage=None, rps=4, l=32, tg=256):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    ops = (32 // l) * rps
    assert h % ops == 0
    act = _LIVE(experts, x, inds, rw, stage="k1")
    if stage == "k1":
        return act
    dummies, _ = _prepare(experts)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    nsg = rows * (h // ops)
    return _k2q(inputs=[act, inds, experts.w2.weight, s82, sb2, bb2, gs2, rw],
                template=[("T", dtype), ("MODE", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                          ("TG", tg), ("RPS", rps), ("L", l)],
                grid=(-(-nsg * 32 // tg) * tg, 1, 1), threadgroup=(tg, 1, 1),
                output_shapes=[(rows, h)], output_dtypes=[mx.float32])[0]


def install(model) -> int:
    """Swap the live expert pair (moe.py's patched Inkling2MoE call looks up moe.fused_experts at
    call time) for the deduplicated K1D + K2D pair on verify blocks of 2 or more rows with at
    most 32 (row, slot) pairs; single rows and larger blocks keep the live pair. Only applies
    where moe.py is installed (looped checkpoints). Experiment overrides:
    INKLING_MOE_IMPL="name@k=v+k=v" (multi-row), INKLING_MOE_IMPL1 (single row)."""
    spec = os.environ.get("INKLING_MOE_IMPL", "fused_experts_dd")
    spec1 = os.environ.get("INKLING_MOE_IMPL1", "")

    def parse(sp):
        if not sp:
            return None
        name, _, extra = sp.partition("@")
        kw = {k: int(v) for k, v in (kv.split("=") for kv in filter(None, extra.split("+")))}
        f = globals()[name]
        return lambda e, x, i, w: f(e, x, i, w, **kw)

    multi, single = parse(spec), parse(spec1)

    def chosen(experts, x, inds, weights, stage=None):
        if stage is None:
            rows, k = inds.shape
            f = single if rows == 1 else (multi if rows * k <= 32 and x.shape[-1] % 256 == 0 else None)
            if f is not None:
                return f(experts, x, inds, weights)
        return _LIVE(experts, x, inds, weights, stage=stage)

    _moe.fused_experts = chosen
    print(f"inkling-kernels: moe_fused multi-row {spec or 'live'}, single-row {spec1 or 'live'}")
    return 1


# ---- K1D: w13 + SwiGLU deduplicated per distinct expert (K2D's structure) -----------------
# threadgroup = (distinct expert u, block of IB intermediate units); a lane group of LPR lanes owns
# one unit (its gate and up rows, interleaved uint4 so a group reads contiguous bytes); the x rows
# routed to u are staged in threadgroup memory as raw T. Each weight word is decoded once for
# all routed rows. Rounding points as stock (gather_qmm output, tensor scale, SwiGLU in FP32).
_K1D_SOURCE = r"""
    threadgroup float lut8[256];
    threadgroup uint4 xs4[ROWS * (H / 8)];          // raw T, 8 per uint4
    threadgroup uint d_info[3];
    threadgroup uint d_rows[ROWS];
    threadgroup uint d_slot[ROWS];
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sgi = simdgroup_index_in_threadgroup;
    for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
    constexpr uint NIB = I / IB;
    uint tg = threadgroup_position_in_grid.x;
    uint ib = tg % NIB;
    uint ud = tg / NIB;
    if (sgi == 0) {
        uint e = (lane < ROWS * K) ? inds[lane] : 0xFFFFFFFFu;
        bool first = lane < ROWS * K;
        for (uint q = 0; q < ROWS * K; ++q) {
            uint eq = simd_shuffle(e, (ushort)q);
            if (q < lane && eq == e) first = false;
        }
        uint rank = simd_prefix_exclusive_sum(first ? 1u : 0u);
        uint nd = simd_sum(first ? 1u : 0u);
        uint me = simd_min((first && rank == ud) ? e : 0xFFFFFFFFu);
        bool hit = lane < ROWS * K && e == me;
        uint hr = simd_prefix_exclusive_sum(hit ? 1u : 0u);
        if (hit) { d_rows[hr] = lane / K; d_slot[hr] = lane % K; }
        uint nr = simd_sum(hit ? 1u : 0u);
        if (lane == 0) { d_info[0] = me; d_info[1] = nd; d_info[2] = nr; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ud >= d_info[1]) return;
    uint e = d_info[0];
    uint nr = d_info[2];
    for (uint ri = 0; ri < nr; ++ri) {
        const device uint4* xr = (const device uint4*)(x + (size_t)d_rows[ri] * H);
        for (uint j = t; j < H / 8; j += TG) xs4[ri * (H / 8) + j] = xr[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint G = 32 / LPR;                    // units per simdgroup step
    constexpr uint NQ = H / 32;                     // uint4 per weight row
    constexpr uint QPL = NQ / LPR;
    uint sub = lane % LPR, grp = lane / LPR;
    float post = (MODE == 0) ? float(T(gs1[e] * (1.0f / 2688.0f))) : 1.0f;
    float gcap = caps[0], ucap = caps[1];
    for (uint u0 = ib * IB + sgi * G; u0 < (ib + 1) * IB; u0 += (TG / 32) * G) {
        uint i = u0 + grp;
        size_t rg = (size_t)e * 2 * I + 2 * i;
        float acc[2][ROWS];
        for (uint h2 = 0; h2 < 2; ++h2) for (uint ri = 0; ri < ROWS; ++ri) acc[h2][ri] = 0.0f;
        for (uint qi = 0; qi < QPL; ++qi) {
            uint q4 = sub + qi * LPR;
            for (uint h2 = 0; h2 < 2; ++h2) {
                size_t row = rg + h2;
                uint4 q = ((const device uint4*)(w + row * (H / 8)))[q4];
                float s0, s1;
                if (MODE == 0) {
                    ushort s2 = ((const device ushort*)(s8 + row * (H / 16)))[q4];
                    s0 = lut8[s2 & 0xFF]; s1 = lut8[s2 >> 8];
                } else {
                    s0 = float(sb[row * (H / 64) + q4 / 2]); s1 = float(bb[row * (H / 64) + q4 / 2]);
                }
                float v[32];
                if (MODE == 0) dec32_fp4_alu(q, v); else dec32_int4_alu(q, v);
                for (uint ri = 0; ri < ROWS; ++ri) {
                    if (ri < nr) {
                        threadgroup const uint4* xp = xs4 + ri * (H / 8) + q4 * 4;
                        float xv[32];
                        for (int j = 0; j < 4; ++j) {
                            uint4 u = xp[j];
                            uint uu[4] = {u.x, u.y, u.z, u.w};
                            for (int b = 0; b < 4; ++b) {
                                if (is_same<T, bfloat>::value) {
                                    xv[8 * j + 2 * b] = as_type<float>(uu[b] << 16);
                                    xv[8 * j + 2 * b + 1] = as_type<float>(uu[b] & 0xFFFF0000u);
                                } else {
                                    float2 f = float2(as_type<half2>(uu[b]));
                                    xv[8 * j + 2 * b] = f.x; xv[8 * j + 2 * b + 1] = f.y;
                                }
                            }
                        }
                        if (MODE == 0) {
                            float d0 = 0.0f, d1 = 0.0f;
                            for (int j = 0; j < 16; ++j) d0 += xv[j] * v[j];
                            for (int j = 16; j < 32; ++j) d1 += xv[j] * v[j];
                            acc[h2][ri] += (d0 * s0 + d1 * s1) * 16384.0f;
                        } else {
                            float d = 0.0f, sx = 0.0f;
                            for (int j = 0; j < 32; ++j) { d += xv[j] * v[j]; sx += xv[j]; }
                            acc[h2][ri] += s0 * d + s1 * sx;
                        }
                    }
                }
            }
        }
        for (uint h2 = 0; h2 < 2; ++h2)
            for (uint ri = 0; ri < ROWS; ++ri)
                for (uint m = 1; m < LPR; m <<= 1) acc[h2][ri] += simd_shuffle_xor(acc[h2][ri], m);
        if (sub == 0)
            for (uint ri = 0; ri < nr; ++ri) {
                float gb = float(T(acc[0][ri])), ub = float(T(acc[1][ri]));
                if (MODE == 0) { gb = float(T(gb * post)); ub = float(T(ub * post)); }
                float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                act[((size_t)d_rows[ri] * K + d_slot[ri]) * I + i] = T(o);
            }
    }
"""

_k1d = mx.fast.metal_kernel(name="inkling_moe_w13_dedup", input_names=["x", "inds", "w", "s8", "sb", "bb", "gs1", "caps"],
                            output_names=["act"], source=_K1D_SOURCE, header=_K2D_HEADER)


def k1_dedup(experts, x, inds, ib=16, lpr=8, tg=128):
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    assert i % ib == 0 and (h // 32) % lpr == 0 and rows * k <= 32 and h % 8 == 0
    dummies, caps = _prepare(experts)
    m1, s81, sb1, bb1, gs1 = _proj_args(experts.w13, dtype, dummies)
    ntg = rows * k * (i // ib)
    return _k1d(inputs=[x, inds, experts.w13.weight, s81, sb1, bb1, gs1, caps],
                template=[("T", dtype), ("MODE", m1), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                          ("TG", tg), ("IB", ib), ("LPR", lpr)],
                grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
                output_shapes=[(rows, k, i)], output_dtypes=[dtype])[0]


def fused_experts_dd(experts, x, inds, weights, stage=None, ib=16, lpr1=8, tg1=128, ob=32, lpr=4, tg=128):
    """K1D + K2D."""
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    rw = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    act = k1_dedup(experts, x, inds, ib=ib, lpr=lpr1, tg=tg1)
    if stage == "k1":
        return act
    dummies, _ = _prepare(experts)
    m2, s82, sb2, bb2, gs2 = _proj_args(experts.w2, dtype, dummies)
    ntg = rows * k * (h // ob)
    return _k2d(inputs=[act, inds, experts.w2.weight, s82, sb2, bb2, gs2, rw],
                template=[("T", dtype), ("MODE", m2), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                          ("TG", tg), ("OB", ob), ("LPR", lpr)],
                grid=(ntg * tg, 1, 1), threadgroup=(tg, 1, 1),
                output_shapes=[(rows, h)], output_dtypes=[mx.float32], init_value=0.0)[0]


def install_text_model(text_model) -> int:
    """Server hook entry (omlx_hook): list after `moe` in INKLING_KERNELS."""
    n = sum(1 for layer in text_model.layers if layer.mlp.__dict__.get("_inkling_fused"))
    if n:
        install(text_model)
    return n
