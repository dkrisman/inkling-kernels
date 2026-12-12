"""Expert kernels deduplicated per distinct expert for wide verify blocks (``INKLING_MOE_DD``).

At 8 and 16 rows a verify block routes 64 / 128 (row, slot) pairs to ~30 / ~43 distinct experts
(real text; one expert often takes most rows). The live pair (K1 + K2C) does one simdgroup of
work per (row, slot): weight loads, scale loads and the 4-bit decode are repeated for every row
that shares an expert, and its cost grows linearly with rows (K1 135 / 269 us, K2C 87 / 183 us
per visit at 8 / 16 rows).

Here a threadgroup owns one distinct expert (the ud-th present expert id, from a bitmap of the
routed ids) and a block of output units. Each lane decodes its weight words once and applies them
to every routed row (RC rows per pass). Every per-row dot keeps the live kernels' per-lane order
(words lane, lane + 32, ...; the same statement shapes), then the same simd_sum, so the values
are bit-identical to K1 / K2C:

- K1W: w13 + SwiGLU for every routed (row, slot), writing ``act`` in the live layout.
- K2W: w2 per routed (row, slot), writing T(z) to a [S, H] buffer.
- KS:  the slot-order weighted sum, the MLP short conv and the residual (K2C's tail).

With ``INKLING_MOE_FAST`` the live kernels add each word's eight products in pairs (j, j+4); these kernels add them
0..7 unless ``INKLING_MOE_DD_PAIR=1``, so under FAST the bit-identity above holds only with that switch.

``INKLING_MOE_DD``: "0" off, "k1" K1W + live K2C, "all" K1W + K2W + KS; used for rows >=
``INKLING_MOE_DD_MIN`` (default 5; the live K2E covers 1-4 rows).
"""

from __future__ import annotations

import os

import mlx.core as mx

import moe

MODE_DD = os.environ.get("INKLING_MOE_DD", "0")
DD_MIN = int(os.environ.get("INKLING_MOE_DD_MIN", "5"))
K1_TG = int(os.environ.get("INKLING_MOE_DD_K1TG", "256"))
K1_RC = int(os.environ.get("INKLING_MOE_DD_K1RC", "4"))
K1_UPS = int(os.environ.get("INKLING_MOE_DD_K1UPS", "1"))     # units per simdgroup
K1_UX = int(os.environ.get("INKLING_MOE_DD_K1UX", "1"))       # K1X: units per simdgroup sharing x loads (1 = K1W)
K2_TG = int(os.environ.get("INKLING_MOE_DD_K2TG", "256"))
K2_RC = int(os.environ.get("INKLING_MOE_DD_K2RC", "4"))
K2_OPS = int(os.environ.get("INKLING_MOE_DD_K2OPS", "2"))     # output channels per simdgroup
K2_G = int(os.environ.get("INKLING_MOE_DD_K2G", "2"))         # of them interleaved
XV = int(os.environ.get("INKLING_MOE_DD_XV", "0"))         # 16-byte activation loads (slower)
KS_OB = int(os.environ.get("INKLING_MOE_DD_KSOB", "32"))
STATS = {"dd": 0}
# The eight products of a dot in the fast decode's order (INKLING_MOE_FAST: pairs (j, j+4), see moe.dot8_fp4 /
# dot8_int4) instead of 0..7, so that these kernels match the kernels of narrower blocks bit for bit under FAST as
# well. Off, or without FAST: 0..7, which matches the table decode.
PAIR = os.environ.get("INKLING_MOE_DD_PAIR", "0") == "1"

_PAIR_REPS = [
    # K1W (nvfp4, affine)
    ("for (int j = 0; j < 8; ++j) { ag += xv[j] * fg[j]; au += xv[j] * fu[j]; }",
     "for (int j = 0; j < 4; ++j) { ag += xv[j] * fg[j] + xv[j + 4] * fg[j + 4]; au += xv[j] * fu[j] + xv[j + 4] * fu[j + 4]; }"),
    ("for (int j = 0; j < 8; ++j) { ag += xv[j] * fg[j]; au += xv[j] * fu[j]; sx += xv[j]; }",
     "for (int j = 0; j < 4; ++j) { ag += xv[j] * fg[j] + xv[j + 4] * fg[j + 4]; au += xv[j] * fu[j] + xv[j + 4] * fu[j + 4]; sx += xv[j] + xv[j + 4]; }"),
    # K1X
    ("for (int j = 0; j < 8; ++j) { ag += xv[c][j] * fg[j]; au += xv[c][j] * fu[j]; }",
     "for (int j = 0; j < 4; ++j) { ag += xv[c][j] * fg[j] + xv[c][j + 4] * fg[j + 4]; au += xv[c][j] * fu[j] + xv[c][j + 4] * fu[j + 4]; }"),
    ("for (int j = 0; j < 8; ++j) { ag += xv[c][j] * fg[j]; au += xv[c][j] * fu[j]; sx += xv[c][j]; }",
     "for (int j = 0; j < 4; ++j) { ag += xv[c][j] * fg[j] + xv[c][j + 4] * fg[j + 4]; au += xv[c][j] * fu[j] + xv[c][j + 4] * fu[j + 4]; sx += xv[c][j] + xv[c][j + 4]; }"),
    # K2W, K2X (and K2X's shared-forward variants, which are built from its source)
    ("for (int j = 0; j < 8; ++j) a += xv[j] * f[g][j];",
     "for (int j = 0; j < 4; ++j) a += xv[j] * f[g][j] + xv[j + 4] * f[g][j + 4];"),
    ("for (int j = 0; j < 8; ++j) s += xv[j];", "for (int j = 0; j < 4; ++j) s += xv[j] + xv[j + 4];"),
    ("for (int j = 0; j < 8; ++j) sx += xv[j];", "for (int j = 0; j < 4; ++j) sx += xv[j] + xv[j + 4];"),
]


def _order(src: str, sums: int) -> str:
    """A kernel source with its `sums` accumulation loops in the pair order (PAIR and FAST), else unchanged."""
    if not (PAIR and moe.FP4_FAST):
        return src
    n = 0
    for a, b in _PAIR_REPS:
        n += src.count(a)
        src = src.replace(a, b)
    assert n == sums, (n, sums)
    return src

# ud-th present expert (ascending id) and its routed slots; TG >= S threads; all threads of a
# threadgroup leave together when ud is past the distinct count.
_PRO = """
    threadgroup atomic_uint d_bm[E / 32];
    threadgroup atomic_uint d_n;
    threadgroup uint d_slot[S];
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    const uint tid = thread_position_in_threadgroup.x;
    for (uint j = tid; j < 256; j += TG) lut8[j] = E4M3[j];
    if (tid < 16) lut2[tid] = E2M1[tid];
    if (tid < E / 32) atomic_store_explicit(&d_bm[tid], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&d_n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint my_e = 0xFFFFFFFFu;
    if (tid < S) {
        my_e = inds[tid];
        atomic_fetch_or_explicit(&d_bm[my_e / 32], 1u << (my_e % 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint me = 0xFFFFFFFFu, seen = 0;
    for (uint j = 0; j < E / 32; ++j) {
        uint b = atomic_load_explicit(&d_bm[j], memory_order_relaxed);
        uint c = popcount(b);
        if (me == 0xFFFFFFFFu && ud < seen + c) {
            for (uint q = ud - seen; q > 0; --q) b &= b - 1;
            me = j * 32 + ctz(b);
        }
        seen += c;
    }
    if (me == 0xFFFFFFFFu) return;
    if (tid < S && my_e == me) d_slot[atomic_fetch_add_explicit(&d_n, 1u, memory_order_relaxed)] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nr = atomic_load_explicit(&d_n, memory_order_relaxed);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
"""


def _k1w_source() -> str:
    return """
    constexpr uint NSG = TG / 32;
    constexpr uint NB = I / (NSG * UPS);
    const uint ud = threadgroup_position_in_grid.x / NB;
    const uint blk = threadgroup_position_in_grid.x % NB;
""" + _PRO + """
    const uint e = me;
    float post = 1.0f;
    if (MODE == 0) post = float(T(gscale[e] * (1.0f / 2688.0f)));   // post_scale cast to T
    const float gcap = caps[0], ucap = caps[1];
    for (uint ui = 0; ui < UPS; ++ui) {
        const uint i = (blk * NSG + sg) * UPS + ui;
        const size_t rg = (size_t)e * 2 * I + 2 * i;      // gate row; up row = rg + 1
        const device uint32_t* wg = w + rg * (H / 8);
        const device uint32_t* wu = wg + H / 8;
        for (uint r0 = 0; r0 < nr; r0 += RC) {
            float cg[RC], cu[RC];
            const device T* xr[RC];
            for (uint c = 0; c < RC; ++c) {
                cg[c] = 0.0f; cu[c] = 0.0f;
                const uint sl = d_slot[min(r0 + c, nr - 1)];
                xr[c] = x + (size_t)(sl / K) * H;
            }
            for (uint v = lane; v < H / 8; v += 32) {
                const uint32_t qg = wg[v], qu = wu[v];
                if (MODE == 0) {
                    float fg[8], fu[8];
                    for (int j = 0; j < 8; ++j) { fg[j] = lut2[(qg >> (4 * j)) & 0xF]; fu[j] = lut2[(qu >> (4 * j)) & 0xF]; }
                    const float sgv = lut8[s8[rg * (H / 16) + v / 2]];
                    const float suv = lut8[s8[(rg + 1) * (H / 16) + v / 2]];
                    for (uint c = 0; c < RC; ++c) {
                        if (r0 + c < nr) {
                            float xv[8];
                            ld8<T, XV>(xr[c] + v * 8, xv);
                            float ag = 0.0f, au = 0.0f;
                            for (int j = 0; j < 8; ++j) { ag += xv[j] * fg[j]; au += xv[j] * fu[j]; }
                            cg[c] += ag * sgv;
                            cu[c] += au * suv;
                        }
                    }
                } else {
                    float fg[8], fu[8];
                    for (int j = 0; j < 8; ++j) { fg[j] = float((qg >> (4 * j)) & 0xF); fu[j] = float((qu >> (4 * j)) & 0xF); }
                    const uint gi = v / 8;
                    const float sbg = float(sb[rg * (H / 64) + gi]), bbg = float(bb[rg * (H / 64) + gi]);
                    const float sbu = float(sb[(rg + 1) * (H / 64) + gi]), bbu = float(bb[(rg + 1) * (H / 64) + gi]);
                    for (uint c = 0; c < RC; ++c) {
                        if (r0 + c < nr) {
                            float xv[8];
                            ld8<T, XV>(xr[c] + v * 8, xv);
                            float ag = 0.0f, au = 0.0f, sx = 0.0f;
                            for (int j = 0; j < 8; ++j) { ag += xv[j] * fg[j]; au += xv[j] * fu[j]; sx += xv[j]; }
                            cg[c] += sbg * ag + bbg * sx;
                            cu[c] += sbu * au + bbu * sx;
                        }
                    }
                }
            }
            for (uint c = 0; c < RC; ++c) {
                if (r0 + c < nr) {
                    const float g = simd_sum(cg[c]);
                    const float u = simd_sum(cu[c]);
                    if (lane == 0) {
                        float gb = float(T(g)), ub = float(T(u));          // gather_qmm output dtype
                        if (MODE == 0) { gb = float(T(gb * post)); ub = float(T(ub * post)); }
                        const float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                        const float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                        act[(size_t)d_slot[r0 + c] * I + i] = T(o);
                    }
                }
            }
        }
    }
"""


def _k2w_source() -> str:
    return """
    constexpr uint NSG = TG / 32;
    constexpr uint NB = H / (NSG * OPS);
    const uint ud = threadgroup_position_in_grid.x / NB;
    const uint blk = threadgroup_position_in_grid.x % NB;
""" + _PRO + """
    const uint e = me;
    for (uint oi0 = 0; oi0 < OPS; oi0 += G) {
        size_t row[G];
        const device uint32_t* wr[G];
        for (uint g = 0; g < G; ++g) {
            row[g] = (size_t)e * H + (blk * NSG + sg) * OPS + oi0 + g;
            wr[g] = w + row[g] * (I / 8);
        }
        for (uint r0 = 0; r0 < nr; r0 += RC) {
            float cc[G][RC];
            const device T* ar[RC];
            for (uint c = 0; c < RC; ++c) {
                for (uint g = 0; g < G; ++g) cc[g][c] = 0.0f;
                ar[c] = act + (size_t)d_slot[min(r0 + c, nr - 1)] * I;
            }
            for (uint v = lane; v < I / 8; v += 32) {
                uint32_t q[G];
                for (uint g = 0; g < G; ++g) q[g] = wr[g][v];
                if (MODE == 0) {
                    float f[G][8], sv[G];
                    for (uint g = 0; g < G; ++g) {
                        for (int j = 0; j < 8; ++j) f[g][j] = lut2[(q[g] >> (4 * j)) & 0xF];
                        sv[g] = lut8[s8[row[g] * (I / 16) + v / 2]];
                    }
                    for (uint c = 0; c < RC; ++c) {
                        if (r0 + c < nr) {
                            float xv[8];
                            ld8<T, XV>(ar[c] + v * 8, xv);
                            for (uint g = 0; g < G; ++g) {
                                float a = 0.0f;
                                for (int j = 0; j < 8; ++j) a += xv[j] * f[g][j];
                                cc[g][c] += a * sv[g];
                            }
                        }
                    }
                } else {
                    float f[G][8], sbv[G], bbv[G];
                    const uint gi = v / 8;
                    for (uint g = 0; g < G; ++g) {
                        for (int j = 0; j < 8; ++j) f[g][j] = float((q[g] >> (4 * j)) & 0xF);
                        sbv[g] = float(sb[row[g] * (I / 64) + gi]); bbv[g] = float(bb[row[g] * (I / 64) + gi]);
                    }
                    for (uint c = 0; c < RC; ++c) {
                        if (r0 + c < nr) {
                            float xv[8];
                            ld8<T, XV>(ar[c] + v * 8, xv);
                            float s = 0.0f;
                            for (int j = 0; j < 8; ++j) s += xv[j];
                            for (uint g = 0; g < G; ++g) {
                                float a = 0.0f;
                                for (int j = 0; j < 8; ++j) a += xv[j] * f[g][j];
                                cc[g][c] += sbv[g] * a + bbv[g] * s;
                            }
                        }
                    }
                }
            }
            for (uint c = 0; c < RC; ++c) {
                if (r0 + c < nr) {
                    for (uint g = 0; g < G; ++g) {
                        const float z = simd_sum(cc[g][c]);
                        if (lane == 0) zb[(size_t)d_slot[r0 + c] * H + row[g] - (size_t)e * H] = T(z);
                    }
                }
            }
        }
    }
"""


_KS_SOURCE = """
    constexpr int P = KC - 1;
    threadgroup float zs[ROWS][OB];
    const uint tid = thread_position_in_threadgroup.x;
    const uint o0 = threadgroup_position_in_grid.x * OB;
    if (tid < ROWS * OB) {
        const uint rr = tid / OB, oo = tid % OB;
        float total = 0.0f;
        for (uint k = 0; k < K; ++k) {
            const uint rk = rr * K + k;
            float coef = rw[rk];
            if (MODE == 0) coef *= gscale[inds[rk]] * (1.0f / 2688.0f);
            total += float(zb[(size_t)rk * H + o0 + oo]) * coef;
        }
        zs[rr][oo] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= (uint)(P + ROWS) * OB) return;
    const int y = int(tid / OB);
    const uint ci = tid % OB;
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

_DD_HEADER = moe._HEADER + r"""
// 8 activations as floats (exact); XV = 1: one 16-byte load (rows are 16-byte aligned)
template <typename T, int XV>
inline void ld8(const device T* p, thread float* xv) {
    if (XV) {
        const uint4 u = *(const device uint4*)p;
        const uint uu[4] = {u.x, u.y, u.z, u.w};
        for (int b = 0; b < 4; ++b) {
            if (is_same<T, bfloat>::value) {
                xv[2 * b] = as_type<float>(uu[b] << 16);
                xv[2 * b + 1] = as_type<float>(uu[b] & 0xFFFF0000u);
            } else {
                const float2 f = float2(as_type<half2>(uu[b]));
                xv[2 * b] = f.x; xv[2 * b + 1] = f.y;
            }
        }
    } else {
        for (int j = 0; j < 8; ++j) xv[j] = float(p[j]);
    }
}
"""


# K1X (INKLING_MOE_DD_K1UX=U > 1): K1W with U output units per simdgroup sharing one load of each
# routed row's activations. K1W reloads every row's x for every unit (1,152 units x 4.6 KB per routed
# slot); here each lane loads its x words once per pass and applies them to U units' gate and up rows.
# Each (unit, row) sum keeps K1W's per-lane order and statements, so act is bit-identical to K1W.
def _k1x_source() -> str:
    return """
    constexpr uint NSG = TG / 32;
    constexpr uint NB = I / (NSG * UX);
    const uint ud = threadgroup_position_in_grid.x / NB;
    const uint blk = threadgroup_position_in_grid.x % NB;
""" + _PRO + """
    const uint e = me;
    float post = 1.0f;
    if (MODE == 0) post = float(T(gscale[e] * (1.0f / 2688.0f)));
    const float gcap = caps[0], ucap = caps[1];
    const uint ib = (blk * NSG + sg) * UX;
    for (uint r0 = 0; r0 < nr; r0 += RC) {
        float cg[UX][RC], cu[UX][RC];
        const device T* xr[RC];
        for (uint c = 0; c < RC; ++c) {
            for (uint u = 0; u < UX; ++u) { cg[u][c] = 0.0f; cu[u][c] = 0.0f; }
            const uint sl = d_slot[min(r0 + c, nr - 1)];
            xr[c] = x + (size_t)(sl / K) * H;
        }
        for (uint v = lane; v < H / 8; v += 32) {
            float xv[RC][8];
            for (uint c = 0; c < RC; ++c) ld8<T, XV>(xr[c] + v * 8, xv[c]);
            for (uint u = 0; u < UX; ++u) {
                const size_t rg = (size_t)e * 2 * I + 2 * (ib + u);
                const uint32_t qg = w[rg * (H / 8) + v], qu = w[(rg + 1) * (H / 8) + v];
                if (MODE == 0) {
                    float fg[8], fu[8];
                    for (int j = 0; j < 8; ++j) { fg[j] = lut2[(qg >> (4 * j)) & 0xF]; fu[j] = lut2[(qu >> (4 * j)) & 0xF]; }
                    const float sgv = lut8[s8[rg * (H / 16) + v / 2]];
                    const float suv = lut8[s8[(rg + 1) * (H / 16) + v / 2]];
                    for (uint c = 0; c < RC; ++c) {
                        if (r0 + c < nr) {
                            float ag = 0.0f, au = 0.0f;
                            for (int j = 0; j < 8; ++j) { ag += xv[c][j] * fg[j]; au += xv[c][j] * fu[j]; }
                            cg[u][c] += ag * sgv;
                            cu[u][c] += au * suv;
                        }
                    }
                } else {
                    float fg[8], fu[8];
                    for (int j = 0; j < 8; ++j) { fg[j] = float((qg >> (4 * j)) & 0xF); fu[j] = float((qu >> (4 * j)) & 0xF); }
                    const uint gi = v / 8;
                    const float sbg = float(sb[rg * (H / 64) + gi]), bbg = float(bb[rg * (H / 64) + gi]);
                    const float sbu = float(sb[(rg + 1) * (H / 64) + gi]), bbu = float(bb[(rg + 1) * (H / 64) + gi]);
                    for (uint c = 0; c < RC; ++c) {
                        if (r0 + c < nr) {
                            float ag = 0.0f, au = 0.0f, sx = 0.0f;
                            for (int j = 0; j < 8; ++j) { ag += xv[c][j] * fg[j]; au += xv[c][j] * fu[j]; sx += xv[c][j]; }
                            cg[u][c] += sbg * ag + bbg * sx;
                            cu[u][c] += sbu * au + bbu * sx;
                        }
                    }
                }
            }
        }
        for (uint u = 0; u < UX; ++u) {
            for (uint c = 0; c < RC; ++c) {
                if (r0 + c < nr) {
                    const float g = simd_sum(cg[u][c]);
                    const float uu = simd_sum(cu[u][c]);
                    if (lane == 0) {
                        float gb = float(T(g)), ub = float(T(uu));
                        if (MODE == 0) { gb = float(T(gb * post)); ub = float(T(ub * post)); }
                        const float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                        const float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                        act[(size_t)d_slot[r0 + c] * I + ib + u] = T(o);
                    }
                }
            }
        }
    }
"""

_k1x = None

_k1w = mx.fast.metal_kernel(name="inkling_moe_w13_dd", input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
                            output_names=["act"], source=_order(_k1w_source(), 2), header=_DD_HEADER)
_k2w = mx.fast.metal_kernel(name="inkling_moe_w2_dd", input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale"],
                            output_names=["zb"], source=_order(_k2w_source(), 3), header=_DD_HEADER)
_ks = mx.fast.metal_kernel(name="inkling_moe_sum_conv", input_names=["zb", "inds", "gscale", "rw", "cw", "state", "residual", "cscale"],
                           output_names=["out", "xp"], source=_KS_SOURCE)


_LOGGED = False


def ok(rows, k, e_count, h, i) -> bool:
    global _LOGGED
    s = rows * k
    good = (MODE_DD in ("k1", "all", "x") and rows >= DD_MIN and moe.V1 == 1 and moe.V2 == 1
            and (moe.FP4_FAST == 0 or os.environ.get("INKLING_MOE_DD_FAST") == "1")
            and s <= min(K1_TG, K2_TG) and e_count % 32 == 0 and i % (K1_TG // 32 * K1_UPS) == 0
            and h % (K2_TG // 32 * K2_OPS) == 0 and K2_OPS % K2_G == 0 and h % KS_OB == 0)
    if good and not _LOGGED:
        _LOGGED = True
        import logging
        logging.getLogger("inkling_kernels").warning("inkling-kernels: expert dedup (moe_dd, mode %s) on a %d-row block", MODE_DD, rows)
    return good


def k1(experts, x, inds, nd=None):
    """K1W: act [rows, K, I] in the live K1 layout (bit-identical). nd: grid for nd distinct experts (benchmarks)."""
    rows, h = x.shape
    k = inds.shape[-1]
    i = experts.w2.weight.shape[-1] * 8
    e_count = experts.w13.weight.shape[0]
    dtype = x.dtype
    dummies, caps = moe._prepare(experts)
    mode1, s8, sb, bb, gs = moe._proj_args(experts.w13, dtype, dummies)
    s = rows * k
    global _k1x
    if K1_UX > 1 and i % (K1_TG // 32 * K1_UX) == 0:
        if _k1x is None:
            _k1x = mx.fast.metal_kernel(name="inkling_moe_w13_dd_x", input_names=["x", "inds", "w", "s8", "sb", "bb", "gscale", "caps"],
                                        output_names=["act"], source=_order(_k1x_source(), 2), header=_DD_HEADER)
        nb = i // (K1_TG // 32 * K1_UX)
        return _k1x(inputs=[x, inds, experts.w13.weight, s8, sb, bb, gs, caps],
                    template=[("T", dtype), ("MODE", mode1), ("H", h), ("I", i), ("K", k), ("S", s), ("E", e_count),
                              ("TG", K1_TG), ("RC", K1_RC), ("UX", K1_UX), ("XV", XV)],
                    grid=((nd or min(s, e_count)) * nb * K1_TG, 1, 1), threadgroup=(K1_TG, 1, 1),
                    output_shapes=[(rows, k, i)], output_dtypes=[dtype])[0]
    nb = i // (K1_TG // 32 * K1_UPS)
    ntg = (nd or min(s, e_count)) * nb
    return _k1w(inputs=[x, inds, experts.w13.weight, s8, sb, bb, gs, caps],
                template=[("T", dtype), ("MODE", mode1), ("H", h), ("I", i), ("K", k), ("S", s), ("E", e_count),
                          ("TG", K1_TG), ("RC", K1_RC), ("UPS", K1_UPS), ("XV", XV)],
                grid=(ntg * K1_TG, 1, 1), threadgroup=(K1_TG, 1, 1),
                output_shapes=[(rows, k, i)], output_dtypes=[dtype])[0]


def k2_conv(experts, act, inds, weights, cw, state, cscale_arr, residual, dtype):
    """K2W + KS: (h [1, rows, H], padded window [1, KC-1+rows, H] FP32), as K2C."""
    rows, k = inds.shape
    h = experts.w2.weight.shape[1]
    i = experts.w2.weight.shape[-1] * 8
    e_count = experts.w2.weight.shape[0]
    dummies, _ = moe._prepare(experts)
    mode2, s8, sb, bb, gs = moe._proj_args(experts.w2, dtype, dummies)
    s = rows * k
    nb = h // (K2_TG // 32 * K2_OPS)
    ntg = min(s, e_count) * nb
    zb = _k2w(inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs],
              template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("S", s), ("E", e_count),
                        ("TG", K2_TG), ("RC", K2_RC), ("OPS", K2_OPS), ("G", K2_G), ("XV", XV)],
              grid=(ntg * K2_TG, 1, 1), threadgroup=(K2_TG, 1, 1),
              output_shapes=[(s, h)], output_dtypes=[dtype])[0]
    kc = cw.shape[-1]
    nt = -(-(kc - 1 + rows) * KS_OB // 32) * 32
    nt = max(nt, -(-rows * KS_OB // 32) * 32)
    out, xp = _ks(inputs=[zb, inds, gs, weights, cw, state, residual, cscale_arr],
                  template=[("T", dtype), ("MODE", mode2), ("H", h), ("K", k), ("ROWS", rows), ("OB", KS_OB),
                            ("KC", kc), ("CW", cw.dtype)],
                  grid=(h // KS_OB * nt, 1, 1), threadgroup=(nt, 1, 1),
                  output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)],
                  output_dtypes=[dtype, mx.float32])
    return out, xp


# K2X: w2 deduplicated inside one threadgroup per O output channels, then the slot-order sum and the
# short conv in the same threadgroup (as K2E): no extra launch, no z buffer. The routed slots are
# counting-sorted by expert; items = (expert, chunk of <= RC slots, OG channels) are spread over the
# simdgroups; each item runs the K2C per-lane dot for its slots (decode once per word, OG channels
# interleaved), writing T(z) to threadgroup memory.
_K2X_SOURCE = """
    constexpr uint NSG = NT / 32;
    constexpr int P = KC - 1;
    constexpr uint NCG = O / OG;
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup atomic_uint x_cnt[E];
    threadgroup uint x_pos[S];
    threadgroup uint x_sorted[S];
    threadgroup uint x_item[S + E];      // (start << 8) | n per (expert, chunk)
    threadgroup uint x_tot[2][NT / 32];
    threadgroup uint x_nitem;
    threadgroup float zk[S][O];
    threadgroup float zs[ROWS][O];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint o0 = threadgroup_position_in_grid.x * O;
    for (uint j = tid; j < 256; j += NT) lut8[j] = E4M3[j];
    if (tid < 16) lut2[tid] = E2M1[tid];
    if (tid < E) atomic_store_explicit(&x_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint my_e = 0;
    if (tid < S) {
        my_e = inds[tid];
        x_pos[tid] = atomic_fetch_add_explicit(&x_cnt[my_e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // per-expert slot offsets and item offsets (exclusive prefix over experts, threads < E)
    uint c = 0, nch = 0, po = 0, pi = 0;
    if (tid < E) {
        c = atomic_load_explicit(&x_cnt[tid], memory_order_relaxed);
        nch = (c + RC - 1) / RC;
    }
    po = simd_prefix_exclusive_sum(c);
    pi = simd_prefix_exclusive_sum(nch);
    if (lane == 31) { x_tot[0][sg] = po + c; x_tot[1][sg] = pi + nch; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < sg; ++j) { po += x_tot[0][j]; pi += x_tot[1][j]; }
    if (tid < E) {
        for (uint q = 0; q < nch; ++q) x_item[pi + q] = ((po + q * RC) << 8) | min((uint)RC, c - q * RC);
        if (tid == E - 1) x_nitem = pi + nch;
        atomic_store_explicit(&x_cnt[tid], po, memory_order_relaxed);   // reuse as the slot offset
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < S) x_sorted[atomic_load_explicit(&x_cnt[my_e], memory_order_relaxed) + x_pos[tid]] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nwork = x_nitem * NCG;
    for (uint wi = sg; wi < nwork; wi += NSG) {
        const uint it = x_item[wi / NCG];
        const uint cg = wi % NCG;
        const uint st = it >> 8, n = it & 0xFF;
        const uint e = inds[x_sorted[st]];
        size_t row[OG];
        const device uint32_t* wr[OG];
        for (uint g = 0; g < OG; ++g) {
            row[g] = (size_t)e * H + o0 + cg * OG + g;
            wr[g] = w + row[g] * (I / 8);
        }
        float cc[OG][RC];
        const device T* ar[RC];
        for (uint q = 0; q < RC; ++q) {
            for (uint g = 0; g < OG; ++g) cc[g][q] = 0.0f;
            ar[q] = act + (size_t)x_sorted[st + min(q, n - 1)] * I;
        }
        for (uint v = lane; v < I / 8; v += 32) {
            uint32_t qw[OG];
            for (uint g = 0; g < OG; ++g) qw[g] = wr[g][v];
            if (MODE == 0) {
                float f[OG][8], sv[OG];
                for (uint g = 0; g < OG; ++g) {
                    for (int j = 0; j < 8; ++j) f[g][j] = lut2[(qw[g] >> (4 * j)) & 0xF];
                    sv[g] = lut8[s8[row[g] * (I / 16) + v / 2]];
                }
                for (uint q = 0; q < RC; ++q) {
                    if (q < n) {
                        float xv[8];
                        ld8<T, 0>(ar[q] + v * 8, xv);
                        for (uint g = 0; g < OG; ++g) {
                            float a = 0.0f;
                            for (int j = 0; j < 8; ++j) a += xv[j] * f[g][j];
                            cc[g][q] += a * sv[g];
                        }
                    }
                }
            } else {
                float f[OG][8], sbv[OG], bbv[OG];
                const uint gi = v / 8;
                for (uint g = 0; g < OG; ++g) {
                    for (int j = 0; j < 8; ++j) f[g][j] = float((qw[g] >> (4 * j)) & 0xF);
                    sbv[g] = float(sb[row[g] * (I / 64) + gi]); bbv[g] = float(bb[row[g] * (I / 64) + gi]);
                }
                for (uint q = 0; q < RC; ++q) {
                    if (q < n) {
                        float xv[8];
                        ld8<T, 0>(ar[q] + v * 8, xv);
                        float sx = 0.0f;
                        for (int j = 0; j < 8; ++j) sx += xv[j];
                        for (uint g = 0; g < OG; ++g) {
                            float a = 0.0f;
                            for (int j = 0; j < 8; ++j) a += xv[j] * f[g][j];
                            cc[g][q] += sbv[g] * a + bbv[g] * sx;
                        }
                    }
                }
            }
        }
        for (uint q = 0; q < RC; ++q) {
            if (q < n) {
                for (uint g = 0; g < OG; ++g) {
                    const float z = simd_sum(cc[g][q]);
                    if (lane == 0) zk[x_sorted[st + q]][cg * OG + g] = float(T(z));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ROWS * O) {
        const uint rr = tid / O, oo = tid % O;
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) {
            const uint rk = rr * K + kk;
            float coef = rw[rk];
            if (MODE == 0) coef *= gscale[inds[rk]] * (1.0f / 2688.0f);
            total += zk[rk][oo] * coef;
        }
        zs[rr][oo] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= (uint)(P + ROWS) * O) return;
    const int y = int(tid / O);
    const uint ci = tid % O;
    const uint ch = o0 + ci;
    #define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + ch]) : float(T(zs[(i) - P][ci])))
    const float own = PADDED(y);
    xp[(size_t)y * H + ch] = own;
    if (y < P) return;
    const int t = y - P;
    const device CW* wrow = cw + (size_t)ch * KC;
    float acc = float(wrow[0]) * PADDED(t);
    for (int j = 1; j < KC; ++j) {
        const float tap = float(wrow[j]);
        const float term = tap * PADDED(t + j);
        acc = acc + term;
    }
    const float conv = float(CW(acc));
    const float res = conv + own;
    const float ov = res * cscale[0];
    float vv = float(T(ov));
    vv = float(residual[(size_t)t * H + ch]) + vv;
    out[(size_t)t * H + ch] = T(vv);
    #undef PADDED
"""
_K2X_SOURCE = _order(_K2X_SOURCE, 3)


def _k2x_seq_source() -> str:
    """K2X for a shared forward (sharedfwd.py): the conv epilogue over SEQ sequences of SL rows (rows
    q*SL .. q*SL+SL-1 are sequence q), each with its own state [P, H] and window [P + SL, H]. The expert
    part and each row's arithmetic are unchanged; with one sequence it is K2X."""
    src = _K2X_SOURCE
    reps = [
        ("""    if (tid >= (uint)(P + ROWS) * O) return;
    const int y = int(tid / O);""", """    if (tid >= (uint)(SEQ * (P + SL)) * O) return;
    const int yy = int(tid / O);
    const int q = yy / (P + SL);
    const int y = yy % (P + SL);"""),
        ("#define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + ch]) : float(T(zs[(i) - P][ci])))",
         "#define PADDED(i) ((i) < P ? float(state[(size_t)(q * P + (i)) * H + ch]) : float(T(zs[q * SL + (i) - P][ci])))"),
        ("xp[(size_t)y * H + ch] = own;", "xp[(size_t)(q * (P + SL) + y) * H + ch] = own;"),
        ("vv = float(residual[(size_t)t * H + ch]) + vv;", "vv = float(residual[(size_t)(q * SL + t) * H + ch]) + vv;"),
        ("out[(size_t)t * H + ch] = T(vv);", "out[(size_t)(q * SL + t) * H + ch] = T(vv);"),
    ]
    for a, b in reps:
        assert a in src, a
        src = src.replace(a, b)
    return src


def _k2x_rag_source() -> str:
    """K2X for a ragged shared forward: sequences of different lengths, one conv state each. xmap[y] for each
    row y of the flat window output [B*P + ROWS, H] = (sequence << 8) | its row in that sequence's window."""
    src = _K2X_SOURCE
    reps = [
        ("""    if (tid >= (uint)(P + ROWS) * O) return;
    const int y = int(tid / O);""", """    if (tid >= (uint)(NX) * O) return;
    const int yy = int(tid / O);
    const uint e = xmap[yy];
    const int q = int(e >> 8);
    const int y = int(e & 255u);
    const int s0 = yy - q * P - y;"""),
        ("#define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + ch]) : float(T(zs[(i) - P][ci])))",
         "#define PADDED(i) ((i) < P ? float(state[(size_t)(q * P + (i)) * H + ch]) : float(T(zs[s0 + (i) - P][ci])))"),
        ("xp[(size_t)y * H + ch] = own;", "xp[(size_t)yy * H + ch] = own;"),
        ("vv = float(residual[(size_t)t * H + ch]) + vv;", "vv = float(residual[(size_t)(s0 + t) * H + ch]) + vv;"),
        ("out[(size_t)t * H + ch] = T(vv);", "out[(size_t)(s0 + t) * H + ch] = T(vv);"),
    ]
    for a, b in reps:
        assert a in src, a
        src = src.replace(a, b)
    return src


_k2x_rag = None


def k2x_conv_rag(experts, act, inds, weights, cw, state, cscale_arr, residual, dtype, xmap, seqs: int):
    """K2X with one conv state per sequence of any length: state [seqs, KC-1, H], xmap [seqs*(KC-1) + rows]
    uint32 -> (h [1, rows, H], flat window [1, seqs*(KC-1) + rows, H])."""
    global _k2x_rag
    if _k2x_rag is None:
        _k2x_rag = mx.fast.metal_kernel(name="inkling_moe_w2_dd_conv_rag",
                                        input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state",
                                                     "residual", "cscale", "xmap"],
                                        output_names=["out", "xp"], source=_k2x_rag_source(), header=_DD_HEADER)
    rows, k = inds.shape
    h = experts.w2.weight.shape[1]
    i = experts.w2.weight.shape[-1] * 8
    e_count = experts.w2.weight.shape[0]
    dummies, _ = moe._prepare(experts)
    mode2, s8, sb, bb, gs = moe._proj_args(experts.w2, dtype, dummies)
    kc = cw.shape[-1]
    nx = seqs * (kc - 1) + rows
    o = K2X_O8 if rows <= 8 else K2X_O
    out, xp = _k2x_rag(inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, weights, cw, state, residual, cscale_arr, xmap],
                       template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("S", rows * k), ("E", e_count),
                                 ("ROWS", rows), ("O", o), ("OG", K2X_OG), ("RC", K2X_RC), ("NT", K2X_NT),
                                 ("KC", kc), ("CW", cw.dtype), ("NX", nx)],
                       grid=(h // o * K2X_NT, 1, 1), threadgroup=(K2X_NT, 1, 1),
                       output_shapes=[(1, rows, h), (1, nx, h)],
                       output_dtypes=[dtype, mx.float32])
    return out, xp


def k2x_rag_ok(rows, k, e_count, h, kc, seqs) -> bool:
    o = K2X_O8 if rows <= 8 else K2X_O
    return k2x_ok(rows, k, e_count, h, kc) and (seqs * (kc - 1) + rows) * o <= K2X_NT


_k2x_seq = None


def k2x_conv_seq(experts, act, inds, weights, cw, state, cscale_arr, residual, dtype, seqs: int):
    """K2X with one conv state per sequence: state [seqs, KC-1, H] -> (h [1, rows, H], window
    [seqs, KC-1+rows/seqs, H])."""
    global _k2x_seq
    if _k2x_seq is None:
        _k2x_seq = mx.fast.metal_kernel(name="inkling_moe_w2_dd_conv_seq",
                                        input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
                                        output_names=["out", "xp"], source=_k2x_seq_source(), header=_DD_HEADER)
    rows, k = inds.shape
    h = experts.w2.weight.shape[1]
    i = experts.w2.weight.shape[-1] * 8
    e_count = experts.w2.weight.shape[0]
    dummies, _ = moe._prepare(experts)
    mode2, s8, sb, bb, gs = moe._proj_args(experts.w2, dtype, dummies)
    kc = cw.shape[-1]
    sl = rows // seqs
    o = K2X_O8 if rows <= 8 else K2X_O
    out, xp = _k2x_seq(inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, weights, cw, state, residual, cscale_arr],
                       template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("S", rows * k), ("E", e_count),
                                 ("ROWS", rows), ("O", o), ("OG", K2X_OG), ("RC", K2X_RC), ("NT", K2X_NT),
                                 ("KC", kc), ("CW", cw.dtype), ("SEQ", seqs), ("SL", sl)],
                       grid=(h // o * K2X_NT, 1, 1), threadgroup=(K2X_NT, 1, 1),
                       output_shapes=[(1, rows, h), (seqs, kc - 1 + sl, h)],
                       output_dtypes=[dtype, mx.float32])
    return out, xp


def k2x_seq_ok(rows, k, e_count, h, kc, seqs) -> bool:
    o = K2X_O8 if rows <= 8 else K2X_O
    return (rows % seqs == 0 and k2x_ok(rows, k, e_count, h, kc)
            and seqs * (kc - 1 + rows // seqs) * o <= K2X_NT)


_k2x = None
K2X_O = int(os.environ.get("INKLING_MOE_DD_K2XO", "16"))      # output channels per threadgroup, 9-16 rows
K2X_O8 = int(os.environ.get("INKLING_MOE_DD_K2XO8", "32"))    # ... 5-8 rows (24, 36, 48, 64 are slower)
K2X_OG = int(os.environ.get("INKLING_MOE_DD_K2XOG", "4"))
K2X_RC = int(os.environ.get("INKLING_MOE_DD_K2XRC", "2"))
K2X_MIN = int(os.environ.get("INKLING_MOE_DD_K2XMIN", "5"))   # rows from which K2X replaces K2C
K2X_NT = int(os.environ.get("INKLING_MOE_DD_K2XNT", "1024"))


def k2x_conv(experts, act, inds, weights, cw, state, cscale_arr, residual, dtype):
    """K2X: (h [1, rows, H], padded window [1, KC-1+rows, H] FP32), as K2C, in one launch."""
    global _k2x
    if _k2x is None:
        _k2x = mx.fast.metal_kernel(name="inkling_moe_w2_dd_conv",
                                    input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "cw", "state", "residual", "cscale"],
                                    output_names=["out", "xp"], source=_K2X_SOURCE, header=_DD_HEADER)
    rows, k = inds.shape
    h = experts.w2.weight.shape[1]
    i = experts.w2.weight.shape[-1] * 8
    e_count = experts.w2.weight.shape[0]
    dummies, _ = moe._prepare(experts)
    mode2, s8, sb, bb, gs = moe._proj_args(experts.w2, dtype, dummies)
    kc = cw.shape[-1]
    o = K2X_O8 if rows <= 8 else K2X_O
    out, xp = _k2x(inputs=[act, inds, experts.w2.weight, s8, sb, bb, gs, weights, cw, state, residual, cscale_arr],
                   template=[("T", dtype), ("MODE", mode2), ("H", h), ("I", i), ("K", k), ("S", rows * k), ("E", e_count),
                             ("ROWS", rows), ("O", o), ("OG", K2X_OG), ("RC", K2X_RC), ("NT", K2X_NT),
                             ("KC", kc), ("CW", cw.dtype)],
                   grid=(h // o * K2X_NT, 1, 1), threadgroup=(K2X_NT, 1, 1),
                   output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)],
                   output_dtypes=[dtype, mx.float32])
    return out, xp


def k2x_ok(rows, k, e_count, h, kc) -> bool:
    o = K2X_O8 if rows <= 8 else K2X_O
    return (rows >= K2X_MIN and h % o == 0 and o % K2X_OG == 0 and rows * k <= K2X_NT and e_count <= K2X_NT
            and (kc - 1 + rows) * o <= K2X_NT and rows * k * o * 4 <= 16384 and K2X_RC <= 255)
