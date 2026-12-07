"""Wide-row 8-bit projections for oMLX's batched verify forward (prototype, not wired in).

projfuse.py splits K over a threadgroup's simdgroups and decodes every weight chunk once per 16 rows, so at 96
rows each weight is decoded six times and the kernel falls behind MLX's qmm. Here a threadgroup owns one tile of 32·CF
columns and all M rows the other way round: each K chunk (64 values, SK chunks per step) is decoded once into
threadgroup memory (double-buffered, the next step's codes loaded into registers ahead), and simdgroup (m, kp) runs
16-row fragment m over the step's chunk kp from there. SK > 1 splits K across simdgroups too (partials added in
threadgroup memory), for narrow weights such as o_proj (72 tiles). Same table, same inputs and dequantization
(scale * q + bias in FP32, rounded once to BF16; FP32 accumulation) as projfuse.qmm.
"""
from __future__ import annotations

import functools

import mlx.core as mx

_SOURCE = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;
    constexpr int NT = 32 * MS * SK;
    constexpr int TW = 32 * CF;
    constexpr int U = SK * TW * 4;
    constexpr int UPT = (U + NT - 1) / NT;
    constexpr int LDW = 72;
    constexpr int ITERS = (GROUPS + SK - 1) / SK;
    threadgroup T wt[2 * SK * TW * LDW];
    threadgroup float red[(SK > 1 ? (SK - 1) * MS : 1) * 2 * CF * 8 * 32];

    const int tile = int(threadgroup_position_in_grid.x);
    const int n0 = tab[3 * tile];
    const int nv = tab[3 * tile + 1];
    const int xin = tab[3 * tile + 2];
    const device T* x = xin == 0 ? x0 : (xin == 1 ? x1 : x2);
    const device uchar* w8 = (const device uchar*)w;
    const int M = int(x0_shape[0]);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int tid = sg * 32 + int(lane);
    const int ms = sg % MS;
    const int kp = sg / MS;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int r0 = 16 * ms;
    const device T* xrow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        xrow[i] = x + ulong(min(r0 + fm + 8 * i, M - 1)) * K + 16 * q4;
    }
    Frag::dtype_frag_t<float> acc[2 * CF];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2 * CF; ++f) {
        acc[f] = Frag::dtype_frag_t<float>(0);
    }

    uint4 wn[UPT];
    T sn[UPT];
    T bn[UPT];
    OMLX_NAX_UNROLL
    for (int p = 0; p < UPT; ++p) {
        const int u = tid + p * NT;
        const int g = u / (TW * 4);
        if (u < U && g < GROUPS) {
            const ulong n = ulong(n0 + min((u / 4) % TW, nv - 1));
            wn[p] = *(const device uint4*)(w8 + n * K + 64 * g + 16 * (u % 4));
            sn[p] = sc[n * GROUPS + g];
            bn[p] = bi[n * GROUPS + g];
        }
    }
    for (int it = 0; it < ITERS; ++it) {
        const int buf = it & 1;
        OMLX_NAX_UNROLL
        for (int p = 0; p < UPT; ++p) {
            const int u = tid + p * NT;
            const int s_ = u / (TW * 4);
            if (u < U && it * SK + s_ < GROUPS) {
                const float s = float(sn[p]);
                const float b = float(bn[p]);
                threadgroup T* dst = wt + ((buf * SK + s_) * TW + (u / 4) % TW) * LDW + 16 * (u % 4);
                OMLX_NAX_UNROLL
                for (int e = 0; e < 4; ++e) {
                    const uint word = wn[p][e];
                    vec<T, 4> v;
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        v[c] = static_cast<T>(metal::fma(s, float((word >> (8 * c)) & 255u), b));
                    }
                    *(threadgroup vec<T, 4>*)(dst + 4 * e) = v;
                }
            }
        }
        if (it + 1 < ITERS) {
            OMLX_NAX_UNROLL
            for (int p = 0; p < UPT; ++p) {
                const int u = tid + p * NT;
                const int g = (it + 1) * SK + u / (TW * 4);
                if (u < U && g < GROUPS) {
                    const ulong n = ulong(n0 + min((u / 4) % TW, nv - 1));
                    wn[p] = *(const device uint4*)(w8 + n * K + 64 * g + 16 * (u % 4));
                    sn[p] = sc[n * GROUPS + g];
                    bn[p] = bi[n * GROUPS + g];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int g = it * SK + kp;
        if (g < GROUPS) {
            const threadgroup T* tb = wt + (buf * SK + kp) * TW * LDW + 16 * q4;
            OMLX_NAX_UNROLL
            for (int j = 0; j < 4; ++j) {
                Frag::dtype_frag_t<T> A;
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[i] + 64 * g + 4 * j);
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        A[4 * i + c] = xv[c];
                    }
                }
                Frag::dtype_frag_t<T> B[2 * CF];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2 * CF; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const vec<T, 4> wv = *(const threadgroup vec<T, 4>*)(tb + (16 * f + fm + 8 * i) * LDW + 4 * j);
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            B[f][4 * i + c] = wv[c];
                        }
                    }
                }
                OMLX_NAX_UNROLL
                for (int cf = 0; cf < CF; ++cf) {
                    Frag::mma(acc[2 * cf], acc[2 * cf + 1], A, metal::false_type{}, B[2 * cf], B[2 * cf + 1],
                              metal::true_type{});
                }
            }
        }
    }
    if (SK > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kp > 0) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                OMLX_NAX_UNROLL
                for (int k = 0; k < 8; ++k) {
                    red[((((kp - 1) * MS + ms) * 2 * CF + f) * 8 + k) * 32 + lane] = acc[f][k];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kp == 0) {
            for (int o = 0; o < SK - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2 * CF; ++f) {
                    OMLX_NAX_UNROLL
                    for (int k = 0; k < 8; ++k) {
                        acc[f][k] += red[(((o * MS + ms) * 2 * CF + f) * 8 + k) * 32 + lane];
                    }
                }
            }
        }
    }
    if (kp == 0) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + fm + 8 * i;
            if (r < M) {
                device T* yp = y + ulong(r) * N + n0;
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2 * CF; ++f) {
                    OMLX_NAX_UNROLL
                    for (int c = 0; c < 4; ++c) {
                        const int col = 16 * f + fn + c;
                        if (col < nv) {
                            yp[col] = static_cast<T>(acc[f][4 * i + c]);
                        }
                    }
                }
            }
        }
    }
"""


@functools.cache
def _kernel():
    from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
    return mx.fast.metal_kernel(name="ik_projwide", input_names=["x0", "x1", "x2", "w", "sc", "bi", "tab"],
                                output_names=["y"], header=NAX_TILE_HEADER, source=_SOURCE)


def qmm(xs, w, sc, bi, tab, n: int, sk: int = 1, cf: int = 1) -> mx.array:
    """projfuse.qmm's contract (tab from projfuse.tiles(segments, cf)); 16-row fragments on their own simdgroups."""
    xs = [mx.contiguous(x) for x in xs]
    m, k = int(xs[0].shape[0]), int(xs[0].shape[1])
    while len(xs) < 3:
        xs.append(xs[0])
    ms = -(-m // 16)
    assert ms * sk <= 32 and k % 64 == 0
    (y,) = _kernel()(
        inputs=[*xs, w, sc, bi, tab],
        template=[("T", xs[0].dtype), ("K", k), ("N", n), ("MS", ms), ("SK", sk), ("CF", cf)],
        grid=(32 * ms * sk * (int(tab.shape[0]) // 3), 1, 1),
        threadgroup=(32 * ms * sk, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[xs[0].dtype],
    )
    return y
