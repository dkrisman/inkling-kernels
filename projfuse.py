"""Multi-input 8-bit projections for oMLX's batched verify forward (INKLING_PROJ_FUSE).

Inkling 2 Mini's attention projections are 8-bit affine, group 64. On a loop-mixed visit oMLX gives q, k and v their
own inputs: a sliding layer runs in_proj as four `_row_slice` calls (q 3072 columns, k 1024, v 1024, the rest 3480,
each its own launch), a full-attention layer runs q_proj, k_proj and v_proj as three. MLX's multi-row qmm reads them at
70-360 GB/s and the small calls pay ~10-20 us each regardless of size.

Here one launch covers all of them: the weight is one [N, K] matrix (a sliding layer's in_proj as it is; a full layer's
q/k/v concatenated once and cached), split into 32-column tiles, and a small table gives each tile its first column,
its valid width and which of up to three inputs it multiplies. A threadgroup owns one tile and all M rows (RF
16-row fragments per weight pass): it reads each weight row once, decodes the 8-bit codes straight into tensor-unit
(NAX) fragments, splits K over S simdgroups (partials added in threadgroup memory) and loads the next chunk's codes
one chunk ahead (PF). The layout is expsplit.py's, itself oMLX's skinny NAX matmul's.

Dequantization as stock MLX: scale * q + bias in FP32, rounded once to BF16; FP32 accumulation. The summation order
differs (K split, K permuted inside 64-value chunks), so outputs are not bit-identical to stock (test_projfuse.py:
~99.97% of outputs equal, the rest one BF16 step apart).

Fastest shape (test_projfuse.py): S = 4, one 16-row fragment per weight pass (RF 1: more fragments per pass spill
registers, so the weights are decoded once per 16 rows), 32-column tiles, PF on. Per visit at 24 / 48 / 96 rows:
loop-mixed in_proj 99 / 156 / 141 -> 53 / 65 / 104 us, q/k/v 150 / 361 / 182 -> 76 / 54 / 88, the one-input
in_proj 63 / 76 / 84 -> 43 / 54 / 85 (so only up to 64 rows), o_proj slower at every size (not routed).

Armed only inside oMLX's batched backbone call ([B, L] inputs, B > 1, L <= 8; as rowsplit.py): project() of
an attention layer records its inputs, and oMLX's `_project_slice` / `_linear` calls for that layer's in_proj or
q/k/v return slices of one fused output.

  INKLING_PROJ_FUSE=1             on (off by default; installed by omlx_hook/conc.py and fable_bxr.py)
  INKLING_PROJ_FUSE_MIN / _MAX    rows (B x L) routed, default 9 / 256
  INKLING_PROJ_FUSE_SINGLE_MAX    one-input in_proj up to this many rows (default 64; 0: off)
  INKLING_PROJ_FUSE_S / _RF / _CF / _PF   kernel shape (default 4 / 1 / 1 / 1)
"""
from __future__ import annotations

import functools
import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
ON = os.environ.get("INKLING_PROJ_FUSE", "") not in ("", "0")
S_FORCE = int(os.environ.get("INKLING_PROJ_FUSE_S", "0") or 0)
RF_MAX = int(os.environ.get("INKLING_PROJ_FUSE_RF", "1") or 1)
CF = int(os.environ.get("INKLING_PROJ_FUSE_CF", "1") or 1)
PF = int(os.environ.get("INKLING_PROJ_FUSE_PF", "1") or 0)
MIN_ROWS = int(os.environ.get("INKLING_PROJ_FUSE_MIN", "9") or 9)
MAX_ROWS = int(os.environ.get("INKLING_PROJ_FUSE_MAX", "256") or 256)
SINGLE_MAX = int(os.environ.get("INKLING_PROJ_FUSE_SINGLE_MAX", "64") or 0)   # one-input in_proj; 0: off
STATS = {"calls": 0, "mixed": 0, "qkv": 0, "single": 0, "wide": 0}
# projwide.py's kernel (each 64-value weight chunk decoded once into threadgroup memory, one simdgroup per 16-row
# fragment) for a sliding layer's in_proj (loop-mixed and one-input) from WIDE_MIN to WIDE_MAX rows; q/k/v stay here.
WIDE_MIN = int(os.environ.get("INKLING_PROJ_WIDE", "0") or 0)
WIDE_MAX = int(os.environ.get("INKLING_PROJ_WIDE_MAX", "128") or 128)
ARMED = [False]

_SOURCE = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const int tile = int(threadgroup_position_in_grid.x);
    const int n0 = tab[3 * tile];
    const int nv = tab[3 * tile + 1];
    const int xin = tab[3 * tile + 2];
    const device T* x = xin == 0 ? x0 : (xin == 1 ? x1 : x2);
    const int M = int(x0_shape[0]);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;

    // The lane's weight rows: columns n0 + 16 f + fm + 8 i (clamped to the tile's valid width); in each 64-value
    // chunk it reads codes 16 q4 .. 16 q4 + 15 (16 bytes) and the chunk's scale and bias.
    const device uchar* wrow[2 * CF][2];
    const device T* srow[2 * CF][2];
    const device T* brow[2 * CF][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2 * CF; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong n = ulong(n0 + min(16 * f + fm + 8 * i, nv - 1));
            wrow[f][i] = (const device uchar*)w + n * K + 16 * q4;
            srow[f][i] = sc + n * GROUPS;
            brow[f][i] = bi + n * GROUPS;
        }
    }
    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * CF * 8 * 32];

    for (int r0 = 0; r0 < M; r0 += 16 * RF) {
        const int rows = min(16 * RF, M - r0);
        const int nt = (rows + 15) / 16;
        const device T* xrow[RF][2];
        OMLX_NAX_UNROLL
        for (int t = 0; t < RF; ++t) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                xrow[t][i] = x + ulong(r0 + min(16 * t + fm + 8 * i, rows - 1)) * K + 16 * q4;
            }
        }
        Frag::dtype_frag_t<float> acc[RF][2 * CF];
        OMLX_NAX_UNROLL
        for (int t = 0; t < RF; ++t) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                acc[t][f] = Frag::dtype_frag_t<float>(0);
            }
        }

        uint4 wn[2 * CF][2];
        T sn[2 * CF][2];
        T bn[2 * CF][2];
        if (PF && sg < GROUPS) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    wn[f][i] = *(const device uint4*)(wrow[f][i] + 64 * sg);
                    sn[f][i] = srow[f][i][sg];
                    bn[f][i] = brow[f][i][sg];
                }
            }
        }
        for (int g = sg; g < GROUPS; g += S) {
            uint4 wv[2 * CF][2];
            float s[2 * CF][2];
            float b[2 * CF][2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    if (PF) {
                        wv[f][i] = wn[f][i];
                        s[f][i] = float(sn[f][i]);
                        b[f][i] = float(bn[f][i]);
                    } else {
                        wv[f][i] = *(const device uint4*)(wrow[f][i] + 64 * g);
                        s[f][i] = float(srow[f][i][g]);
                        b[f][i] = float(brow[f][i][g]);
                    }
                }
            }
            if (PF && g + S < GROUPS) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2 * CF; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        wn[f][i] = *(const device uint4*)(wrow[f][i] + 64 * (g + S));
                        sn[f][i] = srow[f][i][g + S];
                        bn[f][i] = brow[f][i][g + S];
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int j = 0; j < 4; ++j) {
                Frag::dtype_frag_t<T> A[RF];
                OMLX_NAX_UNROLL
                for (int t = 0; t < RF; ++t) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const vec<T, 4> xv = *(const device vec<T, 4>*)(xrow[t][i] + 64 * g + 4 * j);
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            A[t][4 * i + c] = xv[c];
                        }
                    }
                }
                Frag::dtype_frag_t<T> B[2 * CF];
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2 * CF; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        const uint word = wv[f][i][j];
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const float q = float((word >> (8 * c)) & 255u);
                            B[f][4 * i + c] = static_cast<T>(metal::fma(s[f][i], q, b[f][i]));
                        }
                    }
                }
                OMLX_NAX_UNROLL
                for (int t = 0; t < RF; ++t) {
                    if (t < nt) {
                        OMLX_NAX_UNROLL
                        for (int cf = 0; cf < CF; ++cf) {
                            Frag::mma(acc[t][2 * cf], acc[t][2 * cf + 1], A[t], metal::false_type{},
                                      B[2 * cf], B[2 * cf + 1], metal::true_type{});
                        }
                    }
                }
            }
        }

        OMLX_NAX_UNROLL
        for (int t = 0; t < RF; ++t) {
            if (t >= nt) {
                break;
            }
            if (S > 1) {
                if (sg > 0) {
                    OMLX_NAX_UNROLL
                    for (int f = 0; f < 2 * CF; ++f) {
                        OMLX_NAX_UNROLL
                        for (int k = 0; k < 8; ++k) {
                            red[(((sg - 1) * 2 * CF + f) * 8 + k) * 32 + lane] = acc[t][f][k];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    for (int o = 0; o < S - 1; ++o) {
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2 * CF; ++f) {
                            OMLX_NAX_UNROLL
                            for (int k = 0; k < 8; ++k) {
                                acc[t][f][k] += red[((o * 2 * CF + f) * 8 + k) * 32 + lane];
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (sg == 0) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const int r = 16 * t + fm + 8 * i;
                    if (r < rows) {
                        device T* yp = y + ulong(r0 + r) * N + n0;
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2 * CF; ++f) {
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) {
                                const int col = 16 * f + fn + c;
                                if (col < nv) {
                                    yp[col] = static_cast<T>(acc[t][f][4 * i + c]);
                                }
                            }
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
    return mx.fast.metal_kernel(name="ik_projfuse", input_names=["x0", "x1", "x2", "w", "sc", "bi", "tab"],
                                output_names=["y"], header=NAX_TILE_HEADER, source=_SOURCE)


def tiles(segments, cf: int | None = None) -> mx.array:
    """segments: [(start, end, input)] over the weight's columns -> (tiles, 3) int32 [first column, width, input],
    32 * cf columns per tile."""
    w = 32 * (cf or CF)
    rows = []
    for a, b, j in segments:
        for c in range(a, b, w):
            rows.append((c, min(w, b - c), j))
    t = mx.array(rows, dtype=mx.int32).reshape(-1)
    mx.eval(t)
    return t


def split(m: int) -> int:
    return S_FORCE or 4


def supported(proj, x) -> bool:
    return (getattr(proj, "mode", "affine") == "affine" and proj.bits == 8 and proj.group_size == 64
            and proj.get("biases") is not None and x.dtype == mx.bfloat16 and proj.scales.dtype == x.dtype
            and int(x.shape[-1]) % 64 == 0)


def qmm(xs, w, sc, bi, tab, n: int, s: int | None = None, rf: int | None = None, pf: int | None = None,
        cf: int | None = None) -> mx.array:
    """xs: 1-3 inputs (M, K) bf16; w (N, K/4) uint32 8-bit affine g64, sc/bi (N, K/64); tab from tiles().
    Returns (M, N): column c of a tile multiplies the tile's input. tab must be built with the same cf."""
    xs = [mx.contiguous(x) for x in xs]
    m, k = int(xs[0].shape[0]), int(xs[0].shape[1])
    while len(xs) < 3:
        xs.append(xs[0])
    s = s or split(m)
    rf = rf or max(1, min(RF_MAX, -(-m // 16)))
    (y,) = _kernel()(
        inputs=[*xs, w, sc, bi, tab],
        template=[("T", xs[0].dtype), ("K", k), ("N", n), ("RF", rf), ("S", s), ("CF", cf or CF), ("PF", PF if pf is None else pf)],
        grid=(32 * s * (int(tab.shape[0]) // 3), 1, 1),
        threadgroup=(32 * s, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[xs[0].dtype],
    )
    return y


def _tab(holder, key, segments):
    t = holder.__dict__.get(key)
    if t is None:
        t = tiles(segments)
        object.__setattr__(holder, key, t)
    return t


def _qkv(attn):
    """A full layer's q/k/v weights concatenated once (8-bit, ~21 MB per layer) and their tile table."""
    c = attn.__dict__.get("_ik_qkv")
    if c is None:
        ps = (attn.q_proj, attn.k_proj, attn.v_proj)
        w, sc, bi = (mx.concatenate([p[k] for p in ps], axis=0) for k in ("weight", "scales", "biases"))
        n = [int(p.scales.shape[0]) for p in ps]
        segs = [(0, n[0], 0), (n[0], n[0] + n[1], 1), (n[0] + n[1], sum(n), 2)]
        mx.eval(w, sc, bi)
        c = (w, sc, bi, tiles(segs), n)
        object.__setattr__(attn, "_ik_qkv", c)
    return c


def _rows(x):
    return x.size // x.shape[-1]


def _flat(x):
    return x.reshape(-1, x.shape[-1])


def install() -> bool:
    if not ON:
        return False
    import mlx.nn as nn
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.qwen35_verify_qmm import is_row_exact_armed
    if getattr(M.Inkling2Attention.project, "_ik_projfuse", False):
        return True
    CTX = []          # (attn, xq, xk, xv, cache dict) while a fused project() is building its graph
    orig_project = M.Inkling2Attention.project
    orig_slice = M._project_slice
    orig_linear = M._linear

    def wide(m):
        return WIDE_MIN and WIDE_MIN <= m <= WIDE_MAX

    def ok_rows(m, single=False):
        if single and wide(m):
            return True
        return MIN_ROWS <= m <= (SINGLE_MAX if single else MAX_ROWS)

    def in_proj_qmm(xs, p, tab, n):
        if wide(int(xs[0].shape[0])):
            import projwide
            STATS["wide"] += 1
            return projwide.qmm(xs, p.weight, p.scales, p.biases, tab, n)
        return qmm(xs, p.weight, p.scales, p.biases, tab, n)

    def project(self, xq, xk, xv, ks, vs, tau):
        if not ARMED[0] or is_row_exact_armed():
            return orig_project(self, xq, xk, xv, ks, vs, tau)
        m = _rows(xq)
        if self.sliding:
            p = self.in_proj
            use = (type(p) is nn.QuantizedLinear and supported(p, xq)
                   and ok_rows(m, single=xk is None) and (xk is None or (xk.shape == xq.shape == xv.shape)))
        else:
            use = (all(type(q) is nn.QuantizedLinear and supported(q, xq) for q in (self.q_proj, self.k_proj, self.v_proj))
                   and xk is not None and xv is not None and xk.shape == xq.shape == xv.shape and ok_rows(m))
        if not use:
            return orig_project(self, xq, xk, xv, ks, vs, tau)
        CTX.append((self, xq, xk, xv, {}))
        try:
            return orig_project(self, xq, xk, xv, ks, vs, tau)
        finally:
            CTX.pop()

    def sliding_y(c):
        attn, xq, xk, xv, memo = c
        if "y" not in memo:
            p = attn.in_proj
            n = int(p.scales.shape[0])
            if xk is None:
                tab = _tab(p, "_ik_tab1", [(0, n, 0)])
                memo["y"] = in_proj_qmm([_flat(xq)], p, tab, n)
                STATS["single"] += 1
                STATS["calls"] += 1
            else:
                c0, c1, c2 = attn._cuts[:3]
                tab = _tab(attn, "_ik_tabmix", [(0, c0, 0), (c0, c1, 1), (c1, c2, 2), (c2, n, 0)])
                memo["y"] = in_proj_qmm([_flat(xq), _flat(xk), _flat(xv)], p, tab, n)
                STATS["mixed"] += 1
                STATS["calls"] += 1
            memo["y"] = memo["y"].reshape(*xq.shape[:-1], n)
        return memo["y"]

    def project_slice(proj, x, start, end):
        if CTX and CTX[-1][0].sliding and proj is CTX[-1][0].in_proj:
            attn, xq, xk, xv, _ = CTX[-1]
            c0, c1, c2 = attn._cuts[:3]
            want = {0: xq, c0: xk, c1: xv, c2: xq}.get(start)
            if want is x and end == {0: c0, c0: c1, c1: c2, c2: None}[start]:
                y = sliding_y(CTX[-1])
                return y[..., start:] if end is None else y[..., start:end]
        return orig_slice(proj, x, start, end)

    def linear(proj, x):
        if CTX:
            attn, xq, xk, xv, memo = CTX[-1]
            if attn.sliding and proj is attn.in_proj and xk is None and x is xq:
                return sliding_y(CTX[-1])
            if not attn.sliding:
                j = {id(attn.q_proj): 0, id(attn.k_proj): 1, id(attn.v_proj): 2}.get(id(proj))
                if j is not None and x is (xq, xk, xv)[j]:
                    if "y" not in memo:
                        w, sc, bi, tab, n = _qkv(attn)
                        y = qmm([_flat(xq), _flat(xk), _flat(xv)], w, sc, bi, tab, sum(n))
                        memo["y"] = y.reshape(*xq.shape[:-1], sum(n))
                        memo["n"] = n
                        STATS["qkv"] += 1
                        STATS["calls"] += 1
                    n = memo["n"]
                    a = sum(n[:j])
                    return memo["y"][..., a:a + n[j]]
        return orig_linear(proj, x)

    orig_cbc = bg._call_backbone_captured

    def call_backbone_captured(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
        if not (getattr(inputs, "ndim", 0) == 2 and inputs.shape[0] > 1 and inputs.shape[1] <= 8):
            return orig_cbc(model, inputs, cache, n_confirmed, capture_layer_ids)
        ARMED[0] = True
        try:
            return orig_cbc(model, inputs, cache, n_confirmed, capture_layer_ids)
        finally:
            ARMED[0] = False

    project._ik_projfuse = True
    M.Inkling2Attention.project = project
    M._project_slice = project_slice
    M._linear = linear
    bg._call_backbone_captured = call_backbone_captured
    log.warning("inkling-kernels: fused 8-bit attention projections for batched verify (loop-mixed in_proj, q/k/v; "
                "rows %d-%d, one-input in_proj up to %d)%s", MIN_ROWS, MAX_ROWS, SINGLE_MAX,
                f" (sliding in_proj from {WIDE_MIN} to {WIDE_MAX} rows with the wide-row kernel)" if WIDE_MIN else "")
    return True
