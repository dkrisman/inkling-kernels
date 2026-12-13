"""Routed experts for oMLX's batched verify forward, one pass over each expert's weights (INKLING_EXPERT_SPLITK).

From 12 requests a batched verify forward routes 288-768 (row, expert) pairs over Inkling 2 Mini's 128 NVFP4
experts. oMLX runs blocks below 512 pairs pair by pair (the expert pad, lifts 300-511 to 512) and larger ones
through MLX's sorted gather_qmm (on M5 its NAX gather_qmm_rhs), which reads the touched experts at ~670 GB/s,
against ~940 GB/s for a dense NVFP4 matmul of the same bytes.

Here a threadgroup owns one expert and 32 output columns: it reads those weight rows once, decodes each NVFP4 code
straight into tensor-unit (NAX) fragments and multiplies them with the expert's pairs, 16 per fragment (RF
fragments per weight pass; more pairs take another pass). K is split over S = 4 simdgroups, whose partial sums
are added in threadgroup memory (split-K), and each lane loads its next chunk's codes and scales before working
on the current one (PF). The layout is oMLX's skinny NAX matmul (custom_kernels/nax_skinny_qmm.py) with NVFP4
codes and an expert per grid row. Blocks of MIN_PAIRS..511 pairs are sent to the sorted path unpadded.

With INKLING_EXPERT_SPLITK_FUSE the whole block runs as fused_routes: one sort, the expert boundaries once,
gate/up reading its rows through the sort order with the NVFP4 tensor scale and the softcapped SwiGLU in its
epilogue, and down writing each pair to its unsorted position. Bit-identical to the unfused path.

Weights decode exactly as MLX's (an E2M1 code times its E4M3 group scale is exact in BF16; the tensor scale is
applied after, as oMLX does for BF16 activations); the products accumulate in FP32. The summation order differs
from MLX's kernel (K split, K permuted inside 64-value chunks), so outputs are not bit-identical to stock:
test_expsplit.py compares the expert outputs, test_expsplit_logits.py the model's logits.
"""
from __future__ import annotations

import functools
import os

import mlx.core as mx

ON = os.environ.get("INKLING_EXPERT_SPLITK", "") not in ("", "0")
S_FORCE = int(os.environ.get("INKLING_EXPERT_SPLITK_S", "0") or 0)
RF = int(os.environ.get("INKLING_EXPERT_SPLITK_RF", "1") or 1)
CF = int(os.environ.get("INKLING_EXPERT_SPLITK_CF", "1") or 1)
PF = int(os.environ.get("INKLING_EXPERT_SPLITK_PF", "1") or 0)
MIN_PAIRS = int(os.environ.get("INKLING_EXPERT_SPLITK_MIN", "256") or 256)
FUSE = os.environ.get("INKLING_EXPERT_SPLITK_FUSE", "") not in ("", "0")
MAX_PAIRS = int(os.environ.get("INKLING_EXPERT_SPLITK_MAX", "1024") or 1024)   # verify blocks, not prefill chunks
STATS = {"calls": 0, "routed": 0, "fused": 0}

_SOURCE = """
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = K / 64;

    const int e = int(threadgroup_position_in_grid.y);
    const int start = offs[e];
    const int cnt = offs[e + 1] - start;
    if (cnt <= 0) {
        return;
    }
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int n0 = int(threadgroup_position_in_grid.x) * 32 * CF;

    // The lane's weight rows: columns n0 + 16 f + fm + 8 i; in each 64-value chunk it reads codes 16 q4 .. 16 q4 + 15
    // (8 bytes, one E4M3 scale).
    const device uchar* wrow[2 * CF][2];
    const device uchar* srow[2 * CF][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2 * CF; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const ulong n = ulong(e) * N + ulong(n0 + 16 * f + fm + 8 * i);
            wrow[f][i] = (const device uchar*)w + n * (K / 2) + 8 * q4;
            srow[f][i] = sc + n * (K / 16) + q4;
        }
    }
    threadgroup float red[(S > 1 ? S - 1 : 1) * 2 * CF * 8 * 32];

    for (int r0 = 0; r0 < cnt; r0 += 16 * RF) {
        const int rows = min(16 * RF, cnt - r0);
        const int nt = (rows + 15) / 16;
        const device T* xrow[RF][2];
        OMLX_NAX_UNROLL
        for (int t = 0; t < RF; ++t) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                xrow[t][i] = x + ulong(start + r0 + min(16 * t + fm + 8 * i, rows - 1)) * K + 16 * q4;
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

        // raw codes and scale bytes of the lane's next chunk are loaded one chunk ahead (PF)
        uint2 wn[2 * CF][2];
        uint sn[2 * CF][2];
        if (PF && sg < GROUPS) {
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    wn[f][i] = *(const device uint2*)(wrow[f][i] + 32 * sg);
                    sn[f][i] = srow[f][i][4 * sg];
                }
            }
        }
        for (int g = sg; g < GROUPS; g += S) {
            uint2 wv[2 * CF][2];
            float s[2 * CF][2];
            uint sbs[2 * CF][2];
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    if (PF) {
                        wv[f][i] = wn[f][i];
                        sbs[f][i] = sn[f][i];
                    } else {
                        wv[f][i] = *(const device uint2*)(wrow[f][i] + 32 * g);
                        sbs[f][i] = srow[f][i][4 * g];
                    }
                }
            }
            if (PF && g + S < GROUPS) {
                OMLX_NAX_UNROLL
                for (int f = 0; f < 2 * CF; ++f) {
                    OMLX_NAX_UNROLL
                    for (int i = 0; i < 2; ++i) {
                        wn[f][i] = *(const device uint2*)(wrow[f][i] + 32 * (g + S));
                        sn[f][i] = srow[f][i][4 * (g + S)];
                    }
                }
            }
            OMLX_NAX_UNROLL
            for (int f = 0; f < 2 * CF; ++f) {
                OMLX_NAX_UNROLL
                for (int i = 0; i < 2; ++i) {
                    const uint sb = sbs[f][i];
                    const uint ex = (sb >> 3) & 15u;
                    const uint mt = sb & 7u;
                    float v = ex == 0u ? float(mt) * 0.001953125f : as_type<float>(((ex + 120u) << 23) | (mt << 20));
                    s[f][i] = (sb & 128u) ? -v : v;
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
                        const uint word = j < 2 ? wv[f][i].x : wv[f][i].y;
                        OMLX_NAX_UNROLL
                        for (int c = 0; c < 4; ++c) {
                            const uint q = (word >> (4 * ((4 * j + c) & 7))) & 15u;
                            const float v = IK_FP4[q & 7u] * s[f][i];
                            B[f][4 * i + c] = static_cast<T>((q & 8u) ? -v : v);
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
                        device T* yp = y + ulong(start + r0 + r) * N + n0 + fn;
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2 * CF; ++f) {
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) {
                                yp[16 * f + c] = static_cast<T>(acc[t][f][4 * i + c]);
                            }
                        }
                    }
                }
            }
        }
    }
"""


_XROW = "                xrow[t][i] = x + ulong(start + r0 + min(16 * t + fm + 8 * i, rows - 1)) * K + 16 * q4;\n"
_STORE = """                        device T* yp = y + ulong(start + r0 + r) * N + n0 + fn;
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2 * CF; ++f) {
                            OMLX_NAX_UNROLL
                            for (int c = 0; c < 4; ++c) {
                                yp[16 * f + c] = static_cast<T>(acc[t][f][4 * i + c]);
                            }
                        }
"""
# fused gate/up: rows read through the sort order; the epilogue applies the expert's NVFP4 tensor scale and
# oMLX's softcapped SwiGLU to each lane's adjacent (gate, up) column pair, with _softcapped_swiglu's rounding points
_STORE_SWIGLU = """                        device T* yp = y + ulong(start + r0 + r) * (N / 2) + (n0 + fn) / 2;
                        const float sc13 = float(static_cast<T>(gs[e] * (1.0f / 2688.0f)));
                        const float gc = caps[0];
                        const float uc = caps[1];
                        OMLX_NAX_UNROLL
                        for (int f = 0; f < 2 * CF; ++f) {
                            OMLX_NAX_UNROLL
                            for (int c2 = 0; c2 < 2; ++c2) {
                                float g = float(static_cast<T>(acc[t][f][4 * i + 2 * c2]));
                                float u = float(static_cast<T>(acc[t][f][4 * i + 2 * c2 + 1]));
                                g = float(static_cast<T>(g * sc13));
                                u = float(static_cast<T>(u * sc13));
                                const float o = metal::precise::tanh(g / gc) * gc * (1.0f / (1.0f + metal::precise::exp(-g)))
                                                * (metal::precise::tanh(u / uc) * uc);
                                yp[8 * f + c2] = static_cast<T>(o);
                            }
                        }
"""


def _variant(mode: int) -> str:
    src = _SOURCE
    assert src.count(_XROW) == 1 and src.count(_STORE) == 1
    if mode == 1:
        src = src.replace(_XROW, _XROW.replace("ulong(start + r0 + min(16 * t + fm + 8 * i, rows - 1))",
                                               "ulong(order[start + r0 + min(16 * t + fm + 8 * i, rows - 1)] / KTOP)"))
        src = src.replace(_STORE, _STORE_SWIGLU)
    elif mode == 2:   # down projection: each pair written to its unsorted position
        src = src.replace(_STORE, _STORE.replace("ulong(start + r0 + r) * N", "ulong(order[start + r0 + r]) * N"))
    return src


@functools.cache
def _kernel(mode: int = 0):
    from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
    header = NAX_TILE_HEADER + "\nconstant float IK_FP4[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};\n"
    names = {0: ["x", "w", "sc", "offs"], 1: ["x", "w", "sc", "offs", "order", "gs", "caps"],
             2: ["x", "w", "sc", "offs", "order"]}[mode]
    return mx.fast.metal_kernel(name=f"ik_expsplit{mode or ''}", input_names=names, output_names=["y"],
                                header=header, source=_variant(mode))


def split(k: int) -> int:
    if S_FORCE:
        return S_FORCE
    return 4


def supported(proj, x) -> bool:
    if proj.mode != "nvfp4" or proj.group_size != 16 or proj.bits != 4 or x.dtype != mx.bfloat16:
        return False
    if proj.get("biases") is not None:
        return False
    n, k = int(proj.weight.shape[1]), int(proj.weight.shape[2]) * 8
    return n % 32 == 0 and k % 64 == 0


def offsets(idx: mx.array, experts: int) -> mx.array:
    """Start of each expert's pairs in sorted indices, plus the end: (experts + 1,) int32."""
    edges = mx.arange(experts + 1, dtype=mx.uint32)
    return mx.sum(idx[None, :] < edges[:, None], axis=1).astype(mx.int32)


def gather(proj, x: mx.array, idx: mx.array, s: int | None = None, rf: int | None = None, cf: int | None = None,
           pf: int | None = None) -> mx.array:
    """gather_qmm(x, proj, rhs_indices=idx, transpose=True, sorted_indices=True) for x (P, 1, K) bf16, idx (P,) sorted."""
    e, n = int(proj.weight.shape[0]), int(proj.weight.shape[1])
    k = int(proj.weight.shape[2]) * 8
    p = int(x.shape[0])
    s = s or split(k)
    cf = cf or CF
    (y,) = _kernel()(
        inputs=[mx.contiguous(x.reshape(p, k)), proj.weight, proj.scales, offsets(idx, e)],
        template=[("T", x.dtype), ("K", k), ("N", n), ("RF", rf or RF), ("S", s), ("CF", cf), ("PF", PF if pf is None else pf)],
        grid=(32 * s * (n // (32 * cf)), e, 1),
        threadgroup=(32 * s, 1, 1),
        output_shapes=[(p, n)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(p, 1, n)


def _caps(experts):
    c = experts.__dict__.get("_ik_caps")
    if c is None:
        c = mx.stack([experts._gcap.astype(mx.float32), experts._ucap.astype(mx.float32)])
        mx.eval(c)
        object.__setattr__(experts, "_ik_caps", c)
    return c


def fused_routes(experts, x: mx.array, inds: mx.array, s: int | None = None) -> mx.array:
    """Inkling2Experts.routes for a batched block: [rows, K, H] unweighted expert outputs, before the w2
    tensor scale. One sort, the expert boundaries once, gate/up with scale + SwiGLU in its epilogue, down written
    unsorted: no input gather, inverse sort, SwiGLU kernel or unsort gather."""
    rows, k = int(inds.shape[0]), int(inds.shape[1])
    w13, w2 = experts.w13, experts.w2
    e, n13 = int(w13.weight.shape[0]), int(w13.weight.shape[1])
    h, i = int(w13.weight.shape[2]) * 8, int(w2.weight.shape[2]) * 8
    p = rows * k
    s = s or split(h)
    flat = inds.reshape(-1).astype(mx.uint32)
    order = mx.argsort(flat).astype(mx.uint32)
    offs = offsets(flat[order], e)
    (act,) = _kernel(1)(
        inputs=[mx.contiguous(x), w13.weight, w13.scales, offs, order, w13.global_scale, _caps(experts)],
        template=[("T", x.dtype), ("K", h), ("N", n13), ("RF", RF), ("S", s), ("CF", CF), ("PF", PF), ("KTOP", k)],
        grid=(32 * s * (n13 // (32 * CF)), e, 1), threadgroup=(32 * s, 1, 1),
        output_shapes=[(p, n13 // 2)], output_dtypes=[x.dtype])
    s2 = split(i)
    (z,) = _kernel(2)(
        inputs=[act, w2.weight, w2.scales, offs, order],
        template=[("T", x.dtype), ("K", i), ("N", h), ("RF", RF), ("S", s2), ("CF", CF), ("PF", PF)],
        grid=(32 * s2 * (h // (32 * CF)), e, 1), threadgroup=(32 * s2, 1, 1),
        output_shapes=[(p, h)], output_dtypes=[x.dtype])
    return z.reshape(rows, k, h)


def fused_ok(experts, x, inds) -> bool:
    return (x.ndim == 2 and inds.ndim == 2 and x.shape[0] == inds.shape[0] and supported(experts.w13, x)
            and supported(experts.w2, x) and experts.w13.weight.shape[1] % 64 == 0
            and getattr(experts, "_gcap", None) is not None and getattr(experts, "_ucap", None) is not None)


HINTS = frozenset(("batched", "s13"))   # keywords of oMLX's routes that a replacement may drop (see install)


def install() -> bool:
    """Route oMLX's sorted expert gather_qmm (batched verify sizes) through gather()."""
    if not ON:
        return False
    from omlx.patches.inkling2 import model as M
    cls = M.ExpertProj
    if getattr(cls.__call__, "_ik_split", False):
        return True
    orig = cls.__call__

    # oMLX 0.8.5 passes token_rows (the sorted rows' tokens); x is still each pair's row
    def __call__(self, x, idx, sorted_indices, *rest):
        if (sorted_indices and x.ndim == 3 and x.shape[1] == 1 and idx.ndim == 1
                and MIN_PAIRS <= x.shape[0] <= MAX_PAIRS and supported(self, x)):
            STATS["calls"] += 1
            return gather(self, x, idx)
        return orig(self, x, idx, sorted_indices, *rest)

    __call__._ik_split = True
    cls.__call__ = __call__

    # Blocks of MIN_PAIRS..511 pairs: oMLX runs them pair by pair (or exppad pads them to 512); send them to the
    # sorted path unpadded, where __call__ above takes them.
    from omlx.patches.inkling2 import verify_experts as VE
    orig_routes = M.Inkling2Experts.routes

    # oMLX 0.8.5: sorted_rows=True asks for (z, rows); rows None means z is in route order.
    # Keywords a later oMLX adds (HINTS: `batched`, which only picks one of oMLX's own kernels, and `s13`, the w13
    # tensor scale per route computed ahead, which the fused block applies itself) go on to oMLX's routes when it
    # runs and are dropped when the fused block does. Any other new keyword leaves the whole call to oMLX.
    def routes(self, x, inds, call=None, sorted_rows=False, **kw):
        extra = dict(kw, sorted_rows=True) if sorted_rows else kw
        if not kw.keys() <= HINTS:
            return orig_routes(self, x, inds, call, **extra)
        if (FUSE and call is None and inds.ndim == 2 and MIN_PAIRS <= inds.size <= MAX_PAIRS
                and not M.is_row_exact_armed() and fused_ok(self, x, inds)):
            STATS["fused"] += 1
            z = fused_routes(self, x, inds)
            return (z, None) if sorted_rows else z
        if call is None and inds.ndim == 2 and not M.is_row_exact_armed():
            experts = int(self.w13.weight.shape[0])
            target = VE.PAIRS_PER_EXPERT * experts
            if MIN_PAIRS <= inds.size < target and supported(self.w13, x) and supported(self.w2, x):
                STATS["routed"] += 1
                return orig_routes(self, x, inds, call=(target, int(inds.shape[0]), experts), **extra)
        return orig_routes(self, x, inds, call, **extra)

    routes._ik_split = True
    M.Inkling2Experts.routes = routes
    import logging
    logging.getLogger("inkling_kernels").warning(
        "inkling-kernels: split-K NVFP4 experts for batched verify (%d-%d pairs, S %s, RF %d%s)",
        MIN_PAIRS, MAX_PAIRS, S_FORCE or "auto", RF, ", fused block" if FUSE else "")
    return True
