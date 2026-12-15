"""Fused sliding-window attention input stage for Inkling 2 (``Inkling2Layer._pre``).

For a sliding layer visit with at most ``MAX_ROWS`` rows this replaces, after
the attention-residual mix and the loop controllers:

  3x RMSNorm + cast, 4x 8-bit qmv (in_proj row slices: q | k | v | r,gate,sink),
  2x short conv (k, v), 3x l2-clip (q, k, r), unit-RMS + cast of v and the
  r @ rel_proj matmul  (~22 dispatches)

with ONE kernel. Each threadgroup owns one head-sized output slice:

  tg  0..23  q head h      : norm(xq) . Wq[h]    -> l2clip(q_scale[h])
  tg 24..31  k head g      : norm(xk) . Wk[g]    -> short conv (state) -> l2clip
  tg 32..39  v head g      : norm(xv) . Wv[g]    -> short conv (state) -> unit RMS
  tg 40..63  r head h      : norm(xq) . Wr[h]    -> l2clip(r_scale[h]) -> @ rel_proj
  tg 64..87  gate chunk    : norm(xq) . Wgate[128 rows]
  tg 88      sink          : norm(xq) . Wsink[24 rows]

Every threadgroup recomputes the RMSNorm of the input it needs (2304 values)
into threadgroup memory, rounded to BF16 exactly as the stock path, so no
cross-threadgroup synchronisation is needed. Rounding points follow the stock
ops: qmv outputs in BF16; short conv as ``kernels.short_conv`` (statement by
statement); clips and norms in FP32 with BF16 results.
"""

from __future__ import annotations

import os

import mlx.core as mx


def _LW(layer):
    """Loop-controller weights (down, gain_forget) in loopmix's kernel layout when loopmix converted
    them (kept beside the originals, which oMLX's own loop path reads, 0.8.4 and 0.8.5), else the originals."""
    w = layer.__dict__.get("_ik_loop")
    return w if w is not None else (layer.loop_down, layer.loop_gain_forget)

_LAZY_SLICES = os.environ.get("INKLING_PP_LAZY_DEBUG") == "1"   # tests/test_threadcache.py only: the cached loop slices left lazy, as they were before the fix
MAX_ROWS = int(__import__("os").environ.get("INKLING_PREPROJ_ROWS", __import__("os").environ.get("INKLING_WIDE_ROWS", "16")))   # kernel B / B' rows (INKLING_WIDE_ROWS=4: old limit)
A_ROWS = 4   # kernel A stages its rows in threadgroup memory: wider blocks run in chunks
_TG = 256
_SG = _TG // 32
# kernel A geometry (experiment knobs): threads per threadgroup and output rows per simdgroup;
# rows per threadgroup must divide the segment boundaries
_ATG = int(__import__("os").environ.get("INKLING_PREPROJ_ATG", "1024"))
_RPS = int(__import__("os").environ.get("INKLING_PREPROJ_RPS", "2"))
_BTG = int(__import__("os").environ.get("INKLING_PREPROJ_BTG", "256"))   # kernel B threads (>= 128)

_PROJ_SOURCE = """
#define WPF @WPF@
    // Kernel A: RMSNorm + 8-bit qmv. 32 output rows per threadgroup (4 per simdgroup);
    // the segment boundaries (C0..C3) are multiples of 32, so a threadgroup has one source.
    constexpr uint NSG = TG / 32;
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row_base = tg * (NSG * RPS);
    const device float* src = (row_base >= C0 && row_base < C1) ? xk : ((row_base >= C1 && row_base < C2) ? xv : xq);

    threadgroup bfloat xs[L][H];
    threadgroup float red[NSG];
#if WPF
    // this lane's weights, scales and biases loaded before the norm prologue (latency overlap)
    constexpr uint NIT = WPF;   // iterations prefetched (of (H / 16 + 31) / 32)
    uint4 wq[NIT][RPS];
    float wsc[NIT][RPS], wbi[NIT][RPS];
    {
        const uint rr0 = row_base + sg * RPS;
        for (uint it = 0; it < NIT; ++it) {
            const uint v4 = lane + 32 * it;
            for (uint j = 0; j < RPS; ++j) {
                const uint row = rr0 + j;
                if (v4 < H / 16 && row < NROWS) {
                    wq[it][j] = ((const device uint4*)(w + (size_t)row * (H / 4)))[v4];
                    wsc[it][j] = float(ws[(size_t)row * (H / 64) + v4 / 4]);
                    wbi[it][j] = float(wb[(size_t)row * (H / 64) + v4 / 4]);
                }
            }
        }
    }
#endif
    for (uint l = 0; l < L; ++l) {
        const device float* xr = src + (size_t)l * H;
        float ss = 0.0f;
        for (uint i = tid; i < H; i += TG) { float v = xr[i]; ss += v * v; }
        ss = simd_sum(ss);
        if (lane == 0) red[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint j = 0; j < NSG; ++j) tot += red[j];
        float inv = metal::precise::rsqrt(tot / H + 1e-6f);
        for (uint i = tid; i < H; i += TG) xs[l][i] = bfloat((xr[i] * inv) * float(nw[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float acc[RPS][L];
    for (uint j = 0; j < RPS; ++j) for (uint l = 0; l < L; ++l) acc[j][l] = 0.0f;
    uint r0 = row_base + sg * RPS;
    for (uint v4 = lane; v4 < H / 16; v4 += 32) {          // 16 codes per uint4
        uint e = v4 * 16;
#if WPF
        const uint it = (v4 - lane) / 32;
        const bool pf = it < NIT;
#endif
        float xv16[L][16];
        float xsum[L];
        for (uint l = 0; l < L; ++l) {
            xsum[l] = 0.0f;
            for (uint t = 0; t < 16; ++t) { xv16[l][t] = float(xs[l][e + t]); xsum[l] += xv16[l][t]; }
        }
        for (uint j = 0; j < RPS; ++j) {
            uint row = r0 + j;
            if (row >= NROWS) break;
#if WPF
            uint4 q4; float sc, bi;
            if (pf) { q4 = wq[it][j]; sc = wsc[it][j]; bi = wbi[it][j]; }
            else {
                q4 = ((const device uint4*)(w + (size_t)row * (H / 4)))[v4];
                sc = float(ws[(size_t)row * (H / 64) + v4 / 4]);
                bi = float(wb[(size_t)row * (H / 64) + v4 / 4]);
            }
#else
            uint4 q4 = ((const device uint4*)(w + (size_t)row * (H / 4)))[v4];
            float sc = float(ws[(size_t)row * (H / 64) + v4 / 4]);
            float bi = float(wb[(size_t)row * (H / 64) + v4 / 4]);
#endif
            uint qq[4] = {q4.x, q4.y, q4.z, q4.w};
            for (uint l = 0; l < L; ++l) {
                float d = 0.0f;
                for (uint u = 0; u < 4; ++u) {
                    uint q = qq[u];
                    d += xv16[l][4*u] * float(q & 0xff) + xv16[l][4*u+1] * float((q >> 8) & 0xff)
                       + xv16[l][4*u+2] * float((q >> 16) & 0xff) + xv16[l][4*u+3] * float(q >> 24);
                }
                acc[j][l] += sc * d + bi * xsum[l];
            }
        }
    }
    for (uint j = 0; j < RPS; ++j) {
        uint row = r0 + j;
        for (uint l = 0; l < L; ++l) {
            float v = simd_sum(acc[j][l]);
            if (lane == 0 && row < NROWS) y[(size_t)l * NROWS + row] = bfloat(v);
        }
    }
"""

_EPI_SOURCE = """
    // Kernel B: per-head epilogues on the projections y [L, NROWS] (BF16).
    constexpr uint NSG = TG / 32;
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
    threadgroup bfloat rq[L][DR];
    for (uint l = sg; l < L; l += NSG) {   // one simdgroup per row (more rows: loop)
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
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            if (i >= n) continue;
            bfloat o = bfloat(vals[k] * f);
            if (seg == 0) q_out[((size_t)l * HQ + unit) * D + i] = o;
            else if (seg == 1) k_out[((size_t)l * HKV + unit) * D + i] = o;
            else if (seg == 2) v_out[((size_t)l * HKV + unit) * D + i] = o;
            else rq[l][i] = o;
        }
    }
    if (seg != 3) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint l = 0; l < L; ++l)
        for (uint j = tid; j < R; j += TG) {
            float a = 0.0f;
            for (uint i = 0; i < DR; ++i) a += float(rq[l][i]) * float(relp[i * R + j]);
            rel_out[((size_t)l * HQ + unit) * R + j] = bfloat(a);
        }
"""

# Kernel A2 (INKLING_PREPROJ_A2=N: blocks of N..4 rows): the same projection with the work turned
# column-major. A thread owns 16 hidden channels (one uint4 of codes per weight row): it loads and
# normalizes its own activations for every block row once, keeps them in registers, and walks RPT
# weight rows; each row's partial is reduced across the threadgroup's 144 threads (simd_sum per
# simdgroup, the 5 simdgroup parts summed at the end). Nothing is staged in threadgroup memory and
# no activation is reloaded per weight row, which is what kernel A pays for at 4 rows. The dot
# products sum in a different order than kernel A (channel blocks across lanes), so y differs in
# the last FP32 bits before its BF16 rounding (rare one-ulp flips).
_PROJ2_SOURCE = """
    constexpr uint NB = H / 16;
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const device float* src = (row0 >= C0 && row0 < C1) ? xk : ((row0 >= C1 && row0 < C2) ? xv : xq);
    const bool on = tid < NB;
    const uint c0 = min(tid, NB - 1) * 16;
    threadgroup float red[L][NSG];
    threadgroup float part[RPT][L][NSG];
    for (uint l = 0; l < L; ++l) {
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        float ss = 0.0f;
        for (uint u = 0; u < 4; ++u) {
            const float4 v4 = s4[u];
            for (uint t = 0; t < 4; ++t) ss += v4[t] * v4[t];
        }
        ss = simd_sum(on ? ss : 0.0f);
        if (lane == 0) red[l][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // normalized activations as BF16 bits in 16-bit registers (X16) or as floats
    XT x[L][16];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        float tot = 0.0f;
        for (uint j = 0; j < NSG; ++j) tot += red[l][j];
        const float inv = metal::precise::rsqrt(tot / H + 1e-6f);
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        const device float4* n4 = (const device float4*)(nw + c0);
        float s = 0.0f;
        for (uint u = 0; u < 4; ++u) {
            const float4 v4 = s4[u], g4 = n4[u];
            for (uint t = 0; t < 4; ++t) {
                const bfloat vb = bfloat((v4[t] * inv) * g4[t]);
                s += float(vb);
                x[l][4 * u + t] = XSTORE(vb);
            }
        }
        xsum[l] = s;
    }
    for (uint j = 0; j < RPT; j += JU) {
        uint4 qj[JU];
        float scj[JU], bij[JU];
        for (uint u = 0; u < JU; ++u) {
            const uint row = min(row0 + j + u, (uint)NROWS - 1);
            qj[u] = ((const device uint4*)(w + (size_t)row * (H / 4)))[c0 / 16];
            scj[u] = float(ws[(size_t)row * (H / 64) + c0 / 64]);
            bij[u] = float(wb[(size_t)row * (H / 64) + c0 / 64]);
        }
        for (uint u = 0; u < JU; ++u) {
            float d[L];
            for (uint l = 0; l < L; ++l) d[l] = 0.0f;
            for (uint k = 0; k < 4; ++k) {
                const uint q = qj[u][k];
#if XMODE == 3
                half hs[L];
                for (uint l = 0; l < L; ++l) hs[l] = 0.0h;
                for (uint bb = 0; bb < 4; ++bb) {
                    const half f = half((q >> (8 * bb)) & 0xff);
                    for (uint l = 0; l < L; ++l) hs[l] += x[l][4 * k + bb] * f;
                }
                for (uint l = 0; l < L; ++l) d[l] += float(hs[l]);
#elif XMODE == 2
                for (uint bb = 0; bb < 4; ++bb) {
                    const half f = half((q >> (8 * bb)) & 0xff);
                    for (uint l = 0; l < L; ++l) d[l] += float(x[l][4 * k + bb] * f);
                }
#else
                for (uint bb = 0; bb < 4; ++bb) {
                    const float f = float((q >> (8 * bb)) & 0xff);
                    for (uint l = 0; l < L; ++l) d[l] += XLOAD(x[l][4 * k + bb]) * f;
                }
#endif
            }
            for (uint l = 0; l < L; ++l) {
                float v = on ? scj[u] * (d[l] * XUNSCALE) + bij[u] * xsum[l] : 0.0f;
                v = simd_sum(v);
                if (lane == 0) part[j + u][l][sg] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < RPT * L; i += TG) {
        const uint j = i / L, l = i % L;
        const uint row = row0 + j;
        if (row < NROWS) {
            float t = 0.0f;
            for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
            y[(size_t)l * NROWS + row] = bfloat(t);
        }
    }
"""
# activation registers / product arithmetic: 0 float, 1 BF16 bits converted at use (the same values
# as 0), 2 half activations (x 2^-6) and half products summed in float, 3 half sums of 4 products
# (2 and 3 are not exact and no faster in the block). "auto": 0 for 4-row blocks, 1 below, which is
# what each width runs fastest with (4 rows: 13.7 vs 13.8 ms; 3 rows: 11.94 vs 11.90).
_A2_DEFS = {
    0: "#define XT float\n#define XSTORE(v) float(v)\n#define XLOAD(u) (u)\n#define XUNSCALE 1.0f\n",
    1: "#define XT ushort\n#define XSTORE(v) as_type<ushort>(v)\n#define XLOAD(u) as_type<float>(uint(u) << 16)\n#define XUNSCALE 1.0f\n",
    2: "#define XT half\n#define XSTORE(v) half(float(v) * 0.015625f)\n#define XLOAD(u) (u)\n#define XUNSCALE 64.0f\n",
    3: "#define XT half\n#define XSTORE(v) half(float(v) * 0.015625f)\n#define XLOAD(u) (u)\n#define XUNSCALE 64.0f\n",
}
_A2_X = os.environ.get("INKLING_PREPROJ_A2_X", "auto")
A2_MIN = int(os.environ.get("INKLING_PREPROJ_A2", "0"))        # smallest block on kernel A2 (0: off)
A2_RPT = int(os.environ.get("INKLING_PREPROJ_A2_RPT", "32"))   # weight rows per threadgroup
A2_JU = int(os.environ.get("INKLING_PREPROJ_A2_JU", "2"))      # weight rows loaded per step (divides RPT)
# Wide blocks (default 4 = off; SLOWER, kept for the record): blocks of more than 4 rows run kernel A2 in chunks of up to
# A2_WIDE rows (as equal as possible) instead of 4. Kernel A2 keeps rows in registers, so a chunk reads
# the weights once; each row's arithmetic does not depend on the chunk, so the values are those of the
# 4-row chunks wherever those ran kernel A2. Wide chunks use their own activation mode and step.
A2_WIDE = int(os.environ.get("INKLING_PREPROJ_A2_WIDE", "4"))
A2_WIDE_X = int(os.environ.get("INKLING_PREPROJ_A2_WIDE_X", "0"))   # XMODE 1 (16-bit registers) is WRONG at 8 rows
A2_WIDE_JU = int(os.environ.get("INKLING_PREPROJ_A2_WIDE_JU", "1"))


def row_chunks(length: int, a2: bool) -> list[tuple[int, int]]:
    """(start, rows) chunks of a block wider than A_ROWS: 4-row chunks, or with kernel A2 on and
    A2_WIDE > 4, as few chunks of at most A2_WIDE rows as possible, sizes as equal as possible."""
    if not (a2 and A2_WIDE > A_ROWS):
        return [(i, min(A_ROWS, length - i)) for i in range(0, length, A_ROWS)]
    n = -(-length // A2_WIDE)
    base, extra = divmod(length, n)
    out, start = [], 0
    for i in range(n):
        c = base + (i < extra)
        out.append((start, c))
        start += c
    return out


def a2_ju(length: int) -> int:
    return A2_WIDE_JU if length > A_ROWS else A2_JU
HOST_DIET = os.environ.get("INKLING_HOST_DIET", "0") == "1"
_PROJ2 = {}
_A2_TPL = {}
_MOD_M = None
_ATTNRES_FN = None
_LOOPFUSE_MOD = None
_LOOPFUSE_ON = False


def _init_diet_refs():
    global _MOD_M, _ATTNRES_FN, _LOOPFUSE_MOD, _LOOPFUSE_ON
    if _MOD_M is None:
        from omlx.patches.inkling2 import model as M
        _MOD_M = M
    if _ATTNRES_FN is None:
        try:
            import attnres
            _ATTNRES_FN = attnres.attn_res_rms
        except Exception:
            pass
    if _LOOPFUSE_MOD is None:
        try:
            import loopfuse
            _LOOPFUSE_MOD = loopfuse
            _LOOPFUSE_ON = bool(loopfuse.ENABLED)
        except Exception:
            _LOOPFUSE_ON = False


def _proj2(length: int):
    if length > A_ROWS:
        x = 0 if (A2_WIDE_X == 1 and length > 6) else A2_WIDE_X   # XMODE 1 gave wrong values at 8 rows
    else:
        x = (0 if length >= 4 else 1) if _A2_X == "auto" else int(_A2_X)
    k = _PROJ2.get(x)
    if k is None:
        k = _PROJ2[x] = mx.fast.metal_kernel(
            name=f"inkling_sliding_proj_cm{x}", input_names=["xq", "xk", "xv", "nw", "w", "ws", "wb"],
            output_names=["y"], source=_PROJ2_SOURCE, header="#define XMODE %d\n" % x + _A2_DEFS[x])
    return k


_proj = mx.fast.metal_kernel(
    name="inkling_sliding_proj",
    input_names=["xq", "xk", "xv", "nw", "w", "ws", "wb"],
    output_names=["y"],
    source=_PROJ_SOURCE.replace("@WPF@", os.environ.get("INKLING_PREPROJ_WPF", "0")),
)
_epi = mx.fast.metal_kernel(
    name="inkling_sliding_epilogue",
    input_names=["y", "kconv", "vconv", "kst", "vst", "qscale", "rscale", "relp", "consts"],
    output_names=["q_out", "k_out", "v_out", "rel_out", "kxp", "vxp"],
    source=_EPI_SOURCE,
)


LAYER0 = os.environ.get("INKLING_LAYER0_FUSE", "0") == "1"


def supported(layer, rows: int, dtype) -> bool:
    a = layer.attn
    p = a.in_proj if a.sliding else None
    rpt = _ATG // 32 * _RPS
    return (a.sliding and (layer.layer_idx > 0 or LAYER0) and rows <= MAX_ROWS and dtype == mx.bfloat16
            and all(c % rpt == 0 for c in a._cuts[:3])
            and type(p) is __import__("mlx.nn").nn.QuantizedLinear and p.bits == 8 and p.group_size == 64
            and getattr(p, "mode", "affine") == "affine" and a.head_dim == 128 and a.conv_k == 4)


def project_a(layer, xq, xk, xv):
    """Kernel A: RMSNorm + in_proj for all rows. Returns y [B, L, NROWS] BF16."""
    if HOST_DIET:
        pf = layer.__dict__.get("_pp_proj_fast")
        if pf is not None:
            w, ws, wb, nrows, c0, c1, c2, nw32, a2_ok = pf
            b, length, hidden = xq.shape
            if (length <= A_ROWS or length <= A2_WIDE) and a2_ok and length >= A2_MIN:
                xq = xq if xq.dtype == mx.float32 else xq.astype(mx.float32)
                xk = xk if xk.dtype == mx.float32 else xk.astype(mx.float32)
                xv = xv if xv.dtype == mx.float32 else xv.astype(mx.float32)
                key = (length, hidden, nrows, c0, c1, c2)
                cached = _A2_TPL.get(key)
                if cached is None:
                    tg2 = -(-(hidden // 16) // 32) * 32
                    tpl = [("L", length), ("H", hidden), ("NROWS", nrows), ("TG", tg2), ("RPT", A2_RPT),
                           ("JU", a2_ju(length)), ("C0", c0), ("C1", c1), ("C2", c2)]
                    cached = (tpl, (-(-nrows // A2_RPT) * tg2, 1, 1), (tg2, 1, 1), _proj2(length))
                    _A2_TPL[key] = cached
                tpl, grid, tg, kfn = cached
                return kfn(
                    inputs=[xq, xk, xv, nw32, w, ws, wb],
                    template=tpl, grid=grid, threadgroup=tg,
                    output_shapes=[(b, length, nrows)], output_dtypes=[mx.bfloat16],
                )[0]
    a = layer.attn
    p = a.in_proj
    b, length, hidden = xq.shape
    c0, c1, c2 = a._cuts[:3]
    f32 = lambda x: x if x.dtype == mx.float32 else x.astype(mx.float32)
    nrows = p.weight.shape[0]
    rpt = _ATG // 32 * _RPS
    a2 = bool(A2_MIN and hidden % 64 == 0 and all(c % A2_RPT == 0 for c in (c0, c1, c2)))
    if length > A_ROWS and not (a2 and length <= A2_WIDE):   # rows are independent: chunks give the same values
        parts = [project_a(layer, xq[:, i:i + n], xk[:, i:i + n], xv[:, i:i + n])
                 for i, n in row_chunks(length, a2)]
        return mx.concatenate(parts, axis=1)
    if a2 and length >= A2_MIN:
        tg2 = -(-(hidden // 16) // 32) * 32
        return _proj2(length)(
            inputs=[f32(xq), f32(xk), f32(xv), layer._preproj_nw32, p.weight, p.scales, p.biases],
            template=[("L", length), ("H", hidden), ("NROWS", nrows), ("TG", tg2), ("RPT", A2_RPT), ("JU", a2_ju(length)),
                      ("C0", c0), ("C1", c1), ("C2", c2)],
            grid=(-(-nrows // A2_RPT) * tg2, 1, 1),
            threadgroup=(tg2, 1, 1),
            output_shapes=[(b, length, nrows)],
            output_dtypes=[mx.bfloat16],
        )[0]
    return _proj(
        inputs=[f32(xq), f32(xk), f32(xv), layer.attn_norm.weight, p.weight, p.scales, p.biases],
        template=[("L", length), ("H", hidden), ("NROWS", nrows), ("TG", _ATG), ("RPS", _RPS),
                  ("C0", c0), ("C1", c1), ("C2", c2)],
        grid=(-(-nrows // rpt) * _ATG, 1, 1),
        threadgroup=(_ATG, 1, 1),
        output_shapes=[(b, length, nrows)],
        output_dtypes=[mx.bfloat16],
    )[0]


def fused_project(layer, xq, xk, xv, ks, vs):
    """xq/xk/xv: [B=1, L, H] FP32 pre-norm inputs (the same array when not looped).
    Returns project()'s outputs: q, k, v (head-major), rel, gate, sink, ks, vs."""
    a = layer.attn
    p = a.in_proj
    b, length, hidden = xq.shape
    hq, hkv, d, dr = a.n_heads, a.n_kv, a.head_dim, a.d_rel
    r = a.rel_extent
    c0, c1, c2, c3, c4 = a._cuts  # q | k | v | r | gate | sink boundaries
    consts = layer._preproj_consts  # built by prepare() at install (never inside a trace)
    nrows = p.weight.shape[0]
    common = [("L", length), ("H", hidden), ("NROWS", nrows), ("TG", _TG),
              ("C0", c0), ("C1", c1), ("C2", c2)]
    y = project_a(layer, xq, xk, xv)
    q, k, v, rel, kxp, vxp = _epi(
        inputs=[y, a.k_conv, a.v_conv, ks, vs,
                a.q_scale, a.r_scale, a.rel_proj, consts],
        template=common[:3] + [("TG", _BTG)] + common[4:] + [("D", d), ("HQ", hq), ("HKV", hkv), ("DR", dr),
                                                             ("R", r), ("DKV", a.dkv), ("KC", a.conv_k)],
        grid=((2 * hq + 2 * hkv) * _BTG, 1, 1),
        threadgroup=(_BTG, 1, 1),
        output_shapes=[(b, length, hq, d), (b, length, hkv, d), (b, length, hkv, d), (b, length, hq, r),
                       (b, a.conv_k - 1 + length, a.dkv), (b, a.conv_k - 1 + length, a.dkv)],
        output_dtypes=[mx.bfloat16] * 4 + [mx.float32] * 2,
    )
    gate = y[..., c3:c4]
    sink = y[..., c4:]
    return (
        q.transpose(0, 2, 1, 3),
        k.transpose(0, 2, 1, 3),
        v.transpose(0, 2, 1, 3),
        rel,
        gate,
        sink,
        kxp,
        vxp,
    )


def prepare(layer) -> None:
    """Per-layer constants, built eagerly on the model's thread (see moe._prepare)."""
    a = layer.attn
    consts = mx.array([a._qk_clip.item(), a._r_clip.item(), a._sconv_scale], dtype=mx.float32)
    nw32 = layer.attn_norm.weight.astype(mx.float32)   # kernel A2 loads it as float4
    mx.eval(consts, nw32)
    object.__setattr__(layer, "_preproj_consts", consts)
    object.__setattr__(layer, "_preproj_nw32", nw32)
    if HOST_DIET:
        _init_diet_refs()
        p = a.in_proj
        c0, c1, c2 = a._cuts[:3]
        h_dim = layer.attn_norm.weight.shape[0]
        a2_ok = bool(A2_MIN and h_dim % 64 == 0 and all(c % A2_RPT == 0 for c in (c0, c1, c2)))
        object.__setattr__(layer, "_pp_proj_fast",
                           (p.weight, p.scales, p.biases, p.weight.shape[0], c0, c1, c2, nw32, a2_ok))
        object.__setattr__(layer, "_pp_ready_flag", True)


def ready(layer, rows: int, dtype) -> bool:
    if HOST_DIET and layer.__dict__.get("_pp_ready_flag"):
        return rows <= MAX_ROWS and dtype == mx.bfloat16
    return "_preproj_consts" in getattr(layer, "__dict__", {}) and supported(layer, rows, dtype)


def attn_inputs(self, h, blocks, messages=None):
    """The attention-residual mix and loop controllers: (xq, xk, xv, h_n), FP32."""
    if self.layer_idx == 0:   # INKLING_LAYER0_FUSE: layer 0 has no residual mix (stock: xq = xk = xv = h)
        from omlx.patches.inkling2 import model as M
        xf = h if h.dtype == mx.float32 else h.astype(mx.float32)
        return xf, xf, xf, M._unit_rms(xf)
    if HOST_DIET:
        _init_diet_refs()
        if not _LOOPFUSE_ON and _ATTNRES_FN is not None:
            ai = self.__dict__.get("_pp_ai_fast")
            if ai is None:
                q_in = self.attn_input
                rms_s = q_in.__dict__.get("_rms_scale")
                if rms_s is not None:
                    ld = _LW(self)[0][:3] if "loop_down" in self else None
                    lgf = _LW(self)[1][:3] if "loop_gain_forget" in self else None
                    if ld is not None and not _LAZY_SLICES:
                        # Evaluated here, on the thread that builds them. This usually runs inside oMLX's compiled
                        # layer function, on whichever thread takes the layer first with a block of at most
                        # MAX_ROWS tokens. A slice left lazy belongs to that thread's stream: another thread that
                        # uses it fails ("There is no Stream(gpu, N) in current thread"), and a compiled trace
                        # another thread takes meanwhile keeps the lazy slice and fails there for good.
                        mx.eval(ld, lgf)
                    ai = (q_in.query, rms_s, ld, lgf)
                    self.__dict__["_pp_ai_fast"] = ai
            if ai is not None and (not blocks or blocks[0].dtype == mx.float32):
                q_w, rms_s, ld, lgf = ai
                mixed, h_n = _ATTNRES_FN(blocks, h, q_w, rms_s)
                xq = mixed[:, :, 0]
                if messages is not None:
                    if ld is None:
                        ld = _LW(self)[0][:3]
                        lgf = _LW(self)[1][:3]
                    xq, xk, xv = _MOD_M._mix_messages(
                        mx.stack([xq, xq, xq]),
                        messages[:, :, :3].transpose(2, 0, 1, 3),
                        ld,
                        lgf,
                    )
                    return xq, xk, xv, h_n
                return xq, xq, xq, h_n
    from omlx.patches.inkling2 import model as M

    q_in = self.attn_input
    rms_ok = "_rms_scale" in getattr(q_in, "__dict__", {}) and all(x.dtype == mx.float32 for x in blocks)
    if rms_ok and messages is not None:
        import loopfuse
        if "ad" in loopfuse.SIDES and loopfuse.ok(self, blocks, h, messages):
            return loopfuse.attn_side(self, h, blocks, messages)
    if rms_ok:
        mixed, h_n = __import__("attnres").attn_res_rms(blocks, h, q_in.query, q_in._rms_scale)  # attnres installed
    else:
        h_n = M._unit_rms(h.astype(mx.float32))
        mixed = self.attn_input(blocks, h_n)
    xq = xk = xv = mixed[:, :, 0]
    if messages is not None:
        import loopfuse
        if loopfuse.inplace_ok(self, xq, messages):
            out = loopfuse.down_up(self, xq, messages, 3, 0)
            return out[0], out[1], out[2], h_n
        xq, xk, xv = M._mix_messages(
            mx.stack([xq, xk, xv]),
            messages[:, :, :3].transpose(2, 0, 1, 3),
            _LW(self)[0][:3],
            _LW(self)[1][:3],
        )
    return xq, xk, xv, h_n


def _pre_fused(self, h, blocks, ks, vs, tau=None, messages=None):
    from omlx.patches.inkling2 import model as M

    if h.shape[0] != 1 or not ready(self, h.shape[1], h.dtype):   # the kernels compute one sequence
        return _ORIG_PRE(self, h, blocks, ks, vs, tau, messages)
    xq, xk, xv, h_n = attn_inputs(self, h, blocks, messages)
    return (*fused_project(self, xq, xk, xv, ks, vs), h_n)


_ORIG_PRE = None


def install_text_model(text_model) -> int:
    """Route sliding-layer ``_pre`` through the fused stage. Opted in for looped
    checkpoints (Inkling 2 Mini), where it is validated (test_preproj.py)."""
    global _ORIG_PRE
    from omlx.patches.inkling2 import model as M

    if not getattr(text_model.args, "loop_config", None):
        return 0
    if _ORIG_PRE is None:
        _ORIG_PRE = M.Inkling2Layer._pre
        M.Inkling2Layer._pre = _pre_fused
    n = 0
    for layer in text_model.layers:
        if supported(layer, 1, mx.bfloat16):
            prepare(layer)
            n += 1
    return n


def install(model) -> int:
    return install_text_model(model.model)
