"""Single-stream decode path for Inkling 2 Mini: each sliding layer visit as a few big kernels.

Replaces ``Inkling2TextModel.__call__`` for decode and speculative-verify rows (batch 1,
1..MAX_ROWS rows, BF16, no left padding). A sliding visit (39 of 48) runs as:

  PRE   attention-residual mix (+ h_n) + attn_norm + in_proj 8-bit qmv          (269 TGs)
  ATT   k/v short convs + clips, q/r clips, rel bias, banded sink attention over the
        window (split-K, last threadgroup combines) and the sigmoid gate         (72 TGs)
  O     o_proj 8-bit qmv + attention short conv + residual                       (72 TGs)
  R     MLP attention-residual mix + mlp_norm + router logits                    (16 TGs)
  K1    top-k + expert w13 + softcapped SwiGLU               (moe._k1r, unchanged)
  K2C   expert w2 + weighted sum + MLP short conv + residual                     (288 TGs)

Loop passes 1-2 add the controllers: PRE becomes MD (mix + controller down) -> MU (up)
-> PRE3 (norms + in_proj), and R becomes MD -> MU -> route._logits_kernel. Messages for all
12 core layers of a pass come from one attention-residual kernel at the start of the pass.

Layer 0 and the full-attention visits (8) still run the stock layer code (with the
loopmix/moe kernels). New keys and values are written straight into the sliding window
buffers (the kernel writes into an input it does not own: the buffers are only ever read
by this visit's own ATT kernel, one step later). Conv states come out as [1, 3, C] arrays
(plus the padded windows for verify rollback when rows > 1).
"""

from __future__ import annotations

import math
import os

import mlx.core as mx
import mlx.nn as nn

import moe
import route

MAX_ROWS = 4
_TG = 256
_EPS = "1e-6f"

# ---------------------------------------------------------------------------------------
# MSL snippets

_HDR = """
inline float fp_tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint j = 0; j < nsg; ++j) t += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
"""


def _mix_code(nb: int) -> str:
    """Attention-residual mix of blocks b0..b{nb-1} and the partial ``pv`` (registers,
    element tid + k*TG) with ``query``; result in ``xv``. Arithmetic order as
    kernels._attn_res_kernel (per-thread strided dot, simd_sum, sum over simdgroups)."""
    ns = nb + 1
    loads = "\n".join(
        f"        float v{i}[NPT]; for (uint k = 0; k < NPT; ++k) v{i}[k] = b{i}[(size_t)l * H + tid + k * TG];"
        for i in range(nb))
    dots = "\n".join(f"            d[{i}] += v{i}[k] * qv;" for i in range(nb))
    mix = " + ".join([f"w[{i}] * v{i}[k]" for i in range(nb)] + [f"w[{nb}] * pv[k]"])
    return f"""
    {{
{loads}
        float d[{ns}];
        for (uint i = 0; i < {ns}; ++i) d[i] = 0.0f;
        for (uint k = 0; k < NPT; ++k) {{
            float qv = query[tid + k * TG];
{dots}
            d[{nb}] += pv[k] * qv;
        }}
        for (uint i = 0; i < {ns}; ++i) {{
            float v = simd_sum(d[i]);
            if (lane == 0) mred[i][sg] = v;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float w[{ns}];
        for (uint i = 0; i < {ns}; ++i) {{
            float t = 0.0f;
            for (uint j = 0; j < NSG; ++j) t += mred[i][j];
            w[i] = t * mscale;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = -INFINITY;
        for (uint i = 0; i < {ns}; ++i) m = max(m, w[i]);
        float z = 0.0f;
        for (uint i = 0; i < {ns}; ++i) {{ w[i] = metal::exp(w[i] - m); z += w[i]; }}
        for (uint i = 0; i < {ns}; ++i) w[i] /= z;
        for (uint k = 0; k < NPT; ++k) xv[k] = {mix};
    }}
"""


def _partial_code(src: str, dtype_cast: str) -> str:
    """pv = unit_rms(float(src row l)) into registers (+ the sum of squares reduction)."""
    return f"""
        float pv[NPT];
        {{
            float ss = 0.0f;
            for (uint k = 0; k < NPT; ++k) {{ float v = float({src}[(size_t)l * H + tid + k * TG]); pv[k] = v; ss += v * v; }}
            float inv = metal::precise::rsqrt(fp_tg_sum(ss, red1, lane, sg, NSG) / H + {_EPS});
            for (uint k = 0; k < NPT; ++k) pv[k] *= inv;
        }}
"""


# 8-bit affine qmv over threadgroup-resident BF16 inputs xs[L][IN]; 32 output rows per
# threadgroup (4 per simdgroup); writes BF16 y[l * NROWS + row]. As preproj kernel A.
_QMV8 = """
    {
        float acc[RPS][L];
        for (uint j = 0; j < RPS; ++j) for (uint l = 0; l < L; ++l) acc[j][l] = 0.0f;
        uint r0 = row_base + sg * RPS;
        for (uint v4 = lane; v4 < IN / 16; v4 += 32) {
            uint e = v4 * 16;
            float xv16[L][16];
            float xsum[L];
            for (uint l = 0; l < L; ++l) {
                xsum[l] = 0.0f;
                for (uint t = 0; t < 16; ++t) { xv16[l][t] = float(xs[l][e + t]); xsum[l] += xv16[l][t]; }
            }
            for (uint j = 0; j < RPS; ++j) {
                uint row = r0 + j;
                if (row >= NROWS) break;
                uint4 q4 = ((const device uint4*)(w + (size_t)row * (IN / 4)))[v4];
                float sc = float(ws[(size_t)row * (IN / 64) + v4 / 4]);
                float bi = float(wb[(size_t)row * (IN / 64) + v4 / 4]);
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
                QMV_STORE
            }
        }
    }
"""

_COMMON_PROLOGUE = """
    constexpr uint NSG = TG / 32;
    constexpr uint RPS = 4;
    constexpr uint NPT = H / TG;
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float red1[NSG];
"""


def _pre_mix_source(nb: int) -> str:
    """PRE for a sliding visit without loop messages."""
    return _COMMON_PROLOGUE + f"""
    constexpr uint IN = H;
    uint row_base = tg * (NSG * RPS);
    const float mscale = consts[0];
    threadgroup bfloat xs[L][H];
    threadgroup float mred[{nb + 1}][NSG];
    for (uint l = 0; l < L; ++l) {{
{_partial_code("h", "")}
        if (BOUNDARY && tg == 0) for (uint k = 0; k < NPT; ++k) hn[(size_t)l * H + tid + k * TG] = pv[k];
        float xv[NPT];
{_mix_code(nb)}
        float s2 = 0.0f;
        for (uint k = 0; k < NPT; ++k) s2 += xv[k] * xv[k];
        float inv2 = metal::precise::rsqrt(fp_tg_sum(s2, red1, lane, sg, NSG) / H + {_EPS});
        for (uint k = 0; k < NPT; ++k) {{
            uint i = tid + k * TG;
            xs[l][i] = bfloat((xv[k] * inv2) * float(nw[i]));
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _QMV8.replace("QMV_STORE", "if (lane == 0 && row < NROWS) y[(size_t)l * NROWS + row] = bfloat(v);")


_PRE3_SOURCE = _COMMON_PROLOGUE + f"""
    // PRE for a looped visit: q/k/v inputs x3[3][L][H] (controller outputs); RMSNorm + qmv
    constexpr uint IN = H;
    uint row_base = tg * (NSG * RPS);
    uint seg = (row_base >= C0 && row_base < C1) ? 1 : ((row_base >= C1 && row_base < C2) ? 2 : 0);
    const device float* src = x3 + (size_t)seg * L * H;
    threadgroup bfloat xs[L][H];
    for (uint l = 0; l < L; ++l) {{
        const device float* xr = src + (size_t)l * H;
        float ss = 0.0f;
        for (uint i = tid; i < H; i += TG) {{ float v = xr[i]; ss += v * v; }}
        float inv = metal::precise::rsqrt(fp_tg_sum(ss, red1, lane, sg, NSG) / H + {_EPS});
        for (uint i = tid; i < H; i += TG) xs[l][i] = bfloat((xr[i] * inv) * float(nw[i]));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _QMV8.replace("QMV_STORE", "if (lane == 0 && row < NROWS) y[(size_t)l * NROWS + row] = bfloat(v);")


_ATT_SOURCE = """
    // grid: HKV * NSP threadgroups of NSG*32 threads. Writes per-split softmax partials;
    // the O kernel combines them with the sink and the gate.
    constexpr uint G = HQ / HKV;
    constexpr uint LG = L * G;
    constexpr uint PS = D + 2;                 // partial: m, l, acc[D]
    constexpr uint NT = NSG * 32;
    uint tg = threadgroup_position_in_grid.x;
    uint g = tg / NSP;
    uint sp = tg % NSP;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const int n = params[0];                    // keys in the window buffer before this step
    const int CAP = kbuf_shape[2];
    const float qk_clip = consts[0], r_clip = consts[1], cscale = consts[2], ascale = consts[3];
    const int base = max(0, n + 1 - WIN);       // first key row 0 can see
    const int s0 = base + int(sp) * CH;
    const int s1 = min(s0 + CH, n + int(L));

    threadgroup float knew[L][D];
    threadgroup float vnew[L][D];
    threadgroup float qs[LG][D];
    threadgroup float rr[LG][DR];
    threadgroup float relb[LG][CH];

    // 1) k and v short convs of this kv head (one thread per channel), as kernels.short_conv
    if (tid < 2 * D) {
        int seg = tid / D;
        uint c = tid % D;
        uint ch = g * D + c;
        const device bfloat* cw = (seg == 0 ? kconv : vconv) + ch * KC;
        const device float* st = (seg == 0 ? kst : vst);
        uint yrow = (seg == 0 ? C0 : C1) + ch;
        float win[KC - 1 + L];
        for (int j = 0; j < KC - 1; ++j) win[j] = st[j * DKV + ch];
        for (uint l = 0; l < L; ++l) win[KC - 1 + l] = float(y[(size_t)l * NROWS + yrow]);
        if (sp == 0) {
            device float* so = (seg == 0) ? kst_out : vst_out;
            for (int j = 0; j < KC - 1; ++j) so[j * DKV + ch] = win[L + j];
            if (HAS_XP) {
                device float* xo = (seg == 0) ? kxp : vxp;
                for (uint t = 0; t < KC - 1 + L; ++t) xo[t * DKV + ch] = win[t];
            }
        }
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
            if (seg == 0) knew[l][c] = float(bfloat(o));
            else vnew[l][c] = float(bfloat(o));
        }
    }
    for (uint idx = tid; idx < LG * D; idx += NT) {
        uint l = idx / (G * D), j = (idx / D) % G, i = idx % D, h = g * G + j;
        qs[l * G + j][i] = float(y[(size_t)l * NROWS + h * D + i]) * float(qscale[h * D + i]);
    }
    for (uint idx = tid; idx < LG * DR; idx += NT) {
        uint l = idx / (G * DR), j = (idx / DR) % G, i = idx % DR, h = g * G + j;
        rr[l * G + j][i] = float(y[(size_t)l * NROWS + C2 + h * DR + i]) * float(rscale[h * DR + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) clips (k, q: qk l2-clip; v: unit RMS; r: rel l2-clip), one simdgroup per vector
    for (uint vi = sg; vi < 2 * L + 2 * LG; vi += NSG) {
        threadgroup float* p;
        uint len = D;
        int kind = 0;
        if (vi < L) { p = knew[vi]; }
        else if (vi < 2 * L) { p = vnew[vi - L]; kind = 1; }
        else if (vi < 2 * L + LG) { p = qs[vi - 2 * L]; }
        else { p = rr[vi - 2 * L - LG]; len = DR; kind = 2; }
        float vals[D / 32];
        float ss = 0.0f;
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            float x = (i < len) ? p[i] : 0.0f;
            vals[k] = x;
            ss += x * x;
        }
        ss = simd_sum(ss);
        float f;
        if (kind == 1) f = metal::precise::rsqrt(ss / D + 1e-6f);
        else f = min(((kind == 2) ? r_clip : qk_clip) / (metal::precise::sqrt(ss) + 1e-6f), 1.0f);
        for (uint k = 0; k < D / 32; ++k) {
            uint i = lane + 32 * k;
            if (i < len) p[i] = float(bfloat(vals[k] * f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) the first split writes the new keys/values into the window buffers (in place)
    if (sp == 0) {
        device bfloat* kb = (device bfloat*)kbuf;
        device bfloat* vb = (device bfloat*)vbuf;
        for (uint idx = tid; idx < L * D; idx += NT) {
            uint l = idx / D, i = idx % D;
            size_t o = ((size_t)g * CAP + n + l) * D + i;
            kb[o] = bfloat(knew[l][i]);
            vb[o] = bfloat(vnew[l][i]);
        }
    }
    // 4) relative bias of this split's keys: bf16(r . rel_proj[:, d]), d = n + l - s
    for (uint idx = tid; idx < LG * CH; idx += NT) {
        uint lj = idx / CH, kk = idx % CH;
        int l = int(lj / G);
        int s = s0 + int(kk);
        int d = n + l - s;
        float rv = 0.0f;
        if (s < s1 && d >= 0 && d < R) {
            float a = 0.0f;
            for (uint i = 0; i < DR; ++i) a += rr[lj][i] * float(relp[i * R + d]);
            rv = float(bfloat(a));
        }
        relb[lj][kk] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5) online softmax over this split's keys (simdgroup sg takes keys s0+sg, s0+sg+NSG, ...)
    float m[LG], ls[LG];
    float4 acc[LG];
    float4 qv[LG];
    for (uint u = 0; u < LG; ++u) {
        m[u] = -FLT_MAX; ls[u] = 0.0f; acc[u] = 0.0f;
        qv[u] = float4(qs[u][4 * lane], qs[u][4 * lane + 1], qs[u][4 * lane + 2], qs[u][4 * lane + 3]) * ascale;
    }
    const device bfloat* kh = kbuf + (size_t)g * CAP * D + 4 * lane;
    const device bfloat* vh = vbuf + (size_t)g * CAP * D + 4 * lane;
    for (int s = s0 + int(sg); s < s1; s += NSG) {
        float4 kk, vv;
        if (s < n) {
            kk = float4(*(const device bfloat4*)(kh + (size_t)s * D));
            vv = float4(*(const device bfloat4*)(vh + (size_t)s * D));
        } else {
            uint r = s - n;
            kk = float4(knew[r][4 * lane], knew[r][4 * lane + 1], knew[r][4 * lane + 2], knew[r][4 * lane + 3]);
            vv = float4(vnew[r][4 * lane], vnew[r][4 * lane + 1], vnew[r][4 * lane + 2], vnew[r][4 * lane + 3]);
        }
        for (uint l = 0; l < L; ++l) {
            int lo = max(0, n + int(l) + 1 - WIN);
            if (s < lo || s > n + int(l)) continue;
            for (uint j = 0; j < G; ++j) {
                uint u = l * G + j;
                float sc = qv[u].x * kk.x;
                sc += qv[u].y * kk.y;
                sc += qv[u].z * kk.z;
                sc += qv[u].w * kk.w;
                sc = simd_sum(sc);
                sc += relb[u][s - s0];
                float mn = max(m[u], sc);
                float fac = metal::fast::exp(m[u] - mn);
                float e = metal::fast::exp(sc - mn);
                m[u] = mn;
                ls[u] = ls[u] * fac + e;
                acc[u] = acc[u] * fac + e * vv;
            }
        }
    }
    // 6) merge the simdgroups, one (row, head) at a time, and store the split's partial
    threadgroup float tm[NSG], tl[NSG];
    threadgroup float4 ta[NSG][32];
    for (uint u = 0; u < LG; ++u) {
        if (lane == 0) { tm[sg] = m[u]; tl[sg] = ls[u]; }
        ta[sg][lane] = acc[u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float M = -FLT_MAX;
            for (uint i = 0; i < NSG; ++i) M = max(M, tm[i]);
            float Ls = 0.0f;
            float4 A = 0.0f;
            for (uint i = 0; i < NSG; ++i) {
                float wgt = metal::fast::exp(tm[i] - M);
                Ls += tl[i] * wgt;
                A += ta[i][lane] * wgt;
            }
            // layout [l][h][sp][PS] so the O kernel reads one head's splits contiguously
            uint l = u / G, h = g * G + (u % G);
            device float* o = part + (((size_t)l * HQ + h) * NSP + sp) * PS;
            if (lane == 0) { o[0] = M; o[1] = Ls; }
            *(device float4*)(o + 2 + 4 * lane) = A;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


# o_proj + attention short conv + residual (postproj without the gate, which ATT applied)
_O_SOURCE = _COMMON_PROLOGUE + """
    uint row_base = tg * (NSG * RPS);
    threadgroup bfloat xs[L][IN];
    // combine the attention splits (sink logit as a zero-value key) for every (row, head)
    constexpr uint PS = D + 2;
    threadgroup float wsp[L * HQ][NSP + 1];     // per-split weights / total, then 1/total
    for (uint u = tid; u < L * HQ; u += TG) {
        uint l = u / HQ, h = u % HQ;
        const device float* pp = part + (size_t)u * NSP * PS;
        float sk = float(y[(size_t)l * YROWS + C4 + h]);
        float M = sk;
        for (uint p = 0; p < NSP; ++p) M = max(M, pp[p * PS]);
        float Ls = metal::fast::exp(sk - M);
        for (uint p = 0; p < NSP; ++p) {
            float wgt = metal::fast::exp(pp[p * PS] - M);
            wsp[u][p] = wgt;
            Ls += pp[p * PS + 1] * wgt;
        }
        wsp[u][NSP] = 1.0f / Ls;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint l = 0; l < L; ++l)
        for (uint i = tid; i < IN; i += TG) {
            uint h = i / D, dd = i % D, u = l * HQ + h;
            const device float* pp = part + (size_t)u * NSP * PS + 2 + dd;
            float A = 0.0f;
            for (uint p = 0; p < NSP; ++p) A += pp[p * PS] * wsp[u][p];
            float ob = float(bfloat(A * wsp[u][NSP]));
            float gv = float(y[(size_t)l * YROWS + C3 + i]);
            float sgm = 1.0f / (1.0f + metal::precise::exp(-gv));
            xs[l][i] = bfloat(ob * sgm);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ov[RPS][L];
""" + _QMV8.replace("QMV_STORE", "ov[j][l] = float(bfloat(v));") + """
    if (lane == 0) {
        for (uint j = 0; j < RPS; ++j) {
            uint ch = row_base + sg * RPS + j;
            float win[KC - 1 + L];
            for (int t = 0; t < KC - 1; ++t) win[t] = st[t * NROWS + ch];
            for (uint l = 0; l < L; ++l) win[KC - 1 + l] = ov[j][l];
            for (int t = 0; t < KC - 1; ++t) st_out[t * NROWS + ch] = win[L + t];
            if (HAS_XP) for (uint t = 0; t < KC - 1 + L; ++t) xp[t * NROWS + ch] = win[t];
            const device bfloat* cw = conv_w + ch * KC;
            for (uint l = 0; l < L; ++l) {
                float acc = float(cw[0]) * win[l];
                for (int t = 1; t < KC; ++t) {
                    const float tap = float(cw[t]);
                    const float term = tap * win[l + t];
                    acc = acc + term;
                }
                const float conv = float(bfloat(acc));
                const float res = conv + win[KC - 1 + l];
                const float oo = res * consts[0];
                float v = float(bfloat(oo));
                if (HAS_RES) v = float(resid[(size_t)l * NROWS + ch]) + v;
                out[(size_t)l * NROWS + ch] = v;
            }
        }
    }
"""


def _r_mix_source(nb: int) -> str:
    """R: MLP attention-residual mix + mlp_norm + router logits (EPT experts per TG)."""
    return _COMMON_PROLOGUE + f"""
    const float mscale = consts[0];
    threadgroup bfloat xs[L][H];
    threadgroup float mred[{nb + 1}][NSG];
    for (uint l = 0; l < L; ++l) {{
{_partial_code("res", "")}
        float xv[NPT];
{_mix_code(nb)}
        float s2 = 0.0f;
        for (uint k = 0; k < NPT; ++k) s2 += xv[k] * xv[k];
        float inv2 = metal::precise::rsqrt(fp_tg_sum(s2, red1, lane, sg, NSG) / H + {_EPS});
        for (uint k = 0; k < NPT; ++k) {{
            uint i = tid + k * TG;
            bfloat b = bfloat((xv[k] * inv2) * float(nw[i]));
            xs[l][i] = b;
            if (tg == 0) xn[(size_t)l * H + i] = b;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tg * EPT + sg; e < (tg + 1) * EPT; e += NSG) {{
        const device bfloat* wr = rw + (size_t)e * H;
        for (uint l = 0; l < L; ++l) {{
            float acc = 0.0f;
            for (uint i = lane * 4; i < H; i += 128) {{
                bfloat4 wv = *(const device bfloat4*)(wr + i);
                acc += float(xs[l][i]) * float(wv.x) + float(xs[l][i + 1]) * float(wv.y)
                     + float(xs[l][i + 2]) * float(wv.z) + float(xs[l][i + 3]) * float(wv.w);
            }}
            acc = simd_sum(acc);
            if (lane == 0) logits[(size_t)l * E + e] = acc;
        }}
    }}
"""


def _md_source(nb: int, partial_from: str) -> str:
    """MD: mix + loop-controller down projection for NN controllers (as loopmix _down).
    Grid: NN * (R / NSG) threadgroups; simdgroup sg owns output j of controller n."""
    write_hn = ("if (BOUNDARY && tg == 0) for (uint k = 0; k < NPT; ++k) hn[(size_t)l * H + tid + k * TG] = pv[k];"
                if partial_from == "h" else "")
    return _COMMON_PROLOGUE + f"""
    constexpr uint JB = R / NSG;
    uint n = tg / JB;
    uint j = (tg % JB) * NSG + sg;
    const float mscale = consts[0];
    threadgroup float mred[{nb + 1}][NSG];
    threadgroup bfloat zx[H];
    threadgroup bfloat zm[H];
    const device bfloat* w0 = down_t + (((size_t)(N0 + n) * R + j) * 2) * H;
    const device bfloat* w1 = w0 + H;
    for (uint l = 0; l < L; ++l) {{
{_partial_code(partial_from, "")}
        {write_hn}
        float xv[NPT];
{_mix_code(nb)}
        if (tg == 0) for (uint k = 0; k < NPT; ++k) x_out[(size_t)l * H + tid + k * TG] = xv[k];
        const device float* mr = msgs + ((size_t)l * QM + MQ0 + n) * H;
        float sx = 0.0f, sm = 0.0f;
        float mv[NPT];
        for (uint k = 0; k < NPT; ++k) {{
            float b = mr[tid + k * TG];
            mv[k] = b;
            sx += xv[k] * xv[k];
            sm += b * b;
        }}
        float ix = metal::precise::rsqrt(fp_tg_sum(sx, red1, lane, sg, NSG) / H + {_EPS});
        float im = metal::precise::rsqrt(fp_tg_sum(sm, red1, lane, sg, NSG) / H + {_EPS});
        for (uint k = 0; k < NPT; ++k) {{
            zx[tid + k * TG] = bfloat(xv[k] * ix);
            zm[tid + k * TG] = bfloat(mv[k] * im);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0.0f;
        for (uint i = lane * 4; i < H; i += 128) {{
            float4 a0 = float4(*(const device bfloat4*)(w0 + i));
            float4 a1 = float4(*(const device bfloat4*)(w1 + i));
            float4 x4 = float4(zx[i], zx[i + 1], zx[i + 2], zx[i + 3]);
            float4 m4 = float4(zm[i], zm[i + 1], zm[i + 2], zm[i + 3]);
            acc += dot(x4, a0) + dot(m4, a1);
        }}
        acc = simd_sum(acc);
        if (lane == 0) low[((size_t)n * L + l) * R + j] = float(bfloat(acc));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""


_MU_SOURCE = """
    // MU: loop-controller up projection + gated mix (loopmix _up, x shared by the NN controllers)
    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint nl = gid / H;            // n * L + l
    uint c = gid % H;
    uint n = nl / L, l = nl % L;
    threadgroup float lw[R];
    for (uint k = tid; k < R; k += TG) lw[k] = low[(size_t)nl * R + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)(N0 + n) * R * 2 * H;
    float g = 0.0f, f = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float lv = lw[k];
        g += lv * float(gf[(size_t)k * 2 * H + c]);
        f += lv * float(gf[(size_t)k * 2 * H + H + c]);
    }
    float xv = x[(size_t)l * H + c];
    float mv = msgs[((size_t)l * QM + MQ0 + n) * H + c];
    out[(size_t)nl * H + c] = (1.0f - metal::precise::tanh(f)) * xv + metal::precise::tanh(g) * mv;
"""


_K2C_SOURCE = """
    // expert w2 + weighted sum + MLP short conv + residual; one simdgroup per output channel
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    {
        uint t = thread_position_in_threadgroup.x;
        for (uint j = t; j < 256; j += TG) lut8[j] = E4M3[j];
        if (t < 16) lut2[t] = E2M1[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane = thread_index_in_simdgroup;
    uint o = (threadgroup_position_in_grid.x * (TG / 32)) + simdgroup_index_in_threadgroup;
    if (o >= H) return;
    float tot[L];
    for (uint r = 0; r < L; ++r) {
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
        tot[r] = total;
    }
    if (lane != 0) return;
    float win[KC - 1 + L];
    for (int t = 0; t < KC - 1; ++t) win[t] = st[t * H + o];
    for (uint r = 0; r < L; ++r) win[KC - 1 + r] = float(T(tot[r]));
    for (int t = 0; t < KC - 1; ++t) st_out[t * H + o] = win[L + t];
    if (HAS_XP) for (uint t = 0; t < KC - 1 + L; ++t) xp[t * H + o] = win[t];
    const device bfloat* cw = conv_w + o * KC;
    for (uint r = 0; r < L; ++r) {
        float acc = float(cw[0]) * win[r];
        for (int t = 1; t < KC; ++t) {
            const float tap = float(cw[t]);
            const float term = tap * win[r + t];
            acc = acc + term;
        }
        const float conv = float(bfloat(acc));
        const float res = conv + win[KC - 1 + r];
        const float oo = res * cscale[0];
        float v = float(T(oo));
        v = resid[(size_t)r * H + o] + v;
        out[(size_t)r * H + o] = T(v);
    }
"""

# ---------------------------------------------------------------------------------------
# kernel objects (built lazily per block count)

_KERNELS: dict = {}


def _kernel(key, **kw):
    k = _KERNELS.get(key)
    if k is None:
        kw["input_names"] = list(kw["input_names"]) + ["dep"]   # unused: profiling chain link
        k = _KERNELS[key] = mx.fast.metal_kernel(**kw)
    return k


def k_k1r():
    return _kernel("k1r", name="inkling_fp_route_w13", input_names=["x", "logits", "bias", "consts", "w", "s8", "sb",
                   "bb", "gscale", "caps"], output_names=["act", "inds_out", "w_out"], source=moe._K1R_SOURCE,
                   header=moe._HEADER)


def k_logits():
    return _kernel("logits", name="inkling_fp_router_logits", input_names=["y", "nw", "rw"],
                   output_names=["xn", "logits"], source=route._LOGITS_SOURCE)


# FP_DUP=pre,att,...: run those kernels twice, chained (the step-time increase is the
# kernel's in-chain cost). Profiling only.
_SKIP_STOCK = bool(os.environ.get("FP_SKIP_STOCK"))
DUP = set(filter(None, os.environ.get("FP_DUP", "").split(",")))
_DEP = {}


def _dep():
    d = _DEP.get("d")
    if d is None:
        d = _DEP["d"] = mx.zeros((4096,), dtype=mx.float32)
        mx.eval(d)
    return d


def _call(name, kern, inputs, alt=None, **kw):
    if name in DUP:
        first = kern(inputs=(alt or inputs) + [_dep()], **kw)
        return kern(inputs=inputs + [first[0]], **kw)
    # the unused "dep" slot takes any input (no module-level array: MLX arrays are tied to
    # the stream of the thread that made them, and oMLX reloads models on new threads)
    return kern(inputs=inputs + [inputs[0]], **kw)


def _blocks_names(nb):
    return [f"b{i}" for i in range(nb)]


def k_pre_mix(nb):
    return _kernel(("pre", nb), name=f"inkling_fp_pre_mix{nb}",
                   input_names=["h", *_blocks_names(nb), "query", "consts", "nw", "w", "ws", "wb"],
                   output_names=["y", "hn"], source=_pre_mix_source(nb), header=_HDR)


def k_pre3():
    return _kernel("pre3", name="inkling_fp_pre3", input_names=["x3", "nw", "w", "ws", "wb"],
                   output_names=["y"], source=_PRE3_SOURCE, header=_HDR)


def k_att():
    return _kernel("att", name="inkling_fp_attn",
                   input_names=["y", "kconv", "vconv", "kst", "vst", "qscale", "rscale", "relp", "consts",
                                "kbuf", "vbuf", "params"],
                   output_names=["part", "kst_out", "vst_out", "kxp", "vxp"], source=_ATT_SOURCE)


def k_o():
    return _kernel("o", name="inkling_fp_oproj",
                   input_names=["part", "y", "w", "ws", "wb", "conv_w", "st", "resid", "consts"],
                   output_names=["out", "st_out", "xp"], source=_O_SOURCE, header=_HDR)


def k_r_mix(nb):
    return _kernel(("r", nb), name=f"inkling_fp_route_mix{nb}",
                   input_names=["res", *_blocks_names(nb), "query", "consts", "nw", "rw"],
                   output_names=["xn", "logits"], source=_r_mix_source(nb), header=_HDR)


def k_md(nb, partial_from):
    return _kernel(("md", nb, partial_from), name=f"inkling_fp_md{nb}_{partial_from}",
                   input_names=[partial_from, *_blocks_names(nb), "query", "consts", "msgs", "down_t"],
                   output_names=["low", "x_out", "hn"], source=_md_source(nb, partial_from), header=_HDR)


def k_mu():
    return _kernel("mu", name="inkling_fp_mu", input_names=["low", "gain_forget", "x", "msgs"],
                   output_names=["out"], source=_MU_SOURCE)


def k_k2c():
    return _kernel("k2c", name="inkling_fp_w2_conv",
                   input_names=["act", "inds", "w", "s8", "sb", "bb", "gscale", "rw", "conv_w", "st", "resid",
                                "cscale"],
                   output_names=["out", "st_out", "xp"], source=_K2C_SOURCE, header=moe._HEADER)


# ---------------------------------------------------------------------------------------
# per-visit plans


class _Visit:
    """Static inputs of one sliding layer visit."""


def _const(*vals):
    a = mx.array(list(vals), dtype=mx.float32)
    return a


def _prepare_layer(layer, args):
    """Per-layer constants and weight layouts (built eagerly on the model's thread)."""
    if "_fp" in layer.__dict__:
        return layer.__dict__["_fp"]
    a = layer.attn
    p = a.in_proj
    P = _Visit()
    P.layer = layer
    P.idx = layer.layer_idx
    P.boundary = layer.is_boundary
    P.cuts = list(a._cuts)
    P.nrows = p.weight.shape[0]
    P.in_w = (p.weight, p.scales, p.biases)
    o = a.o_proj
    P.o_w = (o.weight, o.scales, o.biases)
    hidden = args.hidden_size
    scale_mix = mx.array([hidden ** -0.5], dtype=mx.float32)
    P.c_mix = scale_mix
    P.attn_query = layer.attn_input.query.astype(mx.float32)
    P.mlp_query = layer.mlp_input.query.astype(mx.float32)
    P.c_att = _const(a._qk_clip.item(), a._r_clip.item(), a._sconv_scale, a.scale)
    P.c_conv = _const(layer._conv_scale)
    P.attn_norm = layer.attn_norm.weight
    P.mlp_norm = layer.mlp_norm.weight
    mlp = layer.mlp
    w16 = mlp.router_weight.astype(mx.bfloat16)
    if not mx.array_equal(w16.astype(mx.float32), mlp.router_weight).item():
        raise ValueError("router weights are not BF16-exact")
    P.router = w16
    P.router_bias = mlp.router_bias.astype(mx.float32)
    P.c_route = _const(float(mlp.route_scale))
    P.top_k = mlp.top_k
    ex = mlp.experts
    dummies, caps = moe._prepare(ex)
    P.caps = caps
    P.w13 = (ex.w13.weight, *moe._proj_args(ex.w13, mx.bfloat16, dummies))
    P.w2 = (ex.w2.weight, *moe._proj_args(ex.w2, mx.bfloat16, dummies))
    P.inter = ex.w2.weight.shape[-1] * 8
    P.looped = "loop_down" in layer
    if P.looped:
        # controller weights in the loopmix layouts (loopmix.convert_layer ran at install)
        P.down_t = layer.loop_down          # [4, r, 2, H] bf16
        P.gain_forget = layer.loop_gain_forget  # [4, r, 2H] bf16
        P.rank = P.down_t.shape[1]
        P.msg_query = layer.loop_message.query.astype(mx.float32)  # [4, H]
    hq, hkv, d = a.n_heads, a.n_kv, a.head_dim
    P.hq, P.hkv, P.d, P.dr, P.rel_extent, P.dkv, P.kc = hq, hkv, d, a.d_rel, a.rel_extent, a.dkv, a.conv_k
    P.window = a.window
    P.attn_tensors = (a.k_conv, a.v_conv, a.q_scale, a.r_scale, a.rel_proj)
    for arr in (P.attn_query, P.mlp_query, P.c_att, P.c_conv, P.router, P.router_bias, P.c_route, P.c_mix):
        mx.eval(arr)
    if P.looped:
        mx.eval(P.msg_query)
    object.__setattr__(layer, "_fp", P)
    return P


def supported_layer(layer) -> bool:
    a = layer.attn
    if not a.sliding or layer.layer_idx == 0:
        return False
    p, o = a.in_proj, a.o_proj
    ok8 = lambda m: (type(m) is nn.QuantizedLinear and m.bits == 8 and m.group_size == 64
                     and getattr(m, "mode", "affine") == "affine")
    return (ok8(p) and ok8(o) and a.head_dim == 128 and a.conv_k == 4 and a.d_rel == 16
            and a.window == a.rel_extent and layer.attn_conv.dtype == mx.bfloat16
            and layer.mlp_conv.dtype == mx.bfloat16 and a.k_conv.dtype == mx.bfloat16
            and moe.supported(layer.mlp.experts, mx.bfloat16)
            and (("loop_down" not in layer) or layer.loop_down.dtype == mx.bfloat16))


# ---------------------------------------------------------------------------------------
# per-visit execution

_NSP_CH = int(os.environ.get('FP_ATT_CH', '128'))
ATT_NSG = int(os.environ.get('FP_ATT_NSG', '16'))


def _blocks_in(blocks, nb):
    return blocks[:nb]


class _Scratch:
    """Per-visit persistent buffers for the ATT split combine."""

    def __init__(self, P, rows_max=MAX_ROWS):
        nsp = -(-(P.window + rows_max) // _NSP_CH)
        g = P.hq // P.hkv
        self.nsp = nsp


def _qmv_grid(nrows):
    return (-(-nrows // 32) * _TG, 1, 1)


def run_sliding(P, S, h, blocks, states, kbuf, vbuf, params, msgs, L):
    """One sliding visit. ``states``: (ks, vs, s2, s3) [1, 3, C] FP32. Returns
    (h, new_states, xps or None); appends h_n to ``blocks`` at a block boundary."""
    H = h.shape[-1]
    c0, c1, c2, c3, c4 = P.cuts
    nrows = P.nrows
    w, ws, wb = P.in_w
    has_xp = L > 1
    xp_shape = lambda c: (1, P.kc - 1 + L, c) if has_xp else (1,)
    ks, vs, s2, s3 = states
    nb = len(blocks)
    base_t = [("L", L), ("H", H), ("TG", _TG)]
    if msgs is None:
        y, hn = _call("pre", k_pre_mix(nb), [h, *blocks, P.attn_query, P.c_mix, P.attn_norm, w, ws, wb],
            alt=[h, *blocks, P.attn_query, P.c_mix, P.attn_norm, *P.alt.in_w],
            template=base_t + [("NROWS", nrows), ("BOUNDARY", P.boundary)],
            grid=_qmv_grid(nrows), threadgroup=(_TG, 1, 1),
            output_shapes=[(L, nrows), (1, L, H)], output_dtypes=[mx.bfloat16, mx.float32])
    else:
        msg_arr, qm, mq0 = msgs
        r = P.rank
        low, x, hn = _call("md", k_md(nb, "h"), [h, *blocks, P.attn_query, P.c_mix, msg_arr, P.down_t],
            template=base_t + [("R", r), ("N0", 0), ("QM", qm), ("MQ0", mq0), ("BOUNDARY", P.boundary)],
            grid=(3 * (r // 8) * _TG, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(3, L, r), (L, H), (1, L, H)], output_dtypes=[mx.float32] * 3)
        x3 = _call("mu", k_mu(), [low, P.gain_forget, x, msg_arr],
            template=[("L", L), ("H", H), ("TG", _TG), ("R", r), ("N0", 0), ("QM", qm), ("MQ0", mq0)],
            grid=(3 * L * H, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(3, L, H)], output_dtypes=[mx.float32])[0]
        y = _call("pre3", k_pre3(), [x3, P.attn_norm, w, ws, wb], alt=[x3, P.attn_norm, *P.alt.in_w],
            template=base_t + [("NROWS", nrows), ("C0", c0), ("C1", c1), ("C2", c2)],
            grid=_qmv_grid(nrows), threadgroup=(_TG, 1, 1),
            output_shapes=[(L, nrows)], output_dtypes=[mx.bfloat16])[0]
    kconv, vconv, qscale, rscale, relp = P.attn_tensors
    nsg = ATT_NSG
    part, ks_n, vs_n, kxp, vxp = _call("att", k_att(), [y, kconv, vconv, ks, vs, qscale, rscale, relp, P.c_att,
                                                        kbuf, vbuf, params],
        template=[("L", L), ("D", P.d), ("HQ", P.hq), ("HKV", P.hkv), ("DR", P.dr), ("R", P.rel_extent),
                  ("DKV", P.dkv), ("KC", P.kc), ("NROWS", nrows), ("C0", c0), ("C1", c1), ("C2", c2),
                  ("C3", c3), ("C4", c4), ("WIN", P.window), ("CH", _NSP_CH), ("NSP", S.nsp),
                  ("NSG", nsg), ("HAS_XP", has_xp)],
        grid=(P.hkv * S.nsp * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(L * P.hq * S.nsp * (P.d + 2),), (1, P.kc - 1, P.dkv), (1, P.kc - 1, P.dkv),
                       xp_shape(P.dkv), xp_shape(P.dkv)],
        output_dtypes=[mx.float32] * 5)
    if P.boundary:
        blocks.append(hn)
    ow, ows, owb = P.o_w
    has_res = not P.boundary
    o_t = [("L", L), ("IN", P.hq * P.d), ("NROWS", H), ("H", H), ("KC", P.kc), ("TG", _TG),
           ("HAS_RES", has_res), ("HAS_XP", has_xp), ("D", P.d), ("HQ", P.hq), ("NSP", S.nsp),
           ("YROWS", nrows), ("C3", c3), ("C4", c4)]
    res, s2_n, xp2 = _call("o", k_o(), [part, y, ow, ows, owb, P.layer.attn_conv, s2, h if has_res else y, P.c_conv],
        alt=[part, y, *P.alt.o_w, P.layer.attn_conv, s2, h if has_res else y, P.c_conv],
        template=o_t, grid=_qmv_grid(H), threadgroup=(_TG, 1, 1),
        output_shapes=[(L, H), (1, P.kc - 1, H), xp_shape(H)], output_dtypes=[mx.float32] * 3)
    nb = len(blocks)
    E = P.router.shape[0]
    ept = 8
    if msgs is None:
        xn, logits = _call("r", k_r_mix(nb), [res, *blocks, P.mlp_query, P.c_mix, P.mlp_norm, P.router],
            template=base_t + [("E", E), ("EPT", ept)],
            grid=((E // ept) * _TG, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(L, H), (L, E)], output_dtypes=[mx.bfloat16, mx.float32])
    else:
        msg_arr, qm, mq0 = msgs
        r = P.rank
        low, ym, _ = _call("md2", k_md(nb, "res"), [res, *blocks, P.mlp_query, P.c_mix, msg_arr, P.down_t],
            template=base_t + [("R", r), ("N0", 3), ("QM", qm), ("MQ0", mq0 + 3), ("BOUNDARY", False)],
            grid=((r // 8) * _TG, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(1, L, r), (L, H), (1,)], output_dtypes=[mx.float32] * 3)
        y2 = _call("mu2", k_mu(), [low, P.gain_forget, ym, msg_arr],
            template=[("L", L), ("H", H), ("TG", _TG), ("R", r), ("N0", 3), ("QM", qm), ("MQ0", mq0 + 3)],
            grid=(L * H, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(L, H)], output_dtypes=[mx.float32])[0]
        xn, logits = _call("r2", k_logits(), [y2, P.mlp_norm, P.router],
            template=[("H", H), ("E", E), ("EPT", ept), ("TG", _TG)],
            grid=(L * (E // ept) * _TG, 1, 1), threadgroup=(_TG, 1, 1),
            output_shapes=[(L, H), (L, E)], output_dtypes=[mx.bfloat16, mx.float32])
    k = P.top_k
    inter = P.inter
    w13, mode1, s8, sb, bb, gs = P.w13
    sgc = L * k * inter
    act, inds, rwt = _call("k1", k_k1r(), [xn, logits, P.router_bias, P.c_route, w13, s8, sb, bb, gs, P.caps],
        alt=[xn, logits, P.router_bias, P.c_route, P.alt.w13[0], *P.alt.w13[2:], P.caps],
        template=[("T", mx.bfloat16), ("MODE", mode1), ("H", H), ("I", inter), ("K", k), ("E", E),
                  ("ROWS", L), ("TG", _TG), ("V1", moe.V1), ("V2", moe.V2)],
        grid=(-(-sgc * 32 // _TG) * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[(L, k, inter), (L, k), (L, k)], output_dtypes=[mx.bfloat16, mx.uint32, mx.float32])
    w2, mode2, s8, sb, bb, gs = P.w2
    hout, s3_n, xp3 = _call("k2", k_k2c(), [act, inds, w2, s8, sb, bb, gs, rwt, P.layer.mlp_conv, s3, res, P.c_conv],
        alt=[act, inds, P.alt.w2[0], *P.alt.w2[2:], rwt, P.layer.mlp_conv, s3, res, P.c_conv],
        template=[("T", mx.bfloat16), ("MODE", mode2), ("H", H), ("I", inter), ("K", k), ("L", L),
                  ("KC", P.kc), ("TG", _TG), ("V1", moe.V1), ("V2", moe.V2), ("HAS_XP", has_xp)],
        grid=(-(-H * 32 // _TG) * _TG, 1, 1), threadgroup=(_TG, 1, 1),
        output_shapes=[(1, L, H), (1, P.kc - 1, H), xp_shape(H)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32])
    xps = (kxp, vxp, xp2, xp3) if has_xp else None
    return hout, (ks_n, vs_n, s2_n, s3_n), xps


# ---------------------------------------------------------------------------------------
# model forward


def _window_state(state, length):
    """The window buffer of a sliding visit, made ready for ``length`` more keys.
    Returns (buffer, n) or None when the fast path cannot use it."""
    from omlx.patches.inkling2 import cache as W

    buf = W._buffer(state)
    if buf.keys is None or any(buf.pads):
        _count("why:" + ("nokeys" if buf.keys is None else "pads"))
        return None
    if buf.n + length > buf.capacity:
        # re-cut exactly as cache.append does (rare: once per ``window`` steps)
        window = state.window
        first = W._floor_tile(buf.n - (window - 1))
        kept = buf.n - first
        b, heads, _, dim = buf.keys.shape
        shape = (b, heads, kept + max(length, window), dim)
        nk = mx.zeros(shape, dtype=buf.keys.dtype)
        nv = mx.zeros(shape, dtype=buf.values.dtype)
        if kept:
            nk[:, :, :kept] = buf.keys[:, :, first:buf.n]
            nv[:, :, :kept] = buf.values[:, :, first:buf.n]
        state.cache[W.KEYS] = state.cache[W.VALUES] = buf.view = None
        buf.keys, buf.values, buf.n = nk, nv, kept
        buf.pads = [max(0, p - first) for p in buf.pads]
        W._publish(state, buf)
    return buf


_ORIG_CALL = None
VISIT_RUNNER = None   # persist.run_visit when persist is installed
FULL_RUNNER = None    # persist.run_full (full-attention visits)
STATS = {"fast": 0, "stock": 0}


def _count(key):
    """Fast/fallback counters (``STATS``), logged every 2,000 forwards."""
    STATS[key] = STATS.get(key, 0) + 1
    n = STATS["fast"] + STATS["stock"]
    if n % 2000 == 0:
        import logging
        logging.getLogger("inkling_kernels").warning("inkling-kernels: fastpath forwards %s", dict(STATS))


def _stock(key):
    STATS["stock"] += 1
    _count("stock:" + key)


def _eligible(tm, inputs, cache, input_embeddings, capture):
    """None if the fast path can run, else the reason it cannot."""
    if cache is None or not tm.__dict__.get("_fp_ready"):
        return "nocache"
    x = input_embeddings if input_embeddings is not None else inputs
    if x is None or x.shape[0] != 1:
        return "batch"
    L = x.shape[1]
    return None if 1 <= L <= MAX_ROWS else "rows"


def fast_call(self, inputs, cache=None, input_embeddings=None, capture=None):
    from omlx.patches.inkling2 import model as M
    from omlx.patches.inkling2 import cache as W

    why = _eligible(self, inputs, cache, input_embeddings, capture)
    if why:
        _stock(why)
        return _ORIG_CALL(self, inputs, cache, input_embeddings, capture)
    if input_embeddings is not None:
        h = input_embeddings
    else:
        h = self.embed_norm(self.embed(inputs))
    if h.dtype != mx.bfloat16:
        _stock("dtype")
        return _ORIG_CALL(self, inputs, cache, input_embeddings, capture)
    L = h.shape[1]
    visits = self.visit_caches(cache)
    # all sliding visits share one window position (they see the same tokens)
    plans = self._fp_plans
    bufs = {}
    n0 = None
    for vi, P in plans.items():
        kv, state = visits[vi]
        buf = _window_state(state, L)
        if buf is None or (n0 is not None and buf.n != n0):
            _stock("window" if buf is None else "window_n")
            return _ORIG_CALL(self, inputs, cache, input_embeddings, capture)
        n0 = buf.n
        bufs[vi] = buf
    caps = {b.capacity for b in bufs.values()}
    if len(caps) != 1:
        _stock("window_cap")
        return _ORIG_CALL(self, inputs, cache, input_embeddings, capture)
    params = mx.array([n0, caps.pop()], dtype=mx.int32)
    fparams = None
    if FULL_RUNNER is not None:
        import persist
        fulls = self._ps_full
        offs, fcaps = set(), set()
        for vi in fulls:
            kv = visits[vi][0]
            if not persist.kv_ready(kv, L):
                offs = None
                break
            offs.add(kv.offset)
            fcaps.add(kv.keys.shape[2])
        if offs is not None and len(offs) == 1 and len(fcaps) == 1:
            off = offs.pop()
            # split size independent of the row count, so a verify row reduces exactly like
            # the decode step of its token (row-exact)
            chf = -(-(off + MAX_ROWS) // persist.NSP_FULL)
            fparams = mx.array([off, fcaps.pop(), chf], dtype=mx.int32)
    STATS["fast"] += 1
    _count(f"fast:L{L}")
    blocks: list = []
    prelude = bank = tau = None
    msgs = None
    core = self._core_start
    for visit, ((idx, loop_pass), c) in enumerate(zip(self._schedule, visits)):
        layer = self.layers[idx]
        if idx == core and prelude is None:
            prelude = (h, list(blocks))
        elif idx == core:
            bank = (blocks[len(prelude[1]) + 1:], M._unit_rms(h.astype(mx.float32)))
            h, blocks = prelude[0], list(prelude[1])
            msgs = None
            if self._fp_msg_query is not None:
                from omlx.patches.inkling2 import kernels as K
                bblocks, bpart = bank
                q48 = self._fp_msg_query
                arr = K._attn_res_kernel(len(bblocks), q48.shape[0])(
                    inputs=[*bblocks, bpart, q48, self._fp_c_mix],
                    template=[("H", h.shape[-1]), ("Q", q48.shape[0]), ("TG", K._ATTN_RES_TG)],
                    grid=(L * K._ATTN_RES_TG, 1, 1), threadgroup=(K._ATTN_RES_TG, 1, 1),
                    output_shapes=[(L, q48.shape[0], h.shape[-1])], output_dtypes=[mx.float32])[0]
                msgs = arr
        if capture is not None and visit in capture:
            capture[visit] = h
        P = plans.get(visit)
        if P is None and fparams is not None and visit in self._ps_full:
            m = None
            if loop_pass:
                m = (msgs, msgs.shape[1], 4 * self._fp_core_pos[idx])
            h = FULL_RUNNER(self._ps_full[visit], self._ps_states[visit], h, blocks, c[1], c[0], fparams, m, L)
            continue
        if P is None:
            if _SKIP_STOCK:   # profiling only: wrong results
                continue
            if not layer.sliding and tau is None:
                tau = layer.attn.log_tau(c[0] if c is not None else None, L)
            h = layer(h, blocks, cache=c, bank=bank if loop_pass else None,
                      tau=None if layer.sliding else tau)
            continue
        kv, state = c
        buf = bufs[visit]
        base = W.CONV
        states = tuple(state[base + s] for s in range(4))
        m = None
        if loop_pass and msgs is not None:
            m = (msgs, msgs.shape[1], 4 * self._fp_core_pos[idx])
        elif loop_pass:
            raise RuntimeError("fastpath: looped visit without messages")
        if VISIT_RUNNER is not None:
            h = VISIT_RUNNER(P, self._ps_states[visit], h, blocks, state, base, buf.keys, buf.values,
                             params, m, L)
        else:
            h, new_states, xps = run_sliding(P, self._fp_scratch[visit], h, blocks, states,
                                             buf.keys, buf.values, params, m, L)
            for s in range(4):
                state[base + s] = new_states[s]
            state._omlx_verify_xp = dict(enumerate(xps)) if xps is not None else None
        buf.n += L
        W._publish(state, buf)
    x = self.final_input(blocks, M._unit_rms(h.astype(mx.float32)))[:, :, 0]
    M._keep_fp32_weight(self.norm)
    out = M._norm(self.norm, x).astype(h.dtype)
    if capture is not None and self.num_visits in capture:
        capture[self.num_visits] = out
    return out


def install_text_model(tm) -> int:
    """Prepare every supported sliding visit of a looped Inkling 2 text model and route
    decode/verify forwards through ``fast_call``. Needs loopmix (controller layouts)."""
    global _ORIG_CALL
    from omlx.patches.inkling2 import model as M

    args = tm.args
    if not getattr(args, "loop_config", None):
        return 0
    if any("loop_down" in l and l.loop_down.dtype != mx.bfloat16 for l in tm.layers):
        import loopmix
        loopmix.install_text_model(tm)
    plans, scratch = {}, {}
    core = list(args.loop_core)
    for visit, (idx, loop_pass) in enumerate(tm._schedule):
        layer = tm.layers[idx]
        if supported_layer(layer):
            P = _prepare_layer(layer, args)
            plans[visit] = P
            scratch[visit] = _Scratch(P)
    uniq = {P.idx: P for P in plans.values()}
    for P in uniq.values():   # profiling (FP_DUP): another layer with the same expert formats
        P.alt = next((Q for Q in uniq.values() if Q.idx != P.idx and abs(Q.idx - P.idx) >= 6
                      and Q.w13[1] == P.w13[1] and Q.w2[1] == P.w2[1]), P)
    object.__setattr__(tm, "_fp_plans", plans)
    object.__setattr__(tm, "_fp_scratch", scratch)
    object.__setattr__(tm, "_fp_core_pos", {i: k for k, i in enumerate(core)})
    qs = [tm.layers[i].loop_message.query.astype(mx.float32) for i in core]
    q48 = mx.concatenate(qs, axis=0) if qs else None
    c_mix = mx.array([args.hidden_size ** -0.5], dtype=mx.float32)
    mx.eval(q48, c_mix)
    object.__setattr__(tm, "_fp_msg_query", q48)
    object.__setattr__(tm, "_fp_c_mix", c_mix)
    object.__setattr__(tm, "_fp_ready", True)
    if _ORIG_CALL is None:
        _ORIG_CALL = M.Inkling2TextModel.__call__
        M.Inkling2TextModel.__call__ = fast_call
    return len(plans)


def install(model) -> int:
    return install_text_model(model.model)
