#!/usr/bin/env python3
"""Zero-drift in-model benchmark of:
  1. Row-shared loopmix (lmdown_rs + lmup_rs: reads down_t & gain_forget ONCE across all L rows!)
  2. Row-shared postmix PR (pr_rs: reads router_weight ONCE across all L rows, G=32/64/128, bfloat xs!)
     + high-grid split P2 (128 TGs) + check if router_weight is BF16-exact!
  3. Tuned op_fast (TG=1024 vs TG=768, precomputed xsum)
  4. K2E_HALF=1 zero-drift check
  5. ALL WINNERS STACKED + full-model logit KL check!
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
import weakref
from omlx.patches.inkling2 import model as M

# ---------------- 1. Row-shared loopmix DOWN ----------------
# Grid: N * JB threadgroups of TG threads; SPLIT simdgroups per output j.
# Each TG processes ALL L rows simultaneously -> reads down_t ONCE instead of L times!
_LMDOWN_RS_SRC = r"""
    constexpr uint SG = TG / 32;
    constexpr uint OPT = SG / SPLIT;
    constexpr uint JB = R / OPT;
    constexpr uint HP = H / SPLIT;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n = tg / JB;
    const uint jb = tg % JB;
    const uint j = jb * OPT + sg / SPLIT;
    const uint part = sg % SPLIT;

    threadgroup float red[2][L][SG];
    threadgroup float pr[L][SG];
    float ix[L], im[L];
    for (uint r = 0; r < L; ++r) {
        const size_t nr = (size_t)n * L + r;
        const device float* xr = x + nr * H;
        const device float* mr = m + nr * H;
        float sx = 0.0f, sm = 0.0f;
        for (uint h = tid; h < H; h += TG) {
            const float a = xr[h], b = mr[h];
            sx += a * a; sm += b * b;
        }
        sx = simd_sum(sx); sm = simd_sum(sm);
        if (lane == 0) { red[0][r][sg] = sx; red[1][r][sg] = sm; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < L; ++r) {
        float tx = 0.0f, tm = 0.0f;
        for (uint i = 0; i < SG; ++i) { tx += red[0][r][i]; tm += red[1][r][i]; }
        ix[r] = metal::precise::rsqrt(tx / float(H) + 1e-6f);
        im[r] = metal::precise::rsqrt(tm / float(H) + 1e-6f);
    }

    const device bfloat* w0 = down_t + (((size_t)n * R + j) * 2) * H;
    const device bfloat* w1 = w0 + H;
    float acc[L];
    for (uint r = 0; r < L; ++r) acc[r] = 0.0f;
    for (uint h = part * HP + lane * 4; h < (part + 1) * HP; h += 128) {
        const float4 a0 = float4(*(const device bfloat4*)(w0 + h));
        const float4 a1 = float4(*(const device bfloat4*)(w1 + h));
        for (uint r = 0; r < L; ++r) {
            const size_t off = ((size_t)n * L + r) * H + h;
            const float4 zx = float4(bfloat4(*(const device float4*)(x + off) * ix[r]));
            const float4 zm = float4(bfloat4(*(const device float4*)(m + off) * im[r]));
            acc[r] += dot(zx, a0) + dot(zm, a1);
        }
    }
    for (uint r = 0; r < L; ++r) {
        const float v = simd_sum(acc[r]);
        if (SPLIT == 1) {
            if (lane == 0) low[((size_t)n * L + r) * R + j] = float(bfloat(v));
        } else {
            if (lane == 0) pr[r][sg] = v;
        }
    }
    if (SPLIT > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && part == 0) {
            for (uint r = 0; r < L; ++r) {
                float t = 0.0f;
                for (uint i = 0; i < SPLIT; ++i) t += pr[r][sg + i];
                low[((size_t)n * L + r) * R + j] = float(bfloat(t));
            }
        }
    }
"""

# ---------------- 2. Row-shared loopmix UP ----------------
# Grid: N * H threads (TG=32/64/128). Each thread owns (n, c) across ALL L rows -> reads gain_forget ONCE!
_LMUP_RS_SRC = r"""
    const uint gid = thread_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint n = gid / H;
    const uint c = gid % H;
    threadgroup float lw[L][R];
    for (uint idx = tid; idx < L * R; idx += TG) {
        const uint r = idx / R, k = idx % R;
        lw[r][k] = low[((size_t)n * L + r) * R + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)n * R * 2 * H;
    float g[L], f[L];
    for (uint r = 0; r < L; ++r) { g[r] = 0.0f; f[r] = 0.0f; }
    for (uint k = 0; k < R; ++k) {
        const float gw = float(gf[(size_t)k * 2 * H + c]);
        const float fw = float(gf[(size_t)k * 2 * H + H + c]);
        for (uint r = 0; r < L; ++r) {
            const float lv = lw[r][k];
            g[r] += lv * gw;
            f[r] += lv * fw;
        }
    }
    for (uint r = 0; r < L; ++r) {
        const size_t o = ((size_t)n * L + r) * H + c;
        out[o] = (1.0f - metal::precise::tanh(f[r])) * x[o] + metal::precise::tanh(g[r]) * m[o];
    }
"""

# ---------------- 3. Row-shared postmix PR (reads router_weight ONCE across all L rows, bfloat xs!) ----------------
_HDR_PM = r"""
inline float pm_tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint j = 0; j < nsg; ++j) t += red[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}
"""

def make_pr_rs_src(nb: int, mode: int, bf16_wr: bool) -> str:
    # Grid = G threadgroups (e.g. 32 or 64). Each TG computes all L rows' xs[L][H] (in bfloat: max 18 KB!)
    # then computes EPT = E/G experts across ALL L rows sharing EVERY wr load!
    # Last TG (atomic counter) runs top-k for all L rows (sg 0..L-1)!
    ns = nb + 1
    loads = "".join(f"                s[{i}][k] = b{i}[(size_t)l * H + c];\n" for i in range(nb))
    mix = " + ".join([f"w[{i}] * s[{i}][k]" for i in range(nb)] + [f"w[{nb}] * pn[k]"])
    if mode == 0:
        phase_a = f"""
            float win[NPT][KC], tap[NPT][KC], hr[NPT], s[NS][NPT], qv[NPT];
            for (uint k = 0; k < NPT; ++k) {{
                const uint c = tid + k * TG;
                for (int j = 0; j < KC; ++j) {{
                    const int i = (int)l + j;
                    win[k][j] = i < P ? st[i * H + c] : float(bfloat(a[(size_t)(i - P) * H + c]));
                    tap[k][j] = float(cw[c * KC + j]);
                }}
                hr[k] = HAS_RES ? float(hres[(size_t)l * H + c]) : 0.0f;
{loads}                qv[k] = query[c];
            }}
            float r[NPT];
            for (uint k = 0; k < NPT; ++k) {{
                const uint c = tid + k * TG;
                float acc = tap[k][0] * win[k][0];
                for (int j = 1; j < KC; ++j) acc = acc + tap[k][j] * win[k][j];
                const float conv = float(W(acc));
                const float rs = conv + win[k][KC - 1];
                const float o = rs * cscale;
                float v = float(bfloat(o));
                if (HAS_RES) v = hr[k] + v;
                r[k] = v;
                if (g == 0) {{
                    res[(size_t)l * H + c] = v;
                    xp[(size_t)(P + l) * H + c] = win[k][KC - 1];
                    if (l == 0) for (int i = 0; i < P; ++i) xp[(size_t)i * H + c] = st[i * H + c];
                }}
            }}
            float ss = 0.0f;
            for (uint k = 0; k < NPT; ++k) ss += r[k] * r[k];
            ss = pm_tg_sum(ss, red, lane, sg, NSG);
            const float inv = metal::precise::rsqrt(ss / float(H) + 1e-6f);
            float pn[NPT];
            for (uint k = 0; k < NPT; ++k) pn[k] = r[k] * inv;
            float d[NS];
            for (uint i = 0; i < NS; ++i) d[i] = 0.0f;
            for (uint k = 0; k < NPT; ++k) {{
                for (uint i = 0; i < NS - 1; ++i) d[i] += s[i][k] * qv[k];
                d[NS - 1] += pn[k] * qv[k];
            }}
            for (uint i = 0; i < NS; ++i) {{
                float v = simd_sum(d[i]);
                if (lane == 0) mred[i][sg] = v;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float w[NS];
            for (uint i = 0; i < NS; ++i) {{
                float t = 0.0f;
                for (uint j = 0; j < NSG; ++j) t += mred[i][j];
                w[i] = t * ascale;
            }}
            float m = -INFINITY;
            for (uint i = 0; i < NS; ++i) m = max(m, w[i]);
            float z = 0.0f;
            for (uint i = 0; i < NS; ++i) {{ w[i] = metal::exp(w[i] - m); z += w[i]; }}
            for (uint i = 0; i < NS; ++i) w[i] /= z;
            for (uint k = 0; k < NPT; ++k) y[k] = {mix};
"""
    else:
        phase_a = """
            for (uint k = 0; k < NPT; ++k) y[k] = yin[(size_t)l * H + tid + k * TG];
"""
    wr_load = "float4(((const device bfloat4*)(wr + (size_t)e * H + h0))[i])" if bf16_wr else "((const device float4*)(wr + (size_t)e * H + h0))[i]"
    return f"""
    constexpr uint NPT = H / TG;
    constexpr uint NSG = TG / 32;
    constexpr int P = KC - 1;
    constexpr uint NS = {ns};
    constexpr uint EPT = E / G;
    constexpr uint SPE = NSG / EPT;
    constexpr uint PART = H / SPE;
    constexpr uint PER = E / 32;
    const uint g = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const float cscale = consts[0], ascale = consts[1], eps = consts[2];
    threadgroup float red[NSG];
    threadgroup float mred[NS][NSG];
    threadgroup bfloat xs[L][H];
    float nwv[NPT];
    for (uint k = 0; k < NPT; ++k) nwv[k] = nw[tid + k * TG];

    for (uint l = 0; l < L; ++l) {{
        float y[NPT];
        {{
{phase_a}
        }}
        float s2 = 0.0f;
        for (uint k = 0; k < NPT; ++k) s2 += y[k] * y[k];
        s2 = pm_tg_sum(s2, red, lane, sg, NSG);
        const float inv2 = metal::precise::rsqrt(s2 / float(H) + eps);
        for (uint k = 0; k < NPT; ++k) {{
            const uint c = tid + k * TG;
            const bfloat xb = bfloat((y[k] * inv2) * nwv[k]);
            xs[l][c] = xb;
            if (g == 0) xo[(size_t)l * H + c] = xb;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    coherent(device) device float* lgc = (coherent(device) device float*)lg;
    device atomic_uint* cnt = (device atomic_uint*)ctr;
    {{
        const uint e = g * EPT + sg / SPE;
        const uint h0 = (sg % SPE) * PART;
        float acc[L];
        for (uint l = 0; l < L; ++l) acc[l] = 0.0f;
        for (uint i = lane; i < PART / 4; i += 32) {{
            const float4 wv = {wr_load};
            for (uint l = 0; l < L; ++l) {{
                const float4 xv = float4(((const threadgroup bfloat4*)(&xs[l][h0]))[i]);
                acc[l] += dot(xv, wv);
            }}
        }}
        for (uint l = 0; l < L; ++l) {{
            const float v = simd_sum(acc[l]);
            if (lane == 0) red[sg] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0 && sg % SPE == 0) {{
                float t = 0.0f;
                for (uint j = 0; j < SPE; ++j) t += red[sg + j];
                lgc[l * E + e] = t;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    threadgroup bool last;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) last = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == G - 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last || sg >= L) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint row = sg;
    float sc[PER], key[PER];
    for (uint j = 0; j < PER; ++j) {{
        uint ex = lane + 32 * j;
        float sv = 1.0f / (1.0f + metal::exp(-lgc[row * E + ex]));
        sc[j] = sv; key[j] = sv + bias[ex];
    }}
    float picked[K]; uint chosen[K]; float total = 0.0f;
    for (uint k = 0; k < K; ++k) {{
        float best = -INFINITY; uint bj = 0;
        for (uint j = 0; j < PER; ++j) {{ if (key[j] > best) {{ best = key[j]; bj = j; }} }}
        float top = simd_max(best);
        uint mine = (best == top) ? (lane + 32 * bj) : 0xFFFFFFFFu;
        uint win2 = simd_min(mine);
        float sv = (lane == win2 % 32) ? sc[win2 / 32] : 0.0f;
        sv = simd_sum(sv);
        if (lane == win2 % 32) key[win2 / 32] = -INFINITY;
        picked[k] = sv; chosen[k] = win2; total += sv;
    }}
    if (lane == 0) {{
        float norm = rscale[0] / (total + 1e-20f);
        for (uint k = 0; k < K; ++k) {{
            inds[row * K + k] = chosen[k];
            wts[row * K + k] = picked[k] * norm;
        }}
    }}
"""

# ---------------- 4. Tuned op_fast (TG=1024 or 768, precomputed xsum optional) ----------------
_OP_FAST_V2_SRC = r"""
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    threadgroup bfloat xs[L][IN];
    for (uint l = 0; l < L; ++l) {
        for (uint i4 = tid; i4 < IN / 4; i4 += TG) {
            const uint c = i4 * 4;
            const uint h = c >> 7, d = c & 127;
            const float4 av = float4(*(const device bfloat4*)(att + h * ash + l * asl + d));
            const float4 gv = float4(*(const device bfloat4*)(gate + l * gsl + c));
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            ((threadgroup bfloat4*)(&xs[l][0]))[i4] = bfloat4(av * sgv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg * NSG + sg;
    float acc[L];
    for (uint l = 0; l < L; ++l) acc[l] = 0.0f;
    const device uint4* wr4 = (const device uint4*)(w + (size_t)row * (IN / 4));
    const device bfloat* wsr = ws + (size_t)row * (IN / 64);
    const device bfloat* wbr = wb + (size_t)row * (IN / 64);
    for (uint v4 = lane; v4 < IN / 16; v4 += 32) {
        const uint4 q4 = wr4[v4];
        const float sc = float(wsr[v4 >> 2]);
        const float bi = float(wbr[v4 >> 2]);
        const float4 w0 = float4(as_type<uchar4>(q4.x));
        const float4 w1 = float4(as_type<uchar4>(q4.y));
        const float4 w2 = float4(as_type<uchar4>(q4.z));
        const float4 w3 = float4(as_type<uchar4>(q4.w));
        for (uint l = 0; l < L; ++l) {
            const threadgroup bfloat4* xp4 = (const threadgroup bfloat4*)(&xs[l][v4 * 16]);
            const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]), x2 = float4(xp4[2]), x3 = float4(xp4[3]);
            const float dd = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
            const float xs_sum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w)
                               + (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w);
            acc[l] += fma(sc, dd, bi * xs_sum);
        }
    }
    for (uint l = 0; l < L; ++l) {
        const float v = simd_sum(acc[l]);
        if (lane == 0) out[(size_t)l * C + row] = bfloat(v);
    }
"""

_OP_FAST_XSUM_SRC = r"""
    constexpr uint NSG = TG / 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    threadgroup bfloat xs[L][IN];
    threadgroup float xsum[L][IN / 16];
    for (uint l = 0; l < L; ++l) {
        for (uint i16 = tid; i16 < IN / 16; i16 += TG) {
            const uint c = i16 * 16;
            const uint h = c >> 7, d = c & 127;
            const device bfloat4* ap = (const device bfloat4*)(att + h * ash + l * asl + d);
            const device bfloat4* gp = (const device bfloat4*)(gate + l * gsl + c);
            threadgroup bfloat4* xp = (threadgroup bfloat4*)(&xs[l][c]);
            float s = 0.0f;
            for (uint u = 0; u < 4; ++u) {
                const float4 av = float4(ap[u]), gv = float4(gp[u]);
                const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
                const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
                const bfloat4 bv = bfloat4(av * sgv);
                xp[u] = bv;
                const float4 fv = float4(bv);
                s += fv.x + fv.y + fv.z + fv.w;
            }
            xsum[l][i16] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = tg * NSG + sg;
    float acc[L];
    for (uint l = 0; l < L; ++l) acc[l] = 0.0f;
    const device uint4* wr4 = (const device uint4*)(w + (size_t)row * (IN / 4));
    const device bfloat* wsr = ws + (size_t)row * (IN / 64);
    const device bfloat* wbr = wb + (size_t)row * (IN / 64);
    for (uint v4 = lane; v4 < IN / 16; v4 += 32) {
        const uint4 q4 = wr4[v4];
        const float sc = float(wsr[v4 >> 2]);
        const float bi = float(wbr[v4 >> 2]);
        const float4 w0 = float4(as_type<uchar4>(q4.x));
        const float4 w1 = float4(as_type<uchar4>(q4.y));
        const float4 w2 = float4(as_type<uchar4>(q4.z));
        const float4 w3 = float4(as_type<uchar4>(q4.w));
        for (uint l = 0; l < L; ++l) {
            const threadgroup bfloat4* xp4 = (const threadgroup bfloat4*)(&xs[l][v4 * 16]);
            const float dd = dot(float4(xp4[0]), w0) + dot(float4(xp4[1]), w1)
                           + dot(float4(xp4[2]), w2) + dot(float4(xp4[3]), w3);
            acc[l] += fma(sc, dd, bi * xsum[l][v4]);
        }
    }
    for (uint l = 0; l < L; ++l) {
        const float v = simd_sum(acc[l]);
        if (lane == 0) out[(size_t)l * C + row] = bfloat(v);
    }
"""

K_LMDOWN = mx.fast.metal_kernel(name="ik_lmdown_rs", input_names=["x","m","down_t"], output_names=["low"], source=_LMDOWN_RS_SRC)
K_LMUP   = mx.fast.metal_kernel(name="ik_lmup_rs", input_names=["low","gain_forget","x","m"], output_names=["out"], source=_LMUP_RS_SRC)
K_OP_V2  = mx.fast.metal_kernel(name="ik_op_fv2", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_OP_FAST_V2_SRC, ensure_row_contiguous=False)
K_OP_XS  = mx.fast.metal_kernel(name="ik_op_fxs", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_OP_FAST_XSUM_SRC, ensure_row_contiguous=False)
K_PR_RS = {}
def get_pr_rs(nb, mode, bf16_wr):
    key = (nb, mode, bf16_wr)
    if key not in K_PR_RS:
        ins = (["a","cw","st","hres",*[f"b{i}" for i in range(nb)],"query"] if mode == 0 else ["yin"])
        K_PR_RS[key] = mx.fast.metal_kernel(
            name=f"ik_pr_rs_{mode}_{nb}_b{int(bf16_wr)}",
            input_names=[*ins, "nw", "consts", "wr", "bias", "rscale"],
            output_names=["res","xp","xo","inds","wts","lg","ctr"],
            source=make_pr_rs_src(nb, mode, bf16_wr), header=_HDR_PM,
        )
    return K_PR_RS[key]

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import loopmix, postmix, moe

# Check if router_weight is BF16-exact!
bf16_exact_layers = 0
max_rw_err = 0.0
for l in model.model.layers:
    rw = l.mlp.router_weight
    rw_bf = rw.astype(mx.bfloat16)
    mx.eval(rw_bf)
    object.__setattr__(l.mlp, "_router_weight_bf16", rw_bf)
    diff = mx.abs(rw - rw_bf.astype(mx.float32)).max().item()
    max_rw_err = max(max_rw_err, diff)
    if diff == 0.0: bf16_exact_layers += 1
print(f"router_weight BF16-exact: {bf16_exact_layers}/24 layers (max_err={max_rw_err:.2e})", flush=True)

# Hook loopmix, postmix.pr, postmix.gated_oproj
CFG = {"lm": None, "pr": None, "op": None, "k2h": False}
_orig_mix = M._mix_messages
_orig_pr = postmix.pr
_orig_op = postmix.gated_oproj

# Notice loopmix.install patched M._mix_messages to loopmix.mix_messages!
def _hook_mix(x, message, down, gain_forget):
    c = CFG["lm"]
    if c is None: return _orig_mix(x, message, down, gain_forget)
    n, b, rows, h = x.shape
    if b != 1 or not (2 <= rows <= 4): return _orig_mix(x, message, down, gain_forget)
    xf = x if x.dtype == mx.float32 else x.astype(mx.float32)
    mf = message if message.dtype == mx.float32 else message.astype(mx.float32)
    r = down.shape[1]
    dtg, sp, utg = c["dtg"], c["sp"], c["utg"]
    opt = (dtg // 32) // sp
    jb = r // opt
    low = K_LMDOWN(
        inputs=[xf, mf, down],
        template=[("L", rows), ("H", h), ("R", r), ("TG", dtg), ("SPLIT", sp)],
        grid=(n * jb * dtg, 1, 1), threadgroup=(dtg, 1, 1),
        output_shapes=[(n, rows, r)], output_dtypes=[mx.float32],
    )[0]
    out = K_LMUP(
        inputs=[low, gain_forget, xf, mf],
        template=[("L", rows), ("H", h), ("R", r), ("TG", utg)],
        grid=(n * h, 1, 1), threadgroup=(utg, 1, 1),
        output_shapes=[(n, 1, rows, h)], output_dtypes=[mx.float32],
    )[0]
    return out

def _hook_pr(mlp, nw, eps, y=None, a=None, cw=None, state=None, hres=None, blocks=(), query=None, cscale=1.0, ascale=1.0):
    c = CFG["pr"]
    src = a if a is not None else y
    _, L, H = src.shape
    if c is None or not (2 <= L <= 4):
        return _orig_pr(mlp, nw, eps, y=y, a=a, cw=cw, state=state, hres=hres, blocks=blocks, query=query, cscale=cscale, ascale=ascale)
    mode = 0 if a is not None else 1
    E, K = mlp.router_weight.shape[0], mlp.top_k
    kc = cw.shape[-1] if mode == 0 else 4
    consts = mx.array([cscale, ascale, eps], dtype=mx.float32)
    ins = ([a, cw, state, hres if hres is not None else a, *blocks, query] if mode == 0 else [y])
    G, TG, bf = c["G"], c["TG"], c["bf"]
    wr = mlp._router_weight_bf16 if bf else mlp.router_weight
    tmpl = [("L", L), ("H", H), ("TG", TG), ("KC", kc), ("G", G), ("E", E), ("K", K)]
    if mode == 0: tmpl += [("W", cw.dtype), ("HAS_RES", hres is not None)]
    outs = get_pr_rs(len(blocks), mode, bf)(
        inputs=[*ins, nw, consts, wr, mlp.router_bias, mx.array([mlp.route_scale], dtype=mx.float32)],
        template=tmpl, grid=(G * TG, 1, 1), threadgroup=(TG, 1, 1),
        output_shapes=[(1, L, H), (1, kc - 1 + L, H), (1, L, H), (L, K), (L, K), (L, E), (1024,)],
        output_dtypes=[mx.float32, mx.float32, mx.bfloat16, mx.uint32, mx.float32, mx.float32, mx.uint32],
        init_value=0,
    )
    if mode == 0: return outs[0], outs[1], outs[2], outs[3], outs[4]
    return outs[2], outs[3], outs[4]

def _hook_op(layer, out, gate):
    c = CFG["op"]
    if c is None: return _orig_op(layer, out, gate)
    p = layer.attn.o_proj; _, hq, L, d = out.shape; ch = p.weight.shape[0]
    tg = c["tg"]; nsg = tg // 32
    fn = K_OP_XS if c["xsum"] else K_OP_V2
    return fn(inputs=[out, gate, p.weight, p.scales, p.biases],
              template=[("L", L), ("IN", hq * d), ("C", ch), ("TG", tg)],
              grid=(ch // nsg * tg, 1, 1), threadgroup=(tg, 1, 1),
              output_shapes=[(1, L, ch)], output_dtypes=[mx.bfloat16])[0]

M._mix_messages = _hook_mix
postmix.pr = _hook_pr
postmix.gated_oproj = _hook_op

# Also build a K2E_HALF kernel on the side for testing K2E_HALF=1!
_k2e_orig = moe._k2e
_k2e_half = mx.fast.metal_kernel(
    name="ik_k2e_half_test",
    input_names=["act","inds","w","s8","sb","bb","gscale","rw","cw","state","residual","cscale"],
    output_names=["out","xp"],
    source=moe._k2e_source(moe.K2E_G, True), header=moe._HEADER,
)

def rebuild():
    for layer in model.model.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 8

# 1. Exactness check on full model (proper finite-masked KL!)
print("\n=== 1. FULL-MODEL LOGIT EXACTNESS (ctx=1024, 3 rows, 10 steps) ===", flush=True)
def eval_logits(lm=None, pr=None, op=None, k2h=False):
    CFG.update(lm=lm, pr=pr, op=op, k2h=k2h)
    postmix.OPROJ = op is not None
    moe.K2E_HALF = k2h; moe._k2e = _k2e_half if k2h else _k2e_orig
    rebuild()
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:1024]]), cache=c), [x.state for x in c if hasattr(x, "state")])
    outs = []; pos = 1024
    for _ in range(10):
        lg = bg._call_backbone_captured(model, mx.array([toks[pos:pos+3]]), c, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(lg); outs.append(lg)
        model.mtp_partial_rollback(c, 0, 2); pos += 1
    return np.array(mx.concatenate(outs, axis=1).astype(mx.float32))

ref_lg = eval_logits()
def check_kl(label, **kw):
    got = eval_logits(**kw)
    # Use log-softmax on unpadded finite logits (exact check_logits.py formula!)
    def lsm(a):
        a = a.copy()
        m = np.max(a, axis=-1, keepdims=True)
        return a - m - np.log(np.sum(np.exp(a - m), axis=-1, keepdims=True))
    lp = lsm(ref_lg); lq = lsm(got)
    ok = np.isfinite(lp) & np.isfinite(lq)
    pr = np.exp(np.where(ok, lp, -1e9))
    kl = np.where(ok, pr * (np.where(ok, lp, 0) - np.where(ok, lq, 0)), 0).sum(-1)
    top1 = (got.argmax(-1) == ref_lg.argmax(-1)).mean() * 100
    print(f"  {label:<28} KL_mean={kl.mean():.2e} KL_max={kl.max():.2e} top1={top1:5.1f}%", flush=True)

check_kl("loopmix_rs (sp=3, utg=32)", lm=dict(dtg=768, sp=3, utg=32))
check_kl("pr_rs (G=32, TG=384, f32)", pr=dict(G=32, TG=384, bf=False))
check_kl("pr_rs (G=32, TG=384, bf16)",pr=dict(G=32, TG=384, bf=True))
check_kl("op_fast (TG=1024)",          op=dict(tg=1024, xsum=False))
check_kl("op_fast (TG=768, xsum)",     op=dict(tg=768, xsum=True))
check_kl("K2E_HALF=1",                 k2h=True)

# 2. Zero-drift in-model benchmark
arms = [
    ("live baseline (start)",      dict()),
    ("lm_rs dtg768 sp3 utg32",     dict(lm=dict(dtg=768, sp=3, utg=32))),
    ("lm_rs dtg768 sp3 utg64",     dict(lm=dict(dtg=768, sp=3, utg=64))),
    ("lm_rs dtg256 sp4 utg32",     dict(lm=dict(dtg=256, sp=4, utg=32))),
    ("lm_rs dtg128 sp4 utg32",     dict(lm=dict(dtg=128, sp=4, utg=32))),
    ("pr_rs G=32 TG=384 f32",      dict(pr=dict(G=32, TG=384, bf=False))),
    ("pr_rs G=32 TG=384 bf16",     dict(pr=dict(G=32, TG=384, bf=True))),
    ("pr_rs G=64 TG=384 bf16",     dict(pr=dict(G=64, TG=384, bf=True))),
    ("pr_rs G=64 TG=256 bf16",     dict(pr=dict(G=64, TG=256, bf=True))),
    ("pr_rs G=32 TG=768 bf16",     dict(pr=dict(G=32, TG=768, bf=True))),
    ("op_fast TG=1024",            dict(op=dict(tg=1024, xsum=False))),
    ("op_fast TG=1024 xsum",       dict(op=dict(tg=1024, xsum=True))),
    ("op_fast TG=768",             dict(op=dict(tg=768, xsum=False))),
    ("op_fast TG=768 xsum",        dict(op=dict(tg=768, xsum=True))),
    ("K2E_HALF=1",                 dict(k2h=True)),
    ("ALL STACKED (lm+pr+op+k2h)", dict(lm=dict(dtg=128, sp=4, utg=32), pr=dict(G=64, TG=384, bf=True), op=dict(tg=1024, xsum=False), k2h=True)),
    ("live baseline (end)",        dict()),
]

print("\n=== 2. ZERO-DRIFT IN-MODEL VERIFY BLOCK (exact same 50 tokens/arm!) ===", flush=True)
for rows in (3, 4, 2):
    print(f"\n--- ROWS = {rows} ---", flush=True)
    for label, kw in arms:
        CFG.update(lm=kw.get("lm"), pr=kw.get("pr"), op=kw.get("op"), k2h=kw.get("k2h", False))
        postmix.OPROJ = CFG["op"] is not None
        moe.K2E_HALF = CFG["k2h"]; moe._k2e = _k2e_half if CFG["k2h"] else _k2e_orig
        rebuild()
        c = make_prompt_cache(model)
        mx.eval(model(mx.array([toks[:1024]]), cache=c), [x.state for x in c if hasattr(x, "state")])
        pos = 1024
        for _ in range(6):
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), c, n_confirmed=1, capture_layer_ids=None)[0])
            model.mtp_partial_rollback(c, 0, rows - 1); pos += 1
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), c, n_confirmed=1, capture_layer_ids=None)[0])
            ts.append(1000 * (time.perf_counter() - t0))
            model.mtp_partial_rollback(c, 0, rows - 1); pos += 1
        print(f"  {label:<28} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)
