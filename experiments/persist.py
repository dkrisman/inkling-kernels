"""One persistent Metal kernel per sliding layer visit of Inkling 2 Mini (decode/verify rows).

fastpath.py runs a sliding visit as 6-10 dependent kernels. Every kernel boundary costs
~7-10 us of GPU ramp-up and drain (skeleton_bench.py), more than most of the kernels' own
work. Here each visit is ONE launch of NTG co-resident threadgroups that walks the same
phases, separated by grid-wide barriers (device atomic counter, ~1.3 us each;
skeleton_persistent.py). Data passed between phases lives in a per-visit scratch buffer
accessed through ``coherent(device)`` pointers: plain or volatile device loads see stale
data across threadgroups even after the barrier's fences (tested), coherent ones do not.

Phases of a visit without loop messages (5 barriers):
  P1  mix + attn_norm (once per threadgroup) -> in_proj qmv rows            -> Y
  P2  per (kv head, key split): convs, clips, rel bias, attention          -> PART, K/V in place
  P3  split combine + sink + gate (once per threadgroup) -> o_proj + conv + residual -> RES
  P4  MLP mix + mlp_norm (once per threadgroup, kept for P5) -> router logits -> LOGITS
  P5  top-k (once per threadgroup, kept for P6) -> expert w13 + SwiGLU      -> ACT
  P6  expert w2 + weighted sum + MLP conv + residual                       -> h
With loop messages, P1 becomes MD (mix + controller down) | MU (up) | PRE3 and P4 becomes
MD | MU | norm + router logits (9 barriers).

All threadgroups spin at each barrier, so NTG must not exceed what the GPU keeps resident
for this kernel; the spin is capped and sets an error flag instead of hanging (checked by
``probe`` at install).

EXPERIMENTAL, do not enable in a server: under oMLX's MTP path the default 320
threadgroups are not all co-resident, every barrier hits the spin cap and the visit then
continues on stale data (wrong tokens, ~2 tok/s). PS_NTG=160 avoids it but loses the gain
over fastpath. See NOTES.md, "Big kernels per layer visit".
"""

from __future__ import annotations

import os

import mlx.core as mx

import fastpath as F
import moe

# co-resident threadgroups: 5 per core (400) is the measured limit for these kernels on the
# 80-core M5 Ultra (480 no longer fits: a visit takes ~9 ms); 4 per core leaves headroom
NTG = int(os.environ.get("PS_NTG", "0"))      # 0: from the shared-memory footprint (_ntg)
_CORES = 80
_TG_FIXED = 1600       # bytes of threadgroup arrays besides smem (reductions, LUTs, routing)
_CORE_BUDGET = int(os.environ.get("PS_CORE_KB", "96")) * 1024


def _ntg(smem):
    """Threadgroups per launch: all must be co-resident. Measured on M5 Ultra: 5 x ~20 KB per
    core fit, 4 x ~29 KB and 6 x ~20 KB do not; 96 KB per core with at most 4 per core keeps
    a margin."""
    if NTG:
        return NTG
    per_core = max(1, min(4, _CORE_BUDGET // (smem + _TG_FIXED)))
    return _CORES * per_core
TG = 256
MAX_ROWS = F.MAX_ROWS
HMAX = 2304          # packed conv-state row width (= hidden size)
SPIN_CAP = 1 << 22
STOP = int(os.environ.get("PS_STOP", "99"))   # profiling: phases to run

# ---------------------------------------------------------------------------------------
# per-layer constant blob


def _blob(entries):
    parts, offs, pos = [], {}, 0
    for name, arr in entries:
        b = arr.reshape(-1)
        b = b if b.dtype == mx.uint8 else b.view(mx.uint8)
        pad = (-pos) % 16
        if pad:
            parts.append(mx.zeros((pad,), dtype=mx.uint8))
            pos += pad
        offs[name] = pos
        parts.append(b)
        pos += b.size
    return mx.concatenate(parts), offs


def _exact(a, dtype):
    b = a.astype(dtype)
    if not mx.array_equal(b.astype(mx.float32), a.astype(mx.float32)).item():
        raise ValueError("not exactly representable")
    return b


def _consts(layer, P):
    a = layer.attn
    ex = layer.mlp.experts
    conv = a._sconv_scale if a.sliding else a._dconv_scale
    alpha = float(a.log_alpha)
    floor = float(a.log_floor) if a.log_floor is not None else 1.0
    return mx.array([P.c_mix.item(), a._qk_clip.item(), a._r_clip.item(), conv, a.scale,
                     layer._conv_scale, float(layer.mlp.route_scale), ex._gcap.item(), ex._ucap.item(),
                     alpha, floor, 0, 0, 0, 0, 0], dtype=mx.float32)


def _layer_blob(layer, P):
    a = layer.attn
    ex = layer.mlp.experts
    gs = lambda p: (p.global_scale.astype(mx.float32) if p.mode == "nvfp4"
                    else mx.zeros((ex.w13.weight.shape[0],), dtype=mx.float32))
    consts = _consts(layer, P)
    entries = [
        ("C", consts),
        ("ATTNQ", P.attn_query.reshape(-1)),
        ("MLPQ", P.mlp_query.reshape(-1)),
        ("ATTNNORM", _exact(layer.attn_norm.weight, mx.bfloat16)),
        ("MLPNORM", _exact(layer.mlp_norm.weight, mx.bfloat16)),
        ("KCONV", _exact(a.k_conv, mx.bfloat16)),
        ("VCONV", _exact(a.v_conv, mx.bfloat16)),
        ("QSCALE", _exact(a.q_scale, mx.bfloat16)),
        ("RSCALE", _exact(a.r_scale, mx.bfloat16)),
        ("RELP", _exact(a.rel_proj, mx.bfloat16)),
        ("ATTNCONV", _exact(layer.attn_conv, mx.bfloat16)),
        ("MLPCONV", _exact(layer.mlp_conv, mx.bfloat16)),
        ("ROUTER", P.router),
        ("RBIAS", P.router_bias),
        ("GS13", gs(ex.w13)),
        ("GS2", gs(ex.w2)),
    ]
    if P.looped:
        entries += [("DOWN", P.down_t), ("GF", P.gain_forget)]
    blob, offs = _blob(entries)
    mx.eval(blob)
    return blob, offs


# ---------------------------------------------------------------------------------------
# MSL

_HDR = """
template <int MODE, int IN, typename XP, typename SP, typename BP>
inline float pdot(XP x, const device uint32_t* w, const device uint8_t* s8, SP sb, BP bb, uint lane,
                  threadgroup const float* lut2, threadgroup const float* lut8) {
    // as moe.row_dot<MODE, IN, T, 1> (LUT decode), for any activation address space
    float acc = 0.0f;
    for (uint v = lane; v < IN / 8; v += 32) {
        uint32_t wv = w[v];
        if (MODE == 0) {
            float a = 0.0f;
            for (int j = 0; j < 8; ++j) a += float(x[v * 8 + j]) * lut2[(wv >> (4 * j)) & 0xF];
            acc += a * lut8[s8[v / 2]];
        } else {
            float a = 0.0f, s = 0.0f;
            for (int j = 0; j < 8; ++j) { float xv = float(x[v * 8 + j]); a += xv * float((wv >> (4 * j)) & 0xF); s += xv; }
            uint g = v / 8;
            acc += float(sb[g]) * a + float(bb[g]) * s;
        }
    }
    return simd_sum(acc);
}
""" + F._HDR + moe._HEADER.split("// dot of 8 activations")[0]   # E4M3 / E2M1 tables

_DONE = """
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        uint done = atomic_fetch_add_explicit(cnt + 2, 1u, memory_order_relaxed);
        if (done == NTG - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(cnt + 2, 0u, memory_order_relaxed);
        }
    }
"""

_GRID_SYNC = """
    threadgroup_barrier(mem_flags::mem_device);
    ++phase;
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
        uint target = phase * NTG;
        uint spins = 0;
        while (atomic_load_explicit(cnt, memory_order_relaxed) < target) {
            if (++spins > SPIN_CAP) { atomic_store_explicit(cnt + 3, 1u, memory_order_relaxed); break; }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (phase >= STOP) {   // profiling: end the launch after this many phases
""" + _DONE + """
        return;
    }
"""


def _offsets_code(offs, sc):
    lines = [f"    constexpr uint O_{k} = {v};" for k, v in offs.items()]
    lines += [f"    constexpr uint S_{k} = {v};" for k, v in sc.items()]
    return "\n".join(lines)


def _scratch_layout(P):
    L = MAX_ROWS
    nsp = P.nsp
    sizes = [
        ("Y", L * P.nrows * 2),
        ("PART", L * P.hq * nsp * (P.d + 2) * 4),
        ("RES", L * HMAX * 4),
        ("LOGITS", L * 128 * 4),
        ("ACT", L * P.top_k * P.inter * 2),
        ("X", 3 * L * HMAX * 4),       # mixed input (MD) / controller outputs (MU)
        ("X3", 3 * L * HMAX * 4),
        ("LOW", 3 * L * 64 * 4),
        ("CNT", 64),
    ]
    offs, pos = {}, 0
    for name, size in sizes:
        pos += (-pos) % 256
        offs[name] = pos
        pos += size
    return offs, pos


def _mix_hn(nb):
    """MLP mix whose last block (index nb-1) is h_n = unit_rms(h) held in registers ``hnv``."""
    code = F._mix_code(nb)
    i = nb - 1
    old = f"        float v{i}[NPT]; for (uint k = 0; k < NPT; ++k) v{i}[k] = b{i}[(size_t)l * H + tid + k * TG];"
    assert old in code
    new = (f"        float v{i}[NPT];\n"
           f"        {{ float ss = 0.0f; for (uint k = 0; k < NPT; ++k) {{ float t = float(h[(size_t)l * H + tid + k * TG]); v{i}[k] = t; ss += t * t; }}\n"
           f"          float inv = metal::precise::rsqrt(fp_tg_sum(ss, red1, lane, sg, NSG) / H + 1e-6f);\n"
           f"          for (uint k = 0; k < NPT; ++k) v{i}[k] *= inv; }}")
    return code.replace(old, new)


def _source(nb_attn, nb_mlp, looped, offs, sc, full=False):
    mix_a = F._mix_code(nb_attn)
    mix_m = _mix_hn(nb_mlp) if nb_mlp > nb_attn else F._mix_code(nb_mlp)
    blk = lambda nb: "\n".join(f"    const device float* b{i} = B{i};" for i in range(min(nb, nb_attn)))
    src = f"""
    constexpr uint NSG = TG / 32;
    constexpr uint RPS = 4;
    constexpr uint NPT = H / TG;
    constexpr uint G = HQ / HKV;
    constexpr uint LG = L * G;
    constexpr uint PS = D + 2;
{_offsets_code(offs, sc)}
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    const device uchar* SM = (const device uchar*)sm;
    const device float* C = (const device float*)(SM + O_C);
    coherent(device) device uchar* SC = (coherent(device) device uchar*)scratch;
    device atomic_uint* cnt = (device atomic_uint*)(scratch + S_CNT);
    coherent(device) device bfloat* YC = (coherent(device) device bfloat*)(SC + S_Y);
    coherent(device) device float* PART = (coherent(device) device float*)(SC + S_PART);
    coherent(device) device float* RES = (coherent(device) device float*)(SC + S_RES);
    coherent(device) device float* LOGITS = (coherent(device) device float*)(SC + S_LOGITS);
    coherent(device) device bfloat* ACT = (coherent(device) device bfloat*)(SC + S_ACT);
    coherent(device) device float* XC = (coherent(device) device float*)(SC + S_X);
    coherent(device) device float* X3 = (coherent(device) device float*)(SC + S_X3);
    coherent(device) device float* LOW = (coherent(device) device float*)(SC + S_LOW);
    const int n = params[0];
    const int CAP = params[1];
    uint phase = 0;
    const float mscale = C[0];

    threadgroup float red1[NSG];
    threadgroup float mred[6][NSG];
    threadgroup float lut2[16];
    threadgroup float lut8[256];
    threadgroup uint t_inds[L][K];
    threadgroup float t_w[L][K];
    threadgroup uchar smem[SMEM];
    for (uint j = tid; j < 256; j += TG) lut8[j] = E4M3[j];
    if (tid < 16) lut2[tid] = E2M1[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    # ---------------- attention input stage
    if full:
        src += _full_input_stage(nb_attn, looped, blk(nb_attn), mix_a)
    elif not looped:
        src += f"""
    // ===== P1: mix + attn_norm once per threadgroup, then in_proj rows
    {{
{blk(nb_attn)}
        const device float* query = (const device float*)(SM + O_ATTNQ);
        const device bfloat* nw = (const device bfloat*)(SM + O_ATTNNORM);
        threadgroup bfloat (*xs)[H] = (threadgroup bfloat (*)[H])smem;
        for (uint l = 0; l < L; ++l) {{
{F._partial_code("h", "")}
            if (BOUNDARY && tg == 0) for (uint k = 0; k < NPT; ++k) hn[(size_t)l * H + tid + k * TG] = pv[k];
            float xv[NPT];
{mix_a}
            float s2 = 0.0f;
            for (uint k = 0; k < NPT; ++k) s2 += xv[k] * xv[k];
            float inv2 = metal::precise::rsqrt(fp_tg_sum(s2, red1, lane, sg, NSG) / H + 1e-6f);
            for (uint k = 0; k < NPT; ++k) {{
                uint i = tid + k * TG;
                xs[l][i] = bfloat((xv[k] * inv2) * float(nw[i]));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint IN = H;
        constexpr uint NROWS = NR1;
        const device uint32_t* w = inw;
        const device bfloat* ws = ins;
        const device bfloat* wb = inb;
        for (uint vt = tg; vt < (NROWS + 31) / 32; vt += NTG) {{
            uint row_base = vt * 32;
{F._QMV8.replace("QMV_STORE", "if (lane == 0 && row < NROWS) YC[(size_t)l * NROWS + row] = bfloat(v);")}
        }}
    }}
{_GRID_SYNC}
"""
    else:
        src += f"""
    // ===== P1m: mix once per threadgroup (shared by the q/k/v controllers) + controller down
    {{
{blk(nb_attn)}
        const device float* query = (const device float*)(SM + O_ATTNQ);
        const device bfloat* down_t = (const device bfloat*)(SM + O_DOWN);
        threadgroup bfloat (*zx)[H] = (threadgroup bfloat (*)[H])smem;     // [4][H]: x, m_q, m_k, m_v
        for (uint l = 0; l < L; ++l) {{
{F._partial_code("h", "")}
            if (BOUNDARY && tg == 0) for (uint k = 0; k < NPT; ++k) hn[(size_t)l * H + tid + k * TG] = pv[k];
            float xv[NPT];
{mix_a}
            if (tg == 0) for (uint k = 0; k < NPT; ++k) XC[(size_t)l * H + tid + k * TG] = xv[k];
            float sx = 0.0f;
            for (uint k = 0; k < NPT; ++k) sx += xv[k] * xv[k];
            float ix = metal::precise::rsqrt(fp_tg_sum(sx, red1, lane, sg, NSG) / H + 1e-6f);
            for (uint k = 0; k < NPT; ++k) zx[0][tid + k * TG] = bfloat(xv[k] * ix);
            for (uint nn = 0; nn < 3; ++nn) {{
                const device float* mr = msgs + ((size_t)l * QM + MQ0 + nn) * H;
                float mv[NPT];
                float sm2 = 0.0f;
                for (uint k = 0; k < NPT; ++k) {{ mv[k] = mr[tid + k * TG]; sm2 += mv[k] * mv[k]; }}
                float im = metal::precise::rsqrt(fp_tg_sum(sm2, red1, lane, sg, NSG) / H + 1e-6f);
                for (uint k = 0; k < NPT; ++k) zx[1 + nn][tid + k * TG] = bfloat(mv[k] * im);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint u = tg * NSG + sg; u < 3 * RK; u += NTG * NSG) {{
                uint nn = u / RK, j = u % RK;
                const device bfloat* w0 = down_t + (((size_t)nn * RK + j) * 2) * H;
                const device bfloat* w1 = w0 + H;
                float acc = 0.0f;
                for (uint i = lane * 4; i < H; i += 128) {{
                    float4 a0 = float4(*(const device bfloat4*)(w0 + i));
                    float4 a1 = float4(*(const device bfloat4*)(w1 + i));
                    float4 x4 = float4(zx[0][i], zx[0][i + 1], zx[0][i + 2], zx[0][i + 3]);
                    float4 m4 = float4(zx[1 + nn][i], zx[1 + nn][i + 1], zx[1 + nn][i + 2], zx[1 + nn][i + 3]);
                    acc += dot(x4, a0) + dot(m4, a1);
                }}
                acc = simd_sum(acc);
                if (lane == 0) LOW[((size_t)nn * L + l) * RK + j] = float(bfloat(acc));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
{_GRID_SYNC}
    // ===== P2m: controller up + gated mix -> X3[3][L][H]
    {{
        const device bfloat* gfw = (const device bfloat*)(SM + O_GF);
        threadgroup float (*lw)[RK] = (threadgroup float (*)[RK])smem;     // [3*L][RK]
        for (uint t = tid; t < 3 * L * RK; t += TG) lw[t / RK][t % RK] = LOW[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint gid = tg * TG + tid; gid < 3 * L * H; gid += NTG * TG) {{
            uint nl = gid / H, c = gid % H;
            uint nn = nl / L, l = nl % L;
            const device bfloat* gf = gfw + (size_t)nn * RK * 2 * H;
            float g = 0.0f, f = 0.0f;
            for (uint k = 0; k < RK; ++k) {{
                float lv = lw[nl][k];
                g += lv * float(gf[(size_t)k * 2 * H + c]);
                f += lv * float(gf[(size_t)k * 2 * H + H + c]);
            }}
            float xv = XC[(size_t)l * H + c];
            float mv = msgs[((size_t)l * QM + MQ0 + nn) * H + c];
            X3[(size_t)nl * H + c] = (1.0f - metal::precise::tanh(f)) * xv + metal::precise::tanh(g) * mv;
        }}
    }}
{_GRID_SYNC}
    // ===== P3m: attn_norm of the segment's input, in_proj rows
    {{
        const device bfloat* nw = (const device bfloat*)(SM + O_ATTNNORM);
        threadgroup bfloat (*xs)[H] = (threadgroup bfloat (*)[H])smem;
        constexpr uint IN = H;
        constexpr uint NROWS = NR1;
        const device uint32_t* w = inw;
        const device bfloat* ws = ins;
        const device bfloat* wb = inb;
        int have = -1;
        for (uint vt = tg; vt < (NROWS + 31) / 32; vt += NTG) {{
            uint row_base = vt * 32;
            int seg = (row_base >= C0 && row_base < C1) ? 1 : ((row_base >= C1 && row_base < C2) ? 2 : 0);
            if (seg != have) {{
                for (uint l = 0; l < L; ++l) {{
                    coherent(device) device float* xr = X3 + ((size_t)seg * L + l) * H;
                    float xv[NPT];
                    float ss = 0.0f;
                    for (uint k = 0; k < NPT; ++k) {{ xv[k] = xr[tid + k * TG]; ss += xv[k] * xv[k]; }}
                    float inv = metal::precise::rsqrt(fp_tg_sum(ss, red1, lane, sg, NSG) / H + 1e-6f);
                    for (uint k = 0; k < NPT; ++k) xs[l][tid + k * TG] = bfloat((xv[k] * inv) * float(nw[tid + k * TG]));
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                have = seg;
            }}
{F._QMV8.replace("QMV_STORE", "if (lane == 0 && row < NROWS) YC[(size_t)l * NROWS + row] = bfloat(v);")}
        }}
    }}
{_GRID_SYNC}
"""
    # ---------------- attention
    if full:
        src += _FULL_ATTN + _GRID_SYNC
    else:
        src += _SLIDING_ATTN + _GRID_SYNC
    src += """
    // ===== P3: split combine + sink + gate (once per active threadgroup), o_proj + conv + residual
    {
        constexpr uint IN = HQ * D;
        constexpr uint NROWS = H;
        const device uint32_t* w = ow;
        const device bfloat* ws = os_;
        const device bfloat* wb = ob;
        const device bfloat* conv_w = (const device bfloat*)(SM + O_ATTNCONV);
        threadgroup bfloat (*xs)[IN] = (threadgroup bfloat (*)[IN])smem;
        threadgroup float (*wsp)[NSP + 1] = (threadgroup float (*)[NSP + 1])(smem + L * IN * 2);
        for (uint vt = tg; vt < H / 32; vt += NTG) {
            if (vt == tg) {
                for (uint u = tid; u < L * HQ; u += TG) {
                    uint l = u / HQ, h = u % HQ;
                    coherent(device) device float* pp = PART + (size_t)u * NSP * PS;
                    float sk = float(YC[(size_t)l * NR1 + C4 + h]);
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
                        coherent(device) device float* pp = PART + (size_t)u * NSP * PS + 2 + dd;
                        float A = 0.0f;
                        for (uint p = 0; p < NSP; ++p) A += pp[p * PS] * wsp[u][p];
                        float ob_ = float(bfloat(A * wsp[u][NSP]));
                        float gv = float(YC[(size_t)l * NR1 + C3 + i]);
                        float sgm = 1.0f / (1.0f + metal::precise::exp(-gv));
                        xs[l][i] = bfloat(ob_ * sgm);
                    }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint row_base = vt * 32;
            float ov[RPS][L];
""" + F._QMV8.replace("QMV_STORE", "ov[j][l] = float(bfloat(v));") + """
            if (lane == 0) {
                for (uint j = 0; j < RPS; ++j) {
                    uint ch = row_base + sg * RPS + j;
                    float win[KC - 1 + L];
                    for (int t = 0; t < KC - 1; ++t) win[t] = st[(2 * 3 + t) * HMAX + ch];
                    for (uint l = 0; l < L; ++l) win[KC - 1 + l] = ov[j][l];
                    for (int t = 0; t < KC - 1; ++t) st_out[(2 * 3 + t) * HMAX + ch] = win[L + t];
                    if (HAS_XP) for (uint t = 0; t < KC - 1 + L; ++t) xp[(2 * (KC - 1 + L) + t) * HMAX + ch] = win[t];
                    const device bfloat* cw = conv_w + ch * KC;
                    for (uint l = 0; l < L; ++l) {
                        float a = float(cw[0]) * win[l];
                        for (int t = 1; t < KC; ++t) {
                            const float tap = float(cw[t]);
                            const float term = tap * win[l + t];
                            a = a + term;
                        }
                        const float conv = float(bfloat(a));
                        const float res = conv + win[KC - 1 + l];
                        const float oo = res * C[5];
                        float v = float(bfloat(oo));
                        if (!BOUNDARY) v = float(h[(size_t)l * H + ch]) + v;
                        RES[(size_t)l * H + ch] = v;
                    }
                }
            }
        }
    }
""" + _GRID_SYNC
    # ---------------- MLP input stage
    if not looped:
        src += f"""
    // ===== P4: MLP mix + mlp_norm once per threadgroup (kept in smem for P5), router logits
    threadgroup bfloat (*xn)[H] = (threadgroup bfloat (*)[H])smem;
    {{
{blk(nb_mlp)}
        const device float* query = (const device float*)(SM + O_MLPQ);
        const device bfloat* nw = (const device bfloat*)(SM + O_MLPNORM);
        for (uint l = 0; l < L; ++l) {{
{F._partial_code("RES", "")}
            float xv[NPT];
{mix_m}
            float s2 = 0.0f;
            for (uint k = 0; k < NPT; ++k) s2 += xv[k] * xv[k];
            float inv2 = metal::precise::rsqrt(fp_tg_sum(s2, red1, lane, sg, NSG) / H + 1e-6f);
            for (uint k = 0; k < NPT; ++k) {{
                uint i = tid + k * TG;
                xn[l][i] = bfloat((xv[k] * inv2) * float(nw[i]));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    else:
        src += f"""
    // ===== P4m: MLP mix once per threadgroup + MLP controller down
    {{
{blk(nb_mlp)}
        const device float* query = (const device float*)(SM + O_MLPQ);
        const device bfloat* down_t = (const device bfloat*)(SM + O_DOWN) + (size_t)3 * RK * 2 * H;
        threadgroup bfloat (*zx)[H] = (threadgroup bfloat (*)[H])smem;     // [2][H]: x, m
        for (uint l = 0; l < L; ++l) {{
{F._partial_code("RES", "")}
            float xv[NPT];
{mix_m}
            if (tg == 0) for (uint k = 0; k < NPT; ++k) XC[(size_t)l * H + tid + k * TG] = xv[k];
            const device float* mr = msgs + ((size_t)l * QM + MQ0 + 3) * H;
            float sx = 0.0f, sm2 = 0.0f;
            float mv[NPT];
            for (uint k = 0; k < NPT; ++k) {{ mv[k] = mr[tid + k * TG]; sx += xv[k] * xv[k]; sm2 += mv[k] * mv[k]; }}
            float ix = metal::precise::rsqrt(fp_tg_sum(sx, red1, lane, sg, NSG) / H + 1e-6f);
            float im = metal::precise::rsqrt(fp_tg_sum(sm2, red1, lane, sg, NSG) / H + 1e-6f);
            for (uint k = 0; k < NPT; ++k) {{
                zx[0][tid + k * TG] = bfloat(xv[k] * ix);
                zx[1][tid + k * TG] = bfloat(mv[k] * im);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = tg * NSG + sg; j < RK; j += NTG * NSG) {{
                const device bfloat* w0 = down_t + ((size_t)j * 2) * H;
                const device bfloat* w1 = w0 + H;
                float acc = 0.0f;
                for (uint i = lane * 4; i < H; i += 128) {{
                    float4 a0 = float4(*(const device bfloat4*)(w0 + i));
                    float4 a1 = float4(*(const device bfloat4*)(w1 + i));
                    float4 x4 = float4(zx[0][i], zx[0][i + 1], zx[0][i + 2], zx[0][i + 3]);
                    float4 m4 = float4(zx[1][i], zx[1][i + 1], zx[1][i + 2], zx[1][i + 3]);
                    acc += dot(x4, a0) + dot(m4, a1);
                }}
                acc = simd_sum(acc);
                if (lane == 0) LOW[(size_t)l * RK + j] = float(bfloat(acc));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
{_GRID_SYNC}
    // ===== P5m: MLP controller up -> X3[0][L][H]
    {{
        const device bfloat* gf = (const device bfloat*)(SM + O_GF) + (size_t)3 * RK * 2 * H;
        threadgroup float (*lw)[RK] = (threadgroup float (*)[RK])smem;
        for (uint t = tid; t < L * RK; t += TG) lw[t / RK][t % RK] = LOW[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint gid = tg * TG + tid; gid < L * H; gid += NTG * TG) {{
            uint l = gid / H, c = gid % H;
            float g = 0.0f, f = 0.0f;
            for (uint k = 0; k < RK; ++k) {{
                float lv = lw[l][k];
                g += lv * float(gf[(size_t)k * 2 * H + c]);
                f += lv * float(gf[(size_t)k * 2 * H + H + c]);
            }}
            float xv = XC[(size_t)l * H + c];
            float mv = msgs[((size_t)l * QM + MQ0 + 3) * H + c];
            X3[(size_t)l * H + c] = (1.0f - metal::precise::tanh(f)) * xv + metal::precise::tanh(g) * mv;
        }}
    }}
{_GRID_SYNC}
    // ===== P6m: mlp_norm once per threadgroup (kept for K1), router logits
    threadgroup bfloat (*xn)[H] = (threadgroup bfloat (*)[H])smem;
    {{
        const device bfloat* nw = (const device bfloat*)(SM + O_MLPNORM);
        for (uint l = 0; l < L; ++l) {{
            coherent(device) device float* yr = X3 + (size_t)l * H;
            float xv[NPT];
            float ss = 0.0f;
            for (uint k = 0; k < NPT; ++k) {{ xv[k] = yr[tid + k * TG]; ss += xv[k] * xv[k]; }}
            float inv = metal::precise::rsqrt(fp_tg_sum(ss, red1, lane, sg, NSG) / H + 1e-6f);
            for (uint k = 0; k < NPT; ++k) xn[l][tid + k * TG] = bfloat((xv[k] * inv) * float(nw[tid + k * TG]));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
"""
    src += """
        const device bfloat* rw = (const device bfloat*)(SM + O_ROUTER);
        for (uint e = tg + sg * NTG; e < E; e += NTG * NSG) {
            const device bfloat* wr = rw + (size_t)e * H;
            for (uint l = 0; l < L; ++l) {
                float acc = 0.0f;
                for (uint i = lane * 4; i < H; i += 128) {
                    bfloat4 wv = *(const device bfloat4*)(wr + i);
                    acc += float(xn[l][i]) * float(wv.x) + float(xn[l][i + 1]) * float(wv.y)
                         + float(xn[l][i + 2]) * float(wv.z) + float(xn[l][i + 3]) * float(wv.w);
                }
                acc = simd_sum(acc);
                if (lane == 0) LOGITS[(size_t)l * E + e] = acc;
            }
        }
    }
""" + _GRID_SYNC + """
    // ===== P5: top-k once per threadgroup (kept for P6), expert w13 + softcapped SwiGLU
    {
        const device float* rbias = (const device float*)(SM + O_RBIAS);
        const device float* gs13 = (const device float*)(SM + O_GS13);
        if (sg == 0) {
            for (uint r = 0; r < L; ++r) {
                constexpr uint PER = E / 32;
                float sc[PER];
                float key[PER];
                for (uint j = 0; j < PER; ++j) {
                    uint ee = lane + 32 * j;
                    float s = 1.0f / (1.0f + metal::exp(-LOGITS[r * E + ee]));
                    sc[j] = s;
                    key[j] = s + rbias[ee];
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
                    float norm = C[6] / (total + 1e-20f);
                    for (uint k = 0; k < K; ++k) { t_inds[r][k] = min(chosen[k], uint(E - 1)); t_w[r][k] = picked[k] * norm; }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gcap = C[7], ucap = C[8];
        for (uint u = tg * NSG + sg; u < L * K * I; u += NTG * NSG) {
            uint i = u % I;
            uint rk = u / I;
            uint r = rk / K;
            uint e = t_inds[r][rk % K];
            threadgroup const bfloat* xr = xn[r];
            size_t rg = (size_t)e * 2 * I + 2 * i;
            float g = pdot<MODE1, H>(xr, e1w + rg * (H / 8), e1s8 + rg * (H / 16), e1sb + rg * (H / 64),
                                      e1bb + rg * (H / 64), lane, lut2, lut8);
            float uu = pdot<MODE1, H>(xr, e1w + (rg + 1) * (H / 8), e1s8 + (rg + 1) * (H / 16),
                                       e1sb + (rg + 1) * (H / 64), e1bb + (rg + 1) * (H / 64), lane, lut2, lut8);
            if (lane == 0) {
                float gb = float(bfloat(g)), ub = float(bfloat(uu));
                if (MODE1 == 0) {
                    float s = float(bfloat(gs13[e] * (1.0f / 2688.0f)));
                    gb = float(bfloat(gb * s)); ub = float(bfloat(ub * s));
                }
                float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
                float o = metal::precise::tanh(gb / gcap) * gcap * sig * (metal::precise::tanh(ub / ucap) * ucap);
                ACT[(size_t)rk * I + i] = bfloat(o);
            }
        }
    }
""" + _GRID_SYNC + """
    // ===== P6: expert w2 + weighted sum + MLP conv + residual
    //   the routed activations of each row are staged in threadgroup memory once (a coherent
    //   load per element per threadgroup instead of one per simdgroup)
    {
        const device float* gs2 = (const device float*)(SM + O_GS2);
        const device bfloat* conv_w = (const device bfloat*)(SM + O_MLPCONV);
        threadgroup bfloat (*as)[I] = (threadgroup bfloat (*)[I])smem;    // [K][I]
        constexpr uint OPS = (H + NTG * NSG - 1) / (NTG * NSG);            // outputs per simdgroup
        float tot[OPS][L];
        for (uint r = 0; r < L; ++r) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t = tid; t < K * I; t += TG) as[t / I][t % I] = ACT[(size_t)r * K * I + t];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = 0; q < OPS; ++q) {
                uint o = tg * NSG + sg + q * NTG * NSG;
                float total = 0.0f;
                if (o < H) {
                    for (uint k = 0; k < K; ++k) {
                        uint e = t_inds[r][k];
                        size_t row = (size_t)e * H + o;
                        float z = pdot<MODE2, I>((threadgroup const bfloat*)as[k], e2w + row * (I / 8),
                                                 e2s8 + row * (I / 16), e2sb + row * (I / 64), e2bb + row * (I / 64),
                                                 lane, lut2, lut8);
                        float coef = t_w[r][k];
                        if (MODE2 == 0) coef *= gs2[e] * (1.0f / 2688.0f);
                        total += float(bfloat(z)) * coef;
                    }
                }
                tot[q][r] = total;
            }
        }
        for (uint q = 0; q < OPS; ++q) {
            uint o = tg * NSG + sg + q * NTG * NSG;
            if (lane != 0 || o >= H) continue;
            float win[KC - 1 + L];
            for (int t = 0; t < KC - 1; ++t) win[t] = st[(3 * 3 + t) * HMAX + o];
            for (uint r = 0; r < L; ++r) win[KC - 1 + r] = float(bfloat(tot[q][r]));
            for (int t = 0; t < KC - 1; ++t) st_out[(3 * 3 + t) * HMAX + o] = win[L + t];
            if (HAS_XP) for (uint t = 0; t < KC - 1 + L; ++t) xp[(3 * (KC - 1 + L) + t) * HMAX + o] = win[t];
            const device bfloat* cw = conv_w + o * KC;
            for (uint r = 0; r < L; ++r) {
                float a = float(cw[0]) * win[r];
                for (int t = 1; t < KC; ++t) {
                    const float tap = float(cw[t]);
                    const float term = tap * win[r + t];
                    a = a + term;
                }
                const float conv = float(bfloat(a));
                const float res = conv + win[KC - 1 + r];
                const float oo = res * C[5];
                float v = float(bfloat(oo));
                v = RES[(size_t)r * H + o] + v;
                hout[(size_t)r * H + o] = bfloat(v);
            }
        }
    }
    // the last threadgroup out resets the barrier counter for the next launch
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        uint done = atomic_fetch_add_explicit(cnt + 2, 1u, memory_order_relaxed);
        if (done == NTG - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(cnt + 2, 0u, memory_order_relaxed);
        }
    }
"""
    return src


_SLIDING_ATTN = """
    // ===== P2: attention per (kv head, key split)
    {
        const device bfloat* kconv = (const device bfloat*)(SM + O_KCONV);
        const device bfloat* vconv = (const device bfloat*)(SM + O_VCONV);
        const device bfloat* qscale = (const device bfloat*)(SM + O_QSCALE);
        const device bfloat* rscale = (const device bfloat*)(SM + O_RSCALE);
        const device bfloat* relp = (const device bfloat*)(SM + O_RELP);
        const float qk_clip = C[1], r_clip = C[2], cscale = C[3], ascale = C[4];
        threadgroup uchar* p0 = smem;
        threadgroup float (*knew)[D] = (threadgroup float (*)[D])p0;                 p0 += L * D * 4;
        threadgroup float (*vnew)[D] = (threadgroup float (*)[D])p0;                 p0 += L * D * 4;
        threadgroup float (*qs)[D] = (threadgroup float (*)[D])p0;                   p0 += LG * D * 4;
        threadgroup float (*rr)[DR] = (threadgroup float (*)[DR])p0;                 p0 += LG * DR * 4;
        threadgroup float (*relb)[CH] = (threadgroup float (*)[CH])p0;               p0 += LG * CH * 4;
        threadgroup float* tm = (threadgroup float*)p0;                              p0 += NSG * 4;
        threadgroup float* tl = (threadgroup float*)p0;                              p0 += NSG * 4;
        threadgroup float4 (*ta)[32] = (threadgroup float4 (*)[32])p0;
        const device float* kst = st;
        const device float* vst = st + 3 * HMAX;
        for (uint vt = tg; vt < HKV * NSP; vt += NTG) {
            uint g = vt / NSP;
            uint sp = vt % NSP;
            const int base = max(0, n + 1 - WIN);
            const int s0 = base + int(sp) * CH;
            const int s1 = min(s0 + CH, n + int(L));
            if (tid < 2 * D) {
                int seg = tid / D;
                uint c = tid % D;
                uint ch = g * D + c;
                const device bfloat* cw = (seg == 0 ? kconv : vconv) + ch * KC;
                const device float* stp = (seg == 0 ? kst : vst);
                uint yrow = (seg == 0 ? C0 : C1) + ch;
                float win[KC - 1 + L];
                for (int j = 0; j < KC - 1; ++j) win[j] = stp[j * HMAX + ch];
                for (uint l = 0; l < L; ++l) win[KC - 1 + l] = float(YC[(size_t)l * NR1 + yrow]);
                if (sp == 0) {
                    for (int j = 0; j < KC - 1; ++j) st_out[(seg * 3 + j) * HMAX + ch] = win[L + j];
                    if (HAS_XP) for (uint t = 0; t < KC - 1 + L; ++t) xp[(seg * (KC - 1 + L) + t) * HMAX + ch] = win[t];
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
            for (uint idx = tid; idx < LG * D; idx += TG) {
                uint l = idx / (G * D), j = (idx / D) % G, i = idx % D, h = g * G + j;
                qs[l * G + j][i] = float(YC[(size_t)l * NR1 + h * D + i]) * float(qscale[h * D + i]);
            }
            for (uint idx = tid; idx < LG * DR; idx += TG) {
                uint l = idx / (G * DR), j = (idx / DR) % G, i = idx % DR, h = g * G + j;
                rr[l * G + j][i] = float(YC[(size_t)l * NR1 + C2 + h * DR + i]) * float(rscale[h * DR + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
            if (sp == 0) {
                device bfloat* kb = (device bfloat*)kbuf;
                device bfloat* vb = (device bfloat*)vbuf;
                for (uint idx = tid; idx < L * D; idx += TG) {
                    uint l = idx / D, i = idx % D;
                    size_t o = ((size_t)g * CAP + n + l) * D + i;
                    kb[o] = bfloat(knew[l][i]);
                    vb[o] = bfloat(vnew[l][i]);
                }
            }
            for (uint idx = tid; idx < LG * CH; idx += TG) {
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
                    uint l = u / G, h = g * G + (u % G);
                    coherent(device) device float* o = PART + (((size_t)l * HQ + h) * NSP + sp) * PS;
                    if (lane == 0) { o[0] = M; o[1] = Ls; }
                    for (uint c = 0; c < 4; ++c) o[2 + 4 * lane + c] = A[c];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
"""


def _qmv_seg(store_stride="NR1"):
    """_QMV8 over rows [row_base, RE) of a merged projection, BF16 out at YC[l * NR1 + row]."""
    return (F._QMV8.replace("if (row >= NROWS) break;", "if (row >= RE) break;")
            .replace("QMV_STORE", f"if (lane == 0 && row < RE) YC[(size_t)l * {store_stride} + row] = bfloat(v);"))


def _full_input_stage(nb, looped, blk_code, mix_a):
    """Full-attention visit: three mixes (q/k/v queries) and input norms; q|k|v projections
    merged into one 8-bit matrix whose 32-row units never straddle a segment."""
    seg_head = """
        constexpr uint IN = H;
        const device uint32_t* w = inw;
        const device bfloat* ws = ins;
        const device bfloat* wb = inb;
        constexpr uint NVQ = (QR + 31) / 32, NVK = (KR + 31) / 32;
        threadgroup bfloat (*xs)[H] = (threadgroup bfloat (*)[H])smem;
        int have = -1;
        for (uint vt = tg; vt < NVQ + 2 * NVK; vt += NTG) {
            uint seg = vt < NVQ ? 0 : (vt < NVQ + NVK ? 1 : 2);
            uint row_base = seg == 0 ? vt * 32 : (seg == 1 ? QR + (vt - NVQ) * 32 : QR + KR + (vt - NVQ - NVK) * 32);
            uint RE = seg == 0 ? QR : (seg == 1 ? QR + KR : QR + 2 * KR);
            const device bfloat* nw = (const device bfloat*)(SM + O_QNORM) + seg * H;
"""
    if not looped:
        return f"""
    // ===== P1F: per segment (q | k | v): its mix and input norm, then its projection rows
    {{
{blk_code}
{seg_head}
            if (int(seg) != have) {{
                const device float* query = (const device float*)(SM + O_ATTNQ) + seg * H;
                for (uint l = 0; l < L; ++l) {{
{F._partial_code("h", "")}
                    float xv[NPT];
{mix_a}
                    float s2 = 0.0f;
                    for (uint k = 0; k < NPT; ++k) s2 += xv[k] * xv[k];
                    float inv2 = metal::precise::rsqrt(fp_tg_sum(s2, red1, lane, sg, NSG) / H + 1e-6f);
                    for (uint k = 0; k < NPT; ++k) xs[l][tid + k * TG] = bfloat((xv[k] * inv2) * float(nw[tid + k * TG]));
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                have = int(seg);
            }}
{_qmv_seg()}
        }}
    }}
{_GRID_SYNC}
"""
    return f"""
    // ===== P1mF: the q/k/v mixes (their own queries) one after the other + that controller's down
    {{
{blk_code}
        const device bfloat* down_t = (const device bfloat*)(SM + O_DOWN);
        threadgroup bfloat (*zz)[H] = (threadgroup bfloat (*)[H])smem;     // [2][H]: x_n, m_n
        for (uint l = 0; l < L; ++l) {{
{F._partial_code("h", "")}
            for (uint nn = 0; nn < 3; ++nn) {{
                const device float* query = (const device float*)(SM + O_ATTNQ) + nn * H;
                float xv[NPT];
{mix_a}
                if (tg == 0) for (uint k = 0; k < NPT; ++k) XC[((size_t)nn * L + l) * H + tid + k * TG] = xv[k];
                const device float* mr = msgs + ((size_t)l * QM + MQ0 + nn) * H;
                float mv[NPT];
                float sx = 0.0f, sm2 = 0.0f;
                for (uint k = 0; k < NPT; ++k) {{ mv[k] = mr[tid + k * TG]; sx += xv[k] * xv[k]; sm2 += mv[k] * mv[k]; }}
                float ix = metal::precise::rsqrt(fp_tg_sum(sx, red1, lane, sg, NSG) / H + 1e-6f);
                float im = metal::precise::rsqrt(fp_tg_sum(sm2, red1, lane, sg, NSG) / H + 1e-6f);
                for (uint k = 0; k < NPT; ++k) {{
                    zz[0][tid + k * TG] = bfloat(xv[k] * ix);
                    zz[1][tid + k * TG] = bfloat(mv[k] * im);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = tg * NSG + sg; j < RK; j += NTG * NSG) {{
                    const device bfloat* w0 = down_t + (((size_t)nn * RK + j) * 2) * H;
                    const device bfloat* w1 = w0 + H;
                    float acc = 0.0f;
                    for (uint i = lane * 4; i < H; i += 128) {{
                        float4 a0 = float4(*(const device bfloat4*)(w0 + i));
                        float4 a1 = float4(*(const device bfloat4*)(w1 + i));
                        float4 x4 = float4(zz[0][i], zz[0][i + 1], zz[0][i + 2], zz[0][i + 3]);
                        float4 m4 = float4(zz[1][i], zz[1][i + 1], zz[1][i + 2], zz[1][i + 3]);
                        acc += dot(x4, a0) + dot(m4, a1);
                    }}
                    acc = simd_sum(acc);
                    if (lane == 0) LOW[((size_t)nn * L + l) * RK + j] = float(bfloat(acc));
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
    }}
{_GRID_SYNC}
    // ===== P2mF: controller up + gated mix -> X3[3][L][H] (each controller its own x)
    {{
        const device bfloat* gfw = (const device bfloat*)(SM + O_GF);
        threadgroup float (*lw)[RK] = (threadgroup float (*)[RK])smem;
        for (uint t = tid; t < 3 * L * RK; t += TG) lw[t / RK][t % RK] = LOW[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint gid = tg * TG + tid; gid < 3 * L * H; gid += NTG * TG) {{
            uint nl = gid / H, c = gid % H;
            uint nn = nl / L, l = nl % L;
            const device bfloat* gf = gfw + (size_t)nn * RK * 2 * H;
            float g = 0.0f, f = 0.0f;
            for (uint k = 0; k < RK; ++k) {{
                float lv = lw[nl][k];
                g += lv * float(gf[(size_t)k * 2 * H + c]);
                f += lv * float(gf[(size_t)k * 2 * H + H + c]);
            }}
            float xv = XC[(size_t)nl * H + c];
            float mv = msgs[((size_t)l * QM + MQ0 + nn) * H + c];
            X3[(size_t)nl * H + c] = (1.0f - metal::precise::tanh(f)) * xv + metal::precise::tanh(g) * mv;
        }}
    }}
{_GRID_SYNC}
    // ===== P3mF: per segment input norm of the controller output, its projection rows
    {{
{seg_head}
            if (int(seg) != have) {{
                for (uint l = 0; l < L; ++l) {{
                    coherent(device) device float* xr = X3 + ((size_t)seg * L + l) * H;
                    float xv[NPT];
                    float ss = 0.0f;
                    for (uint k = 0; k < NPT; ++k) {{ xv[k] = xr[tid + k * TG]; ss += xv[k] * xv[k]; }}
                    float inv = metal::precise::rsqrt(fp_tg_sum(ss, red1, lane, sg, NSG) / H + 1e-6f);
                    for (uint k = 0; k < NPT; ++k) xs[l][tid + k * TG] = bfloat((xv[k] * inv) * float(nw[tid + k * TG]));
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                have = int(seg);
            }}
{_qmv_seg()}
        }}
    }}
{_GRID_SYNC}
"""


_FULL_ATTN = """
    // ===== P2F: full attention per (kv head, key split): dynamic k/v convs, clips, log-tau,
    //            all keys [0, n + l], relative bias for d < R computed per key
    {
        const device bfloat* kstat = (const device bfloat*)(SM + O_KSTATIC);
        const device bfloat* vstat = (const device bfloat*)(SM + O_VSTATIC);
        const device bfloat* qscale = (const device bfloat*)(SM + O_QSCALE);
        const device bfloat* rscale = (const device bfloat*)(SM + O_RSCALE);
        const device bfloat* relp = (const device bfloat*)(SM + O_RELP);
        const float qk_clip = C[1], r_clip = C[2], cscale = C[3], ascale = C[4], alpha = C[9], lfloor = C[10];
        const int CHF = params[2];
        threadgroup uchar* p0 = smem;
        threadgroup float (*knew)[D] = (threadgroup float (*)[D])p0;                 p0 += L * D * 4;
        threadgroup float (*vnew)[D] = (threadgroup float (*)[D])p0;                 p0 += L * D * 4;
        threadgroup float (*qs)[D] = (threadgroup float (*)[D])p0;                   p0 += LG * D * 4;
        threadgroup float (*rr)[DR] = (threadgroup float (*)[DR])p0;                 p0 += LG * DR * 4;
        threadgroup float* tm = (threadgroup float*)p0;                              p0 += NSG * 4;
        threadgroup float* tl = (threadgroup float*)p0;                              p0 += NSG * 4;
        threadgroup float4 (*ta)[32] = (threadgroup float4 (*)[32])p0;
        for (uint vt = tg; vt < HKV * NSP; vt += NTG) {
            uint g = vt / NSP;
            uint sp = vt % NSP;
            const int s0 = int(sp) * CHF;
            const int s1 = min(s0 + CHF, n + int(L));
            if (tid < 2 * D) {
                int seg = tid / D;
                uint c = tid % D;
                uint ch = g * D + c;
                uint x0 = (seg == 0 ? QR : QR + KR);
                const device bfloat* sw = (seg == 0 ? kstat : vstat);
                const device float* stp = st + seg * 3 * HMAX;
                float win[KC - 1 + L];
                for (int j = 0; j < KC - 1; ++j) win[j] = stp[j * HMAX + ch];
                for (uint l = 0; l < L; ++l) win[KC - 1 + l] = float(YC[(size_t)l * NR1 + x0 + ch]);
                if (sp == 0) {
                    for (int j = 0; j < KC - 1; ++j) st_out[(seg * 3 + j) * HMAX + ch] = win[L + j];
                    if (HAS_XP) for (uint t = 0; t < KC - 1 + L; ++t) xp[(seg * (KC - 1 + L) + t) * HMAX + ch] = win[t];
                }
                for (uint l = 0; l < L; ++l) {
                    // as kernels._DYNAMIC_CONV_SOURCE: lags newest first, no rounding before the residual
                    float acc = 0.0f;
                    for (int lag = 0; lag < KC; ++lag) {
                        const float tap = float(sw[lag * DKV + ch]) + float(YC[(size_t)l * NR1 + x0 + DKV + g * KC + lag]);
                        const float term = win[KC - 1 + l - lag] * tap;
                        acc = lag == 0 ? term : acc + term;
                    }
                    const float res = acc + win[KC - 1 + l];
                    const float o = res * cscale;
                    if (seg == 0) knew[l][c] = float(bfloat(o));
                    else vnew[l][c] = float(bfloat(o));
                }
            }
            for (uint idx = tid; idx < LG * D; idx += TG) {
                uint l = idx / (G * D), j = (idx / D) % G, i = idx % D, h = g * G + j;
                qs[l * G + j][i] = float(YC[(size_t)l * NR1 + h * D + i]) * float(qscale[h * D + i]);
            }
            for (uint idx = tid; idx < LG * DR; idx += TG) {
                uint l = idx / (G * DR), j = (idx / DR) % G, i = idx % DR, h = g * G + j;
                rr[l * G + j][i] = float(YC[(size_t)l * NR1 + C2 + h * DR + i]) * float(rscale[h * DR + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
            // log-tau of each row's position (1 below the floor: then the products are exact)
            for (uint idx = tid; idx < LG * (D + DR); idx += TG) {
                uint u = idx / (D + DR), i = idx % (D + DR);
                uint l = u / G;
                float tau = 1.0f + alpha * metal::precise::log(max(float(n + int(l) + 1) / lfloor, 1.0f));
                if (i < D) qs[u][i] = float(bfloat(qs[u][i] * tau));
                else rr[u][i - D] = float(bfloat(rr[u][i - D] * tau));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sp == 0) {
                device bfloat* kb = (device bfloat*)kbuf;
                device bfloat* vb = (device bfloat*)vbuf;
                for (uint idx = tid; idx < L * D; idx += TG) {
                    uint l = idx / D, i = idx % D;
                    size_t o = ((size_t)g * CAP + n + l) * D + i;
                    kb[o] = bfloat(knew[l][i]);
                    vb[o] = bfloat(vnew[l][i]);
                }
            }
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
                    int d = n + int(l) - s;
                    if (d < 0) continue;
                    for (uint j = 0; j < G; ++j) {
                        uint u = l * G + j;
                        float sc = qv[u].x * kk.x;
                        sc += qv[u].y * kk.y;
                        sc += qv[u].z * kk.z;
                        sc += qv[u].w * kk.w;
                        sc = simd_sum(sc);
                        if (d < R) {
                            float pr = lane < DR ? rr[u][lane] * float(relp[lane * R + d]) : 0.0f;
                            sc += float(bfloat(simd_sum(pr)));
                        }
                        float mn = max(m[u], sc);
                        float fac = metal::fast::exp(m[u] - mn);
                        float e = metal::fast::exp(sc - mn);
                        m[u] = mn;
                        ls[u] = ls[u] * fac + e;
                        acc[u] = acc[u] * fac + e * vv;
                    }
                }
            }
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
                    uint l = u / G, h = g * G + (u % G);
                    coherent(device) device float* o = PART + (((size_t)l * HQ + h) * NSP + sp) * PS;
                    if (lane == 0) { o[0] = M; o[1] = Ls; }
                    for (uint c = 0; c < 4; ++c) o[2 + 4 * lane + c] = A[c];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
"""


_INPUTS = ["h", "B0", "B1", "B2", "B3", "sm", "inw", "ins", "inb", "ow", "os_", "ob",
           "e1w", "e1s8", "e1sb", "e1bb", "e2w", "e2s8", "e2sb", "e2bb", "kbuf", "vbuf", "st", "params",
           "scratch"]
_KERNELS = {}


def _kernel(nb_attn, nb_mlp, looped, offs, sc, full=False):
    key = (nb_attn, nb_mlp, looped, full)
    k = _KERNELS.get(key)
    if k is None:
        k = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"inkling_ps_visit_{nb_attn}{nb_mlp}{'m' if looped else ''}{'f' if full else ''}",
            input_names=_INPUTS + (["msgs"] if looped else []),
            output_names=["hout", "hn", "st_out", "xp"],
            source=_source(nb_attn, nb_mlp, looped, offs, sc, full),
            header=_HDR)
    return k


# ---------------------------------------------------------------------------------------
# per-visit state


class _VS:
    """Per-visit persistent state: scratch (with the barrier counter) and packed conv states."""

    def __init__(self, P):
        self.sc_offs, size = _scratch_layout(P)
        self.scratch = mx.zeros((size,), dtype=mx.uint8)
        self.packed = None     # [4, 3, HMAX] f32, the slots hold views of it
        self.views = None
        mx.eval(self.scratch)


def _pack_states(state, base, vs, P):
    """The visit's four conv states as one [4, 3, HMAX] array (no copy when unchanged)."""
    cur = tuple(state[base + s] for s in range(4))
    if vs.views is not None and all(a is b for a, b in zip(cur, vs.views)):
        return vs.packed
    rows = []
    for s, a in enumerate(cur):
        a = a.reshape(3, -1).astype(mx.float32)
        if a.shape[1] < HMAX:
            a = mx.pad(a, [(0, 0), (0, HMAX - a.shape[1])])
        rows.append(a)
    return mx.stack(rows)


def _publish_states(state, base, vs, P, packed):
    widths = (P.dkv, P.dkv, HMAX, HMAX)
    views = tuple(packed[s:s + 1, :, :widths[s]] for s in range(4))
    for s in range(4):
        state[base + s] = views[s]
    vs.packed, vs.views = packed, views


def run_visit(P, VS, h, blocks, state, base, kbuf, vbuf, params, msgs, L):
    H = h.shape[-1]
    c0, c1, c2, c3, c4 = P.cuts
    nb_attn = len(blocks)
    nb_mlp = nb_attn + (1 if P.boundary else 0)
    st = _pack_states(state, base, VS, P)
    looped = msgs is not None
    kern = _kernel(nb_attn, nb_mlp, looped, P.ps_offs, VS.sc_offs)
    bl = list(blocks) + [blocks[0] if blocks else h] * (4 - len(blocks))
    w13, mode1, s8a, sba, bba, _ = P.w13
    w2, mode2, s8b, sbb, bbb, _ = P.w2
    nsp = -(-(P.window + MAX_ROWS) // F._NSP_CH)
    # P3/P4 smem: max over phases (bytes)
    g = P.hq // P.hkv
    smem = max(4 * H * 2, L * H * 2, P.top_k * P.inter * 2,              # P1m zx; xs/xn; P6 act
               L * P.hq * P.d * 2 + L * P.hq * (nsp + 1) * 4,            # P3 xs + wsp
               (2 * L * P.d + L * g * P.d + L * g * P.dr + L * g * F._NSP_CH) * 4 + 8 * 8 + 8 * 32 * 16,
               3 * L * 64 * 4)
    smem = -(-smem // 16) * 16
    ntg = _ntg(smem)
    inputs = [h, *bl, P.ps_blob, *P.in_w, *P.o_w, w13, s8a, sba, bba, w2, s8b, sbb, bbb, kbuf, vbuf, st, params,
              VS.scratch]
    tmpl = [("L", L), ("H", H), ("TG", TG), ("NTG", ntg), ("NR1", P.nrows), ("C0", c0), ("C1", c1), ("C2", c2),
            ("C3", c3), ("C4", c4), ("HQ", P.hq), ("HKV", P.hkv), ("D", P.d), ("DR", P.dr), ("R", P.rel_extent),
            ("KC", P.kc), ("WIN", P.window), ("CH", F._NSP_CH), ("NSP", nsp), ("E", P.router.shape[0]),
            ("K", P.top_k), ("I", P.inter), ("MODE1", mode1), ("MODE2", mode2), ("HMAX", HMAX),
            ("SMEM", smem), ("SPIN_CAP", SPIN_CAP), ("STOP", STOP), ("BOUNDARY", P.boundary), ("HAS_XP", L > 1)]
    if looped:
        msg_arr, qm, mq0 = msgs
        inputs.append(msg_arr)
        tmpl += [("QM", qm), ("MQ0", mq0), ("RK", P.rank)]
    has_xp = L > 1
    hout, hn, st_out, xp = kern(
        inputs=inputs, template=tmpl, grid=(ntg * TG, 1, 1), threadgroup=(TG, 1, 1),
        output_shapes=[(1, L, H), (1, L, H), (4, 3, HMAX), (4, 3 + L, HMAX) if has_xp else (1,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32, mx.float32])
    if P.boundary:
        blocks.append(hn)
    _publish_states(state, base, VS, P, st_out)
    if has_xp:
        widths = (P.dkv, P.dkv, HMAX, HMAX)
        state._omlx_verify_xp = {s: xp[s:s + 1, :, :widths[s]] for s in range(4)}
    else:
        state._omlx_verify_xp = None
    return hout


class _Full:
    """Static inputs of a full-attention layer (merged q|k|v projection)."""


def _prepare_full(layer, args, tm):
    if "_ps_full" in layer.__dict__:
        return layer.__dict__["_ps_full"]
    import mlx.nn as nn
    a = layer.attn
    projs = (a.q_proj, a.k_proj, a.v_proj)
    if not all(type(m) is nn.QuantizedLinear and m.bits == 8 and m.group_size == 64
               and getattr(m, "mode", "affine") == "affine" for m in (*projs, a.o_proj)):
        return None
    if a.head_dim != 128 or a.conv_k != 4 or a.d_rel != 16 or a.rel_extent != 1024:
        return None
    P = _Full()
    P.layer, P.idx, P.boundary = layer, layer.layer_idx, layer.is_boundary
    qr, kr = a.q_proj.weight.shape[0], a.k_proj.weight.shape[0]
    # one matrix for the three projections; the modules keep row views of it (no copy left)
    merged = []
    for name in ("weight", "scales", "biases"):
        m = mx.concatenate([getattr(p, name) for p in projs])
        mx.eval(m)
        merged.append(m)
        offs = (0, qr, qr + kr, qr + 2 * kr)
        for i, p in enumerate(projs):
            setattr(p, name, m[offs[i]:offs[i + 1]])
    P.in_w = tuple(merged)
    P.qr, P.kr = qr, kr
    P.nrows = qr + 2 * kr
    c0, c1, c2 = a._cuts                          # q | r | gate | sink within q_proj
    P.cuts = (0, 0, c0, c1, c2)                   # C2 = r start, C3 = gate, C4 = sink
    o = a.o_proj
    P.o_w = (o.weight, o.scales, o.biases)
    P.c_mix = mx.array([args.hidden_size ** -0.5], dtype=mx.float32)
    P.attn_query = layer.attn_input.query.astype(mx.float32)      # [3, H]
    P.mlp_query = layer.mlp_input.query.astype(mx.float32)
    mlp = layer.mlp
    w16 = mlp.router_weight.astype(mx.bfloat16)
    if not mx.array_equal(w16.astype(mx.float32), mlp.router_weight).item():
        return None
    P.router, P.router_bias = w16, mlp.router_bias.astype(mx.float32)
    P.top_k = mlp.top_k
    ex = mlp.experts
    if not moe.supported(ex, mx.bfloat16):
        return None
    dummies, caps = moe._prepare(ex)
    P.w13 = (ex.w13.weight, *moe._proj_args(ex.w13, mx.bfloat16, dummies))
    P.w2 = (ex.w2.weight, *moe._proj_args(ex.w2, mx.bfloat16, dummies))
    P.inter = ex.w2.weight.shape[-1] * 8
    P.looped = "loop_down" in layer
    if P.looped:
        if layer.loop_down.dtype != mx.bfloat16:
            return None
        P.down_t, P.gain_forget = layer.loop_down, layer.loop_gain_forget
        P.rank = P.down_t.shape[1]
    P.hq, P.hkv, P.d, P.dr, P.rel_extent, P.dkv, P.kc = a.n_heads, a.n_kv, a.head_dim, a.d_rel, a.rel_extent, a.dkv, a.conv_k
    P.window = 0
    P.nsp = NSP_FULL
    gs = lambda p: (p.global_scale.astype(mx.float32) if p.mode == "nvfp4"
                    else mx.zeros((ex.w13.weight.shape[0],), dtype=mx.float32))
    entries = [
        ("C", _consts(layer, P)),
        ("ATTNQ", P.attn_query.reshape(-1)),
        ("MLPQ", P.mlp_query.reshape(-1)),
        ("QNORM", _exact(layer.q_input_norm.weight, mx.bfloat16)),
        ("KNORM", _exact(layer.k_input_norm.weight, mx.bfloat16)),
        ("VNORM", _exact(layer.v_input_norm.weight, mx.bfloat16)),
        ("MLPNORM", _exact(layer.mlp_norm.weight, mx.bfloat16)),
        ("KSTATIC", _exact(a.k_static, mx.bfloat16)),
        ("VSTATIC", _exact(a.v_static, mx.bfloat16)),
        ("QSCALE", _exact(a.q_scale, mx.bfloat16)),
        ("RSCALE", _exact(a.r_scale, mx.bfloat16)),
        ("RELP", _exact(a.rel_proj, mx.bfloat16)),
        ("ATTNCONV", _exact(layer.attn_conv, mx.bfloat16)),
        ("MLPCONV", _exact(layer.mlp_conv, mx.bfloat16)),
        ("ROUTER", P.router),
        ("RBIAS", P.router_bias),
        ("GS13", gs(ex.w13)),
        ("GS2", gs(ex.w2)),
    ]
    if P.looped:
        entries += [("DOWN", P.down_t), ("GF", P.gain_forget)]
    P.ps_blob, P.ps_offs = _blob(entries)
    assert P.ps_offs["KNORM"] == P.ps_offs["QNORM"] + 2 * args.hidden_size
    assert P.ps_offs["VNORM"] == P.ps_offs["KNORM"] + 2 * args.hidden_size
    mx.eval(P.ps_blob, P.attn_query, P.mlp_query, P.c_mix, P.router, P.router_bias)
    object.__setattr__(layer, "_ps_full", P)
    return P


NSP_FULL = 12


def kv_ready(kv, length):
    """Grow a KVCache for ``length`` more keys exactly as update_and_fetch would (without
    writing). Returns False when the fast path cannot use this cache."""
    from mlx_lm.models.cache import KVCache
    if type(kv) is not KVCache or kv.keys is None:
        return False
    prev = kv.offset
    if prev + length > kv.keys.shape[2]:
        b, heads, _, dim = kv.keys.shape
        n_steps = (kv.step + length - 1) // kv.step
        shape = (b, heads, n_steps * kv.step, dim)
        nk = mx.zeros(shape, kv.keys.dtype)
        nv = mx.zeros(shape, kv.values.dtype)
        if prev % kv.step != 0:
            kv.keys = kv.keys[..., :prev, :]
            kv.values = kv.values[..., :prev, :]
        kv.keys = mx.concatenate([kv.keys, nk], axis=2)
        kv.values = mx.concatenate([kv.values, nv], axis=2)
    return True


def run_full(P, VS, h, blocks, state, kv, params, msgs, L):
    """One full-attention visit (kv: KVCache already grown; state: its 4-slot conv cache)."""
    H = h.shape[-1]
    _, _, c2, c3, c4 = P.cuts
    nb = len(blocks)
    st = _pack_states(state, 0, VS, P)
    looped = msgs is not None
    kern = _kernel(nb, nb, looped, P.ps_offs, VS.sc_offs, full=True)
    bl = list(blocks) + [blocks[0]] * (4 - len(blocks))
    w13, mode1, s8a, sba, bba, _ = P.w13
    w2, mode2, s8b, sbb, bbb, _ = P.w2
    g = P.hq // P.hkv
    smem = max(2 * H * 2, L * H * 2, P.top_k * P.inter * 2,
               L * P.hq * P.d * 2 + L * P.hq * (P.nsp + 1) * 4,
               (2 * L * P.d + L * g * P.d + L * g * P.dr) * 4 + 8 * 8 + 8 * 32 * 16,
               3 * L * 64 * 4)
    smem = -(-smem // 16) * 16
    ntg = _ntg(smem)
    inputs = [h, *bl, P.ps_blob, *P.in_w, *P.o_w, w13, s8a, sba, bba, w2, s8b, sbb, bbb, kv.keys, kv.values, st,
              params, VS.scratch]
    tmpl = [("L", L), ("H", H), ("TG", TG), ("NTG", ntg), ("NR1", P.nrows), ("QR", P.qr), ("KR", P.kr),
            ("C0", 0), ("C1", 0), ("C2", c2), ("C3", c3), ("C4", c4), ("HQ", P.hq), ("HKV", P.hkv), ("D", P.d),
            ("DR", P.dr), ("R", P.rel_extent), ("DKV", P.dkv), ("KC", P.kc), ("WIN", 0), ("CH", 0), ("NSP", P.nsp),
            ("E", P.router.shape[0]), ("K", P.top_k), ("I", P.inter), ("MODE1", mode1), ("MODE2", mode2),
            ("HMAX", HMAX), ("SMEM", smem), ("SPIN_CAP", SPIN_CAP), ("STOP", STOP), ("BOUNDARY", False),
            ("HAS_XP", L > 1)]
    if looped:
        msg_arr, qm, mq0 = msgs
        inputs.append(msg_arr)
        tmpl += [("QM", qm), ("MQ0", mq0), ("RK", P.rank)]
    has_xp = L > 1
    hout, _, st_out, xp = kern(
        inputs=inputs, template=tmpl, grid=(ntg * TG, 1, 1), threadgroup=(TG, 1, 1),
        output_shapes=[(1, L, H), (1,), (4, 3, HMAX), (4, 3 + L, HMAX) if has_xp else (1,)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.float32, mx.float32])
    _publish_states(state, 0, VS, P, st_out)
    if has_xp:
        widths = (P.dkv, P.dkv, HMAX, HMAX)
        state._omlx_verify_xp = {s: xp[s:s + 1, :, :widths[s]] for s in range(4)}
    kv.offset += L
    return hout


def error_flags(tm):
    """Spin-cap overflows since install (forces a sync): nonzero means NTG is too large."""
    flags = []
    for vs in tm._ps_states.values():
        off = vs.sc_offs["CNT"]
        flags.append(int(vs.scratch[off + 12:off + 16].view(mx.uint32).item()))
    return sum(flags)


def install_text_model(tm) -> int:
    """fastpath plans + per-layer blobs; fastpath.fast_call then runs sliding visits here."""
    n = F.install_text_model(tm)
    if not n:
        return 0
    states = {}
    for visit, P in tm._fp_plans.items():
        if "ps_blob" not in P.__dict__:
            P.nsp = -(-(P.window + MAX_ROWS) // F._NSP_CH)
            P.ps_blob, P.ps_offs = _layer_blob(P.layer, P)
        states[visit] = _VS(P)
    full = {}
    if os.environ.get("PS_FULL", "1") == "1":
        for visit, (idx, _) in enumerate(tm._schedule):
            layer = tm.layers[idx]
            if not layer.attn.sliding:
                Pf = _prepare_full(layer, tm.args, tm)
                if Pf is None:
                    full = {}
                    break
                full[visit] = Pf
                states[visit] = _VS(Pf)
    object.__setattr__(tm, "_ps_states", states)
    object.__setattr__(tm, "_ps_full", full)
    F.VISIT_RUNNER = run_visit
    F.FULL_RUNNER = run_full if full else None
    return n + len(full)


def install(model) -> int:
    return install_text_model(model.model)
