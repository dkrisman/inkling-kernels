"""Fused loop-controller kernels for Inkling 2 looped checkpoints.

Replaces ``omlx.patches.inkling2.model._mix_messages``:

    z    = bf16(unit_rms(x)), bf16(unit_rms(message))            # [N, rows, H] x2
    low  = bf16(z_x @ down[:, 0] + z_m @ down[:, 1])             # [N, rows, r]
    g, f = split(low @ gain_forget, 2)                            # [N, rows, H] x2
    out  = (1 - tanh(f)) * x + tanh(g) * message

The stock path runs this as ~20 ops including four batched one-row FP32
matmuls per call, which costs ~8 ms of a ~14 ms decode step on Inkling 2 Mini.
Here it is two kernels. The controller weights are FP32 copies of BF16 values,
so they are stored as BF16 (exactly) in a transposed layout:

    down_t       [N, r, 2, H]  bf16   (row j holds both halves contiguously)
    gain_forget  [N, r, 2H]    bf16

Each output row only depends on its own inputs, so decode and multi-row
speculative verify give identical per-row results (the property the stock
"row-exact" path enforces with per-row matmuls).
"""

from __future__ import annotations

import mlx.core as mx

import os

_TG = int(os.environ.get("INKLING_LOOPMIX_TG", "256"))   # threads per threadgroup (up kernel)
_SG_PER_TG = _TG // 32
# down kernel: DTG threads, each output's dot product split over SPLIT simdgroups
_DTG = int(os.environ.get("INKLING_LOOPMIX_DTG", "768"))
_SPLIT = int(os.environ.get("INKLING_LOOPMIX_SPLIT", "3"))
# _unit_rms epsilon (1e-6) is a literal in the kernel source

_DOWN_SOURCE = """
    // grid: (rows_total * R / OPT) threadgroups of TG threads; SPLIT simdgroups per output j.
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint OPT = SG / SPLIT;         // outputs per threadgroup
    constexpr uint JB = R / OPT;             // threadgroups per (n,row)
    constexpr uint HP = H / SPLIT;
    uint nr = tg / JB;                        // flattened (n, row)
    uint j = (tg % JB) * OPT + sg / SPLIT;
    uint part = sg % SPLIT;
    uint n = nr / ROWS;
    const device float* xr = x + (size_t)nr * H;
    const device float* mr = m + (size_t)nr * H;

    // unit-RMS of both inputs (threadgroup reduction)
    float sx = 0.0f, sm = 0.0f;
    for (uint h = tid; h < H; h += TG) {
        float a = xr[h], b = mr[h];
        sx += a * a; sm += b * b;
    }
    threadgroup float red[2][SG];
    threadgroup float pr[SG];
    sx = simd_sum(sx); sm = simd_sum(sm);
    if (lane == 0) { red[0][sg] = sx; red[1][sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tx = 0.0f, tm = 0.0f;
    for (uint i = 0; i < SG; ++i) { tx += red[0][i]; tm += red[1][i]; }
    float ix = metal::precise::rsqrt(tx / H + 1e-6f);
    float im = metal::precise::rsqrt(tm / H + 1e-6f);

    // low[j] = sum_h bf16(x*ix) * Wd[j,0,h] + bf16(m*im) * Wd[j,1,h]
    const device bfloat* w0 = down_t + (((size_t)n * R + j) * 2) * H;
    const device bfloat* w1 = w0 + H;
    float acc = 0.0f;
    for (uint h = part * HP + lane * 4; h < (part + 1) * HP; h += 128) {
        float4 xa = *(const device float4*)(xr + h);
        float4 ma = *(const device float4*)(mr + h);
        bfloat4 a0 = *(const device bfloat4*)(w0 + h);
        bfloat4 a1 = *(const device bfloat4*)(w1 + h);
        float4 zx = float4(bfloat4(xa * ix));
        float4 zm = float4(bfloat4(ma * im));
        acc += dot(zx, float4(a0)) + dot(zm, float4(a1));
    }
    acc = simd_sum(acc);
    if (SPLIT == 1) {
        if (lane == 0) low[(size_t)nr * R + j] = float(bfloat(acc));
    } else {
        if (lane == 0) pr[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && part == 0) {
            float t = 0.0f;
            for (uint i = 0; i < SPLIT; ++i) t += pr[sg + i];
            low[(size_t)nr * R + j] = float(bfloat(t));
        }
    }
"""

_UP_SOURCE = """
    // grid: rows_total * H threads; threadgroups never straddle a row (H % TG == 0).
    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint nr = gid / H;
    uint c = gid % H;
    uint n = nr / ROWS;
    threadgroup float lw[R];
    for (uint k = tid; k < R; k += TG) lw[k] = low[(size_t)nr * R + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)n * R * 2 * H;
    float g = 0.0f, f = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float l = lw[k];
        g += l * float(gf[(size_t)k * 2 * H + c]);
        f += l * float(gf[(size_t)k * 2 * H + H + c]);
    }
    size_t o = (size_t)nr * H + c;
    out[o] = (1.0f - metal::precise::tanh(f)) * x[o] + metal::precise::tanh(g) * m[(size_t)nr * MS + c];
"""

# INKLING_LOOPMIX_DOWN_PROBE=1 (timing only, WRONG values): the down kernel without the message
# half (no unit-RMS of m, no m / Wd[:, 1] reads), the most a pass-entry precompute of
# bf16(unit_rms(m)) @ Wd[:, 1] (Neon 8) could save in the chain.
_DOWN_PROBE = os.environ.get("INKLING_LOOPMIX_DOWN_PROBE", "0") == "1"
if _DOWN_PROBE:
    _DOWN_SOURCE = (_DOWN_SOURCE
                    .replace("float a = xr[h], b = mr[h];", "float a = xr[h], b = 0.0f;")
                    .replace("float4 ma = *(const device float4*)(mr + h);", "")
                    .replace("bfloat4 a1 = *(const device bfloat4*)(w1 + h);", "")
                    .replace("float4 zm = float4(bfloat4(ma * im));", "")
                    .replace("acc += dot(zx, float4(a0)) + dot(zm, float4(a1));", "acc += dot(zx, float4(a0));"))
    assert "w1 + h" not in _DOWN_SOURCE and "mr + h" not in _DOWN_SOURCE
_down_kernel = mx.fast.metal_kernel(
    name="inkling_loopmix_down" + ("_probe" if _DOWN_PROBE else ""),
    input_names=["x", "m", "down_t"],
    output_names=["low"],
    source=_DOWN_SOURCE,
)
# INKLING_LOOPMIX_SPLITM=1 (Neon 8): the message half of the down kernel,
# lowm = sum_h bf16(unit_rms(m)) * Wd[j, 1, h], as its own kernel. The messages come from the previous
# pass's bank, so it depends on nothing in the chain and MLX runs it alongside earlier work; the
# in-chain kernel (DOWNX) reads only x and Wd[:, 0] and adds lowm before the BF16 rounding. The
# order of the FP32 sums changes (not bit-identical; the result is rounded to BF16 either way).
_SPLITM = os.environ.get("INKLING_LOOPMIX_SPLITM", "0") in ("1", "2")
_HALF_HEAD = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint OPT = SG / SPLIT;
    constexpr uint JB = R / OPT;
    constexpr uint HP = H / SPLIT;
    uint nr = tg / JB;
    uint j = (tg % JB) * OPT + sg / SPLIT;
    uint part = sg % SPLIT;
    uint n = nr / ROWS;
    const device float* vr = v + (size_t)nr * H;
    float sv = 0.0f;
    for (uint h = tid; h < H; h += TG) { float a = vr[h]; sv += a * a; }
    threadgroup float red[SG];
    threadgroup float pr[SG];
    sv = simd_sum(sv);
    if (lane == 0) red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tv = 0.0f;
    for (uint i = 0; i < SG; ++i) tv += red[i];
    float iv = metal::precise::rsqrt(tv / H + 1e-6f);
    const device bfloat* wv = down_t + (((size_t)n * R + j) * 2 + HALF) * H;
    float acc = 0.0f;
    for (uint h = part * HP + lane * 4; h < (part + 1) * HP; h += 128) {
        float4 va = *(const device float4*)(vr + h);
        bfloat4 a0 = *(const device bfloat4*)(wv + h);
        acc += dot(float4(bfloat4(va * iv)), float4(a0));
    }
    acc = simd_sum(acc);
    if (lane == 0) pr[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0 || part != 0) return;
    float t = 0.0f;
    for (uint i = 0; i < SPLIT; ++i) t += pr[sg + i];
"""
_lowm_kernel = _downx_kernel = None
# INKLING_LOOPMIX_SPLITM=2 (with the loopmsg kernel): the message halves of all 12 core layers and 4 slots
# in one dispatch at pass entry, when loopmsg computes the pass's messages (batched_lowm). They ride in
# the messages themselves (row width H + R: the compiled layer stages take messages as an input), and
# DOWNXW reads each row's R sums from the tail; the up kernels read m at row stride MS = H + R.
_lowmb_kernel = _downxw_kernel = None
if os.environ.get("INKLING_LOOPMIX_SPLITM") == "2":
    _lowmb_kernel = mx.fast.metal_kernel(
        name="inkling_loopmix_lowm_batched", input_names=["v", "down_t"], output_names=["low"],
        source=("    constexpr uint HALF = 1;\n"
                + _HALF_HEAD.replace("uint n = nr / ROWS;", "uint n = (nr / (ROWS * 4)) * 4 + nr % 4;")
                + "    low[(size_t)nr * R + j] = t;\n"))
    _downxw_kernel = mx.fast.metal_kernel(
        name="inkling_loopmix_downx_wide", input_names=["v", "down_t", "mw"], output_names=["low"],
        source=("    constexpr uint HALF = 0;\n" + _HALF_HEAD
                + "    low[(size_t)nr * R + j] = float(bfloat(t + mw[(size_t)nr * MS + H + j]));\n"))


def batched_lowm(msgs, wd_all):
    """msgs [G, B, L, 4, H] FP32 (loopmsg), wd_all [G * 4, R, 2, H] bf16 -> [G, B*L, 4, R] FP32."""
    g, b, length, nq, hidden = msgs.shape
    rows = b * length
    r = wd_all.shape[1]
    return _lowmb_kernel(
        inputs=[msgs, wd_all],
        template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", _DTG), ("SG", _DTG // 32), ("SPLIT", _SPLIT)],
        grid=(g * rows * nq * (r // (_DTG // 32 // _SPLIT)) * _DTG, 1, 1), threadgroup=(_DTG, 1, 1),
        output_shapes=[(g, rows, nq, r)], output_dtypes=[mx.float32])[0]


if _SPLITM and os.environ.get("INKLING_LOOPMIX_SPLITM") == "1":
    _lowm_kernel = mx.fast.metal_kernel(
        name="inkling_loopmix_lowm", input_names=["v", "down_t"], output_names=["low"],
        source="    constexpr uint HALF = 1;\n" + _HALF_HEAD + "    low[(size_t)nr * R + j] = t;\n")
    _downx_kernel = mx.fast.metal_kernel(
        name="inkling_loopmix_downx", input_names=["v", "down_t", "lowm"], output_names=["low"],
        source="    constexpr uint HALF = 0;\n" + _HALF_HEAD
               + "    low[(size_t)nr * R + j] = float(bfloat(t + lowm[(size_t)nr * R + j]));\n")

_up_kernel = mx.fast.metal_kernel(
    name="inkling_loopmix_up",
    input_names=["low", "gain_forget", "x", "m"],
    output_names=["out"],
    source=_UP_SOURCE,
)

# up kernel, 4 channels per thread (bfloat4 weight loads); each channel's sums keep the same order
_UP4_SOURCE = """
    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    constexpr uint H4 = H / 4;
    uint nr = gid / H4;
    uint c = (gid % H4) * 4;
    uint n = nr / ROWS;
    threadgroup float lw[R];
    for (uint k = tid; k < R; k += TG) lw[k] = low[(size_t)nr * R + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)n * R * 2 * H;
    float4 g = 0.0f, f = 0.0f;
    for (uint k = 0; k < R; ++k) {
        float l = lw[k];
        float4 gw = float4(*(const device bfloat4*)(gf + (size_t)k * 2 * H + c));
        float4 fw = float4(*(const device bfloat4*)(gf + (size_t)k * 2 * H + H + c));
        g += l * gw;
        f += l * fw;
    }
    size_t o = (size_t)nr * H + c;
    float4 xv = *(const device float4*)(x + o);
    float4 mv = *(const device float4*)(m + o);
    float4 r;
    for (uint i = 0; i < 4; ++i) r[i] = (1.0f - metal::precise::tanh(f[i])) * xv[i] + metal::precise::tanh(g[i]) * mv[i];
    *(device float4*)(out + o) = r;
"""
_up4_kernel = mx.fast.metal_kernel(
    name="inkling_loopmix_up4",
    input_names=["low", "gain_forget", "x", "m"],
    output_names=["out"],
    source=_UP4_SOURCE,
)
_UP4_TG = int(os.environ.get("INKLING_LOOPMIX_UP4", "0"))   # >0: 4-channel up kernel with this many threads

# up kernel with each channel's 64-term sums split over S threads (INKLING_LOOPMIX_UPS=S, 2 or 4).
# UPS_MODE "x": S adjacent lanes per channel, terms k = part, part + S, ..., combined by simd shuffles
# (no barrier). "t": S simdgroup bands per channel block, contiguous k ranges, combined through
# threadgroup memory. Both change the summation order: not bit-identical.
_UPS = int(os.environ.get("INKLING_LOOPMIX_UPS", "0"))
_UPS_MODE = os.environ.get("INKLING_LOOPMIX_UPS_MODE", "x")
_UPSX_SOURCE = """
    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint q = gid / S;
    uint part = gid % S;
    uint nr = q / H;
    uint c = q % H;
    uint n = nr / ROWS;
    threadgroup float lw[R];
    for (uint k = tid; k < R; k += TG) lw[k] = low[(size_t)nr * R + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)n * R * 2 * H;
    float g = 0.0f, f = 0.0f;
    for (uint k = part; k < R; k += S) {
        float l = lw[k];
        g += l * float(gf[(size_t)k * 2 * H + c]);
        f += l * float(gf[(size_t)k * 2 * H + H + c]);
    }
    for (uint s = 1; s < S; s <<= 1) { g += simd_shuffle_xor(g, s); f += simd_shuffle_xor(f, s); }
    if (part != 0) return;
    size_t o = (size_t)nr * H + c;
    out[o] = (1.0f - metal::precise::tanh(f)) * x[o] + metal::precise::tanh(g) * m[(size_t)nr * MS + c];
"""
_UPST_SOURCE = """
    constexpr uint CH = TG / S;               // channels per threadgroup
    constexpr uint TPR = H / CH;
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint nr = tg / TPR;
    uint ci = tid % CH;
    uint c = (tg % TPR) * CH + ci;
    uint part = tid / CH;
    uint n = nr / ROWS;
    threadgroup float lw[R];
    threadgroup float pg[S][CH];
    threadgroup float pf[S][CH];
    for (uint k = tid; k < R; k += TG) lw[k] = low[(size_t)nr * R + k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)n * R * 2 * H;
    float g = 0.0f, f = 0.0f;
    for (uint k = part * (R / S); k < (part + 1) * (R / S); ++k) {
        float l = lw[k];
        g += l * float(gf[(size_t)k * 2 * H + c]);
        f += l * float(gf[(size_t)k * 2 * H + H + c]);
    }
    pg[part][ci] = g; pf[part][ci] = f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    for (uint p = 1; p < S; ++p) { g += pg[p][ci]; f += pf[p][ci]; }
    size_t o = (size_t)nr * H + c;
    out[o] = (1.0f - metal::precise::tanh(f)) * x[o] + metal::precise::tanh(g) * m[(size_t)nr * MS + c];
"""
_LM_FASTMATH = os.environ.get("INKLING_LOOPMIX_FASTMATH", "0") == "1"
_ups_kernel = None
if _UPS:
    _ups_src = _UPSX_SOURCE if _UPS_MODE == "x" else _UPST_SOURCE
    if _LM_FASTMATH:
        _ups_src = _ups_src.replace("metal::precise::tanh(", "metal::fast::tanh(")
    _ups_kernel = mx.fast.metal_kernel(
        name=f"inkling_loopmix_ups_{_UPS_MODE}" + ("_fm" if _LM_FASTMATH else ""),
        input_names=["low", "gain_forget", "x", "m"],
        output_names=["out"],
        source=_ups_src,
    )


# Wide blocks (INKLING_LOOPMIX_WIDE=RT, default 0 = off; no gain: RT 2 ties, RT 4 / 8 are slower): blocks of more than WIDE_MIN rows run the
# down kernel and the split-sum up kernel (UPS mode "t") with one threadgroup per RT rows, so each
# controller weight is read once per RT rows instead of once per row. Every row keeps the per-row
# kernels' arithmetic: the same threads own the same terms in the same order, and the partial sums
# meet in the same order (test_loopmix_wide.py: bit for bit).
WIDE_RT = int(os.environ.get("INKLING_LOOPMIX_WIDE", "0"))
WIDE_MIN = int(os.environ.get("INKLING_LOOPMIX_WIDE_MIN", "5"))
_WDOWN_SOURCE = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr uint OPT = SG / SPLIT;
    constexpr uint JB = R / OPT;
    constexpr uint HP = H / SPLIT;
    constexpr uint NCH = (ROWS + RT - 1) / RT;
    const uint jb = tg % JB;
    const uint ch = (tg / JB) % NCH;
    const uint n = tg / (JB * NCH);
    const uint j = jb * OPT + sg / SPLIT;
    const uint part = sg % SPLIT;
    const uint r0 = ch * RT;
    const uint nrr = min((uint)RT, (uint)ROWS - r0);
    threadgroup float red[2][RT][SG];
    threadgroup float pr[RT][SG];
    for (uint r = 0; r < nrr; ++r) {
        const device float* xr = x + ((size_t)n * ROWS + r0 + r) * H;
        const device float* mr = m + ((size_t)n * ROWS + r0 + r) * H;
        float sx = 0.0f, sm = 0.0f;
        for (uint h = tid; h < H; h += TG) {
            float a = xr[h], b = mr[h];
            sx += a * a; sm += b * b;
        }
        sx = simd_sum(sx); sm = simd_sum(sm);
        if (lane == 0) { red[0][r][sg] = sx; red[1][r][sg] = sm; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ix[RT], im[RT], acc[RT];
    for (uint r = 0; r < RT; ++r) {
        float tx = 0.0f, tm = 0.0f;
        if (r < nrr)
            for (uint i = 0; i < SG; ++i) { tx += red[0][r][i]; tm += red[1][r][i]; }
        ix[r] = metal::precise::rsqrt(tx / H + 1e-6f);
        im[r] = metal::precise::rsqrt(tm / H + 1e-6f);
        acc[r] = 0.0f;
    }
    const device bfloat* w0 = down_t + (((size_t)n * R + j) * 2) * H;
    const device bfloat* w1 = w0 + H;
    for (uint h = part * HP + lane * 4; h < (part + 1) * HP; h += 128) {
        bfloat4 a0 = *(const device bfloat4*)(w0 + h);
        bfloat4 a1 = *(const device bfloat4*)(w1 + h);
        for (uint r = 0; r < RT; ++r) {
            if (r < nrr) {
                const size_t o = ((size_t)n * ROWS + r0 + r) * H + h;
                float4 xa = *(const device float4*)(x + o);
                float4 ma = *(const device float4*)(m + o);
                float4 zx = float4(bfloat4(xa * ix[r]));
                float4 zm = float4(bfloat4(ma * im[r]));
                acc[r] += dot(zx, float4(a0)) + dot(zm, float4(a1));
            }
        }
    }
    for (uint r = 0; r < nrr; ++r) {
        float a = simd_sum(acc[r]);
        if (lane == 0) pr[r][sg] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && part == 0) {
        for (uint r = 0; r < nrr; ++r) {
            float t = 0.0f;
            if (SPLIT == 1) t = pr[r][sg];
            else for (uint i = 0; i < SPLIT; ++i) t += pr[r][sg + i];
            low[((size_t)n * ROWS + r0 + r) * R + j] = float(bfloat(t));
        }
    }
"""
_WUPT_SOURCE = """
    constexpr uint CH = TG / S;
    constexpr uint TPR = H / CH;
    constexpr uint NCH = (ROWS + RT - 1) / RT;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint cb = tg % TPR;
    const uint ch = (tg / TPR) % NCH;
    const uint n = tg / (TPR * NCH);
    const uint ci = tid % CH;
    const uint c = cb * CH + ci;
    const uint part = tid / CH;
    const uint r0 = ch * RT;
    const uint nrr = min((uint)RT, (uint)ROWS - r0);
    threadgroup float lw[RT][R];
    threadgroup float pg[S][RT][CH];
    threadgroup float pf[S][RT][CH];
    for (uint i = tid; i < RT * R; i += TG) {
        const uint r = i / R, k = i % R;
        lw[r][k] = r < nrr ? low[((size_t)n * ROWS + r0 + r) * R + k] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* gf = gain_forget + (size_t)n * R * 2 * H;
    float g[RT], f[RT];
    for (uint r = 0; r < RT; ++r) { g[r] = 0.0f; f[r] = 0.0f; }
    for (uint k = part * (R / S); k < (part + 1) * (R / S); ++k) {
        const float wg = float(gf[(size_t)k * 2 * H + c]);
        const float wf = float(gf[(size_t)k * 2 * H + H + c]);
        for (uint r = 0; r < RT; ++r) {
            float l = lw[r][k];
            g[r] += l * wg;
            f[r] += l * wf;
        }
    }
    for (uint r = 0; r < RT; ++r) { pg[part][r][ci] = g[r]; pf[part][r][ci] = f[r]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    for (uint r = 0; r < nrr; ++r) {
        float gg = g[r], ff = f[r];
        for (uint p = 1; p < S; ++p) { gg += pg[p][r][ci]; ff += pf[p][r][ci]; }
        const size_t row = (size_t)n * ROWS + r0 + r;
        const size_t o = row * H + c;
        out[o] = (1.0f - metal::precise::tanh(ff)) * x[o] + metal::precise::tanh(gg) * m[row * MS + c];
    }
"""
_wide_k = {}


def _wide_kernels():
    if not _wide_k:
        up = _WUPT_SOURCE.replace("metal::precise::tanh(", "metal::fast::tanh(") if _LM_FASTMATH else _WUPT_SOURCE
        _wide_k["down"] = mx.fast.metal_kernel(name="inkling_loopmix_down_wide", input_names=["x", "m", "down_t"],
                                               output_names=["low"], source=_WDOWN_SOURCE)
        _wide_k["up"] = mx.fast.metal_kernel(name="inkling_loopmix_ups_t_wide" + ("_fm" if _LM_FASTMATH else ""),
                                             input_names=["low", "gain_forget", "x", "m"], output_names=["out"],
                                             source=up)
    return _wide_k["down"], _wide_k["up"]


def wide_ok(rows: int, hidden: int, ms: int) -> bool:
    return (WIDE_RT > 0 and rows >= WIDE_MIN and ms == hidden and _downx_kernel is None
            and _ups_kernel is not None and _UPS_MODE == "t" and (hidden * _UPS) % _TG == 0
            and hidden % (_TG // _UPS) == 0)


def mix_wide(xf, mf, down_t, gain_forget, rt: int | None = None):
    """The down and up kernels with one threadgroup per rt rows: [N, B, L, H] FP32 out."""
    n, b, length, hidden = xf.shape
    rows = b * length
    r = down_t.shape[1]
    rt = min(WIDE_RT if rt is None else rt, rows)
    nch = -(-rows // rt)
    kd, ku = _wide_kernels()
    opt = _DTG // 32 // _SPLIT
    low = kd(inputs=[xf, mf, down_t],
             template=[("H", hidden), ("R", r), ("ROWS", rows), ("RT", rt), ("TG", _DTG), ("SG", _DTG // 32),
                       ("SPLIT", _SPLIT)],
             grid=(n * nch * (r // opt) * _DTG, 1, 1), threadgroup=(_DTG, 1, 1),
             output_shapes=[(n, rows, r)], output_dtypes=[mx.float32])[0]
    tpr = hidden // (_TG // _UPS)
    return ku(inputs=[low, gain_forget, xf, mf],
              template=[("H", hidden), ("R", r), ("ROWS", rows), ("RT", rt), ("TG", _TG), ("S", _UPS),
                        ("MS", hidden)],
              grid=(n * nch * tpr * _TG, 1, 1), threadgroup=(_TG, 1, 1),
              output_shapes=[(n, b, length, hidden)], output_dtypes=[mx.float32])[0]


_ORIG_MIX = None


def mix_messages(x, message, down_t, gain_forget):
    """Drop-in for ``_mix_messages`` taking the converted weight layouts.

    ``x``/``message``: [N, B, L, H] FP32. ``down_t``: [N, r, 2, H] bf16.
    ``gain_forget``: [N, r, 2H] bf16. Called with the original FP32 layout ([N, 2, H, r]; a stock
    oMLX stage that reads ``layer.loop_down``), it runs oMLX's own ``_mix_messages``.
    """
    if down_t.dtype == mx.float32 and _ORIG_MIX is not None:
        return _ORIG_MIX(x, message, down_t, gain_forget)
    n, b, length, hidden = x.shape
    rows = b * length
    r = down_t.shape[1]
    assert hidden % _TG == 0 and hidden % 128 == 0 and r % _SG_PER_TG == 0
    # metal_kernel copies non-contiguous inputs itself; avoid extra graph nodes per call
    xf = x if x.dtype == mx.float32 else x.astype(mx.float32)
    mf = message if message.dtype == mx.float32 else message.astype(mx.float32)
    ms = message.shape[-1]
    if WIDE_RT and wide_ok(rows, hidden, ms):
        return mix_wide(xf, mf, down_t, gain_forget)
    if ms != hidden:
        assert _downxw_kernel is not None and ms == hidden + r, "widened messages need INKLING_LOOPMIX_SPLITM=2"
        dtpl = [("H", hidden), ("R", r), ("ROWS", rows), ("TG", _DTG), ("SG", _DTG // 32), ("SPLIT", _SPLIT),
                ("MS", ms)]
        low = _downxw_kernel(inputs=[xf, down_t, mf], template=dtpl,
                             grid=(n * rows * (r // (_DTG // 32 // _SPLIT)) * _DTG, 1, 1),
                             threadgroup=(_DTG, 1, 1), output_shapes=[(n, rows, r)], output_dtypes=[mx.float32])[0]
    elif _downx_kernel is not None:
        dtpl = [("H", hidden), ("R", r), ("ROWS", rows), ("TG", _DTG), ("SG", _DTG // 32), ("SPLIT", _SPLIT)]
        dgrid = (n * rows * (r // (_DTG // 32 // _SPLIT)) * _DTG, 1, 1)
        lowm = _lowm_kernel(inputs=[mf, down_t], template=dtpl, grid=dgrid, threadgroup=(_DTG, 1, 1),
                            output_shapes=[(n, rows, r)], output_dtypes=[mx.float32])[0]
        low = _downx_kernel(inputs=[xf, down_t, lowm], template=dtpl, grid=dgrid, threadgroup=(_DTG, 1, 1),
                            output_shapes=[(n, rows, r)], output_dtypes=[mx.float32])[0]
    else:
        low = _down_kernel(
            inputs=[xf, mf, down_t],
            template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", _DTG), ("SG", _DTG // 32),
                      ("SPLIT", _SPLIT)],
            grid=(n * rows * (r // (_DTG // 32 // _SPLIT)) * _DTG, 1, 1),
            threadgroup=(_DTG, 1, 1),
            output_shapes=[(n, rows, r)],
            output_dtypes=[mx.float32],
        )[0]
    if _ups_kernel is not None and (hidden * _UPS) % _TG == 0 and hidden % (_TG // _UPS) == 0:
        return _ups_kernel(
            inputs=[low, gain_forget, xf, mf],
            template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", _TG), ("S", _UPS), ("MS", ms)],
            grid=(n * rows * hidden * _UPS, 1, 1),
            threadgroup=(_TG, 1, 1),
            output_shapes=[(n, b, length, hidden)],
            output_dtypes=[mx.float32],
        )[0]
    if _UP4_TG and (hidden // 4) % _UP4_TG == 0 and ms == hidden:
        return _up4_kernel(
            inputs=[low, gain_forget, xf, mf],
            template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", _UP4_TG)],
            grid=(n * rows * hidden // 4, 1, 1),
            threadgroup=(_UP4_TG, 1, 1),
            output_shapes=[(n, b, length, hidden)],
            output_dtypes=[mx.float32],
        )[0]
    out = _up_kernel(
        inputs=[low, gain_forget, xf, mf],
        template=[("H", hidden), ("R", r), ("ROWS", rows), ("TG", _TG), ("MS", ms)],
        grid=(n * rows * hidden, 1, 1),
        threadgroup=(_TG, 1, 1),
        output_shapes=[(n, b, length, hidden)],
        output_dtypes=[mx.float32],
    )[0]
    return out


def convert_layer(layer) -> bool:
    """Swap one looped layer's FP32 controller weights for the BF16 kernel layouts.

    Returns False (and leaves the layer alone) if the weights are not exactly
    BF16-representable, so the fused path would change the math.
    """
    down, gf = layer.loop_down, layer.loop_gain_forget  # [4,2,H,r], [4,r,2H] fp32
    if down.dtype != mx.float32:
        return False
    d16, g16 = down.astype(mx.bfloat16), gf.astype(mx.bfloat16)
    exact = mx.array_equal(d16.astype(mx.float32), down) and mx.array_equal(g16.astype(mx.float32), gf)
    if not exact.item():
        return False
    # The kernel layouts live beside the original weights (the kernels' callers read them through
    # _LW(layer)); the originals stay for oMLX's own loop path (0.8.4 and 0.8.5: _mix_messages_normed on prefill).
    conv = (mx.contiguous(d16.transpose(0, 3, 1, 2)), mx.contiguous(g16))  # [4, r, 2, H], [4, r, 2H]
    mx.eval(*conv)
    layer.__dict__["_ik_loop"] = conv
    return True


def install_text_model(text_model) -> int:
    """Convert every looped layer of an ``Inkling2TextModel`` and route
    ``_mix_messages`` through the kernels. Must run before the first forward
    (the compiled layer stages trace ``_mix_messages`` and the weights)."""
    from omlx.patches.inkling2 import model as M

    global _ORIG_MIX
    converted = sum(convert_layer(l) for l in text_model.layers if "loop_down" in l)
    if converted and _ORIG_MIX is None:
        _ORIG_MIX = M._mix_messages
        M._mix_messages = mix_messages
    return converted


def install(model) -> int:
    """Same, from the top-level ``Model``."""
    return install_text_model(model.model)
