#!/usr/bin/env python3
"""Prototype & benchmark next-gen K2 kernels (Question A):
  1. K2E-opt:   non-dedup K2E with PLAIN + 19-op decode + bfloat4 + coloc-blk64
  2. K2E-sub8:  non-dedup 8-lane sub-simdgroups (uint2 = 16 weights = 1 scale, 9 exact steps!)
                in FP32 and half2 FMA
  3. K2D-sub8:  DEDUPLICATED 8-lane sub-simdgroups (TG=128/256, 4 consecutive rows/sg,
                ZERO divergence, 1 scale/16 weights, 9 exact steps, coloc-blk64)
                in FP32 and half2 FMA
Tests exactness vs live K2E first, then times inside real 2/3/4-row verify blocks.
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db

_HEADER = """
inline void decode_fp4_u32(uint32_t qw, thread uint32_t hq[4]) {
    hq[0] = ((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12);
    hq[1] = ((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8);
    hq[2] = ((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4);
    hq[3] = ((qw & 0x70007000u) >> 3) | (qw & 0x80008000u);
}

inline void decode_fp4_h2(uint32_t qw, thread half2 hq[4]) {
    const half2 s = half2(16384.0h);
    hq[0] = as_type<half2>(((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12)) * s;
    hq[1] = as_type<half2>(((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8)) * s;
    hq[2] = as_type<half2>(((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4)) * s;
    hq[3] = as_type<half2>(((qw & 0x70007000u) >> 3) | (qw & 0x80008000u)) * s;
}

inline float dot16_fp32(const device bfloat* xp, uint2 qw, float sc) {
    const device bfloat4* xp4 = (const device bfloat4*)xp;
    const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]);
    const float4 x2 = float4(xp4[2]), x3 = float4(xp4[3]);
    uint32_t h0[4], h1[4];
    decode_fp4_u32(qw.x, h0);
    decode_fp4_u32(qw.y, h1);
    float2 v;
    v = float2(as_type<half2>(h0[0])); float a = x0.x * v.x + x1.x * v.y;
    v = float2(as_type<half2>(h0[1])); a += x0.y * v.x + x1.y * v.y;
    v = float2(as_type<half2>(h0[2])); a += x0.z * v.x + x1.z * v.y;
    v = float2(as_type<half2>(h0[3])); a += x0.w * v.x + x1.w * v.y;
    v = float2(as_type<half2>(h1[0])); a += x2.x * v.x + x3.x * v.y;
    v = float2(as_type<half2>(h1[1])); a += x2.y * v.x + x3.y * v.y;
    v = float2(as_type<half2>(h1[2])); a += x2.z * v.x + x3.z * v.y;
    v = float2(as_type<half2>(h1[3])); a += x2.w * v.x + x3.w * v.y;
    return (a * 16384.0f) * sc;
}

inline float dot16_h2(const device bfloat* xp, uint2 qw, float sc) {
    const device bfloat4* xp4 = (const device bfloat4*)xp;
    const half4 x0 = half4(float4(xp4[0])), x1 = half4(float4(xp4[1]));
    const half4 x2 = half4(float4(xp4[2])), x3 = half4(float4(xp4[3]));
    half2 h0[4], h1[4];
    decode_fp4_h2(qw.x, h0);
    decode_fp4_h2(qw.y, h1);
    half2 a = half2(x0.x, x1.x) * h0[0];
    a = fma(half2(x0.y, x1.y), h0[1], a);
    a = fma(half2(x0.z, x1.z), h0[2], a);
    a = fma(half2(x0.w, x1.w), h0[3], a);
    a = fma(half2(x2.x, x3.x), h1[0], a);
    a = fma(half2(x2.y, x3.y), h1[1], a);
    a = fma(half2(x2.z, x3.z), h1[2], a);
    a = fma(half2(x2.w, x3.w), h1[3], a);
    return float(a.x + a.y) * sc;
}

inline void load_g16_blk64(const device uint32_t* wblk, size_t row, uint g, thread uint2& qw, thread float& sc) {
    // blk128 layout per row: 9 blocks of 18 uint32 (72B, 8B-aligned) = [16 uint32 weights | 2 uint32 = 8 uint8 scales]
    const uint b = g >> 3;
    const uint sub = g & 7;
    const device uint32_t* bp = wblk + row * 162 + b * 18;
    qw = ((const device uint2*)bp)[sub];
    const uint32_t sw = bp[16 + (sub >> 2)];
    const uint8_t sb8 = uint8_t((sw >> ((sub & 3) * 8)) & 0xFFu);
    sc = float(as_type<half>(ushort((uint(sb8) << 7) + 0x2000u)));
}

inline void load_g16_raw(const device uint32_t* w, const device uint8_t* s8, size_t row, uint g, thread uint2& qw, thread float& sc) {
    qw = ((const device uint2*)(w + row * (1152 / 8)))[g];
    const uint8_t sb8 = s8[row * (1152 / 16) + g];
    sc = float(as_type<half>(ushort((uint(sb8) << 7) + 0x2000u)));
}
"""

def make_k2e_sub8_src(use_h2: bool, use_blk64: bool) -> str:
    load_fn = "load_g16_blk64(w, row, g, qw, sc);" if use_blk64 else "load_g16_raw(w, s8, row, g, qw, sc);"
    dot_fn = "dot16_h2(a + g * 16, qw, sc)" if use_h2 else "dot16_fp32(a + g * 16, qw, sc)"
    return f"""
    constexpr uint NT = ROWS * K * 32;
    constexpr int P = KC - 1;
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint sl = lane & 7;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r = sg / K;
    const uint k = sg % K;
    const uint o0 = threadgroup_position_in_grid.x * O;
    const uint rk = r * K + k;
    const uint e = inds[rk];
    const device T* a = act + (size_t)rk * I;
    if (lane == 0) cf[r][k] = rw[rk] * gscale[e] * (1.0f / 2688.0f);

    for (uint oi = 0; oi < O; oi += 4) {{
        const size_t row = (size_t)e * H + o0 + oi + sub;
        float acc = 0.0f;
        for (uint g = sl; g < I / 16; g += 8) {{
            uint2 qw; float sc;
            {load_fn}
            acc += {dot_fn};
        }}
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (sl == 0) zk[r][k][oi + sub] = float(T(acc));
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ROWS * O) {{
        const uint rr = tid / O, oo = tid % O;
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) total += zk[rr][kk][oo] * cf[rr][kk];
        zs[rr][oo] = total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= (uint)(P + ROWS) * O) return;
    const int y = int(tid / O);
    const uint ci = tid % O;
    const uint c = o0 + ci;
    #define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + c]) : float(T(zs[(i) - P][ci])))
    const float own = PADDED(y);
    xp[(size_t)y * H + c] = own;
    if (y < P) return;
    const int t = y - P;
    const device CW* wrow = cw + (size_t)c * KC;
    float acc = float(wrow[0]) * PADDED(t);
    for (int j = 1; j < KC; ++j) {{
        const float tap = float(wrow[j]);
        const float term = tap * PADDED(t + j);
        acc = acc + term;
    }}
    const float conv = float(CW(acc));
    const float res = conv + own;
    const float ov = res * cscale[0];
    float v = float(T(ov));
    v = float(residual[(size_t)t * H + c]) + v;
    out[(size_t)t * H + c] = T(v);
    #undef PADDED
"""

def make_k2d_sub8_src(use_h2: bool, use_blk64: bool) -> str:
    load_fn = "load_g16_blk64(w, row, g, qw, sc);" if use_blk64 else "load_g16_raw(w, s8, row, g, qw, sc);"
    if use_h2:
        decode_block = """
                half2 h0[4], h1[4];
                decode_fp4_h2(qw.x, h0);
                decode_fp4_h2(qw.y, h1);
                for (uint q = 0; q < ROWS; ++q) {
                    if (srow[q] != 0xFFFFu) {
                        const device bfloat4* xp4 = (const device bfloat4*)(act + (size_t)srow[q] * I + g * 16);
                        const half4 x0 = half4(float4(xp4[0])), x1 = half4(float4(xp4[1]));
                        const half4 x2 = half4(float4(xp4[2])), x3 = half4(float4(xp4[3]));
                        half2 a = half2(x0.x, x1.x) * h0[0];
                        a = fma(half2(x0.y, x1.y), h0[1], a);
                        a = fma(half2(x0.z, x1.z), h0[2], a);
                        a = fma(half2(x0.w, x1.w), h0[3], a);
                        a = fma(half2(x2.x, x3.x), h1[0], a);
                        a = fma(half2(x2.y, x3.y), h1[1], a);
                        a = fma(half2(x2.z, x3.z), h1[2], a);
                        a = fma(half2(x2.w, x3.w), h1[3], a);
                        acc[q] += float(a.x + a.y) * sc;
                    }
                }
        """
    else:
        decode_block = """
                uint32_t h0[4], h1[4];
                decode_fp4_u32(qw.x, h0);
                decode_fp4_u32(qw.y, h1);
                for (uint q = 0; q < ROWS; ++q) {
                    if (srow[q] != 0xFFFFu) {
                        const device bfloat4* xp4 = (const device bfloat4*)(act + (size_t)srow[q] * I + g * 16);
                        const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]);
                        const float4 x2 = float4(xp4[2]), x3 = float4(xp4[3]);
                        float2 v;
                        v = float2(as_type<half2>(h0[0])); float a = x0.x * v.x + x1.x * v.y;
                        v = float2(as_type<half2>(h0[1])); a += x0.y * v.x + x1.y * v.y;
                        v = float2(as_type<half2>(h0[2])); a += x0.z * v.x + x1.z * v.y;
                        v = float2(as_type<half2>(h0[3])); a += x0.w * v.x + x1.w * v.y;
                        v = float2(as_type<half2>(h1[0])); a += x2.x * v.x + x3.x * v.y;
                        v = float2(as_type<half2>(h1[1])); a += x2.y * v.x + x3.y * v.y;
                        v = float2(as_type<half2>(h1[2])); a += x2.z * v.x + x3.z * v.y;
                        v = float2(as_type<half2>(h1[3])); a += x2.w * v.x + x3.w * v.y;
                        acc[q] += (a * 16384.0f) * sc;
                    }
                }
        """
    return f"""
    constexpr uint S = ROWS * K;
    constexpr uint NT = NSG * 32;
    constexpr uint O4 = O / 4;
    constexpr int P = KC - 1;
    threadgroup uint u_exp[S];
    threadgroup uint16_t u_slot[S][ROWS];
    threadgroup uint u_cnt;
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane >> 3;
    const uint sl = lane & 7;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint o0 = threadgroup_position_in_grid.x * O;

    if (sg == 0) {{
        const uint my_e = (lane < S) ? inds[lane] : 0xFFFFFFFFu;
        if (lane < S) {{
            cf[lane / K][lane % K] = rw[lane] * gscale[my_e] * (1.0f / 2688.0f);
        }}
        bool is_first = (lane < S);
        uint16_t my_slots[ROWS];
        for (uint q = 0; q < ROWS; ++q) my_slots[q] = 0xFFFFu;
        for (uint j = 0; j < S; ++j) {{
            const uint ej = simd_shuffle(my_e, ushort(j));
            if (ej == my_e) {{
                if (j < lane) is_first = false;
                my_slots[j / K] = uint16_t(j);
            }}
        }}
        const uint uid = simd_prefix_exclusive_sum(is_first ? 1u : 0u);
        const uint tot = simd_sum(is_first ? 1u : 0u);
        if (lane == 0) u_cnt = tot;
        if (is_first) {{
            u_exp[uid] = my_e;
            for (uint q = 0; q < ROWS; ++q) u_slot[uid][q] = my_slots[q];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ntasks = u_cnt * O4;
    for (uint task = sg; task < ntasks; task += NSG) {{
        const uint u = task / O4;
        const uint oi = (task % O4) * 4 + sub;
        const uint e = u_exp[u];
        uint16_t srow[ROWS];
        for (uint q = 0; q < ROWS; ++q) srow[q] = u_slot[u][q];
        const size_t row = (size_t)e * H + o0 + oi;
        float acc[ROWS];
        for (uint q = 0; q < ROWS; ++q) acc[q] = 0.0f;
        for (uint g = sl; g < I / 16; g += 8) {{
            uint2 qw; float sc;
            {load_fn}
            {decode_block}
        }}
        for (uint q = 0; q < ROWS; ++q) {{
            if (srow[q] != 0xFFFFu) {{
                float z = acc[q];
                z += simd_shuffle_xor(z, 4);
                z += simd_shuffle_xor(z, 2);
                z += simd_shuffle_xor(z, 1);
                if (sl == 0) zk[q][srow[q] % K][oi] = float(T(z));
            }}
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < ROWS * O; idx += NT) {{
        const uint rr = idx / O, oo = idx % O;
        float total = 0.0f;
        for (uint kk = 0; kk < K; ++kk) total += zk[rr][kk][oo] * cf[rr][kk];
        zs[rr][oo] = total;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < (uint)(P + ROWS) * O; idx += NT) {{
        const int y = int(idx / O);
        const uint ci = idx % O;
        const uint c = o0 + ci;
        #define PADDED(i) ((i) < P ? float(state[(size_t)(i) * H + c]) : float(T(zs[(i) - P][ci])))
        const float own = PADDED(y);
        xp[(size_t)y * H + c] = own;
        if (y >= P) {{
            const int t = y - P;
            const device CW* wrow = cw + (size_t)c * KC;
            float acc = float(wrow[0]) * PADDED(t);
            for (int j = 1; j < KC; ++j) {{
                const float tap = float(wrow[j]);
                const float term = tap * PADDED(t + j);
                acc = acc + term;
            }}
            const float conv = float(CW(acc));
            const float res = conv + own;
            const float ov = res * cscale[0];
            float v = float(T(ov));
            v = float(residual[(size_t)t * H + c]) + v;
            out[(size_t)t * H + c] = T(v);
        }}
        #undef PADDED
    }}
"""

KERNELS = {}
def get_k(kind, h2, blk64):
    key = (kind, h2, blk64)
    if key not in KERNELS:
        src = make_k2e_sub8_src(h2, blk64) if kind == "k2e_s8" else make_k2d_sub8_src(h2, blk64)
        KERNELS[key] = mx.fast.metal_kernel(
            name=f"ik_{kind}_h{int(h2)}_b{int(blk64)}",
            input_names=["act", "inds", "w", "s8", "gscale", "rw", "cw", "state", "residual", "cscale"],
            output_names=["out", "xp"],
            source=src,
            header=_HEADER,
        )
    return KERNELS[key]

def pack_blk64(experts):
    """Pack [E, H, 144] uint32 + [E, H, 72] uint8 -> [E, H, 9, 18] uint32 (8B-aligned interleaved 128-weight blocks)."""
    w = experts.w2.weight.reshape(128, 2304, 9, 16)
    s32 = experts.w2.scales.view(mx.uint32).reshape(128, 2304, 9, 2)
    wp = mx.contiguous(mx.concatenate([w, s32], axis=-1).reshape(128, 2304, 162))
    mx.eval(wp)
    return wp

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import moe

t0 = time.perf_counter()
n_packed = 0
for layer in model.model.layers:
    ex = layer.mlp.experts
    if ex.w2.mode == "nvfp4" and ex.__dict__.get("_plain_scales"):
        object.__setattr__(ex, "_w2_blk64", pack_blk64(ex))
        n_packed += 1
print(f"Packed {n_packed} NVFP4 layers' w2+s8 blk64 in {time.perf_counter()-t0:.2f}s (3.82 GB)", flush=True)

# 1. Unit exactness check vs live K2E
print("\n=== 1. Exactness check vs live K2E (layer 0, NVFP4) ===", flush=True)
layer0 = model.model.layers[0]
ex0 = layer0.mlp.experts
H, I, K = 2304, 1152, 8
for rows in (2, 3, 4):
    act = mx.random.normal((rows * K, I)).astype(mx.bfloat16) * 0.5
    base_e = np.array([1, 5, 12, 23, 44, 67, 89, 102], dtype=np.uint32)
    inds_np = np.stack([np.where(np.arange(K) < 4, base_e, (base_e + r * 7) % 128) for r in range(rows)])
    inds = mx.array(inds_np, dtype=mx.uint32)
    rw = mx.abs(mx.random.normal((rows, K))).astype(mx.float32) * 0.1
    state = mx.random.normal((1, 3, H)).astype(mx.float32) * 0.2
    res = mx.random.normal((1, rows, H)).astype(mx.bfloat16) * 0.2
    cw = layer0.mlp_conv
    cscale_arr = mx.array([layer0._conv_scale], dtype=mx.float32)
    dummies, _ = moe._prepare(ex0)
    _, s8, sb, bb, gs = moe._proj_args(ex0.w2, mx.bfloat16, dummies)
    mx.eval(act, inds, rw, state, res, cscale_arr)

    nt_ref = rows * K * 32
    ref_out, ref_xp = moe._k2e(
        inputs=[act, inds, ex0.w2.weight, s8, sb, bb, gs, rw, cw, state, res, cscale_arr],
        template=[("T", mx.bfloat16), ("MODE", 0), ("H", H), ("I", I), ("K", K), ("ROWS", rows),
                  ("O", 8), ("KC", 4), ("CW", cw.dtype), ("PLAIN", False), ("PROBE", 0)],
        grid=(H // 8 * nt_ref, 1, 1), threadgroup=(nt_ref, 1, 1),
        output_shapes=[(1, rows, H), (1, 3 + rows, H)], output_dtypes=[mx.bfloat16, mx.float32],
    )
    mx.eval(ref_out, ref_xp)
    for kind, h2, blk64, nsg, O in [
        ("k2e_s8", False, True, rows*K, 8),
        ("k2e_s8", True,  True, rows*K, 8),
        ("k2d_s8", False, True, 8, 8),
        ("k2d_s8", True,  True, 8, 8),
    ]:
        kn = get_k(kind, h2, blk64)
        w_in = ex0._w2_blk64 if blk64 else ex0.w2.weight
        tpl = [("T", mx.bfloat16), ("H", H), ("I", I), ("K", K), ("ROWS", rows), ("O", O), ("KC", 4), ("CW", cw.dtype)]
        if kind == "k2d_s8":
            tpl.append(("NSG", nsg))
        out, xp = kn(
            inputs=[act, inds, w_in, s8, gs, rw, cw, state, res, cscale_arr],
            template=tpl,
            grid=(H // O * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(1, rows, H), (1, 3 + rows, H)], output_dtypes=[mx.bfloat16, mx.float32],
        )
        mx.eval(out, xp)
        diff = mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32))
        maxd = diff.max().item()
        frac_eq = (out == ref_out).mean().item()
        print(f"  r={rows} {kind} h2={int(h2)} blk64={int(blk64)}: eq={frac_eq*100:.2f}% max_diff={maxd:.6f}", flush=True)

# 2. In-model real verify block benchmark
CFG = {"on": False}
_orig_fec = moe.fused_experts_conv
def _hook_fec(experts, x, inds, weights, cw, state, cscale, residual):
    rows, h = x.shape
    k = inds.shape[-1]
    if not (CFG["on"] and 2 <= rows <= 4 and experts.w2.mode == "nvfp4" and experts.__dict__.get("_plain_scales")):
        return _orig_fec(experts, x, inds, weights, cw, state, cscale, residual)
    i = experts.w2.weight.shape[-1] * 8
    dtype = x.dtype
    inds = inds if inds.dtype == mx.uint32 else inds.astype(mx.uint32)
    act = moe.fused_experts(experts, x, inds, weights, stage="k1")
    dummies, _ = moe._prepare(experts)
    _, s8, _, _, gs = moe._proj_args(experts.w2, dtype, dummies)
    kc = cw.shape[-1]
    consts = experts.__dict__.get("_k2c_scale")
    if consts is None or consts[0] != cscale:
        arr = mx.array([cscale], dtype=mx.float32); mx.eval(arr)
        consts = (cscale, arr); object.__setattr__(experts, "_k2c_scale", consts)
    rwf = weights if weights.dtype == mx.float32 else weights.astype(mx.float32)
    kind, h2, blk64, O = CFG["kind"], CFG["h2"], CFG["blk64"], CFG["O"]
    nsg = rows * k if kind == "k2e_s8" else CFG["nsg"]
    kn = get_k(kind, h2, blk64)
    w_in = experts._w2_blk64 if blk64 else experts.w2.weight
    tpl = [("T", dtype), ("H", h), ("I", i), ("K", k), ("ROWS", rows), ("O", O), ("KC", kc), ("CW", cw.dtype)]
    if kind == "k2d_s8":
        tpl.append(("NSG", nsg))
    return kn(
        inputs=[act, inds, w_in, s8, gs, rwf, cw, state, residual, consts[1]],
        template=tpl,
        grid=(h // O * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(1, rows, h), (1, kc - 1 + rows, h)], output_dtypes=[dtype, mx.float32],
    )
moe.fused_experts_conv = _hook_fec

from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
import weakref
from omlx.patches.inkling2 import model as M
def rebuild():
    for layer in model.model.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 8
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache), [c.state for c in cache if hasattr(c, "state")])

variants = [
    ("live K2E",                dict(on=False)),
    ("K2E-s8 fp32 raw O8",      dict(on=True, kind="k2e_s8", h2=False, blk64=False, O=8)),
    ("K2E-s8 fp32 blk64 O8",    dict(on=True, kind="k2e_s8", h2=False, blk64=True,  O=8)),
    ("K2E-s8 h2   blk64 O8",    dict(on=True, kind="k2e_s8", h2=True,  blk64=True,  O=8)),
    ("K2E-s8 h2   blk64 O4",    dict(on=True, kind="k2e_s8", h2=True,  blk64=True,  O=4)),
    ("K2D-s8 fp32 raw nsg8 O8", dict(on=True, kind="k2d_s8", h2=False, blk64=False, nsg=8, O=8)),
    ("K2D-s8 fp32 b64 nsg8 O8", dict(on=True, kind="k2d_s8", h2=False, blk64=True,  nsg=8, O=8)),
    ("K2D-s8 h2   b64 nsg8 O8", dict(on=True, kind="k2d_s8", h2=True,  blk64=True,  nsg=8, O=8)),
    ("K2D-s8 h2   b64 nsg4 O8", dict(on=True, kind="k2d_s8", h2=True,  blk64=True,  nsg=4, O=8)),
    ("K2D-s8 h2   b64 nsg8 O16",dict(on=True, kind="k2d_s8", h2=True,  blk64=True,  nsg=8, O=16)),
    ("K2D-s8 h2   b64 nsg4 O4", dict(on=True, kind="k2d_s8", h2=True,  blk64=True,  nsg=4, O=4)),
    ("K2D-s8 fp32 b64 nsg4 O8", dict(on=True, kind="k2d_s8", h2=False, blk64=True,  nsg=4, O=8)),
    ("K2D-s8 h2   raw nsg8 O8", dict(on=True, kind="k2d_s8", h2=True,  blk64=False, nsg=8, O=8)),
]

print("\n=== 2. In-model real verify block sweep (synced median of 45 blocks, rows=3,4,2) ===", flush=True)
pos = [1024]
for rows in (3, 4, 2):
    print(f"\n--- ROWS = {rows} ---", flush=True)
    for label, cfg in variants:
        CFG.clear(); CFG.update(cfg)
        rebuild()
        for _ in range(6):
            p = pos[0]
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[p:p+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
            model.mtp_partial_rollback(cache, 0, rows - 1); pos[0] = p + 1
        ts = []
        for _ in range(45):
            p = pos[0]
            t0 = time.perf_counter()
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[p:p+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
            ts.append(1000 * (time.perf_counter() - t0))
            model.mtp_partial_rollback(cache, 0, rows - 1); pos[0] = p + 1
        print(f"  {label:<26} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)
