#!/usr/bin/env python3
"""Zero-drift in-model benchmark (exact same 50 tokens per arm, +-0.01 ms precision):
  - High-occupancy gated_oproj: TG=256/512/1024 with uchar4+bfloat4, A2-384 RPT=8/12, NAX N16 S=4/8/12
  - in_proj: projA2 + uchar4 unpack, NAX-inproj S=4/6
  - Zero-drift confirmation of K2E-s8 and K1G-s16-u4
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db
from omlx.custom_kernels.nax_tiles import NAX_TILE_HEADER
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
import weakref
from omlx.patches.inkling2 import model as M

# 1. Fast postmix-style gated_oproj: uchar4 unpack + bfloat4 xs loads + configurable TG (256/512/1024)
_OP_FAST_SRC = r"""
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

# 2. A2-oproj-384 with small RPT (8, 12, 16 -> 288, 192, 144 TGs!)
_A2_OP_384_SRC = r"""
    constexpr uint NSG = 12;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const uint c0 = tid * 8;
    const uint h = c0 >> 7, d0 = c0 & 127;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    float4 x0[L], x1[L];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        const device bfloat4* ap = (const device bfloat4*)(att + h * ash + l * asl + d0);
        const device bfloat4* gp = (const device bfloat4*)(gate + l * gsl + c0);
        float s = 0.0f; float4 xv[2];
        for (uint u = 0; u < 2; ++u) {
            const float4 av = float4(ap[u]), gv = float4(gp[u]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            xv[u] = float4(bfloat4(av * sgv));
            s += xv[u].x + xv[u].y + xv[u].z + xv[u].w;
        }
        x0[l] = xv[0]; x1[l] = xv[1]; xsum[l] = s;
    }
    threadgroup float part[RPT][L][NSG];
    for (uint j = 0; j < RPT; j += 2) {
        const uint2 q0 = ((const device uint2*)(w + (size_t)(row0 + j) * (IN / 4)))[tid];
        const uint2 q1 = ((const device uint2*)(w + (size_t)(row0 + j + 1) * (IN / 4)))[tid];
        const float sc0 = float(ws[(size_t)(row0 + j) * (IN / 64) + (tid >> 3)]);
        const float bi0 = float(wb[(size_t)(row0 + j) * (IN / 64) + (tid >> 3)]);
        const float sc1 = float(ws[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 3)]);
        const float bi1 = float(wb[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 3)]);
        const float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
        const float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
        for (uint l = 0; l < L; ++l) {
            float v0 = simd_sum(fma(sc0, dot(x0[l], w0a) + dot(x1[l], w0b), bi0 * xsum[l]));
            float v1 = simd_sum(fma(sc1, dot(x0[l], w1a) + dot(x1[l], w1b), bi1 * xsum[l]));
            if (lane == 0) { part[j][l][sg] = v0; part[j + 1][l][sg] = v1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < RPT * L; i += 384) {
        const uint j = i / L, l = i % L;
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
        out[(size_t)l * C + row0 + j] = bfloat(t);
    }
"""

# 3. NAX-gated-oproj with N_TILE=16 (144 TGs across 80 cores!) and S in {4, 8, 12}
_NAX_OP16_SRC = r"""
    using namespace omlx_nax;
    using Frag = BaseNAXFrag;
    constexpr int GROUPS = IN / 64;
    const int tg = int(threadgroup_position_in_grid.x);
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short2 coord = Frag::get_coord();
    const int fm = coord.y;
    const int fn = coord.x;
    const int q4 = fn >> 2;
    const int n0 = tg * 16;

    const device uchar* wrow[2];
    const device bfloat* srow[2];
    const device bfloat* brow[2];
    OMLX_NAX_UNROLL
    for (int i = 0; i < 2; ++i) {
        const int n = n0 + fm + 8 * i;
        wrow[i] = (const device uchar*)w + ulong(n) * IN + 16 * q4;
        srow[i] = ws + ulong(n) * GROUPS;
        brow[i] = wb + ulong(n) * GROUPS;
    }
    const int r0 = min(fm, L - 1);
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
    OMLX_NAX_UNROLL for (short e = 0; e < 8; ++e) ct_c[e] = 0.0f;

    for (int g = sg; g < GROUPS; g += S) {
        const uint4 wv0 = *(const device uint4*)(wrow[0] + g * 64);
        const uint4 wv1 = *(const device uint4*)(wrow[1] + g * 64);
        const float sc0 = float(srow[0][g]), bi0 = float(brow[0][g]);
        const float sc1 = float(srow[1][g]), bi1 = float(brow[1][g]);
        const int h = g >> 1;
        const int d_base = (g & 1) * 64 + 16 * q4;
        const int c_base = g * 64 + 16 * q4;
        const device bfloat4* ap0 = (const device bfloat4*)(att + h * ash + r0 * asl + d_base);
        const device bfloat4* gp0 = (const device bfloat4*)(gate + r0 * gsl + c_base);
        OMLX_NAX_UNROLL
        for (int p = 0; p < 2; ++p) {
            OMLX_NAX_UNROLL
            for (int kk = 0; kk < 2; ++kk) {
                const int j = 2 * p + kk;
                const float4 av = float4(ap0[j]), gv = float4(gp0[j]);
                const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
                const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
                const bfloat4 xv = bfloat4(av * sgv);
                const float4 f0 = fma(float4(as_type<uchar4>(wv0[j])), sc0, bi0);
                const float4 f1 = fma(float4(as_type<uchar4>(wv1[j])), sc1, bi1);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) {
                    ct_a[8 * kk + c] = xv[c]; ct_a[8 * kk + 4 + c] = bfloat(0);
                    ct_b[8 * kk + c] = bfloat(f0[c]); ct_b[8 * kk + 4 + c] = bfloat(f1[c]);
                }
            }
            gemm_op.run(ct_a, ct_b, ct_c);
        }
    }
    threadgroup float red_k[(S > 1 ? S - 1 : 1) * 8 * 32];
    if (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL for (int e = 0; e < 8; ++e) red_k[((sg - 1) * 8 + e) * 32 + lane] = ct_c[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL for (int e = 0; e < 8; ++e) ct_c[e] += red_k[(o * 8 + e) * 32 + lane];
            }
        }
    }
    if (sg == 0 && fm < L) {
        device bfloat* yp = out + ulong(fm) * C + n0 + fn;
        OMLX_NAX_UNROLL for (int c = 0; c < 4; ++c) yp[c] = bfloat(ct_c[c]);
    }
"""

# 4. Preproj A2 with uchar4 unpack (drop-in upgrade of preproj._PROJ2_SOURCE!)
_A2_UCHAR4_SRC = r"""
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
        float ss = dot(s4[0], s4[0]) + dot(s4[1], s4[1]) + dot(s4[2], s4[2]) + dot(s4[3], s4[3]);
        ss = simd_sum(on ? ss : 0.0f);
        if (lane == 0) red[l][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    XT x[L][4];
    float xsum[L];
    const device float4* n4 = (const device float4*)(nw + c0);
    const float4 g0 = n4[0], g1 = n4[1], g2 = n4[2], g3 = n4[3];
    for (uint l = 0; l < L; ++l) {
        float tot = 0.0f;
        for (uint j = 0; j < NSG; ++j) tot += red[l][j];
        const float inv = metal::precise::rsqrt(tot / float(H) + 1e-6f);
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        const bfloat4 b0 = bfloat4((s4[0] * inv) * g0), b1 = bfloat4((s4[1] * inv) * g1);
        const bfloat4 b2 = bfloat4((s4[2] * inv) * g2), b3 = bfloat4((s4[3] * inv) * g3);
        const float4 f0 = float4(b0), f1 = float4(b1), f2 = float4(b2), f3 = float4(b3);
        x[l][0] = XSTORE(b0); x[l][1] = XSTORE(b1); x[l][2] = XSTORE(b2); x[l][3] = XSTORE(b3);
        xsum[l] = (f0.x+f0.y+f0.z+f0.w) + (f1.x+f1.y+f1.z+f1.w) + (f2.x+f2.y+f2.z+f2.w) + (f3.x+f3.y+f3.z+f3.w);
    }
    for (uint j = 0; j < RPT; j += 2) {
        const uint r0 = min(row0 + j, (uint)NROWS - 1);
        const uint r1 = min(row0 + j + 1, (uint)NROWS - 1);
        const uint4 q0 = ((const device uint4*)(w + (size_t)r0 * (H / 4)))[c0 / 16];
        const uint4 q1 = ((const device uint4*)(w + (size_t)r1 * (H / 4)))[c0 / 16];
        const float sc0 = float(ws[(size_t)r0 * (H / 64) + c0 / 64]);
        const float bi0 = float(wb[(size_t)r0 * (H / 64) + c0 / 64]);
        const float sc1 = float(ws[(size_t)r1 * (H / 64) + c0 / 64]);
        const float bi1 = float(wb[(size_t)r1 * (H / 64) + c0 / 64]);
        const float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
        const float4 w0c = float4(as_type<uchar4>(q0.z)), w0d = float4(as_type<uchar4>(q0.w));
        const float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
        const float4 w1c = float4(as_type<uchar4>(q1.z)), w1d = float4(as_type<uchar4>(q1.w));
        for (uint l = 0; l < L; ++l) {
            const float4 f0 = XLOAD(x[l][0]), f1 = XLOAD(x[l][1]), f2 = XLOAD(x[l][2]), f3 = XLOAD(x[l][3]);
            const float d0 = dot(f0, w0a) + dot(f1, w0b) + dot(f2, w0c) + dot(f3, w0d);
            const float d1 = dot(f0, w1a) + dot(f1, w1b) + dot(f2, w1c) + dot(f3, w1d);
            const float v0 = simd_sum(on ? fma(sc0, d0, bi0 * xsum[l]) : 0.0f);
            const float v1 = simd_sum(on ? fma(sc1, d1, bi1 * xsum[l]) : 0.0f);
            if (lane == 0) { part[j][l][sg] = v0; part[j + 1][l][sg] = v1; }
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

_XDEFS = {
    0: "#define XT float4\n#define XSTORE(b) float4(b)\n#define XLOAD(x) (x)\n",
    1: "#define XT ushort4\n#define XSTORE(b) as_type<ushort4>(b)\n#define XLOAD(x) float4(as_type<bfloat4>(x))\n",
}

k_op_fast = mx.fast.metal_kernel(name="ik_op_fast", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_OP_FAST_SRC, ensure_row_contiguous=False)
k_op_384  = mx.fast.metal_kernel(name="ik_op_384_hi", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_A2_OP_384_SRC, ensure_row_contiguous=False)
k_op_n16  = mx.fast.metal_kernel(name="ik_op_nax16", input_names=["att","gate","w","ws","wb"], output_names=["out"], header=NAX_TILE_HEADER, source=_NAX_OP16_SRC, ensure_row_contiguous=False)
k_in_u4   = {xm: mx.fast.metal_kernel(name=f"ik_a2_u4_x{xm}", input_names=["xq","xk","xv","nw","w","ws","wb"], output_names=["y"], source=_A2_UCHAR4_SRC, header=_XDEFS[xm]) for xm in (0, 1)}

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import preproj, postmix

# Quick exactness check
L1 = model.model.layers[1]
att = mx.random.normal((1, 24, 3, 128)).astype(mx.bfloat16) * 0.5
gate = mx.random.normal((1, 3, 3072)).astype(mx.bfloat16) * 0.5
xq = mx.random.normal((1, 3, 2304)).astype(mx.float32) * 0.5
mx.eval(att, gate, xq)
ref_op = L1.attn.output(att, gate); op = L1.attn.o_proj
o1 = k_op_fast(inputs=[att, gate, op.weight, op.scales, op.biases], template=[("L",3),("IN",3072),("C",2304),("TG",512)], grid=(2304//16*512,1,1), threadgroup=(512,1,1), output_shapes=[(1,3,2304)], output_dtypes=[mx.bfloat16])[0]
o2 = k_op_n16(inputs=[att, gate, op.weight, op.scales, op.biases], template=[("L",3),("IN",3072),("C",2304),("S",8)], grid=(2304//16*8*32,1,1), threadgroup=(8*32,1,1), output_shapes=[(1,3,2304)], output_dtypes=[mx.bfloat16])[0]
ref_in = preproj.project_a(L1, xq, xq, xq); p = L1.attn.in_proj; c0,c1,c2 = L1.attn._cuts[:3]; nr = p.weight.shape[0]
i1 = k_in_u4[1](inputs=[xq,xq,xq,L1._preproj_nw32,p.weight,p.scales,p.biases], template=[("L",3),("H",2304),("NROWS",nr),("TG",160),("RPT",32),("C0",c0),("C1",c1),("C2",c2)], grid=(-(-nr//32)*160,1,1), threadgroup=(160,1,1), output_shapes=[(1,3,nr)], output_dtypes=[mx.bfloat16])[0]
mx.eval(ref_op, o1, o2, ref_in, i1)
print(f"Exactness: op_fast maxd={mx.abs(o1.astype(mx.float32)-ref_op.astype(mx.float32)).max().item():.6f} | "
      f"op_nax16 maxd={mx.abs(o2.astype(mx.float32)-ref_op.astype(mx.float32)).max().item():.6f} | "
      f"in_u4 maxd={mx.abs(i1.astype(mx.float32)-ref_in.astype(mx.float32)).max().item():.6f}", flush=True)

OP_CFG = {"mode": "stock"}
IN_CFG = {"mode": "live"}
_orig_proj_a = preproj.project_a
_orig_gated_op = postmix.gated_oproj

def _hook_op(layer, out, gate):
    m = OP_CFG["mode"]
    if m == "old_tg1024": return _orig_gated_op(layer, out, gate)
    p = layer.attn.o_proj; _, hq, L, d = out.shape; c = p.weight.shape[0]
    if m == "op_fast":
        tg = OP_CFG["tg"]; nsg = tg // 32
        return k_op_fast(inputs=[out, gate, p.weight, p.scales, p.biases],
                         template=[("L",L),("IN",hq*d),("C",c),("TG",tg)],
                         grid=(c//nsg*tg, 1, 1), threadgroup=(tg, 1, 1),
                         output_shapes=[(1,L,c)], output_dtypes=[mx.bfloat16])[0]
    if m == "a2_384":
        rpt = OP_CFG["rpt"]
        return k_op_384(inputs=[out, gate, p.weight, p.scales, p.biases],
                        template=[("L",L),("IN",hq*d),("C",c),("RPT",rpt)],
                        grid=(c//rpt*384, 1, 1), threadgroup=(384, 1, 1),
                        output_shapes=[(1,L,c)], output_dtypes=[mx.bfloat16])[0]
    if m == "nax16":
        S = OP_CFG["S"]
        return k_op_n16(inputs=[out, gate, p.weight, p.scales, p.biases],
                        template=[("L",L),("IN",hq*d),("C",c),("S",S)],
                        grid=(c//16*S*32, 1, 1), threadgroup=(S*32, 1, 1),
                        output_shapes=[(1,L,c)], output_dtypes=[mx.bfloat16])[0]
    return layer.attn.output(out, gate)

def _hook_in(layer, xq, xk, xv):
    if IN_CFG["mode"] == "a2_u4":
        a = layer.attn; p = a.in_proj; b, L, H = xq.shape
        c0, c1, c2 = a._cuts[:3]; nr = p.weight.shape[0]
        f32 = lambda x: x if x.dtype == mx.float32 else x.astype(mx.float32)
        xm = 0 if L >= 4 else 1
        return k_in_u4[xm](inputs=[f32(xq),f32(xk),f32(xv),layer._preproj_nw32,p.weight,p.scales,p.biases],
                           template=[("L",L),("H",H),("NROWS",nr),("TG",160),("RPT",32),("C0",c0),("C1",c1),("C2",c2)],
                           grid=(-(-nr//32)*160, 1, 1), threadgroup=(160, 1, 1),
                           output_shapes=[(b,L,nr)], output_dtypes=[mx.bfloat16])[0]
    return _orig_proj_a(layer, xq, xk, xv)

postmix.gated_oproj = _hook_op
preproj.project_a = _hook_in

def rebuild():
    for layer in model.model.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 8
def make_base_cache():
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:1024]]), cache=c), [x.state for x in c if hasattr(x, "state")])
    return c

arms = [
    ("live baseline (start)",    False, dict(mode="stock"),      dict(mode="live")),
    ("old postmix oproj TG1024", True,  dict(mode="old_tg1024"), dict(mode="live")),
    ("op_fast uchar4 TG1024",    True,  dict(mode="op_fast", tg=1024), dict(mode="live")),
    ("op_fast uchar4 TG512",     True,  dict(mode="op_fast", tg=512),  dict(mode="live")),
    ("op_fast uchar4 TG256",     True,  dict(mode="op_fast", tg=256),  dict(mode="live")),
    ("op_fast uchar4 TG128",     True,  dict(mode="op_fast", tg=128),  dict(mode="live")),
    ("A2-op-384 RPT=8 (288TG)",  True,  dict(mode="a2_384", rpt=8),    dict(mode="live")),
    ("A2-op-384 RPT=12 (192TG)", True,  dict(mode="a2_384", rpt=12),   dict(mode="live")),
    ("NAX-op-N16 S=4 (144TG)",   True,  dict(mode="nax16", S=4),       dict(mode="live")),
    ("NAX-op-N16 S=8 (144TG)",   True,  dict(mode="nax16", S=8),       dict(mode="live")),
    ("NAX-op-N16 S=12 (144TG)",  True,  dict(mode="nax16", S=12),      dict(mode="live")),
    ("projA2 uchar4 (in_proj)",  False, dict(mode="stock"),            dict(mode="a2_u4")),
    ("op_fast512 + projA2_u4",   True,  dict(mode="op_fast", tg=512),  dict(mode="a2_u4")),
    ("live baseline (end)",      False, dict(mode="stock"),            dict(mode="live")),
]

print("\n=== ZERO-DRIFT IN-MODEL VERIFY BLOCK (exact same 50 tokens per arm!) ===", flush=True)
for rows in (3, 4, 2):
    print(f"\n--- ROWS = {rows} ---", flush=True)
    for label, use_op, op_c, in_c in arms:
        postmix.OPROJ = use_op
        OP_CFG.clear(); OP_CFG.update(op_c)
        IN_CFG.clear(); IN_CFG.update(in_c)
        rebuild()
        cache = make_base_cache()
        pos = 1024
        for _ in range(6):
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
            model.mtp_partial_rollback(cache, 0, rows - 1); pos += 1
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
            ts.append(1000 * (time.perf_counter() - t0))
            model.mtp_partial_rollback(cache, 0, rows - 1); pos += 1
        print(f"  {label:<28} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)
