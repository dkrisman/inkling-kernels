#!/usr/bin/env python3
"""Zero-drift in-model benchmark (identical cache snapshot -> identical 60 tokens for every arm!)
testing A2-oproj (192/384, XMODE 0/1, RPT 24/32), NAX-gated-oproj, A2-288 in_proj, and lm_head+tail.
Also prints exact weight bit-widths and pure DRAM read BW.
"""
import os, sys, time, copy, statistics as st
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

_XDEFS = {
    0: "#define XT float4\n#define XSTORE(b) float4(b)\n#define XLOAD(x) (x)\n",
    1: "#define XT ushort4\n#define XSTORE(b) as_type<ushort4>(b)\n#define XLOAD(x) float4(as_type<bfloat4>(x))\n",
}

_A2_OP_192_SRC = r"""
    constexpr uint NSG = 6;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const uint c0 = tid * 16;
    const uint h = c0 >> 7;
    const uint d0 = c0 & 127;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];

    XT x0[L], x1[L], x2[L], x3[L];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        const device bfloat4* ap = (const device bfloat4*)(att + h * ash + l * asl + d0);
        const device bfloat4* gp = (const device bfloat4*)(gate + l * gsl + c0);
        float s = 0.0f;
        bfloat4 bv[4];
        for (uint u = 0; u < 4; ++u) {
            const float4 av = float4(ap[u]), gv = float4(gp[u]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            bv[u] = bfloat4(av * sgv);
            const float4 fv = float4(bv[u]);
            s += fv.x + fv.y + fv.z + fv.w;
        }
        x0[l] = XSTORE(bv[0]); x1[l] = XSTORE(bv[1]); x2[l] = XSTORE(bv[2]); x3[l] = XSTORE(bv[3]);
        xsum[l] = s;
    }
    threadgroup float part[RPT][L][NSG];
    for (uint j = 0; j < RPT; j += 2) {
        const uint4 q0 = ((const device uint4*)(w + (size_t)(row0 + j) * (IN / 4)))[tid];
        const uint4 q1 = ((const device uint4*)(w + (size_t)(row0 + j + 1) * (IN / 4)))[tid];
        const float sc0 = float(ws[(size_t)(row0 + j) * (IN / 64) + (tid >> 2)]);
        const float bi0 = float(wb[(size_t)(row0 + j) * (IN / 64) + (tid >> 2)]);
        const float sc1 = float(ws[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 2)]);
        const float bi1 = float(wb[(size_t)(row0 + j + 1) * (IN / 64) + (tid >> 2)]);
        const float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
        const float4 w0c = float4(as_type<uchar4>(q0.z)), w0d = float4(as_type<uchar4>(q0.w));
        const float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
        const float4 w1c = float4(as_type<uchar4>(q1.z)), w1d = float4(as_type<uchar4>(q1.w));
        for (uint l = 0; l < L; ++l) {
            const float4 f0 = XLOAD(x0[l]), f1 = XLOAD(x1[l]), f2 = XLOAD(x2[l]), f3 = XLOAD(x3[l]);
            float d0v = dot(f0, w0a) + dot(f1, w0b) + dot(f2, w0c) + dot(f3, w0d);
            float d1v = dot(f0, w1a) + dot(f1, w1b) + dot(f2, w1c) + dot(f3, w1d);
            float v0 = simd_sum(fma(sc0, d0v, bi0 * xsum[l]));
            float v1 = simd_sum(fma(sc1, d1v, bi1 * xsum[l]));
            if (lane == 0) { part[j][l][sg] = v0; part[j + 1][l][sg] = v1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < RPT * L; i += 192) {
        const uint j = i / L, l = i % L;
        float t = 0.0f;
        for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
        out[(size_t)l * C + row0 + j] = bfloat(t);
    }
"""

_A2_OP_384_SRC = r"""
    constexpr uint NSG = 12;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const uint c0 = tid * 8;
    const uint h = c0 >> 7;
    const uint d0 = c0 & 127;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];

    XT x0[L], x1[L];
    float xsum[L];
    for (uint l = 0; l < L; ++l) {
        const device bfloat4* ap = (const device bfloat4*)(att + h * ash + l * asl + d0);
        const device bfloat4* gp = (const device bfloat4*)(gate + l * gsl + c0);
        float s = 0.0f;
        bfloat4 bv[2];
        for (uint u = 0; u < 2; ++u) {
            const float4 av = float4(ap[u]), gv = float4(gp[u]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            bv[u] = bfloat4(av * sgv);
            const float4 fv = float4(bv[u]);
            s += fv.x + fv.y + fv.z + fv.w;
        }
        x0[l] = XSTORE(bv[0]); x1[l] = XSTORE(bv[1]);
        xsum[l] = s;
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
            const float4 f0 = XLOAD(x0[l]), f1 = XLOAD(x1[l]);
            float d0v = dot(f0, w0a) + dot(f1, w0b);
            float d1v = dot(f0, w1a) + dot(f1, w1b);
            float v0 = simd_sum(fma(sc0, d0v, bi0 * xsum[l]));
            float v1 = simd_sum(fma(sc1, d1v, bi1 * xsum[l]));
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

_NAX_OP_SRC = r"""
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
    const int n0 = tg * 32;

    const device uchar* wrow[2][2];
    const device bfloat* srow[2][2];
    const device bfloat* brow[2][2];
    OMLX_NAX_UNROLL
    for (int f = 0; f < 2; ++f) {
        OMLX_NAX_UNROLL
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + 16 * f + fm + 8 * i;
            wrow[f][i] = (const device uchar*)w + ulong(n) * IN + 16 * q4;
            srow[f][i] = ws + ulong(n) * GROUPS;
            brow[f][i] = wb + ulong(n) * GROUPS;
        }
    }
    const int r0 = min(fm, L - 1);
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    Frag::dtype_frag_t<float> acc0 = Frag::dtype_frag_t<float>(0);
    Frag::dtype_frag_t<float> acc1 = Frag::dtype_frag_t<float>(0);
    for (int g = sg; g < GROUPS; g += S) {
        uint4 wv[2][2];
        float sc[2][2], bi[2][2];
        OMLX_NAX_UNROLL
        for (int f = 0; f < 2; ++f) {
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint4*)(wrow[f][i] + g * 64);
                sc[f][i] = float(srow[f][i][g]);
                bi[f][i] = float(brow[f][i][g]);
            }
        }
        const int h = g >> 1;
        const int d_base = (g & 1) * 64 + 16 * q4;
        const int c_base = g * 64 + 16 * q4;
        const device bfloat4* ap0 = (const device bfloat4*)(att + h * ash + r0 * asl + d_base);
        const device bfloat4* gp0 = (const device bfloat4*)(gate + r0 * gsl + c_base);
        OMLX_NAX_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float4 av = float4(ap0[j]), gv = float4(gp0[j]);
            const float4 yv = 1.0f / (1.0f + metal::precise::exp(metal::abs(gv)));
            const float4 sgv = select(1.0f - yv, yv, gv < 0.0f);
            const bfloat4 xv = bfloat4(av * sgv);
            Frag::dtype_frag_t<bfloat> A;
            OMLX_NAX_UNROLL
            for (int c = 0; c < 4; ++c) { A[c] = xv[c]; A[4 + c] = bfloat(0); }
            Frag::dtype_frag_t<bfloat> B0, B1;
            OMLX_NAX_UNROLL
            for (int i = 0; i < 2; ++i) {
                const uchar4 b0 = as_type<uchar4>(wv[0][i][j]);
                const uchar4 b1 = as_type<uchar4>(wv[1][i][j]);
                const float4 f0 = fma(float4(b0), sc[0][i], bi[0][i]);
                const float4 f1 = fma(float4(b1), sc[1][i], bi[1][i]);
                OMLX_NAX_UNROLL
                for (int c = 0; c < 4; ++c) { B0[4 * i + c] = bfloat(f0[c]); B1[4 * i + c] = bfloat(f1[c]); }
            }
            Frag::mma(acc0, acc1, A, metal::false_type{}, B0, B1, metal::true_type{});
        }
    }
    threadgroup float red_k[(S > 1 ? S - 1 : 1) * 2 * 8 * 32];
    if (S > 1) {
        if (sg > 0) {
            OMLX_NAX_UNROLL
            for (int e = 0; e < 8; ++e) {
                red_k[(((sg - 1) * 2 + 0) * 8 + e) * 32 + lane] = acc0[e];
                red_k[(((sg - 1) * 2 + 1) * 8 + e) * 32 + lane] = acc1[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (int o = 0; o < S - 1; ++o) {
                OMLX_NAX_UNROLL
                for (int e = 0; e < 8; ++e) {
                    acc0[e] += red_k[((o * 2 + 0) * 8 + e) * 32 + lane];
                    acc1[e] += red_k[((o * 2 + 1) * 8 + e) * 32 + lane];
                }
            }
        }
    }
    if (sg == 0 && fm < L) {
        device bfloat* yp = out + ulong(fm) * C + n0 + fn;
        OMLX_NAX_UNROLL
        for (int c = 0; c < 4; ++c) { yp[c] = bfloat(acc0[c]); yp[16 + c] = bfloat(acc1[c]); }
    }
"""

_A2_288_IN_SRC = r"""
    constexpr uint NSG = 9;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row0 = tg * RPT;
    const device float* src = (row0 >= C0 && row0 < C1) ? xk : ((row0 >= C1 && row0 < C2) ? xv : xq);
    const uint c0 = tid * 8;
    threadgroup float red[L][NSG];
    threadgroup float part[RPT][L][NSG];
    for (uint l = 0; l < L; ++l) {
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        const float4 v0 = s4[0], v1 = s4[1];
        float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0) red[l][sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    XT xa[L], xb[L];
    float xsum[L];
    const device float4* n4 = (const device float4*)(nw + c0);
    const float4 g0 = n4[0], g1 = n4[1];
    for (uint l = 0; l < L; ++l) {
        float tot = 0.0f;
        for (uint j = 0; j < NSG; ++j) tot += red[l][j];
        const float inv = metal::precise::rsqrt(tot / float(H) + 1e-6f);
        const device float4* s4 = (const device float4*)(src + (size_t)l * H + c0);
        const bfloat4 b0 = bfloat4((s4[0] * inv) * g0);
        const bfloat4 b1 = bfloat4((s4[1] * inv) * g1);
        const float4 f0 = float4(b0), f1 = float4(b1);
        xa[l] = XSTORE(b0); xb[l] = XSTORE(b1);
        xsum[l] = (f0.x + f0.y + f0.z + f0.w) + (f1.x + f1.y + f1.z + f1.w);
    }
    for (uint j = 0; j < RPT; j += 2) {
        const uint r0 = min(row0 + j, (uint)NROWS - 1);
        const uint r1 = min(row0 + j + 1, (uint)NROWS - 1);
        const uint2 q0 = ((const device uint2*)(w + (size_t)r0 * (H / 4)))[tid];
        const uint2 q1 = ((const device uint2*)(w + (size_t)r1 * (H / 4)))[tid];
        const float sc0 = float(ws[(size_t)r0 * (H / 64) + (tid >> 3)]);
        const float bi0 = float(wb[(size_t)r0 * (H / 64) + (tid >> 3)]);
        const float sc1 = float(ws[(size_t)r1 * (H / 64) + (tid >> 3)]);
        const float bi1 = float(wb[(size_t)r1 * (H / 64) + (tid >> 3)]);
        const float4 w0a = float4(as_type<uchar4>(q0.x)), w0b = float4(as_type<uchar4>(q0.y));
        const float4 w1a = float4(as_type<uchar4>(q1.x)), w1b = float4(as_type<uchar4>(q1.y));
        for (uint l = 0; l < L; ++l) {
            const float4 f0 = XLOAD(xa[l]), f1 = XLOAD(xb[l]);
            const float d0 = dot(f0, w0a) + dot(f1, w0b);
            const float d1 = dot(f0, w1a) + dot(f1, w1b);
            const float v0 = simd_sum(fma(sc0, d0, bi0 * xsum[l]));
            const float v1 = simd_sum(fma(sc1, d1, bi1 * xsum[l]));
            if (lane == 0) { part[j][l][sg] = v0; part[j + 1][l][sg] = v1; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < RPT * L; i += 288) {
        const uint j = i / L, l = i % L;
        const uint row = row0 + j;
        if (row < NROWS) {
            float t = 0.0f;
            for (uint s = 0; s < NSG; ++s) t += part[j][l][s];
            y[(size_t)l * NROWS + row] = bfloat(t);
        }
    }
"""

K_OP192 = {xm: mx.fast.metal_kernel(name=f"ik_a2op192_x{xm}", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_A2_OP_192_SRC, header=_XDEFS[xm], ensure_row_contiguous=False) for xm in (0, 1)}
K_OP384 = {xm: mx.fast.metal_kernel(name=f"ik_a2op384_x{xm}", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_A2_OP_384_SRC, header=_XDEFS[xm], ensure_row_contiguous=False) for xm in (0, 1)}
K_OPNAX = mx.fast.metal_kernel(name="ik_naxop", input_names=["att","gate","w","ws","wb"], output_names=["out"], header=NAX_TILE_HEADER, source=_NAX_OP_SRC, ensure_row_contiguous=False)
K_IN288 = {xm: mx.fast.metal_kernel(name=f"ik_a2in288_x{xm}", input_names=["xq","xk","xv","nw","w","ws","wb"], output_names=["y"], source=_A2_288_IN_SRC, header=_XDEFS[xm]) for xm in (0, 1)}

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import preproj, postmix

print(f"lm_head: {model.lm_head.weight.shape} bits={model.lm_head.bits} gs={model.lm_head.group_size} nbytes={(model.lm_head.weight.nbytes+model.lm_head.scales.nbytes+model.lm_head.biases.nbytes)/1e6:.1f} MB", flush=True)
print(f"in_proj: {model.model.layers[1].attn.in_proj.weight.shape} bits={model.model.layers[1].attn.in_proj.bits} gs={model.model.layers[1].attn.in_proj.group_size} nbytes={(model.model.layers[1].attn.in_proj.weight.nbytes+model.model.layers[1].attn.in_proj.scales.nbytes+model.model.layers[1].attn.in_proj.biases.nbytes)/1e6:.2f} MB", flush=True)
print(f"o_proj:  {model.model.layers[1].attn.o_proj.weight.shape} bits={model.model.layers[1].attn.o_proj.bits} gs={model.model.layers[1].attn.o_proj.group_size} nbytes={(model.model.layers[1].attn.o_proj.weight.nbytes+model.model.layers[1].attn.o_proj.scales.nbytes+model.model.layers[1].attn.o_proj.biases.nbytes)/1e6:.2f} MB", flush=True)

# Hook postmix.gated_oproj & preproj.project_a
OP_CFG = {"mode": "stock"}
IN_CFG = {"mode": "live"}
_orig_proj_a = preproj.project_a
_orig_gated_op = postmix.gated_oproj

def _hook_gated_op(layer, out, gate):
    m = OP_CFG["mode"]
    if m == "old_tg1024":
        return _orig_gated_op(layer, out, gate)
    p = layer.attn.o_proj
    _, hq, L, d = out.shape
    c = p.weight.shape[0]
    if m == "a2_192":
        rpt, xm = OP_CFG["rpt"], OP_CFG["xm"]
        return K_OP192[xm](inputs=[out, gate, p.weight, p.scales, p.biases],
                           template=[("L", L), ("IN", hq * d), ("C", c), ("RPT", rpt)],
                           grid=(c // rpt * 192, 1, 1), threadgroup=(192, 1, 1),
                           output_shapes=[(1, L, c)], output_dtypes=[mx.bfloat16])[0]
    if m == "a2_384":
        rpt, xm = OP_CFG["rpt"], OP_CFG["xm"]
        return K_OP384[xm](inputs=[out, gate, p.weight, p.scales, p.biases],
                           template=[("L", L), ("IN", hq * d), ("C", c), ("RPT", rpt)],
                           grid=(c // rpt * 384, 1, 1), threadgroup=(384, 1, 1),
                           output_shapes=[(1, L, c)], output_dtypes=[mx.bfloat16])[0]
    if m == "nax":
        S = OP_CFG["S"]
        return K_OPNAX(inputs=[out, gate, p.weight, p.scales, p.biases],
                       template=[("L", L), ("IN", hq * d), ("C", c), ("S", S)],
                       grid=(c // 32 * S * 32, 1, 1), threadgroup=(S * 32, 1, 1),
                       output_shapes=[(1, L, c)], output_dtypes=[mx.bfloat16])[0]
    return layer.attn.output(out, gate)

def _hook_proj_a(layer, xq, xk, xv):
    if IN_CFG["mode"] == "a2_288":
        a = layer.attn; p = a.in_proj; b, L, H = xq.shape
        c0, c1, c2 = a._cuts[:3]; nr = p.weight.shape[0]
        f32 = lambda x: x if x.dtype == mx.float32 else x.astype(mx.float32)
        rpt, xm = IN_CFG["rpt"], IN_CFG["xm"]
        return K_IN288[xm](inputs=[f32(xq), f32(xk), f32(xv), layer._preproj_nw32, p.weight, p.scales, p.biases],
                           template=[("L", L), ("H", H), ("NROWS", nr), ("RPT", rpt), ("C0", c0), ("C1", c1), ("C2", c2)],
                           grid=(-(-nr // rpt) * 288, 1, 1), threadgroup=(288, 1, 1),
                           output_shapes=[(b, L, nr)], output_dtypes=[mx.bfloat16])[0]
    return _orig_proj_a(layer, xq, xk, xv)

postmix.gated_oproj = _hook_gated_op
preproj.project_a = _hook_proj_a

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
    ("live baseline (start)",   False, dict(mode="stock"),      dict(mode="live")),
    ("old postmix oproj TG1024",True,  dict(mode="old_tg1024"), dict(mode="live")),
    ("A2-oproj-192 RPT=32 f32", True,  dict(mode="a2_192", rpt=32, xm=0), dict(mode="live")),
    ("A2-oproj-192 RPT=32 bf16",True,  dict(mode="a2_192", rpt=32, xm=1), dict(mode="live")),
    ("A2-oproj-192 RPT=24 bf16",True,  dict(mode="a2_192", rpt=24, xm=1), dict(mode="live")),
    ("A2-oproj-384 RPT=32 f32", True,  dict(mode="a2_384", rpt=32, xm=0), dict(mode="live")),
    ("A2-oproj-384 RPT=32 bf16",True,  dict(mode="a2_384", rpt=32, xm=1), dict(mode="live")),
    ("A2-oproj-384 RPT=24 f32", True,  dict(mode="a2_384", rpt=24, xm=0), dict(mode="live")),
    ("NAX-gated-oproj S=4",     True,  dict(mode="nax", S=4),   dict(mode="live")),
    ("A2-288 in_proj RPT=32 f32",False,dict(mode="stock"),      dict(mode="a2_288", rpt=32, xm=0)),
    ("A2-288 in_proj RPT=32 bf", False,dict(mode="stock"),      dict(mode="a2_288", rpt=32, xm=1)),
    ("A2-op192+in288 combined", True,  dict(mode="a2_192", rpt=32, xm=1), dict(mode="a2_288", rpt=32, xm=0)),
    ("live baseline (end)",     False, dict(mode="stock"),      dict(mode="live")),
]

print("\n=== ZERO-DRIFT IN-MODEL VERIFY BLOCK BENCHMARK (exact same 50 tokens 1024..1074 per arm!) ===", flush=True)
for rows in (3, 4, 2):
    print(f"\n--- ROWS = {rows} ---", flush=True)
    for label, use_op, op_c, in_c in arms:
        postmix.OPROJ = use_op
        OP_CFG.clear(); OP_CFG.update(op_c)
        IN_CFG.clear(); IN_CFG.update(in_c)
        rebuild()
        cache = make_base_cache()
        pos = 1024
        for _ in range(8):
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
            model.mtp_partial_rollback(cache, 0, rows - 1); pos += 1
        ts = []
        for _ in range(50):
            t0 = time.perf_counter()
            mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
            ts.append(1000 * (time.perf_counter() - t0))
            model.mtp_partial_rollback(cache, 0, rows - 1); pos += 1
        print(f"  {label:<28} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)
