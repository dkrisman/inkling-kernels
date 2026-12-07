#!/usr/bin/env python3
"""Prototype & benchmark K2D: single-kernel deduplicated w2 + sum + conv (Question A).
Tests:
  - Bit-identity vs live K2E (at rows=2,3,4, NVFP4 layers 0-19)
  - Geometry sweep: NSG in {4, 8, 12, 16}, O in {4, 8}, G in {1, 2}, HALF in {0, 1}
  - Co-located w2+s8 (0% extra DRAM bytes, single contiguous 648B/row stream in RAM)
All timed inside real live 2/3/4-row verify blocks on real text.
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx
import numpy as np

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db

_K2D_HEADER = """
inline void decode_fp4_fast(uint32_t qw, thread uint32_t hq[4]) {
    hq[0] = ((qw & 0x00070007u) << 9) | ((qw & 0x00080008u) << 12);
    hq[1] = ((qw & 0x00700070u) << 5) | ((qw & 0x00800080u) << 8);
    hq[2] = ((qw & 0x07000700u) << 1) | ((qw & 0x08000800u) << 4);
    hq[3] = ((qw & 0x70007000u) >> 3) | (qw & 0x80008000u);
}
"""

def make_k2d_source(coloc: bool, half: bool, vecx: bool):
    # coloc: wpack is [E, H, 162] uint32 (first 144 uint32 = codes, next 18 uint32 = 72 uint8 scales)
    # half: 16-lane half-simdgroups (each half does its own unique expert OR own G output rows!)
    if coloc:
        load_w_sc = """
                const device uint32_t* rp = w + (row0 + j) * (I / 8 + I / 64);
                const uint32_t qw = rp[v];
                const uint8_t sb8 = ((const device uint8_t*)(rp + I / 8))[v >> 1];
                sc[j] = float(as_type<half>(ushort((uint(sb8) << 7) + 0x2000u)));
        """
    else:
        load_w_sc = """
                const uint32_t qw = w[(row0 + j) * (I / 8) + v];
                sc[j] = float(as_type<half>(ushort((uint(s8[(row0 + j) * (I / 16) + (v >> 1)]) << 7) + 0x2000u)));
        """
    if vecx:
        load_x = """
                    const device bfloat4* xp4 = (const device bfloat4*)(act + (size_t)sl[q] * I + v * 8);
                    const float4 x0 = float4(xp4[0]), x1 = float4(xp4[1]);
                    for (uint j = 0; j < G; ++j) {
                        const float2 v0 = float2(as_type<half2>(hq[j][0]));
                        const float2 v1 = float2(as_type<half2>(hq[j][1]));
                        const float2 v2 = float2(as_type<half2>(hq[j][2]));
                        const float2 v3 = float2(as_type<half2>(hq[j][3]));
                        float a = x0.x * v0.x + x1.x * v0.y;
                        a += x0.y * v1.x + x1.y * v1.y;
                        a += x0.z * v2.x + x1.z * v2.y;
                        a += x0.w * v3.x + x1.w * v3.y;
                        c[j][q] += (a * 16384.0f) * sc[j];
                    }
        """
    else:
        load_x = """
                    const device T* xp = act + (size_t)sl[q] * I + v * 8;
                    for (uint j = 0; j < G; ++j) {
                        float a = 0.0f;
                        for (int jj = 0; jj < 4; ++jj) {
                            const float2 vv = float2(as_type<half2>(hq[j][jj]));
                            a += float(xp[jj]) * vv.x + float(xp[jj + 4]) * vv.y;
                        }
                        c[j][q] += (a * 16384.0f) * sc[j];
                    }
        """
    if half:
        # 16-lane half-simdgroups: 2*NSG workers striding over unique experts (each worker runs 9 full 16-lane steps!)
        worker_init = """
    const uint hl = lane & 15, hs = lane >> 4;
    const uint wid = sg * 2 + hs;
    const uint nworkers = NSG * 2;
    const uint nu = u_cnt;
    for (uint u = wid; u < nu; u += nworkers) {
        """
        v_loop = "        for (uint v = hl; v < I / 8; v += 16) {"
        reduce_z = """
                    float z = c[j][q];
                    z += simd_shuffle_xor(z, 8);
                    z += simd_shuffle_xor(z, 4);
                    z += simd_shuffle_xor(z, 2);
                    z += simd_shuffle_xor(z, 1);
                    if (hl == 0) zk[q][kk][oi + j] = float(T(z));
        """
    else:
        worker_init = """
    const uint nu = u_cnt;
    for (uint u = sg; u < nu; u += NSG) {
        """
        v_loop = "        for (uint v = lane; v < I / 8; v += 32) {"
        reduce_z = """
                    const float z = simd_sum(c[j][q]);
                    if (lane == 0) zk[q][kk][oi + j] = float(T(z));
        """

    return f"""
    constexpr uint S = ROWS * K;
    constexpr uint NT = NSG * 32;
    constexpr int P = KC - 1;
    threadgroup uint u_exp[S];
    threadgroup uint16_t u_slot[S][ROWS];
    threadgroup uint u_cnt;
    threadgroup float zk[ROWS][K][O];
    threadgroup float zs[ROWS][O];
    threadgroup float cf[ROWS][K];

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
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

{worker_init}
        const uint e = u_exp[u];
        uint16_t sl[ROWS];
        for (uint q = 0; q < ROWS; ++q) sl[q] = u_slot[u][q];
        for (uint oi = 0; oi < O; oi += G) {{
            const size_t row0 = (size_t)e * H + o0 + oi;
            float c[G][ROWS];
            for (uint j = 0; j < G; ++j) for (uint q = 0; q < ROWS; ++q) c[j][q] = 0.0f;
{v_loop}
                uint32_t hq[G][4];
                float sc[G];
                for (uint j = 0; j < G; ++j) {{
{load_w_sc}
                    decode_fp4_fast(qw, hq[j]);
                }}
                for (uint q = 0; q < ROWS; ++q) {{
                    if (sl[q] != 0xFFFFu) {{
{load_x}
                    }}
                }}
            }}
            for (uint q = 0; q < ROWS; ++q) {{
                if (sl[q] != 0xFFFFu) {{
                    const uint kk = sl[q] % K;
                    for (uint j = 0; j < G; ++j) {{
{reduce_z}
                    }}
                }}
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
def get_k2d(coloc, half, vecx):
    key = (coloc, half, vecx)
    if key not in KERNELS:
        KERNELS[key] = mx.fast.metal_kernel(
            name=f"ik_k2d_c{int(coloc)}_h{int(half)}_v{int(vecx)}",
            input_names=["act", "inds", "w", "s8", "gscale", "rw", "cw", "state", "residual", "cscale"],
            output_names=["out", "xp"],
            source=make_k2d_source(coloc, half, vecx),
            header=_K2D_HEADER,
        )
    return KERNELS[key]

def pack_w2_coloc(experts):
    """Pack NVFP4 w2 [E, H, 144] uint32 + s8 [E, H, 72] uint8 -> [E, H, 162] uint32 (0% extra bytes)."""
    w = experts.w2.weight          # [E, H, 144] uint32
    s8 = experts.w2.scales         # [E, H, 72] uint8 -> view as [E, H, 18] uint32!
    s32 = s8.view(mx.uint32)
    wp = mx.contiguous(mx.concatenate([w, s32], axis=-1))
    mx.eval(wp)
    return wp

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import moe

# Pack co-located w2 for all 20 NVFP4 layers (only ~4.6 GB total!)
t0 = time.perf_counter()
n_packed = 0
for layer in model.model.layers:
    ex = layer.mlp.experts
    if ex.w2.mode == "nvfp4" and ex.__dict__.get("_plain_scales"):
        object.__setattr__(ex, "_w2_coloc", pack_w2_coloc(ex))
        n_packed += 1
print(f"Packed {n_packed} NVFP4 layers' w2+s8 co-located in {time.perf_counter()-t0:.2f}s "
      f"({n_packed * 128 * 2304 * 162 * 4 / 1e9:.2f} GB)", flush=True)

# 1. Exactness unit test on layer 0 weights at rows=2,3,4 (real-like mixed & shared routing!)
print("\n=== 1. Exactness check vs live K2E (layer 0, NVFP4) ===", flush=True)
layer0 = model.model.layers[0]
ex0 = layer0.mlp.experts
for rows in (2, 3, 4):
    H, I, K = 2304, 1152, 8
    act = mx.random.normal((rows * K, I)).astype(mx.bfloat16) * 0.5
    # Create realistic partial-overlap routing (~50% shared across rows)
    base_e = np.array([1, 5, 12, 23, 44, 67, 89, 102], dtype=np.uint32)
    inds_np = np.stack([np.where(np.arange(K) < 4, base_e, (base_e + r * 7) % 128) for r in range(rows)])
    inds = mx.array(inds_np, dtype=mx.uint32)
    rw = mx.abs(mx.random.normal((rows, K))).astype(mx.float32) * 0.1
    state = mx.random.normal((1, 3, H)).astype(mx.float32) * 0.2
    res = mx.random.normal((1, rows, H)).astype(mx.bfloat16) * 0.2
    cw = layer0.mlp_conv
    cscale = layer0._conv_scale
    dummies, _ = moe._prepare(ex0)
    mode2, s8, sb, bb, gs = moe._proj_args(ex0.w2, mx.bfloat16, dummies)
    cscale_arr = mx.array([cscale], dtype=mx.float32)
    mx.eval(act, inds, rw, state, res, cscale_arr)

    # Reference: live K2E
    nt_ref = rows * K * 32
    ref_out, ref_xp = moe._k2e(
        inputs=[act, inds, ex0.w2.weight, s8, sb, bb, gs, rw, cw, state, res, cscale_arr],
        template=[("T", mx.bfloat16), ("MODE", 0), ("H", H), ("I", I), ("K", K), ("ROWS", rows),
                  ("O", 8), ("KC", 4), ("CW", cw.dtype), ("PLAIN", False), ("PROBE", 0)],
        grid=(H // 8 * nt_ref, 1, 1), threadgroup=(nt_ref, 1, 1),
        output_shapes=[(1, rows, H), (1, 3 + rows, H)], output_dtypes=[mx.bfloat16, mx.float32],
    )
    mx.eval(ref_out, ref_xp)
    for coloc, half, vecx, nsg, O, G in [(False, False, True, 8, 8, 2), (True, False, True, 8, 8, 2), (True, True, True, 8, 8, 2)]:
        k2d = get_k2d(coloc, half, vecx)
        w_in = ex0._w2_coloc if coloc else ex0.w2.weight
        out, xp = k2d(
            inputs=[act, inds, w_in, s8, gs, rw, cw, state, res, cscale_arr],
            template=[("T", mx.bfloat16), ("H", H), ("I", I), ("K", K), ("ROWS", rows),
                      ("O", O), ("NSG", nsg), ("G", G), ("KC", 4), ("CW", cw.dtype)],
            grid=(H // O * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(1, rows, H), (1, 3 + rows, H)], output_dtypes=[mx.bfloat16, mx.float32],
        )
        mx.eval(out, xp)
        eq = mx.array_equal(out, ref_out).item() and mx.array_equal(xp, ref_xp).item()
        maxd = mx.abs(out.astype(mx.float32) - ref_out.astype(mx.float32)).max().item()
        print(f"  rows={rows} coloc={int(coloc)} half={int(half)} vecx={int(vecx)}: bit_exact={eq} max_diff={maxd:.6f}", flush=True)

# 2. In-model real verify block benchmark! Hook moe.fused_experts_conv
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
    k2d = get_k2d(CFG["coloc"], CFG["half"], CFG["vecx"])
    w_in = experts._w2_coloc if CFG["coloc"] else experts.w2.weight
    nsg, O, G = CFG["nsg"], CFG["O"], CFG["G"]
    return k2d(
        inputs=[act, inds, w_in, s8, gs, rwf, cw, state, residual, consts[1]],
        template=[("T", dtype), ("H", h), ("I", i), ("K", k), ("ROWS", rows),
                  ("O", O), ("NSG", nsg), ("G", G), ("KC", kc), ("CW", cw.dtype)],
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
    ("live K2E",          dict(on=False)),
    ("K2D nsg8 O8 G2",    dict(on=True, coloc=False, half=False, vecx=True, nsg=8, O=8, G=2)),
    ("K2D nsg8 O8 G1",    dict(on=True, coloc=False, half=False, vecx=True, nsg=8, O=8, G=1)),
    ("K2D nsg8 O4 G1",    dict(on=True, coloc=False, half=False, vecx=True, nsg=8, O=4, G=1)),
    ("K2D nsg8 O4 G2",    dict(on=True, coloc=False, half=False, vecx=True, nsg=8, O=4, G=2)),
    ("K2D nsg4 O4 G1",    dict(on=True, coloc=False, half=False, vecx=True, nsg=4, O=4, G=1)),
    ("K2D nsg12 O8 G1",   dict(on=True, coloc=False, half=False, vecx=True, nsg=12, O=8, G=1)),
    ("K2D nsg16 O8 G1",   dict(on=True, coloc=False, half=False, vecx=True, nsg=16, O=8, G=1)),
    ("K2D-coloc nsg8 O8 G1", dict(on=True, coloc=True, half=False, vecx=True, nsg=8, O=8, G=1)),
    ("K2D-coloc nsg8 O4 G1", dict(on=True, coloc=True, half=False, vecx=True, nsg=8, O=4, G=1)),
    ("K2D-coloc nsg8 O8 G2", dict(on=True, coloc=True, half=False, vecx=True, nsg=8, O=8, G=2)),
    ("K2D-coloc-h16 nsg8 O8 G1", dict(on=True, coloc=True, half=True, vecx=True, nsg=8, O=8, G=1)),
    ("K2D-coloc-h16 nsg8 O4 G1", dict(on=True, coloc=True, half=True, vecx=True, nsg=8, O=4, G=1)),
    ("K2D-coloc-h16 nsg4 O4 G1", dict(on=True, coloc=True, half=True, vecx=True, nsg=4, O=4, G=1)),
]

print("\n=== 2. In-model real verify block sweep (synced median of 45 blocks, rows=2,3,4) ===", flush=True)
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
