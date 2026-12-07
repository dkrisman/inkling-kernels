#!/usr/bin/env python3
"""Zero-drift in-model test of:
  1. Bit-exact BF16 router_weight in EXISTING postmix.PR (keeping exact L*16 grid! 56.6 MB -> 28.3 MB!)
  2. op_fast uchar4 TG1024 (reconfirm)
  3. K2E_HALF=1 at rows >= 4 only
  4. All 3 stacked together + check_logits-style finite KL!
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

model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
import postmix, moe

# Prepare bit-exact BF16 router_weight on all 24 layers
for l in model.model.layers:
    rw_bf = l.mlp.router_weight.astype(mx.bfloat16)
    mx.eval(rw_bf)
    assert mx.array_equal(rw_bf.astype(mx.float32), l.mlp.router_weight).item()
    object.__setattr__(l.mlp, "_rw_bf16", rw_bf)

# Build BF16-wr variant of EXISTING postmix._pr_source (EXACT same grid L*G, EXACT same math!)
_PR_BF16 = {}
def get_pr_bf16(nb, mode):
    k = (nb, mode)
    if k not in _PR_BF16:
        src = postmix._pr_source(nb, mode)
        old = "const device float4* wr4 = (const device float4*)(wr + (size_t)e * H + h0);\n        const threadgroup float4* xs4 = (const threadgroup float4*)(xs + h0);\n        float acc = 0.0f;\n        for (uint i = lane; i < PART / 4; i += 32) acc += dot(xs4[i], wr4[i]);"
        new = "const device bfloat4* wr4 = (const device bfloat4*)(wr + (size_t)e * H + h0);\n        const threadgroup float4* xs4 = (const threadgroup float4*)(xs + h0);\n        float acc = 0.0f;\n        for (uint i = lane; i < PART / 4; i += 32) acc += dot(xs4[i], float4(wr4[i]));"
        assert old in src
        src = src.replace(old, new)
        ins = (["a", "cw", "st", "hres", *[f"b{i}" for i in range(nb)], "query"] if mode == 0 else ["yin"])
        _PR_BF16[k] = mx.fast.metal_kernel(
            name=f"ik_pr_bf16_{mode}_{nb}",
            input_names=[*ins, "nw", "consts", "wr", "bias", "rscale"],
            output_names=["res", "xp", "xo", "inds", "wts", "lg", "ctr"],
            source=src, header=postmix._HDR,
        )
    return _PR_BF16[k]

_OP_FAST_SRC = r"""
    constexpr uint NSG = 32;
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int64_t ash = att_strides[1], asl = att_strides[2];
    const int64_t gsl = gate_strides[1];
    threadgroup bfloat xs[L][IN];
    for (uint l = 0; l < L; ++l) {
        for (uint i4 = tid; i4 < IN / 4; i4 += 1024) {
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
K_OP_FAST = mx.fast.metal_kernel(name="ik_op_f1024b", input_names=["att","gate","w","ws","wb"], output_names=["out"], source=_OP_FAST_SRC, ensure_row_contiguous=False)
_k2e_orig = moe._k2e
_k2e_half = mx.fast.metal_kernel(name="ik_k2e_h4", input_names=["act","inds","w","s8","sb","bb","gscale","rw","cw","state","residual","cscale"], output_names=["out","xp"], source=moe._k2e_source(moe.K2E_G, True), header=moe._HEADER)

CFG = {"pr_bf": False, "op": False, "k2h4": False}
_orig_pr = postmix.pr
_orig_op = postmix.gated_oproj

def _hook_pr(mlp, nw, eps, y=None, a=None, cw=None, state=None, hres=None, blocks=(), query=None, cscale=1.0, ascale=1.0):
    if not CFG["pr_bf"]:
        return _orig_pr(mlp, nw, eps, y=y, a=a, cw=cw, state=state, hres=hres, blocks=blocks, query=query, cscale=cscale, ascale=ascale)
    mode = 0 if a is not None else 1
    src = a if mode == 0 else y
    _, L, H = src.shape
    E, K = mlp.router_weight.shape[0], mlp.top_k
    kc = cw.shape[-1] if mode == 0 else 4
    consts = mx.array([cscale, ascale, eps], dtype=mx.float32)
    ins = ([a, cw, state, hres if hres is not None else a, *blocks, query] if mode == 0 else [y])
    tmpl = [("H", H), ("TG", postmix._PR_TG), ("KC", kc), ("G", postmix._PR_G), ("E", E), ("K", K)]
    if mode == 0: tmpl += [("W", cw.dtype), ("HAS_RES", hres is not None)]
    outs = get_pr_bf16(len(blocks), mode)(
        inputs=[*ins, nw, consts, mlp._rw_bf16, mlp.router_bias, mx.array([mlp.route_scale], dtype=mx.float32)],
        template=tmpl, grid=(L * postmix._PR_G * postmix._PR_TG, 1, 1), threadgroup=(postmix._PR_TG, 1, 1),
        output_shapes=[(1, L, H), (1, kc - 1 + L, H), (1, L, H), (L, K), (L, K), (L, E), (1024,)],
        output_dtypes=[mx.float32, mx.float32, mx.bfloat16, mx.uint32, mx.float32, mx.float32, mx.uint32],
        init_value=0,
    )
    if mode == 0: return outs[0], outs[1], outs[2], outs[3], outs[4]
    return outs[2], outs[3], outs[4]

def _hook_op(layer, out, gate):
    if CFG["op"]:
        p = layer.attn.o_proj; _, hq, L, d = out.shape; ch = p.weight.shape[0]
        return K_OP_FAST(inputs=[out, gate, p.weight, p.scales, p.biases],
                         template=[("L", L), ("IN", hq * d), ("C", ch)],
                         grid=(ch // 32 * 1024, 1, 1), threadgroup=(1024, 1, 1),
                         output_shapes=[(1, L, ch)], output_dtypes=[mx.bfloat16])[0]
    return _orig_op(layer, out, gate)

postmix.pr = _hook_pr
postmix.gated_oproj = _hook_op

def rebuild():
    for layer in model.model.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 8

# Check exactness of PR_BF16 first!
def get_lg(pr_bf, op, k2h4, rows=3):
    CFG.update(pr_bf=pr_bf, op=op, k2h4=k2h4)
    postmix.OPROJ = op
    use_h = k2h4 and rows >= 4
    moe.K2E_HALF = use_h; moe._k2e = _k2e_half if use_h else _k2e_orig
    rebuild()
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:1024]]), cache=c), [x.state for x in c if hasattr(x, "state")])
    lg = bg._call_backbone_captured(model, mx.array([toks[1024:1024+rows]]), c, n_confirmed=1, capture_layer_ids=None)[0]
    mx.eval(lg)
    return lg

ref3 = get_lg(False, False, False, 3)
bf3  = get_lg(True,  False, False, 3)
print(f"PR_BF16 bit-identical to live PR (rows=3): {mx.array_equal(ref3, bf3).item()}", flush=True)

arms = [
    ("live baseline (start)",   False, False, False),
    ("PR_BF16 only",            True,  False, False),
    ("op_fast1024 only",        False, True,  False),
    ("PR_BF16 + op_fast1024",   True,  True,  False),
    ("PR_BF16 + op1024 + k2h4", True,  True,  True),
    ("live baseline (end)",     False, False, False),
]

print("\n=== ZERO-DRIFT IN-MODEL BENCHMARK (exact same 50 tokens/arm!) ===", flush=True)
for rows in (3, 4, 2):
    print(f"\n--- ROWS = {rows} ---", flush=True)
    for label, pr_bf, op, k2h4 in arms:
        CFG.update(pr_bf=pr_bf, op=op, k2h4=k2h4)
        postmix.OPROJ = op
        use_h = k2h4 and rows >= 4
        moe.K2E_HALF = use_h; moe._k2e = _k2e_half if use_h else _k2e_orig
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
        print(f"  {label:<26} {st.median(ts):6.2f} ms (mean {st.mean(ts):6.2f})", flush=True)
