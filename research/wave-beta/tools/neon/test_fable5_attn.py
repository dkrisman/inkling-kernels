#!/usr/bin/env python3
"""Test Question B & H: Fable's Idea 5 — reshape q to [1, 8, 3*L, 128] so MLX routes to
steel_attention_nax (M5 NAX matrix attention), vs oMLX sdpa_decode, vs stock MLX SDPA,
inside the real live verify block at rows=2,3,4 and ctx=1024,11000.
Also verifies exactness (max abs diff and KL vs omlx sdpa_decode).
"""
import os, sys, time, statistics as st
from pathlib import Path
import mlx.core as mx

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)

# First: unit test exactness & dispatch of reshaped [1, 8, 3*L, 128] with sinks!
from omlx.custom_kernels.attention.fast import sdpa_decode

print("=== 1. Unit exactness check of [1, 8, G*L, 128] matrix SDPA vs sdpa_decode ===", flush=True)
for L in (2, 3, 4):
    for S in (1027, 11003):
        hq, hkv, d = 24, 8, 128
        g = hq // hkv  # 3
        nq = g * L     # 6, 9, 12
        q = mx.random.normal((1, hq * L, 1, d)).astype(mx.bfloat16) * 0.2
        k = mx.random.normal((1, hkv, S, d)).astype(mx.bfloat16) * 0.2
        v = mx.random.normal((1, hkv, S, d)).astype(mx.bfloat16) * 0.2
        mask = mx.random.normal((1, hq * L, 1, S)).astype(mx.bfloat16) * 0.1
        sinks = mx.random.normal((hq * L,)).astype(mx.bfloat16) * 0.5
        mx.eval(q, k, v, mask, sinks)
        scale = d ** -0.5

        ref = sdpa_decode(q, k, v, scale, mask=mask, sinks=sinks)

        # Reshape: [1, hkv*nq, 1, d] -> [1, hkv, nq, d] (ZERO-COPY reshape!)
        # Mask: [1, hkv*nq, 1, S] -> [1, hkv, nq, S] (ZERO-COPY reshape!)
        # Sinks: mlx SDPA sinks has shape (num_heads,) = (hkv,)! It does NOT support per-query-row sinks!
        # Wait: Fable 5 proposed a reserved zero key column with mask = sink! Let's test BOTH:
        # (a) appended 1 zero key/value column (or pre-allocated slot 0 in k/v!) with mask column = sink / 1.0!
        # Wait: in softmax(Q K^T * scale + mask): if K_sink = 0 and V_sink = 0, then Q.K_sink * scale + sink_val = sink_val!
        # So appending 1 zero K/V column (or reserving slot 0 in the window buffer!) reproduces per-(head,row) sinks EXACTLY!
        q_m = q.reshape(1, hkv, nq, d)
        z_kv = mx.zeros((1, hkv, 1, d), dtype=mx.bfloat16)
        k_m = mx.concatenate([k, z_kv], axis=2)
        v_m = mx.concatenate([v, z_kv], axis=2)
        m_m = mx.concatenate([mask.reshape(1, hkv, nq, S), sinks.reshape(1, hkv, nq, 1)], axis=3)
        out_m = mx.fast.scaled_dot_product_attention(q_m, k_m, v_m, scale=scale, mask=m_m)
        out_m = out_m.reshape(1, hq * L, 1, d)
        mx.eval(ref, out_m)
        diff = mx.abs(ref.astype(mx.float32) - out_m.astype(mx.float32))
        print(f"  L={L} S={S:5d}: max_diff={diff.max().item():.5f} mean_diff={diff.mean().item():.6f}", flush=True)

# 2. In-model benchmark (real verify block, Max GPU clock!) comparing:
#    - omlx sdpa_decode (live)
#    - matrix SDPA [1, 8, 3*L, 128] (with pre-zeroed extra slot in kview/vview or concat)
#    - matrix SDPA without concat (simulating reserved zero slot at index 0 of KV buffer!)
print("\n=== 2. In-model verify block benchmark (live stack, rows=2,3,4, ctx=1024 & 11000) ===", flush=True)
import decode_bench as db
model, tok = db.load()
db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.custom_kernels.attention import fast as omlx_attn

MODE = ["omlx"]
_orig_sdpad = omlx_attn.sdpa_decode
_zero_kv = mx.zeros((1, 8, 1, 128), dtype=mx.bfloat16)
mx.eval(_zero_kv)

def _hook_sdpa(q, k, v, scale, causal=False, mask=None, sinks=None, **kw):
    if MODE[0] == "omlx":
        return _orig_sdpad(q, k, v, scale, causal=causal, mask=mask, sinks=sinks, **kw)
    # q: [1, 24*L, 1, 128], k/v: [1, 8, S, 128], mask: [1, 24*L, 1, S], sinks: [24*L]
    hkv = k.shape[1]
    nq = q.shape[1] // hkv
    S = k.shape[2]
    d = q.shape[3]
    qm = q.reshape(1, hkv, nq, d)
    if MODE[0] == "mat_nocat":
        # Upper-bound speed if zero sink slot is already inside K/V buffer & mask (zero concat cost!)
        mm = mask.reshape(1, hkv, nq, S)
        out = mx.fast.scaled_dot_product_attention(qm, k, v, scale=scale, mask=mm)
    elif MODE[0] == "mat_cat":
        km = mx.concatenate([k, _zero_kv], axis=2)
        vm = mx.concatenate([v, _zero_kv], axis=2)
        mm = mx.concatenate([mask.reshape(1, hkv, nq, S), sinks.reshape(1, hkv, nq, 1)], axis=3)
        out = mx.fast.scaled_dot_product_attention(qm, km, vm, scale=scale, mask=mm)
    elif MODE[0] == "mat_nomask":
        # Upper-bound speed of steel_attention_nax with NO float mask (causal only — tests mask read overhead!)
        out = mx.fast.scaled_dot_product_attention(qm, k, v, scale=scale)
    elif MODE[0] == "omlx_nomask":
        # Upper-bound speed of sdpa_decode with NO float mask (tests mask overhead in sdpa_decode!)
        return _orig_sdpad(q, k, v, scale, causal=False, mask=None, sinks=sinks, **kw)
    return out.reshape(1, hkv * nq, 1, d)

omlx_attn.sdpa_decode = _hook_sdpa
import attnfuse, vattn
# Ensure both attnfuse and vattn call through omlx_attn.sdpa_decode (they import it dynamically!)

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 16

for ctx in (1024, 11000):
    cache = make_prompt_cache(model)
    for s in range(0, ctx, 2048):
        e = min(ctx, s + 2048)
        mx.eval(model(mx.array([toks[s:e]]), cache=cache), [c.state for c in cache if hasattr(c, "state")])
    print(f"\n--- CTX = {ctx} ---", flush=True)
    for rows in (2, 3, 4):
        res = []
        for mode in ("omlx", "mat_nocat", "mat_cat", "mat_nomask", "omlx_nomask"):
            MODE[0] = mode
            pos = ctx
            for _ in range(5):
                mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
                model.mtp_partial_rollback(cache, 0, rows - 1); pos += 1
            ts = []
            for _ in range(40):
                t0 = time.perf_counter()
                mx.eval(bg._call_backbone_captured(model, mx.array([toks[pos:pos+rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0])
                ts.append(1000 * (time.perf_counter() - t0))
                model.mtp_partial_rollback(cache, 0, rows - 1); pos += 1
            res.append(f"{mode}={st.median(ts):5.2f}ms")
        print(f"  rows={rows}: " + " | ".join(res), flush=True)
