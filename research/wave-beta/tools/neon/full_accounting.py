#!/usr/bin/env python3
"""Full accounting of the unhooked ~2.4 ms (Question D) and the +1.1 ms 11k context penalty (Question H)
using chaincost's dup-dep / cold-dep method inside real 3- and 4-row live verify blocks.
"""
import collections, os, sys, time, statistics as st, weakref
from pathlib import Path
import mlx.core as mx

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db

model, tok = db.load()
kernels = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
db.install_kernels(model, kernels)

from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.inkling2 import model as M, kernels as KN
import attnfuse, vattn, preproj, fullproj, moe, postmix, attnres, loopmix
from omlx.custom_kernels.attention import fast as omlx_attn

ACTIVE = {"mode": None, "target": None}
COUNT = collections.Counter()
RING = collections.defaultdict(lambda: collections.deque(maxlen=7))

def _first(y):
    return _first(y[0]) if isinstance(y, (list, tuple)) else y

# Wrap unhooked targets carefully
# 1. attn.output (gate + o_proj): split into warm dup and cold (swapping o_proj weights from 6 layers back)
_orig_output = M.Inkling2Attention.output
def _wrap_output(self, out, gate):
    COUNT["output"] += 1
    RING["output"].append(self.o_proj)
    if ACTIVE["target"] != "output":
        return _orig_output(self, out, gate)
    if ACTIVE["mode"] == "dup":
        y1 = _orig_output(self, out, gate)
        src = y1
    elif ACTIVE["mode"] == "cold":
        old_proj = RING["output"][0]
        orig_proj = self.o_proj
        try:
            self.o_proj = old_proj
            src = _orig_output(self, out, gate)
        finally:
            self.o_proj = orig_proj
    else:
        src = out
    out2 = out + (src.reshape(-1)[:1] * 0).astype(out.dtype)
    return _orig_output(self, out2, gate)
M.Inkling2Attention.output = _wrap_output

# 2. attnfuse._epi (39 calls)
_orig_epi2 = attnfuse._epi
def _wrap_epi2(*a, **k):
    COUNT["epi2"] += 1
    if ACTIVE["target"] != "epi2":
        return _orig_epi2(*a, **k)
    ins = list(k["inputs"])
    x = ins[0]
    src = _first(_orig_epi2(*a, **k)) if ACTIVE["mode"] == "dup" else x
    ins[0] = x + (src.reshape(-1)[:1] * 0).astype(x.dtype)
    return _orig_epi2(*a, **dict(k, inputs=ins))
attnfuse._epi = _wrap_epi2

# 3. vattn._K["prep"] via verify_attention_sdpa (9 calls: layer 0 + 8 full)
_orig_vsdpa = vattn.verify_attention_sdpa
def _wrap_vattn_prep(q, k, v, rel, sink, scale, window):
    is_full = (not window)
    key = "vprep_full" if is_full else "vprep_l0"
    COUNT[key] += 1
    _, hq, L, d = q.shape
    S = int(k.shape[2]); R = int(rel.shape[-1])
    if "prep" not in vattn._K:
        vattn._K["prep"] = mx.fast.metal_kernel(name="ik_vattn_prep", input_names=["q", "rel", "sink", "kshape"],
                                                output_names=["mask", "qo", "so"], source=vattn._PREP,
                                                ensure_row_contiguous=False)
    kshape = mx.array([1, int(k.shape[1]), S, d], dtype=mx.int32)
    n = max(hq * L * S, hq * L * 128)
    def run_prep(qin):
        return vattn._K["prep"](inputs=[qin, rel, sink, kshape],
                                template=[("HQ", hq), ("L", L), ("W", int(window or 0)), ("R", R), ("OUT_T", q.dtype)],
                                grid=(n, 1, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(1, hq * L, 1, S), (1, hq * L, 1, d), (hq * L,)],
                                output_dtypes=[q.dtype, q.dtype, q.dtype])
    if ACTIVE["target"] == key:
        src = run_prep(q)[0] if ACTIVE["mode"] == "dup" else q
        q = q + (src.reshape(-1)[:1] * 0).astype(q.dtype)
    mask, qo, so = run_prep(q)
    sdpa_key = "sdpad_full" if is_full else "sdpad_l0"
    COUNT[sdpa_key] += 1
    if ACTIVE["target"] == sdpa_key:
        src = omlx_attn.sdpa_decode(qo, k, v, scale, mask=mask, sinks=so) if ACTIVE["mode"] == "dup" else qo
        qo = qo + (src.reshape(-1)[:1] * 0).astype(qo.dtype)
    out = omlx_attn.sdpa_decode(qo, k, v, scale, mask=mask, sinks=so)
    return out.reshape(1, hq, L, d)
vattn.verify_attention_sdpa = _wrap_vattn_prep

# 4. sdpad_sliding (39 calls inside attnfuse)
_orig_sdpad = omlx_attn.sdpa_decode
def _wrap_sdpad_sliding(qo, k, v, scale, *a, **kw):
    # Note: vattn_prep calls _orig_sdpad? Wait: vattn_prep above calls omlx_attn.sdpa_decode!
    # So distinguish by shape or call stack? Easiest: check k.shape[2] <= 1040? No, at 1k full is also 1027!
    # Instead, let _wrap_vattn_prep call _orig_sdpad directly!
    COUNT["sdpad_sl"] += 1
    if ACTIVE["target"] == "sdpad_sl":
        src = _orig_sdpad(qo, k, v, scale, *a, **kw) if ACTIVE["mode"] == "dup" else qo
        qo = qo + (src.reshape(-1)[:1] * 0).astype(qo.dtype)
    return _orig_sdpad(qo, k, v, scale, *a, **kw)
# Fix _wrap_vattn_prep to call _orig_sdpad directly
def _wrap_vattn_prep2(q, k, v, rel, sink, scale, window):
    is_full = (not window)
    key = "vprep_full" if is_full else "vprep_l0"
    COUNT[key] += 1
    _, hq, L, d = q.shape
    S = int(k.shape[2]); R = int(rel.shape[-1])
    if "prep" not in vattn._K:
        vattn._K["prep"] = mx.fast.metal_kernel(name="ik_vattn_prep", input_names=["q", "rel", "sink", "kshape"],
                                                output_names=["mask", "qo", "so"], source=vattn._PREP,
                                                ensure_row_contiguous=False)
    kshape = mx.array([1, int(k.shape[1]), S, d], dtype=mx.int32)
    n = max(hq * L * S, hq * L * 128)
    def run_prep(qin):
        return vattn._K["prep"](inputs=[qin, rel, sink, kshape],
                                template=[("HQ", hq), ("L", L), ("W", int(window or 0)), ("R", R), ("OUT_T", q.dtype)],
                                grid=(n, 1, 1), threadgroup=(256, 1, 1),
                                output_shapes=[(1, hq * L, 1, S), (1, hq * L, 1, d), (hq * L,)],
                                output_dtypes=[q.dtype, q.dtype, q.dtype])
    if ACTIVE["target"] == key:
        src = run_prep(q)[0] if ACTIVE["mode"] == "dup" else q
        q = q + (src.reshape(-1)[:1] * 0).astype(q.dtype)
    mask, qo, so = run_prep(q)
    sdpa_key = "sdpad_full" if is_full else "sdpad_l0"
    COUNT[sdpa_key] += 1
    if ACTIVE["target"] == sdpa_key:
        src = _orig_sdpad(qo, k, v, scale, mask=mask, sinks=so) if ACTIVE["mode"] == "dup" else qo
        qo = qo + (src.reshape(-1)[:1] * 0).astype(qo.dtype)
    out = _orig_sdpad(qo, k, v, scale, mask=mask, sinks=so)
    return out.reshape(1, hq, L, d)
vattn.verify_attention_sdpa = _wrap_vattn_prep2
omlx_attn.sdpa_decode = _wrap_sdpad_sliding

# 5. layer 0 _pre (1 call), final_tail (final_input + final norm + logit_tail), logit_tail alone, embed, kv_update
_orig_pre = M.Inkling2Layer._pre
def _wrap_pre(self, h, blocks, ks, vs, tau=None, messages=None):
    if self.layer_idx == 0:
        COUNT["layer0_pre"] += 1
        if ACTIVE["target"] == "layer0_pre":
            src = _orig_pre(self, h, blocks, ks, vs, tau, messages)[0] if ACTIVE["mode"] == "dup" else h
            h = h + (src.reshape(-1)[:1] * 0).astype(h.dtype)
    return _orig_pre(self, h, blocks, ks, vs, tau, messages)
M.Inkling2Layer._pre = _wrap_pre

_orig_ltail = M._logit_tail_compiled
def _wrap_ltail(logits, cap, bias):
    COUNT["logit_tail"] += 1
    if ACTIVE["target"] == "logit_tail":
        src = _orig_ltail(logits, cap, bias) if ACTIVE["mode"] == "dup" else logits
        logits = logits + (src.reshape(-1)[:1] * 0).astype(logits.dtype)
    return _orig_ltail(logits, cap, bias)
M._logit_tail_compiled = _wrap_ltail

_orig_final_in = model.model.final_input.__call__
# Wrap logits_from_hidden to separate lmhead vs logit_tail
_orig_lm = M.Model.logits_from_hidden
def _wrap_lm(self, h):
    COUNT["lm_total"] += 1
    if ACTIVE["target"] == "lm_total":
        src = _orig_lm(self, h) if ACTIVE["mode"] == "dup" else h
        h = h + (src.reshape(-1)[:1] * 0).astype(h.dtype)
    return _orig_lm(self, h)
M.Model.logits_from_hidden = _wrap_lm

from mlx_lm.models.cache import KVCache
_orig_uaf = KVCache.update_and_fetch
def _wrap_uaf(self, keys, values):
    COUNT["kv_update"] += 1
    if ACTIVE["target"] == "kv_update":
        if ACTIVE["mode"] == "dup":
            # can't mutate offset twice; just copy keys/values via concat dummy? Skip dup, just time slice update via offset restore
            old_off = self.offset
            k1, _ = _orig_uaf(self, keys, values)
            self.offset = old_off
            src = k1
        else:
            src = keys
        keys = keys + (src.reshape(-1)[:1] * 0).astype(keys.dtype)
    return _orig_uaf(self, keys, values)
KVCache.update_and_fetch = _wrap_uaf

def rebuild(tm):
    for layer in tm.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 16

def run_suite(ctx_len, rows, targets, cold_targets=(), rounds=2, blocks=45):
    cache = make_prompt_cache(model)
    for s in range(0, ctx_len, 2048):
        e = min(ctx_len, s + 2048)
        out = model(mx.array([toks[s:e]]), cache=cache)
        mx.eval(out, [c.state for c in cache if hasattr(c, "state")])
    pos = [ctx_len]
    def block():
        p = pos[0]
        blk = mx.array([toks[p:p + rows]])
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        dt = time.perf_counter() - t0
        model.mtp_partial_rollback(cache, 0, rows - 1)
        pos[0] = p + 1
        return dt

    # Warmup 2 blocks so attnfuse window buffer is allocated, THEN count calls on block 3!
    for _ in range(3):
        block()
    mx.disable_compile(); COUNT.clear(); block(); counts = dict(COUNT); mx.enable_compile()
    print(f"\n================ CTX={ctx_len} ROWS={rows} ================", flush=True)
    print("calls:", {t: counts.get(t, 0) for t in targets}, flush=True)

    variants = [("base", None, None)]
    for t in targets:
        variants += [(f"dep:{t}", "dep", t), (f"dup:{t}", "dup", t)]
        if t in cold_targets:
            variants += [(f"cold:{t}", "cold", t)]
    res = collections.defaultdict(list)
    for r in range(rounds):
        for label, mode, tgt in variants:
            ACTIVE["mode"], ACTIVE["target"] = mode, tgt
            rebuild(model.model)
            for _ in range(5):
                block()
            ts = [block() for _ in range(blocks)]
            res[label].append(1000 * st.median(ts))
        ACTIVE["mode"] = ACTIVE["target"] = None
    base = st.median(res["base"])
    print(f"base synced = {base:.2f} ms", flush=True)
    tot = 0.0
    for t in targets:
        dep = st.median(res[f"dep:{t}"]); dup = st.median(res[f"dup:{t}"])
        n = counts.get(t, 0)
        delta = dup - dep
        per = 1000 * delta / n if n else float("nan")
        cs = ""
        if t in cold_targets and n:
            cdelta = st.median(res[f"cold:{t}"]) - dep
            cs = f"  cold {cdelta:+.2f} ms ({1000*cdelta/n:5.1f} us/call)"
            tot += cdelta
        else:
            tot += delta
        print(f"  {t:<12} calls={n:2d}  dup-dep={delta:+.2f} ms ({per:5.1f} us/call){cs}", flush=True)
    print(f"  SUM of measured targets: {tot:.2f} ms", flush=True)

run_suite(1024, 3, ["output", "epi2", "vprep_full", "vprep_l0", "sdpad_sl", "sdpad_full", "sdpad_l0", "layer0_pre", "logit_tail", "kv_update"], cold_targets=("output",))
run_suite(1024, 4, ["output", "epi2", "vprep_full", "sdpad_sl", "sdpad_full", "logit_tail"], cold_targets=("output",))
run_suite(11000, 3, ["vprep_full", "sdpad_full", "kv_update"])
run_suite(11000, 4, ["vprep_full", "sdpad_full", "kv_update"])
