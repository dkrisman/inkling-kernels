#!/usr/bin/env python3
"""In-chain cost of each piece of a 3-row MTP verify block, measured in the real forward.

For a target function f on the block's dependency chain, variant ``dup:f`` runs f twice in
series: y1 = f(x); x' = x + 0*y1[0]; y = f(x'). Variant ``dep:f`` adds only the dependency
op (x' = x + 0*x[0]). The block-time difference dup - dep is f's cost on the chain, with the
block's numbers (and so its expert routing) unchanged. ``tiny:N`` inserts N dependent
one-op elementwise kernels per layer visit (h * 1, outside the compiled stages).

Everything runs in one process: the layers' compiled stages are rebuilt for each variant,
and variants are interleaved over rounds. Blocks verify consecutive real text through oMLX's
verify wrapper; one token is kept per block (the rest rolled back like rejected drafts), so
the context grows slowly.

  $OMLX_PY -I chaincost.py [--rounds 3] [--blocks 60]
      [--targets unitrms,norm,mix,conv,route,router,topk,experts,attn,output,preproj,mixmsg]
"""

import argparse
import collections
import os
import statistics as st
import sys
import time
import weakref
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import decode_bench as db  # noqa: E402

KERNELS = "loopmix,moe,preproj,vattn,overlap"
ACTIVE = {"mode": None, "target": None}
COUNT = collections.Counter()
# cold:f runs the extra f on the weights of the call LAG back (another layer, long evicted), so its
# cost includes the weight bytes; dup:f re-reads weights f has just touched (warm compute only).
COLD = {"projA": (3, 4, 5, 6), "projA2": (3, 4, 5, 6), "fpA": (3, 4, 5, 6), "k1": (2, 3, 4, 5, 6),
        "k2e": (2, 3, 4, 5, 6), "k2eh": (2, 3, 4, 5, 6), "k2c": (2, 3, 4, 5, 6)}
LAG = 6
RING = collections.defaultdict(lambda: collections.deque(maxlen=LAG + 1))
# alt:f runs a candidate replacement of f (same arguments) as the extra dependent call, so a new
# kernel shape is priced in the chain with the block's values unchanged (wave beta).
ALT = {}


def _alt_sdpa_matrix(q, k, v, scale, mask=None, sinks=None, **kw):
    """Fable 5 (wave alpha): the queries of each KV head as the query axis of one plain attention
    call, q [1, HK, G, D] instead of rows-as-heads [1, HK * G, 1, D]. Timing only (no sinks)."""
    hk = k.shape[1]
    g = q.shape[1] // hk
    q2 = q.reshape(1, hk, g, q.shape[-1])
    m2 = mask.reshape(1, hk, g, mask.shape[-1]) if mask is not None else None
    return mx.fast.scaled_dot_product_attention(q2, k, v, scale=scale, mask=m2)


def _alt_sdpa_mlx(q, k, v, scale, mask=None, sinks=None, **kw):
    """MLX's own SDPA on the live rows-as-heads call (what sdpa_decode replaced)."""
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)


_EMPTY = {}


def _alt_empty_grid(**kw):
    """The same grid and threadgroup size as the target kernel, every thread returning at once
    (thread 0 writes one element so the launch is not elided): what launching the grid costs."""
    k = _EMPTY.get("k")
    if k is None:
        k = _EMPTY["k"] = mx.fast.metal_kernel(
            name="fable_empty_grid", input_names=["x"], output_names=["out"],
            source="if (thread_position_in_grid.x == 0) { out[0] = x[0]; }")
    x = kw["inputs"][0]
    return k(inputs=[x], template=[("T", x.dtype)], grid=kw["grid"], threadgroup=kw["threadgroup"],
             output_shapes=[(64,)], output_dtypes=[x.dtype])


_HEAD4 = {}


def _alt_head4(self, h):
    """A 4-bit copy of the LM head (draftq.py's head4) on the verify rows: the screen of a two-stage
    head. Built once, on the model's thread."""
    if "w" not in _HEAD4:
        head = self.lm_head
        w = mx.dequantize(head.weight, head.scales, head.get("biases"), head.group_size, head.bits)
        _HEAD4["w"] = mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=4)
        mx.eval(*_HEAD4["w"])
    w4, s4, b4 = _HEAD4["w"]
    return mx.quantized_matmul(h, w4, s4, b4, transpose=True, group_size=64, bits=4)


ALT["lmhead"] = _alt_head4
for _name in ("k1g", "k2e", "projA2"):
    ALT[_name] = _alt_empty_grid
ALT["sdpad"] = _alt_sdpa_matrix
ALT["sdpas"] = ALT["sdpaf"] = _alt_sdpa_matrix
if os.environ.get("CHAIN_ALT") == "mlx":
    ALT["sdpad"] = ALT["sdpas"] = ALT["sdpaf"] = _alt_sdpa_mlx


def _alt_sdpa_nomask(q, k, v, scale, mask=None, sinks=None, **kw):
    """The live sdpa_decode call without its float mask: what the mask costs inside the attention
    (Carbon, wave beta: 91% of an 11k full-attention mask is zeros). Timing only."""
    return _ORIG_SDPA[0](q, k, v, scale, mask=None, sinks=sinks)   # the unwrapped call


_ORIG_SDPA = []
if os.environ.get("CHAIN_ALT") == "nomask":
    ALT["sdpad"] = ALT["sdpas"] = ALT["sdpaf"] = _alt_sdpa_nomask


def _first(y):
    if isinstance(y, (list, tuple)):
        return _first(y[0])
    return y


def _wrap(holder, attr, argidx, key):
    setattr(holder, attr, _make(getattr(holder, attr), argidx, key))


def _wrap_factory(holder, attr, key):
    """A function that returns the kernel to call (preproj._proj2(length)): wrap what it returns."""
    fac = getattr(holder, attr)
    setattr(holder, attr, lambda *a, **k: _make(fac(*a, **k), "inputs:0", key))


def _make(f, argidx, key):
    def g(*a, **k):
        COUNT[key] += 1
        if key in COLD:
            RING[key].append(list(k["inputs"]))
        if ACTIVE["target"] != key:
            return f(*a, **k)
        a = list(a)
        kwname = None
        if isinstance(argidx, str) and argidx.startswith("kw:"):   # keyword argument(s), first present
            kwname = next(n for n in argidx[3:].split("|") if k.get(n) is not None); x = k[kwname]
        elif isinstance(argidx, str):          # metal kernel: inputs=[...] keyword, index after ':'
            ins = list(k["inputs"]); i = int(argidx.split(":")[1]); x = ins[i]
        else:
            x = a[argidx]
        if ACTIVE["mode"] == "dup":
            y1 = _first(f(*a, **k))
            src = y1
        elif ACTIVE["mode"] == "alt":
            src = _first(ALT[key](*a, **k))
        elif ACTIVE["mode"] == "cold":
            old = RING[key][0]
            ins2 = list(k["inputs"])
            if all(old[j].shape == ins2[j].shape for j in COLD[key]):
                for j in COLD[key]:
                    ins2[j] = old[j]
            src = _first(f(*a, **dict(k, inputs=ins2)))
        else:
            src = x
        if src is None:      # the target declined (oMLX's attn_res_fused returns None): nothing to chain
            return f(*a, **k)
        x2 = x + (src.reshape(-1)[:1] * 0).astype(x.dtype)
        if kwname:
            k = dict(k, **{kwname: x2})
        elif isinstance(argidx, str):
            ins[i] = x2; k = dict(k, inputs=ins)
        else:
            a[argidx] = x2
        return f(*a, **k)

    return g


def install_targets():
    from omlx.patches.inkling2 import kernels as KN, model as M, cache as windows
    import moe
    import preproj
    T = {
        "unitrms": (M, "_unit_rms", 0),
        "norm": (M, "_norm", 1),
        "mix": (KN, "attn_res_mix", 1),
        "conv": (KN, "short_conv", 0),
        "route": (M.Inkling2MoE, "route", 1),
        "router": (M, "_row_matmul", 0),
        "topk": (KN, "route_topk", 0),
        "experts": (moe, "fused_experts", 1),
        "attn": (KN, "banded_sink_attention", 0),
        "output": (M.Inkling2Attention, "output", 1),
        "preproj": (preproj, "fused_project", 1),
        "mixmsg": (M, "_mix_messages", 0),
        "fullpre": (preproj, "_ORIG_PRE", 1),
        "append": (windows, "append", 1),
        "lmhead": (M.Model, "logits_from_hidden", 1),
    }
    T.update({"projA": (preproj, "_proj", "inputs:0"), "projB": (preproj, "_epi", "inputs:0")})
    import mlx.nn as nn
    T.update({"qlin": (nn.QuantizedLinear, "__call__", 1)})
    try:
        import vattn2
        T.update({"vattn2": (vattn2, "window_attention", 0)})
    except ImportError:
        pass
    try:
        import postmix
        T.update({"p1": (postmix, "p1", 0), "p2": (postmix, "p2", 0), "pr": (postmix, "pr", "kw:a|y")})
    except ImportError:
        pass
    # live-stack kernels (round 6)
    import attnres, loopmix, attnfuse, fullproj
    T.update({"attnres": (attnres, "attn_res_rms", 1), "k1": (moe, "_k1", "inputs:0"),
              "k2c": (moe, "_k2c", "inputs:0"), "k2e": (moe, "_k2e", "inputs:0"),
              "k2eh": (moe, "_k2e_half", "inputs:0"),   # 16-lane K2E rows (INKLING_MOE_K2E_HALF)
              "epi2": (attnfuse, "_epi", "inputs:0"),
              "sdpa": (mx.fast, "scaled_dot_product_attention", 0),
              "lmdown": (loopmix, "_down_kernel", "inputs:0"), "lmup": (loopmix, "_up_kernel", "inputs:0"),
              "fpA": (fullproj, "_proj", "inputs:0"), "fpB": (fullproj, "_epi", "inputs:0")})
    import moe_dd
    from omlx.custom_kernels.attention import fast as omlx_attn
    import vattn
    T.update({"oproj": (postmix, "gated_oproj", 1),      # gate + o_proj (INKLING_POSTMIX_OPROJ)
              "vfull": (vattn, "verify_attention_sdpa", 0)})   # full-attention visit: mask prep + sdpa
    T.update({"ks": (moe_dd, "_ks", "inputs:0"), "k2f": (moe, "_k2f", "inputs:0"),
              "k1n": (moe, "_k1n", "inputs:0"), "k1g": (moe, "_k1g", "inputs:0"),
              "sdpad": (omlx_attn, "sdpa_decode", 0)})
    # wide rows: the whole expert block (any row count), and moe_dd's K1W / K2X that 5+ row blocks use
    T.update({"fec": (moe, "fused_experts_conv", 1), "ddk1": (moe_dd, "k1", 1), "ddk2x": (moe_dd, "k2x_conv", 1)})
    # oMLX's own batched path (--batch): the pieces a [B, R] forward runs when this repo's kernels step aside
    from omlx.patches.inkling2 import fused as FU
    T.update({"routes": (M.Inkling2Experts, "routes", 1), "linear": (M, "_linear", 1),
              "qkvpost": (KN, "qkv_post", 0), "dynconv": (KN, "dynamic_conv", 0), "moeconv": (KN, "moe_short_conv", 0),
              "resfused": (KN, "attn_res_fused", 1), "longattn": (FU, "long_decode_attention", 0),
              "msgnorm": (M, "_mix_messages_normed", 0), "rowmm": (M, "_row_matmul", 0),
              "gqa": (KN, "gqa_flash_decode_attention", 0)})   # batched sliding attention (batchattn)
    COLD.update({"k2f": (2, 3), "k1n": (2, 3, 4, 5, 6), "k1g": (2, 3, 4, 5, 6), "fpA2": (3, 4, 5, 6, 7, 8)})
    _ORIG_SDPA.append(omlx_attn.sdpa_decode)
    for key, (holder, attr, idx) in T.items():
        _wrap(holder, attr, idx, key)
    # sdpas / sdpaf: the sliding-window and the full-attention calls, told apart by their key count
    # (meaningful at a context well above the window: CHAIN_CTX=11000)
    inner = omlx_attn.sdpa_decode
    g_s, g_f = _make(inner, 0, "sdpas"), _make(inner, 0, "sdpaf")
    cut = int(os.environ.get("CHAIN_FULL_MIN", "2048"))
    omlx_attn.sdpa_decode = lambda q, k, *a, **kw: (g_f if k.shape[2] >= cut else g_s)(q, k, *a, **kw)
    T["sdpas"] = T["sdpaf"] = None
    # kernels handed out by a factory (kernel A2: one kernel per register mode)
    _wrap_factory(preproj, "_proj2", "projA2")
    _wrap_factory(fullproj, "_proj2", "fpA2")
    T["projA2"] = T["fpA2"] = None
    # tiny dependent kernels per visit
    orig_call = M.Inkling2Layer.__call__
    one = {}

    def call(self, h, blocks, cache=None, bank=None, tau=None):
        if ACTIVE["mode"] == "tiny":
            c = one.setdefault(h.dtype, mx.array(1.0, dtype=h.dtype))
            for _ in range(ACTIVE["target"]):
                h = h * c
        return orig_call(self, h, blocks, cache=cache, bank=bank, tau=tau)

    M.Inkling2Layer.__call__ = call
    return list(T)


def rebuild(tm):
    from omlx.patches.inkling2 import model as M
    for layer in tm.layers:
        p = weakref.proxy(layer)
        layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
        layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
        layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--blocks", type=int, default=60)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--targets", default="")
    ap.add_argument("--tiny", default="2,4")
    ap.add_argument("--kernels", default=KERNELS)
    ap.add_argument("--batch", type=int, default=1, help="B sequences on one merged cache: [B, rows] blocks")
    a = ap.parse_args()

    model, tok = db.load()
    db.install_kernels(model, a.kernels)
    # the batched path's live pieces (as fable_bxr.py), so --batch profiles what production runs
    for env, mod in (("INKLING_EXPERT_PAD", "exppad"), ("INKLING_BATCH_KERNELS", "batchkern"),
                     ("INKLING_EXPERT_SPLITK", "expsplit"), ("INKLING_ROWMM_SPLITK", "rowsplit"),
                     ("INKLING_PROJ_FUSE", "projfuse")):
        if os.environ.get(env):
            __import__(mod).install()
    names = install_targets()
    targets = [t for t in (a.targets.split(",") if a.targets else names) if t]
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    tm = model.model
    text = open(Path(__file__).resolve().parent / "NOTES.md").read()
    toks = tok.encode(text) * 4
    ctx = int(os.environ.get("CHAIN_CTX", "1024"))
    while len(toks) < ctx + 4096 + 997 * a.batch:
        toks = toks * 2
    B = a.batch
    offs = [997 * b for b in range(B)]               # B sequences: the text at different offsets

    def prefilled(off):
        c = make_prompt_cache(model)
        for i in range(0, ctx, 4096):                # prefill in chunks
            mx.eval(model(mx.array([toks[off + i:off + min(ctx, i + 4096)]]), cache=c))
        return c

    if B == 1:
        cache = prefilled(0)
    else:
        rows_c = [prefilled(o) for o in offs]
        cache = [type(rows_c[0][j]).merge([rc[j] for rc in rows_c]) for j in range(len(rows_c[0]))]
        cache = model.restore_cache(cache) if hasattr(model, "restore_cache") else cache
    pos = [ctx]

    def blk_at(p):
        return mx.array([toks[o + p:o + p + a.rows] for o in offs])

    def roll():
        model.mtp_partial_rollback(cache, 0 if B == 1 else [0] * B, a.rows - 1)

    def block():
        p = pos[0]
        blk = blk_at(p)
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        dt = time.perf_counter() - t0
        roll()
        pos[0] = p + 1
        return dt

    # calls per block (compile off so every visit calls through)
    mx.disable_compile()
    block()   # the first block after the prefill resizes the windows (attnfuse falls back once): not counted
    COUNT.clear(); block(); counts = dict(COUNT)
    mx.enable_compile()
    print("calls per block:", {t: counts.get(t, 0) for t in targets})

    def pipe(n):
        """GPU-bound ms/block: block s+1 is built while block s runs."""
        outs = []
        t0 = time.perf_counter()
        for _ in range(n):
            p = pos[0]
            out = bg._call_backbone_captured(model, blk_at(p), cache,
                                             n_confirmed=1, capture_layer_ids=None)[0]
            mx.async_eval(out)
            roll()
            pos[0] = p + 1
            outs.append(out)
            if len(outs) > 2:
                mx.eval(outs.pop(0))
        mx.eval(outs)
        return 1000 * (time.perf_counter() - t0) / n

    variants = [("base", None, None)]
    variants += [(f"tiny{n}", "tiny", int(n)) for n in a.tiny.split(",") if n]
    for t in targets:
        variants += [(f"dep:{t}", "dep", t), (f"dup:{t}", "dup", t)]
        if t in COLD:
            variants += [(f"cold:{t}", "cold", t)]
        if t in ALT and os.environ.get("CHAIN_ALT"):
            variants += [(f"alt:{t}", "alt", t)]
    res = collections.defaultdict(list)
    for r in range(a.rounds):
        for label, mode, tgt in variants:
            ACTIVE["mode"], ACTIVE["target"] = mode, tgt
            rebuild(tm)
            for _ in range(6):
                block()
            ts = [block() for _ in range(a.blocks)]
            res[label].append(1000 * st.median(ts))
            if label == "base":
                res["pipe"].append(pipe(a.blocks))
                print(f"r{r} pipelined      {res['pipe'][-1]:6.2f} ms", flush=True)
            print(f"r{r} {label:14s} {res[label][-1]:6.2f} ms  (ctx {pos[0]})", flush=True)
        ACTIVE["mode"] = ACTIVE["target"] = None
    base = st.median(res["base"])
    print(f"\nbase {base:.2f} ms/block synced, {st.median(res['pipe']):.2f} pipelined (median of rounds)")
    for n in a.tiny.split(","):
        if n:
            d = st.median(res[f"tiny{n}"]) - base
            print(f"tiny x{n}/visit: +{d:.2f} ms/block -> {1000 * d / (48 * int(n)):.1f} us per dependent tiny kernel")
    for t in targets:
        dep = st.median(res[f"dep:{t}"]); dup = st.median(res[f"dup:{t}"])
        n = counts.get(t, 0)
        per = 1000 * (dup - dep) / n if n else float("nan")
        cold = ""
        if t in COLD and n:
            cold = f"   cold {1000 * (st.median(res[f'cold:{t}']) - dep) / n:6.1f} us/call"
        if f"alt:{t}" in res and n:
            cold += f"   alt {1000 * (st.median(res[f'alt:{t}']) - dep) / n:6.1f} us/call"
        print(f"{t:8s} calls {n:3d}  dep {dep - base:+.2f}  dup-dep {dup - dep:+.2f} ms/block  -> {per:6.1f} us/call{cold}")


if __name__ == "__main__":
    main()
