#!/usr/bin/env python3
"""Step 2 diagnostic audit:
1. Device architecture & sdpa_decode 1-pass vs 2-pass dispatch check on M5 Ultra.
2. Full verify-block accounting at ctx=1024 (rows=3 and rows=4), hooking all previously
   unhooked pieces (attn.output / o_proj warm+cold, attnfuse._epi after warmup, layer 0,
   loop_message, final_input+norm+logit_tail, vattn_prep, sdpad_slid vs sdpad_full).
3. Overlap schedule sweep (synced vs pipelined) to isolate the 1.7 ms host/early-submit gap.
4. 11k context (ctx=11264) block accounting (rows=3 and rows=4) to locate the +0.8-1.05 ms delta.
"""
import collections
import os
import statistics as st
import sys
import time
import weakref
from pathlib import Path

# Set production environment before importing kernels
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1000")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "4000")
os.environ.setdefault("INKLING_OVERLAP_EARLY", "1,2")
os.environ.setdefault("INKLING_ATTNFUSE_ATTN", "omlx")
os.environ.setdefault("INKLING_VATTN_ATTN", "omlx")
os.environ.setdefault("INKLING_MOE_FAST", "1")
os.environ.setdefault("INKLING_MOE_DD_FAST", "1")
os.environ.setdefault("INKLING_MOE_DD", "x")
os.environ.setdefault("INKLING_PREPROJ_A2", "1")
os.environ.setdefault("INKLING_FULLPROJ_A2", "3")
os.environ.setdefault("INKLING_MOE_K1N", "1")
os.environ.setdefault("INKLING_MOE_K1G", "2")

REPO = Path("~/src/inkling-kernels")
sys.path.insert(0, str(REPO))

import mlx.core as mx
import mlx.nn as nn
import decode_bench as db

LIVE_KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def check_device_and_sdpa():
    info = mx.device_info()
    arch = str(info.get("architecture", ""))
    devc = arch[-1] if arch else "?"
    print("=== 1. DEVICE & SDPA_DECODE DISPATCH ===")
    print(f"device_info: {info}")
    print(f"arch={arch!r}, devc={devc!r}")
    from omlx.custom_kernels.attention.fast import sdpa_decode
    from omlx.custom_kernels.nax_skinny_qmm import gpu_cores
    print(f"detected gpu_cores={gpu_cores()}")

    # Micro-check S=1023 (1-pass if devc=='d') vs S=1024 (2-pass if devc=='d')
    for L in (3, 4):
        for S in (1020, 1023, 1024, 1028, 11264):
            q = mx.random.normal((1, 24 * L, 1, 128)).astype(mx.bfloat16)
            k = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16)
            v = mx.random.normal((1, 8, S, 128)).astype(mx.bfloat16)
            mask = mx.zeros((1, 24 * L, 1, S), dtype=mx.bfloat16)
            sinks = mx.zeros((24 * L,), dtype=mx.bfloat16)
            mx.eval(q, k, v, mask, sinks)
            for _ in range(10):
                mx.eval(sdpa_decode(q, k, v, 128**-0.5, mask=mask, sinks=sinks))
            t0 = time.perf_counter()
            outs = []
            for _ in range(200):
                q2 = q if not outs else q + (outs[-1].reshape(-1)[:1] * 0)
                outs.append(sdpa_decode(q2, k, v, 128**-0.5, mask=mask, sinks=sinks))
            mx.eval(outs[-1])
            us_mask = (time.perf_counter() - t0) * 1e6 / 200

            # Also without mask
            for _ in range(10):
                mx.eval(sdpa_decode(q, k, v, 128**-0.5, sinks=sinks))
            t0 = time.perf_counter()
            outs = []
            for _ in range(200):
                q2 = q if not outs else q + (outs[-1].reshape(-1)[:1] * 0)
                outs.append(sdpa_decode(q2, k, v, 128**-0.5, sinks=sinks))
            mx.eval(outs[-1])
            us_nomask = (time.perf_counter() - t0) * 1e6 / 200
            print(f"  sdpa_decode chained L={L} S={S:5d}: with_mask={us_mask:5.1f} us, nomask={us_nomask:5.1f} us")


def run_accounting(model, tok):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.inkling2 import kernels as KN, model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.custom_kernels.attention import fast as omlx_attn
    import attnfuse, attnres, fullproj, loopmix, moe, overlap, postmix, preproj, vattn

    ACTIVE = {"mode": None, "target": None}
    COUNT = collections.Counter()
    LAG = 6
    RING = collections.defaultdict(lambda: collections.deque(maxlen=LAG + 1))

    def _first(y):
        while isinstance(y, (list, tuple)):
            y = y[0]
        return y

    # Hook attn.output (gate + o_proj) with cold o_proj support!
    orig_output = M.Inkling2Attention.output

    def wrapped_output(self, out, gate):
        COUNT["output"] += 1
        RING["output"].append(self.o_proj)
        if ACTIVE["target"] != "output":
            return orig_output(self, out, gate)
        if ACTIVE["mode"] == "dup":
            src = orig_output(self, out, gate)
        elif ACTIVE["mode"] == "cold":
            old_proj = RING["output"][0]
            saved = self.o_proj
            self.o_proj = old_proj
            try:
                src = orig_output(self, out, gate)
            finally:
                self.o_proj = saved
        else:
            src = out
        out2 = out + (src.reshape(-1)[:1] * 0).astype(out.dtype)
        return orig_output(self, out2, gate)

    M.Inkling2Attention.output = wrapped_output

    # Hook attnfuse._epi (sliding epilogue + mask + window append)
    orig_epi2 = attnfuse._epi

    def wrapped_epi2(*a, **k):
        COUNT["epi2"] += 1
        if ACTIVE["target"] != "epi2":
            return orig_epi2(*a, **k)
        ins = list(k["inputs"])
        x = ins[0]
        src = _first(orig_epi2(*a, **k)) if ACTIVE["mode"] == "dup" else x
        ins[0] = x + (src.reshape(-1)[:1] * 0).astype(x.dtype)
        return orig_epi2(*a, **dict(k, inputs=ins))

    attnfuse._epi = wrapped_epi2

    # Hook sdpa_decode separately for sliding (attnfuse) vs full/layer0 (vattn)
    orig_sdpa = omlx_attn.sdpa_decode

    def make_sdpa_hook(key):
        def f(q, k, v, scale, *a, **kw):
            COUNT[key] += 1
            if ACTIVE["target"] != key:
                return orig_sdpa(q, k, v, scale, *a, **kw)
            src = orig_sdpa(q, k, v, scale, *a, **kw) if ACTIVE["mode"] == "dup" else q
            q2 = q + (src.reshape(-1)[:1] * 0).astype(q.dtype)
            return orig_sdpa(q2, k, v, scale, *a, **kw)
        return f

    # Replace inside vattn and attnfuse by patching omlx_attn.sdpa_decode based on mask width or caller
    sdpa_slid = make_sdpa_hook("sdpad_slid")
    sdpa_full = make_sdpa_hook("sdpad_full")

    # Patch attnfuse._call to tag sliding sdpa vs vattn
    IN_SLID = [False]
    orig_af_call = attnfuse._call

    def af_call(self, *a, **kw):
        IN_SLID[0] = True
        try:
            return orig_af_call(self, *a, **kw)
        finally:
            IN_SLID[0] = False

    attnfuse._call = af_call
    # Note: overlap._ORIG_LAYER points to attnfuse._call! Update it:
    if overlap._ORIG_LAYER is orig_af_call:
        overlap._ORIG_LAYER = af_call

    def dispatch_sdpa(q, k, v, scale, *a, **kw):
        if IN_SLID[0]:
            return sdpa_slid(q, k, v, scale, *a, **kw)
        return sdpa_full(q, k, v, scale, *a, **kw)

    omlx_attn.sdpa_decode = dispatch_sdpa

    # Hook vattn._K["prep"] (full-attention & layer-0 mask + qo + so prep)
    vattn.verify_attention_sdpa(
        mx.zeros((1, 24, 3, 128), dtype=mx.bfloat16),
        mx.zeros((1, 8, 16, 128), dtype=mx.bfloat16),
        mx.zeros((1, 8, 16, 128), dtype=mx.bfloat16),
        mx.zeros((1, 3, 24, 16), dtype=mx.bfloat16),
        mx.zeros((1, 3, 24), dtype=mx.bfloat16),
        128**-0.5,
        0,
    )
    orig_vprep = vattn._K["prep"]

    def wrapped_vprep(*a, **k):
        COUNT["vprep"] += 1
        if ACTIVE["target"] != "vprep":
            return orig_vprep(*a, **k)
        ins = list(k["inputs"])
        x = ins[0]
        src = _first(orig_vprep(*a, **k)) if ACTIVE["mode"] == "dup" else x
        ins[0] = x + (src.reshape(-1)[:1] * 0).astype(x.dtype)
        return orig_vprep(*a, **dict(k, inputs=ins))

    vattn._K["prep"] = wrapped_vprep

    # Hook layer 0 _pre (which runs stock!)
    orig_pre0 = preproj._ORIG_PRE

    def wrapped_pre0(self, h, blocks, ks, vs, tau=None, messages=None):
        if self.layer_idx == 0:
            COUNT["layer0_pre"] += 1
            if ACTIVE["target"] == "layer0_pre":
                if ACTIVE["mode"] == "dup":
                    src = orig_pre0(self, h, blocks, ks, vs, tau, messages)[0]
                else:
                    src = h
                h = h + (src.reshape(-1)[:1] * 0).astype(h.dtype)
        return orig_pre0(self, h, blocks, ks, vs, tau, messages)

    preproj._ORIG_PRE = wrapped_pre0

    # Hook loop_message (24 calls per block) & final_input (1 call per block)
    orig_ar_call = M.AttnResQuery.__call__

    def wrapped_ar_call(self, blocks, partial_n):
        key = "loop_msg" if self.query.shape[0] == 4 else "attnres_stock"
        COUNT[key] += 1
        if ACTIVE["target"] != key:
            return orig_ar_call(self, blocks, partial_n)
        src = orig_ar_call(self, blocks, partial_n) if ACTIVE["mode"] == "dup" else partial_n
        p2 = partial_n + (src.reshape(-1)[:1] * 0).astype(partial_n.dtype)
        return orig_ar_call(self, blocks, p2)

    M.AttnResQuery.__call__ = wrapped_ar_call

    # Hook lmhead (with cold not needed since it's 463 MB once per block, wait: consecutive dup IS warm in 96MB SLC only for ~20% of 463MB!)
    orig_lmhead = M.Model.logits_from_hidden

    def wrapped_lmhead(self, h):
        COUNT["lmhead"] += 1
        if ACTIVE["target"] != "lmhead":
            return orig_lmhead(self, h)
        src = orig_lmhead(self, h) if ACTIVE["mode"] == "dup" else h
        h2 = h + (src.reshape(-1)[:1] * 0).astype(h.dtype)
        return orig_lmhead(self, h2)

    M.Model.logits_from_hidden = wrapped_lmhead

    def rebuild(tm):
        for layer in tm.layers:
            p = weakref.proxy(layer)
            layer._pre_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
            layer._post_compiled = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))
            layer._pre_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._pre(p, *a))
            layer._post_exact = mx.compile(lambda *a, p=p: M.Inkling2Layer._post(p, *a))

    text = open(REPO / "NOTES.md").read()
    toks = tok.encode(text) * 8

    for ctx in (1024, 11264):
        print(f"\n=== 2. BLOCK ACCOUNTING AT CTX={ctx} ===")
        cache = make_prompt_cache(model)
        # Chunked prefill for 11k
        for i in range(0, ctx, 2048):
            chunk = mx.array([toks[i:min(i + 2048, ctx)]])
            mx.eval(model(chunk, cache=cache))
        pos = [ctx]

        def run_one_block(rows):
            p = pos[0]
            blk = mx.array([toks[p:p + rows]])
            t0 = time.perf_counter()
            out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48])[0]
            t1 = time.perf_counter()
            mx.eval(out)
            t2 = time.perf_counter()
            model.mtp_partial_rollback(cache, 0, rows - 1)
            pos[0] = p + 1
            return (t2 - t0) * 1000.0, (t1 - t0) * 1000.0

        def run_pipe(rows, n):
            outs = []
            t0 = time.perf_counter()
            for _ in range(n):
                p = pos[0]
                out = bg._call_backbone_captured(
                    model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48]
                )[0]
                mx.async_eval(out)
                model.mtp_partial_rollback(cache, 0, rows - 1)
                pos[0] = p + 1
                outs.append(out)
                if len(outs) > 2:
                    mx.eval(outs.pop(0))
            mx.eval(outs)
            return 1000.0 * (time.perf_counter() - t0) / n

        for rows in (3, 4):
            rebuild(model.model)
            # Warmup FIRST so sliding buffers resize before counting!
            for _ in range(6):
                run_one_block(rows)
            mx.disable_compile()
            COUNT.clear()
            run_one_block(rows)
            counts = dict(COUNT)
            mx.enable_compile()
            print(f"\n--- ctx={ctx}, rows={rows} | calls/block: {counts} ---")

            targets = ["output", "epi2", "layer0_pre", "vprep", "sdpad_slid", "sdpad_full", "loop_msg", "attnres_stock", "lmhead"]
            variants = [("base", None, None)]
            for t in targets:
                variants += [(f"dep:{t}", "dep", t), (f"dup:{t}", "dup", t)]
                if t == "output":
                    variants.append(("cold:output", "cold", "output"))

            res = collections.defaultdict(list)
            builds = []
            rounds = 2
            nblocks = 45
            for r in range(rounds):
                for label, mode, tgt in variants:
                    ACTIVE["mode"], ACTIVE["target"] = mode, tgt
                    rebuild(model.model)
                    for _ in range(4):
                        run_one_block(rows)
                    pairs = [run_one_block(rows) for _ in range(nblocks)]
                    res[label].append(st.median([x[0] for x in pairs]))
                    if label == "base":
                        builds.append(st.median([x[1] for x in pairs]))
                        res["pipe"].append(run_pipe(rows, nblocks))
                ACTIVE["mode"] = ACTIVE["target"] = None

            base_ms = st.median(res["base"])
            pipe_ms = st.median(res["pipe"])
            build_ms = st.median(builds)
            print(f"  base synced: {base_ms:.2f} ms (host build {build_ms:.2f} ms), pipelined: {pipe_ms:.2f} ms")
            for t in targets:
                dep = st.median(res[f"dep:{t}"])
                dup = st.median(res[f"dup:{t}"])
                n = counts.get(t, 0)
                per = 1000.0 * (dup - dep) / n if n else float("nan")
                extra = ""
                if f"cold:{t}" in res and n:
                    cd = st.median(res[f"cold:{t}"])
                    extra = f" | cold {cd - dep:+.3f} ms/blk ({1000.0 * (cd - dep) / n:.1f} us/call)"
                print(f"  {t:14s} calls={n:2d}  dup-dep={dup - dep:+.3f} ms/blk  ({per:5.1f} us/call){extra}")

        if ctx == 1024:
            print("\n=== 3. OVERLAP SCHEDULE SWEEP (CTX=1024, ROWS=3 & 4) ===")
            schedules = [
                ("live(E=1,2 EV=4)", frozenset({1, 2}), 4),
                ("E=2 EV=4", frozenset({2}), 4),
                ("E=1,2 EV=8", frozenset({1, 2}), 8),
                ("E=1,2 EV=12", frozenset({1, 2}), 12),
                ("E=1,2 EV=16", frozenset({1, 2}), 16),
                ("E=1,2 EV=24", frozenset({1, 2}), 24),
                ("E=1,2 EV=48", frozenset({1, 2}), 48),
                ("E=2 EV=16", frozenset({2}), 16),
                ("E=2,6 EV=24", frozenset({2, 6}), 24),
                ("none(E= EV=99)", frozenset(), 99),
            ]
            for rows in (3, 4):
                print(f"  -- rows={rows} --")
                for name, early, every in schedules:
                    overlap.EARLY = early
                    overlap.EVERY = every
                    for _ in range(5):
                        run_one_block(rows)
                    syn = st.median([run_one_block(rows)[0] for _ in range(50)])
                    pip = run_pipe(rows, 50)
                    # Also simulate 0.75 ms predraft queued before verify starts!
                    t_sim = []
                    for _ in range(40):
                        # queue ~0.75ms dummy GPU work (1.5x lm_head)
                        p = pos[0]
                        dummy = model.lm_head(mx.zeros((1, 4, 2304), dtype=mx.bfloat16))
                        mx.async_eval(dummy)
                        t0 = time.perf_counter()
                        out = bg._call_backbone_captured(
                            model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48]
                        )[0]
                        mx.eval(out, dummy)
                        t_sim.append((time.perf_counter() - t0) * 1000.0)
                        model.mtp_partial_rollback(cache, 0, rows - 1)
                        pos[0] = p + 1
                    print(f"    {name:18s}: synced={syn:6.2f} ms | pipelined={pip:6.2f} ms | after_0.5ms_gpu={st.median(t_sim):6.2f} ms")
            overlap.EARLY = frozenset({1, 2})
            overlap.EVERY = 4


def main():
    check_device_and_sdpa()
    model, tok = db.load()
    db.install_kernels(model, LIVE_KERNELS)
    run_accounting(model, tok)


if __name__ == "__main__":
    main()
