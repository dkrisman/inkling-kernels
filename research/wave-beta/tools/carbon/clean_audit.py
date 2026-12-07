#!/usr/bin/env python3
"""Clean, invariant-checked Step 2 audit (no nn.Module mutation):
1. Full verify-block accounting at ctx=1024 (rows=3 and rows=4) for all previously unhooked pieces:
   - output (gate + o_proj, 48 calls, warm + cold via direct old_proj call)
   - epi2 (attnfuse._epi, 39 calls)
   - layer0_pre (visit 0 stock _pre, 1 call)
   - vprep (vattn._K['prep'] on layer 0 + 8 full visits = 9 calls)
   - sdpad_slid (39 sliding calls) vs sdpad_full (9 calls: layer 0 + 8 full)
   - loop_msg (24 calls), fin_mix (1 call), fin_norm (1 call), logit_tail (1 call)
2. 11k context (ctx=11264) exact delta breakdown (rows=3 and rows=4).
3. Overlap schedule sweep (EARLY, EVERY) on unmodified model (synced vs pipelined).
4. Empirical routing variance across top-8 draft candidates on real text (for Question F).
"""
import collections
import os
import statistics as st
import sys
import time
import weakref
from pathlib import Path

os.environ["MLX_MAX_OPS_PER_BUFFER"] = "1000"
os.environ["MLX_MAX_MB_PER_BUFFER"] = "4000"
os.environ["INKLING_OVERLAP_EARLY"] = "1,2"
os.environ["INKLING_ATTNFUSE_ATTN"] = "omlx"
os.environ["INKLING_VATTN_ATTN"] = "omlx"
os.environ["INKLING_MOE_FAST"] = "1"
os.environ["INKLING_MOE_DD_FAST"] = "1"
os.environ["INKLING_MOE_DD"] = "x"
os.environ["INKLING_PREPROJ_A2"] = "1"
os.environ["INKLING_FULLPROJ_A2"] = "3"
os.environ["INKLING_MOE_K1N"] = "1"
os.environ["INKLING_MOE_K1G"] = "2"

REPO = Path("~/src/inkling-kernels")
sys.path.insert(0, str(REPO))

import mlx.core as mx
import decode_bench as db

LIVE_KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
OUT_LOG = Path("~/src/inkling-research/wave-beta/carbon-scratch/clean_audit.txt")


class Tee:
    def __init__(self, path):
        self.f = open(path, "w")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


sys.stdout = Tee(OUT_LOG)


def run_overlap_sweep(model, toks):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    import overlap

    print("=== 1. OVERLAP SCHEDULE SWEEP (UNMODIFIED MODEL, CTX=1024) ===", flush=True)
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[:1024]]), cache=cache))
    pos = [1024]

    def one_block(rows):
        p = pos[0]
        blk = mx.array([toks[p:p + rows]])
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        model.mtp_partial_rollback(cache, 0, rows - 1)
        pos[0] = p + 1
        return (t2 - t0) * 1000.0, (t1 - t0) * 1000.0

    def pipe(rows, n):
        outs = []
        t0 = time.perf_counter()
        for _ in range(n):
            p = pos[0]
            out = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.async_eval(out)
            model.mtp_partial_rollback(cache, 0, rows - 1)
            pos[0] = p + 1
            outs.append(out)
            if len(outs) > 2:
                mx.eval(outs.pop(0))
        mx.eval(outs)
        return 1000.0 * (time.perf_counter() - t0) / n

    schedules = [
        ("live(E=1,2 EV=4)", frozenset({1, 2}), 4),
        ("E=1 EV=4", frozenset({1}), 4),
        ("E=2 EV=4", frozenset({2}), 4),
        ("E=1,2 EV=8", frozenset({1, 2}), 8),
        ("E=1,2 EV=12", frozenset({1, 2}), 12),
        ("E=1,2 EV=16", frozenset({1, 2}), 16),
        ("E=2 EV=8", frozenset({2}), 8),
        ("E=2 EV=12", frozenset({2}), 12),
        ("E=2,6 EV=12", frozenset({2, 6}), 12),
        ("none(E= EV=4)", frozenset(), 4),
        ("none(E= EV=99)", frozenset(), 99),
    ]
    for rows in (3, 4):
        print(f"  -- rows={rows} --", flush=True)
        for _ in range(6):
            one_block(rows)
        for name, early, every in schedules:
            overlap.EARLY = early
            overlap.EVERY = every
            for _ in range(4):
                one_block(rows)
            pairs = [one_block(rows) for _ in range(50)]
            syn = st.median([x[0] for x in pairs])
            bld = st.median([x[1] for x in pairs])
            pip = pipe(rows, 50)
            print(f"    {name:18s}: synced={syn:6.2f} ms (build={bld:5.2f} ms) | pipelined={pip:6.2f} ms", flush=True)
    overlap.EARLY = frozenset({1, 2})
    overlap.EVERY = 4


def run_expert_variance(model, toks):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    import moe

    print("\n=== 2. EMPIRICAL ROUTING VARIANCE ACROSS PLAUSIBLE NEXT TOKENS ===", flush=True)
    # At 15 positions in NOTES.md, take [t0, t1] fixed and test 8 top-probability candidates for t2!
    # Record mean distinct experts across all 48 visits for each candidate t2.
    SEEN = []
    orig_fec = moe.fused_experts_conv

    def spy_fec(experts, x, inds, *a, **k):
        SEEN.append(inds)
        return orig_fec(experts, x, inds, *a, **k)

    moe.fused_experts_conv = spy_fec
    mx.disable_compile()
    try:
        cache = make_prompt_cache(model)
        mx.eval(model(mx.array([toks[:512]]), cache=cache))
        stds = []
        ranges = []
        for step in range(15):
            p = 512 + step * 5
            # Run 2-row block [t0, t1] to get top-8 plausible continuations from target row 1!
            logits2 = bg._call_backbone_captured(model, mx.array([toks[p:p + 2]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(logits2)
            top8 = mx.argsort(-logits2[0, 1])[:8].tolist()
            model.mtp_partial_rollback(cache, 0, 1)

            cand_means = []
            for cand in top8:
                SEEN.clear()
                blk = mx.array([[toks[p], toks[p + 1], int(cand)]])
                out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
                mx.eval(out, *SEEN)
                # Count distinct experts per visit across 48 visits
                u = [len(set( x for row in s.tolist() for x in row )) for s in SEEN if s.shape[0] == 3]
                cand_means.append(st.mean(u))
                model.mtp_partial_rollback(cache, 0, 2)
            stds.append(st.pstdev(cand_means))
            ranges.append(max(cand_means) - min(cand_means))
            # Advance cache by 5 tokens
            mx.eval(model(mx.array([toks[p:p + 5]]), cache=cache))
        print(f"  Across 15 real contexts, top-8 target continuations for row 2:", flush=True)
        print(f"    std of 48-visit mean distinct experts: {st.mean(stds):.3f} experts/visit "
              f"(={st.mean(stds)*0.126:.4f} ms std; max-min spread={st.mean(ranges):.3f} experts/visit = {st.mean(ranges)*0.126:.4f} ms)", flush=True)
    finally:
        moe.fused_experts_conv = orig_fec
        mx.enable_compile()


def run_accounting(model, toks):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.custom_kernels.attention import fast as omlx_attn
    import attnfuse, preproj, vattn

    ACTIVE = {"mode": None, "target": None}
    COUNT = collections.Counter()
    RING = collections.deque(maxlen=7)

    def _first(y):
        while isinstance(y, (list, tuple)):
            y = y[0]
        return y

    # 1. Clean hook on Inkling2Attention.output (NO mutation of self!)
    orig_output = M.Inkling2Attention.output

    def run_output_with_proj(out, gate, proj):
        b, _, length, _ = out.shape
        x = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
        x = (x.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(gate.dtype)
        return proj(x)

    # Pre-collect layer o_projs in a plain Python tuple outside any Module!
    ALL_OPROJS = tuple(l.attn.o_proj for l in model.model.layers)

    def wrapped_output(self, out, gate):
        COUNT["output"] += 1
        if ACTIVE["target"] != "output":
            return orig_output(self, out, gate)
        if ACTIVE["mode"] == "dup":
            src = orig_output(self, out, gate)
        elif ACTIVE["mode"] == "cold":
            # Pick another layer's o_proj without mutating self!
            idx = next((i for i, p in enumerate(ALL_OPROJS) if p is self.o_proj), 0)
            other_proj = ALL_OPROJS[(idx + 6) % len(ALL_OPROJS)]
            src = run_output_with_proj(out, gate, other_proj)
        else:
            src = out
        out2 = out + (src.reshape(-1)[:1] * 0).astype(out.dtype)
        return orig_output(self, out2, gate)

    M.Inkling2Attention.output = wrapped_output

    # 2. Hook attnfuse._epi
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

    # 3. Hook sdpa_decode separately for attnfuse (sliding, 39 calls) vs vattn (layer 0 + 8 full = 9 calls)
    # In attnfuse.py line 223, it does `from omlx.custom_kernels.attention.fast import sdpa_decode` per call!
    # In vattn.py line 252, it ALSO does `from omlx.custom_kernels.attention.fast import sdpa_decode` per call!
    # Distinguish them cleanly by patching vattn.verify_attention_sdpa vs omlx_attn.sdpa_decode!
    orig_sdpa = omlx_attn.sdpa_decode
    IN_VATTN = [False]
    orig_vas = vattn.verify_attention_sdpa

    def wrapped_vas(q, k, v, rel, sink, scale, window):
        key_prep = "vattn_l0" if window else "vattn_full"
        COUNT[key_prep] += 1
        if ACTIVE["target"] == key_prep:
            src = orig_vas(q, k, v, rel, sink, scale, window) if ACTIVE["mode"] == "dup" else q
            q = q + (src.reshape(-1)[:1] * 0).astype(q.dtype)
        IN_VATTN[0] = True
        try:
            return orig_vas(q, k, v, rel, sink, scale, window)
        finally:
            IN_VATTN[0] = False

    vattn.verify_attention_sdpa = wrapped_vas

    def wrapped_sdpa(q, k, v, scale, *a, **kw):
        key = "sdpad_vattn" if IN_VATTN[0] else "sdpad_slid"
        COUNT[key] += 1
        if ACTIVE["target"] != key:
            return orig_sdpa(q, k, v, scale, *a, **kw)
        src = orig_sdpa(q, k, v, scale, *a, **kw) if ACTIVE["mode"] == "dup" else q
        q2 = q + (src.reshape(-1)[:1] * 0).astype(q.dtype)
        return orig_sdpa(q2, k, v, scale, *a, **kw)

    omlx_attn.sdpa_decode = wrapped_sdpa

    # 4. Hook layer 0 _pre
    orig_pre0 = preproj._ORIG_PRE

    def wrapped_pre0(self, h, blocks, ks, vs, tau=None, messages=None):
        if self.layer_idx == 0:
            COUNT["layer0_pre"] += 1
            if ACTIVE["target"] == "layer0_pre":
                src = orig_pre0(self, h, blocks, ks, vs, tau, messages)[0] if ACTIVE["mode"] == "dup" else h
                h = h + (src.reshape(-1)[:1] * 0).astype(h.dtype)
        return orig_pre0(self, h, blocks, ks, vs, tau, messages)

    preproj._ORIG_PRE = wrapped_pre0

    # 5. Hook loop_message & final_input
    orig_ar = M.AttnResQuery.__call__

    def wrapped_ar(self, blocks, partial_n):
        key = "loop_msg" if self.query.shape[0] == 4 else "final_mix"
        COUNT[key] += 1
        if ACTIVE["target"] != key:
            return orig_ar(self, blocks, partial_n)
        src = orig_ar(self, blocks, partial_n) if ACTIVE["mode"] == "dup" else partial_n
        p2 = partial_n + (src.reshape(-1)[:1] * 0).astype(partial_n.dtype)
        return orig_ar(self, blocks, p2)

    M.AttnResQuery.__call__ = wrapped_ar

    # 6. Hook lm_head vs _logit_tail_compiled separately!
    orig_tail = M._logit_tail_compiled

    def wrapped_tail(logits, cap, bias):
        COUNT["logit_tail"] += 1
        if ACTIVE["target"] != "logit_tail":
            return orig_tail(logits, cap, bias)
        src = orig_tail(logits, cap, bias) if ACTIVE["mode"] == "dup" else logits
        l2 = logits + (src.reshape(-1)[:1] * 0).astype(logits.dtype)
        return orig_tail(l2, cap, bias)

    M._logit_tail_compiled = wrapped_tail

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

    for ctx in (1024, 11264):
        print(f"\n=== 3. CLEAN BLOCK ACCOUNTING AT CTX={ctx} ===", flush=True)
        cache = make_prompt_cache(model)
        for i in range(0, ctx, 2048):
            mx.eval(model(mx.array([toks[i:min(i + 2048, ctx)]]), cache=cache))
        pos = [ctx]

        def block(rows):
            p = pos[0]
            blk = mx.array([toks[p:p + rows]])
            t0 = time.perf_counter()
            out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(out)
            dt = (time.perf_counter() - t0) * 1000.0
            model.mtp_partial_rollback(cache, 0, rows - 1)
            pos[0] = p + 1
            return dt

        targets = [
            "output", "epi2", "layer0_pre", "vattn_l0", "vattn_full",
            "sdpad_slid", "sdpad_vattn", "loop_msg", "final_mix", "lmhead", "logit_tail",
        ]
        for rows in (3, 4):
            rebuild(model.model)
            for _ in range(6):
                block(rows)
            mx.disable_compile()
            COUNT.clear()
            block(rows)
            counts = dict(COUNT)
            mx.enable_compile()
            print(f"\n--- ctx={ctx}, rows={rows} | calls: {counts} ---", flush=True)

            variants = [("base", None, None)]
            for t in targets:
                variants += [(f"dep:{t}", "dep", t), (f"dup:{t}", "dup", t)]
                if t == "output":
                    variants.append(("cold:output", "cold", "output"))

            res = collections.defaultdict(list)
            for r in range(2):
                for label, mode, tgt in variants:
                    ACTIVE["mode"], ACTIVE["target"] = mode, tgt
                    rebuild(model.model)
                    for _ in range(4):
                        block(rows)
                    ts = [block(rows) for _ in range(45)]
                    med = st.median(ts)
                    res[label].append(med)
                    if label == "base":
                        print(f"  [r{r} base = {med:.2f} ms]", flush=True)
                ACTIVE["mode"] = ACTIVE["target"] = None

            base_ms = st.median(res["base"])
            print(f"  base median: {base_ms:.2f} ms", flush=True)
            for t in targets:
                dep = st.median(res[f"dep:{t}"])
                dup = st.median(res[f"dup:{t}"])
                n = counts.get(t, 0)
                per = 1000.0 * (dup - dep) / n if n else float("nan")
                extra = ""
                if f"cold:{t}" in res and n:
                    cd = st.median(res[f"cold:{t}"])
                    extra = f" | cold {cd - dep:+.3f} ms/blk ({1000.0 * (cd - dep) / n:.1f} us/call)"
                print(f"  {t:14s} calls={n:2d}  dup-dep={dup - dep:+.3f} ms/blk  ({per:5.1f} us/call){extra}", flush=True)


def main():
    model, tok = db.load()
    db.install_kernels(model, LIVE_KERNELS)
    text = (REPO / "NOTES.md").read_text()
    toks = tok.encode(text) * 8
    run_overlap_sweep(model, toks)
    run_expert_variance(model, toks)
    run_accounting(model, toks)


if __name__ == "__main__":
    main()
