#!/usr/bin/env python3
"""1. Measure TRUE host-free GPU time (host builds ahead, but GPU block s+1 depends on block s's output
   so blocks run strictly serially on GPU with zero host stalls and zero illegal cross-block overlap).
2. Measure the unhooked ~2.4 ms pieces (gate+o_proj, epi2, layer 0, final norm, vattn_prep, window appends)
   at rows=2,3,4 and ctx=1024 vs ctx=11000.
"""
import collections, os, sys, time, statistics as st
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
import overlap

text = open(Path(REPO) / "NOTES.md").read()
toks = tok.encode(text) * 16

def bench_ctx(ctx_len, rows_list=(2, 3, 4)):
    cache = make_prompt_cache(model)
    # Prefill in 2048-token chunks for 11k
    for s in range(0, ctx_len, 2048):
        e = min(ctx_len, s + 2048)
        out = model(mx.array([toks[s:e]]), cache=cache)
        mx.eval(out, [c.state for c in cache if hasattr(c, "state")])
    pos = [ctx_len]
    print(f"\n================ CTX = {ctx_len} ================", flush=True)
    for rows in rows_list:
        for label, ev, ea in [("live (E=4, early=1,2)", 4, frozenset({1, 2})),
                              ("E=4, early=none", 4, frozenset()),
                              ("E=8, early=none", 8, frozenset()),
                              ("E=99 (off)", 99, frozenset())]:
            overlap.EVERY = ev
            overlap.EARLY = ea
            # Warmup
            for _ in range(5):
                p = pos[0]
                out = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
                mx.eval(out)
                model.mtp_partial_rollback(cache, 0, rows - 1)
                pos[0] = p + 1
            # 1. Synced
            ts = []
            for _ in range(35):
                p = pos[0]
                blk = mx.array([toks[p:p + rows]])
                t0 = time.perf_counter()
                out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
                mx.eval(out)
                ts.append(1000 * (time.perf_counter() - t0))
                model.mtp_partial_rollback(cache, 0, rows - 1)
                pos[0] = p + 1
            sync_ms = st.median(ts)

            # 2. TRUE serial-GPU pipelined (host ahead by 1 block, but GPU block s depends on block s-1 output!)
            outs = []
            prev = None
            t0 = time.perf_counter()
            n = 35
            for _ in range(n):
                p = pos[0]
                blk = mx.array([toks[p:p + rows]])
                if prev is not None:
                    # Force GPU dependency on previous block's final logits without host sync
                    blk = blk + (prev.reshape(-1)[:1] * 0).astype(blk.dtype)
                out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
                mx.async_eval(out)
                model.mtp_partial_rollback(cache, 0, rows - 1)
                pos[0] = p + 1
                prev = out
                outs.append(out)
                if len(outs) > 2:
                    mx.eval(outs.pop(0))
            mx.eval(outs)
            serial_pipe_ms = 1000 * (time.perf_counter() - t0) / n
            print(f"  rows={rows} {label:<22} synced={sync_ms:6.2f} ms | serial-GPU-pipe={serial_pipe_ms:6.2f} ms | host_exposed={sync_ms - serial_pipe_ms:+5.2f} ms", flush=True)

bench_ctx(1024, (2, 3, 4))
bench_ctx(11000, (2, 3, 4))
