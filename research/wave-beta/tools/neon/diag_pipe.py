#!/usr/bin/env python3
"""Diagnose why pipelined varies 9.83 vs 11.42 ms across overlap schedules,
and cProfile the Python verify forward + measure rollback/outside overhead."""
import cProfile, pstats, os, sys, time, statistics as st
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
toks = tok.encode(text) * 4
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache))
pos = [1024]

def test_pipe(rows, ev, ea, qdepth=2, n=50, do_rollback=True):
    overlap.EVERY = ev
    overlap.EARLY = ea
    for _ in range(5):
        p = pos[0]
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        if do_rollback:
            model.mtp_partial_rollback(cache, 0, rows - 1)
            pos[0] = p + 1
        else:
            pos[0] = p + rows
    outs = []
    t0 = time.perf_counter(); c0 = time.thread_time()
    for _ in range(n):
        p = pos[0]
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.async_eval(out)
        if do_rollback:
            model.mtp_partial_rollback(cache, 0, rows - 1)
            pos[0] = p + 1
        else:
            pos[0] = p + rows
        outs.append(out)
        if len(outs) > qdepth:
            mx.eval(outs.pop(0))
    mx.eval(outs)
    dt = 1000 * (time.perf_counter() - t0) / n
    dc = 1000 * (time.thread_time() - c0) / n
    return dt, dc

print("=== 1. Pipelined diagnostics (rows=3, ctx ~1024) ===", flush=True)
for label, ev, ea in [
    ("E=4 early=1,2", 4, frozenset({1, 2})),
    ("E=4 early=1", 4, frozenset({1})),
    ("E=4 early=2", 4, frozenset({2})),
    ("E=4 early=none", 4, frozenset()),
    ("E=8 early=none", 8, frozenset()),
    ("E=12 early=none", 12, frozenset()),
    ("E=99 early=none", 99, frozenset()),
]:
    r1 = test_pipe(3, ev, ea, qdepth=1)
    r2 = test_pipe(3, ev, ea, qdepth=2)
    r4 = test_pipe(3, ev, ea, qdepth=4)
    print(f"  {label:<18} q=1: {r1[0]:5.2f}ms (cpu {r1[1]:4.2f}) | q=2: {r2[0]:5.2f}ms (cpu {r2[1]:4.2f}) | q=4: {r4[0]:5.2f}ms (cpu {r4[1]:4.2f})", flush=True)

# Check single-block GPU time using mx.metal.start_capture? No, check command buffer split count via timing gap between E=8 and E=12!
# Wait: what about ctx? Reset cache to 1024 and re-test E=4 early=1,2 vs E=8 early=none in BOTH orders!
print("\n=== 2. Interleaved A/B at fresh ctx=1024 (rows=3, q=2) ===", flush=True)
for rnd in range(2):
    for label, ev, ea in [("E=4 early=1,2", 4, frozenset({1, 2})), ("E=8 early=none", 8, frozenset()), ("E=12 early=none", 12, frozenset()), ("E=99 early=none", 99, frozenset())]:
        dt, dc = test_pipe(3, ev, ea, qdepth=2, n=50)
        print(f"  r{rnd} {label:<18} {dt:5.2f} ms (cpu {dc:4.2f} ms)", flush=True)

# 3. cProfile of forward + rollback with E=99 (pure graph build) and E=4 early=1,2
print("\n=== 3. cProfile of 100 forward+rollback calls (E=99, rows=3) ===", flush=True)
overlap.EVERY = 99; overlap.EARLY = frozenset()
pr = cProfile.Profile()
pr.enable()
for _ in range(100):
    p = pos[0]
    out = bg._call_backbone_captured(model, mx.array([toks[p:p + 3]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
    model.mtp_partial_rollback(cache, 0, 2)
    pos[0] = p + 1
pr.disable()
mx.eval(out)
ps = pstats.Stats(pr).sort_stats("tottime")
ps.print_stats(35)
print("\n--- by cumtime ---")
pstats.Stats(pr).sort_stats("cumtime").print_stats(30)
