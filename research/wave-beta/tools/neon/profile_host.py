#!/usr/bin/env python3
"""Untraced per-visit host CPU/wall breakdown and overlap sweep on live settings."""
import os, sys, time, statistics as st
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

def run_synced(rows, n=60, warm=8):
    ts = []
    for i in range(warm + n):
        p = pos[0]
        blk = mx.array([toks[p:p + rows]])
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        dt = time.perf_counter() - t0
        model.mtp_partial_rollback(cache, 0, rows - 1)
        pos[0] = p + 1
        if i >= warm:
            ts.append(1000 * dt)
    return st.median(ts), st.mean(ts)

def run_pipelined(rows, n=60, warm=8):
    # warm
    for _ in range(warm):
        p = pos[0]
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + rows]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        model.mtp_partial_rollback(cache, 0, rows - 1)
        pos[0] = p + 1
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
    return 1000 * (time.perf_counter() - t0) / n

print("=== 1. Overlap schedule sweep (untraced, rows=2,3,4) ===", flush=True)
configs = [
    ("live (E=4, early=1,2)", 4, frozenset({1, 2})),
    ("E=4, early=none", 4, frozenset()),
    ("E=6, early=2", 6, frozenset({2})),
    ("E=8, early=2", 8, frozenset({2})),
    ("E=8, early=none", 8, frozenset()),
    ("E=12, early=2", 12, frozenset({2})),
    ("E=12, early=none", 12, frozenset()),
    ("E=16, early=2", 16, frozenset({2})),
    ("E=24, early=none", 24, frozenset()),
    ("E=99 (off), early=none", 99, frozenset()),
]
for rows in (2, 3, 4):
    print(f"\n--- ROWS = {rows} ---", flush=True)
    for label, ev, ea in configs:
        overlap.EVERY = ev
        overlap.EARLY = ea
        s_med, s_mean = run_synced(rows, n=40, warm=5)
        p_ms = run_pipelined(rows, n=40, warm=3)
        print(f"  {label:<24} synced {s_med:6.2f} ms (mean {s_mean:6.2f}) | pipelined {p_ms:6.2f} ms", flush=True)

# 2. Instrument per-visit build vs async_eval wall & thread CPU on live settings (rows=3)
print("\n=== 2. Per-visit untraced host breakdown (rows=3, live E=4 early=1,2 vs E=99) ===", flush=True)
from omlx.patches.inkling2 import model as M
orig_ae = mx.async_eval

for label, ev, ea in [("live E=4 early=1,2", 4, frozenset({1, 2})), ("no-overlap E=99", 99, frozenset())]:
    overlap.EVERY = ev
    overlap.EARLY = ea
    v_build = [[] for _ in range(48)]
    v_ae = [[] for _ in range(48)]
    v_aecpu = [[] for _ in range(48)]
    tot_build, tot_ae, tot_eval, tot_wall, tot_cpu = [], [], [], [], []

    orig_layer = overlap._ORIG_LAYER
    cur_v = [0]
    def timed_layer(self, h, blocks, cache=None, bank=None, tau=None):
        t0 = time.perf_counter()
        out = orig_layer(self, h, blocks, cache=cache, bank=bank, tau=tau)
        t1 = time.perf_counter()
        idx = cur_v[0]
        if 0 <= idx < 48:
            v_build[idx].append((t1 - t0) * 1e6)
        cur_v[0] = idx + 1
        return out

    ae_sum = [0.0]
    def timed_ae(*a, **k):
        t0 = time.perf_counter(); c0 = time.thread_time()
        r = orig_ae(*a, **k)
        dt = (time.perf_counter() - t0) * 1e6; dc = (time.thread_time() - c0) * 1e6
        idx = cur_v[0] - 1
        if 0 <= idx < 48:
            v_ae[idx].append(dt); v_aecpu[idx].append(dc)
        ae_sum[0] += dt
        return r

    overlap._ORIG_LAYER = timed_layer
    mx.async_eval = timed_ae
    for i in range(35):
        cur_v[0] = 0
        ae_sum[0] = 0.0
        p = pos[0]
        blk = mx.array([toks[p:p + 3]])
        t0 = time.perf_counter(); c0 = time.thread_time()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        t1 = time.perf_counter(); c1 = time.thread_time()
        mx.eval(out)
        t2 = time.perf_counter(); c2 = time.thread_time()
        model.mtp_partial_rollback(cache, 0, 2)
        pos[0] = p + 1
        if i >= 5:
            tot_build.append((t1 - t0) * 1e3)
            tot_ae.append(ae_sum[0] * 1e-3)
            tot_eval.append((t2 - t1) * 1e3)
            tot_wall.append((t2 - t0) * 1e3)
            tot_cpu.append((c2 - c0) * 1e3)
    overlap._ORIG_LAYER = orig_layer
    mx.async_eval = orig_ae

    print(f"\n[{label}] wall={st.median(tot_wall):.2f}ms | forward={st.median(tot_build):.2f}ms (of which async_eval={st.median(tot_ae):.2f}ms) | final mx.eval={st.median(tot_eval):.2f}ms | total thread CPU={st.median(tot_cpu):.2f}ms", flush=True)
    # print grouped by 4 visits
    for g in range(0, 48, 4):
        b_s = sum(st.median(v_build[j][5:]) for j in range(g, g + 4))
        ae_s = sum(st.median(v_ae[j][5:]) if len(v_ae[j]) > 5 else 0 for j in range(g, g + 4))
        aec_s = sum(st.median(v_aecpu[j][5:]) if len(v_aecpu[j]) > 5 else 0 for j in range(g, g + 4))
        print(f"  visits {g:2d}-{g+3:2d}: py_build={b_s:5.0f}us  async_eval={ae_s:5.0f}us (cpu {aec_s:5.0f}us)", flush=True)
