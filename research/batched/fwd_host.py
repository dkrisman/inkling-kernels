#!/usr/bin/env python3
"""Is oMLX's batched verify forward host-bound at 5-16 requests? (E91 sizing)

  source tools/live_env.sh
  $OMLX_PY -I research/batched/fwd_host.py [B ...]        (default 5 6 8 12 16; CTX=1024; B=1: one request's own cache)

Production's batch pieces installed, compile on (as served). For one [B, 3] verify forward on a merged cache:
  host       time for _call_backbone_captured to return (graph built; overlap.py submits partial graphs on the way)
  synced     host + waiting for the result (one forward alone)
  pipelined  per forward over N forwards issued back to back (async_eval, rollback each, one sync at the end):
             ~ max(host per forward, GPU per forward) in steady state
  rollback   host time of model.mtp_partial_rollback (mixed accepted counts)
If pipelined ~ host + rollback, the forward is host-bound and host savings show up 1:1; if pipelined is well above
host, the GPU is the limit and the host has that much slack.
"""
import os
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402

BS = [int(b) for b in sys.argv[1:]] or [5, 6, 8, 12, 16]
CTX, R, N = int(os.environ.get("CTX", "1024")), 3, 12

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
for env, mod in (("INKLING_EXPERT_PAD", "exppad"), ("INKLING_BATCH_KERNELS", "batchkern"),
                 ("INKLING_EXPERT_SPLITK", "expsplit"), ("INKLING_ROWMM_SPLITK", "rowsplit"),
                 ("INKLING_PROJ_FUSE", "projfuse")):
    if os.environ.get(env):
        __import__(mod).install()
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

toks = tok.encode(open(HERE / "NOTES.md").read())
while len(toks) < CTX + 400 + 997 * max(BS):
    toks = toks * 2


def merged(B):
    rows = []
    for b in range(B):
        c = make_prompt_cache(model)
        mx.eval(model(mx.array([toks[997 * b:997 * b + CTX]]), cache=c))
        rows.append(c)
    if B == 1:   # a single request: its own cache, as the lanes path verifies (E92)
        return rows[0]
    m = [type(rows[0][j]).merge([rc[j] for rc in rows]) for j in range(len(rows[0]))]
    return model.restore_cache(m) if hasattr(model, "restore_cache") else m


for B in BS:
    cache = merged(B)
    pos = [CTX]
    acc = [(b % 3) for b in range(B)]

    def forward():
        blk = mx.array([toks[997 * b + pos[0]:997 * b + pos[0] + R] for b in range(B)])
        t0 = time.perf_counter()
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        t1 = time.perf_counter()
        return out, t1 - t0

    def rollback():
        t0 = time.perf_counter()
        model.rollback_speculative_cache(cache, None, acc, R)
        pos[0] += 1
        return time.perf_counter() - t0

    for _ in range(4):                       # warm-up (traces / compiles this shape)
        out, _h = forward(); mx.eval(out); rollback()
    hosts, synced, rbs = [], [], []
    for _ in range(8):
        mx.synchronize()
        t0 = time.perf_counter()
        out, h = forward()
        mx.eval(out)
        synced.append(time.perf_counter() - t0)
        hosts.append(h)
        rbs.append(rollback())
        mx.synchronize()
    pipe = []
    for _ in range(3):
        mx.synchronize()
        t0 = time.perf_counter()
        hs = 0.0
        for _ in range(N):
            out, h = forward()
            hs += h
            mx.async_eval(out)
            rollback()
        mx.eval(out)
        pipe.append(((time.perf_counter() - t0) / N, hs / N))
    p, ph = sorted(pipe)[1]
    print(f"{B} requests: host {1e3 * st.median(hosts):.1f} ms, synced {1e3 * st.median(synced):.1f}, "
          f"rollback host {1e3 * st.median(rbs):.2f}; pipelined {1e3 * p:.1f} ms per forward (host while pipelined "
          f"{1e3 * ph:.1f}); slack {1e3 * (p - ph - st.median(rbs)):.1f} ms", flush=True)
    del cache
    mx.clear_cache()
