#!/usr/bin/env python3
"""kvcore M2: time of an MTP verify block (ROWS tokens through the model, oMLX's verify wrapper) at a long context,
with the kernels given, on one prefilled cache: dense as production runs it, dense with full-attention visits on
oMLX's long path (INKLING_VATTN_LONG_MIN), then the same cache packed (kvcore.PackedKV + kvattn).

  source tools/live_env.sh; $OMLX_PY -I research/kvcore/decode_long.py --ctx 211000 [--rows 3] [--steps 40]
        [--profiles fit4,balanced] [--kernels $LIVE_KERNELS]

The prompt is synthetic token ids (prefilled dense in 2,048-token chunks); the blocks are consecutive tokens of
NOTES.md. Every arm continues the same cache (each adds ROWS x STEPS rows). Reports ms per block (median), the KV
bytes the full-attention visits hold, and MLX's active memory.
"""
import argparse
import os
import statistics as st
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root)]
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ctx", type=int, default=211000)
ap.add_argument("--rows", default="3")
ap.add_argument("--steps", type=int, default=40)
ap.add_argument("--profiles", default="fit4")
ap.add_argument("--long-min", type=int, default=32768)
ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", ""))
a = ap.parse_args()
model, tok = db.load()
db.install_kernels(model, a.kernels)
import kvattn  # noqa: E402
import kvcore  # noqa: E402
import vattn  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

kvattn.install(model)
profiles = a.profiles.split(",")
cache = kvcore.wrap(make_prompt_cache(model), profiles[0], pack_min=1 << 60, tail=1024, mirror=False)
pks = [c for c in cache if type(c) is kvcore.PackedKV]
mx.set_cache_limit(8 << 30)
print(f"host load {os.getloadavg()[0]:.2f}; kernels {a.kernels or '(none)'}; {len(pks)} full-attention visits", flush=True)
t0 = time.time()
for s0 in range(0, a.ctx, 2048):
    chunk = mx.array([[(i * 7919) % 50000 + 100 for i in range(s0, min(s0 + 2048, a.ctx))]])
    mx.eval(model(chunk, cache=cache))
    if s0 % (8 * 2048) == 0:        # the buffer pool otherwise keeps every chunk's larger temporaries (87 GB at 850k)
        mx.clear_cache()
print(f"prefilled {a.ctx} tokens in {time.time() - t0:.0f} s ({a.ctx / (time.time() - t0):.0f} tok/s, dense)", flush=True)
text = tok.encode(open(root / "NOTES.md").read())
at = [0]


def blocks(rows, steps):
    ts = []
    for s in range(steps + 4):
        blk = mx.array([text[at[0]:at[0] + rows]])
        at[0] += rows
        t = time.perf_counter()
        mx.eval(bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0])
        if s >= 4:
            ts.append(time.perf_counter() - t)
    return 1000 * st.median(ts), 1000 * min(ts)


def held():
    mx.eval([x for c in pks for x in (c.state if c.packed else (c.keys, c.values)) if x is not None])
    mx.clear_cache()
    return sum(c.nbytes for c in pks) / 2**30, mx.get_active_memory() / 2**30


def report(name):
    kv, act = held()
    out = [f"{r} rows {m:.2f} ms (min {b:.2f})" for r in [int(x) for x in a.rows.split(",")] for m, b in [blocks(r, a.steps)]]
    print(f"{name:28s} {' | '.join(out)} | full-attention KV {kv:.2f} GB ({kv * 2**20 / pks[0].offset:.1f} KB per token), "
          f"MLX active {act:.1f} GB; context {pks[0].offset}", flush=True)


vattn.LONG_MIN = 0
report("dense, production's path")
vattn.LONG_MIN = a.long_min
report(f"dense, oMLX long path")
vattn.LONG_MIN = 0
for n, prof in enumerate(profiles):
    kc, vc = kvcore.profile(prof)
    t0 = time.time()
    for c in pks:
        if n:                       # re-pack from the decoded history: only the timing is of interest for later profiles
            k, v = c.fetch()
            c.state = (k, v, c.offset)
        c.kc, c.vc, c.pack_min = kc, vc, 0
        c.flush()
    dt = time.time() - t0
    report(f"packed {prof}")
    print(f"    (packing took {dt:.1f} s; P {pks[0].P}, tail {pks[0].T})", flush=True)
