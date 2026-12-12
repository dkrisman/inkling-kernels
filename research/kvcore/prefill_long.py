#!/usr/bin/env python3
"""kvcore M3: prefill of a long prompt, dense or onto a packed cache: speed by context length, peak memory, and a
few verify blocks afterwards. One arm per process (peak memory is the process's).

  source tools/live_env.sh; $OMLX_PY -I research/kvcore/prefill_long.py --ctx 211000 --arm dense|packed
        [--profile fit4] [--pack-min 32768] [--kernels $LIVE_KERNELS]

The prompt is synthetic token ids in 2,048-token chunks through model() (oMLX's prefill path with the kernels
given). packed: every full-attention visit's cache is a kvcore.PackedKV (storage only), packed from --pack-min
rows on; kvattn / kvprefill read it in place. MLX's buffer pool is cleared every 8 chunks and capped at 8 GB.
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
ap.add_argument("--arm", default="dense")
ap.add_argument("--profile", default="fit4")
ap.add_argument("--pack-min", type=int, default=32768)
ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", ""))
a = ap.parse_args()
model, tok = db.load()
db.install_kernels(model, a.kernels)
import kvattn  # noqa: E402
import kvcore  # noqa: E402
from mlx_lm.models.cache import KVCache, make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

cache = make_prompt_cache(model)
if a.arm == "packed":
    kvattn.install(model)
    cache = kvcore.wrap(cache, a.profile, pack_min=a.pack_min, tail=1024, mirror=False)
full = [c for c in cache if isinstance(c, KVCache)]
mx.set_cache_limit(8 << 30)
mx.clear_cache()
base = mx.get_active_memory()
mx.reset_peak_memory()
print(f"{a.arm}{' ' + a.profile if a.arm == 'packed' else ''}: host load {os.getloadavg()[0]:.2f}; model in memory {base / 2**30:.1f} GB; "
      f"{len(full)} full-attention visits", flush=True)
marks = [m for m in (16384, 32768, 65536, 131072, 211000, 425000, 850000) if m <= a.ctx]
t0 = t_win = time.time()
n_win = 0
logits = None
for s0 in range(0, a.ctx, 2048):
    chunk = mx.array([[(i * 7919) % 50000 + 100 for i in range(s0, min(s0 + 2048, a.ctx))]])
    logits = model(chunk, cache=cache)
    mx.eval(logits)
    n_win += chunk.shape[1]
    if s0 % (8 * 2048) == 0:
        mx.clear_cache()
    done = s0 + chunk.shape[1]
    if marks and done >= marks[0]:
        now = time.time()
        print(f"  at {done:7d} tokens: {n_win / (now - t_win):6.0f} tok/s since the last mark, {done / (now - t0):6.0f} overall; "
              f"peak so far +{(mx.get_peak_memory() - base) / 2**30:.2f} GB, in use +{(mx.get_active_memory() - base) / 2**30:.2f} GB", flush=True)
        marks.pop(0)
        t_win, n_win = time.time(), 0
dt = time.time() - t0
mx.clear_cache()
kv = sum(c.nbytes for c in full) / 2**30
print(f"prefilled {a.ctx} tokens in {dt:.1f} s ({a.ctx / dt:.0f} tok/s); peak +{(mx.get_peak_memory() - base) / 2**30:.2f} GB over the model "
      f"({(mx.get_peak_memory() - base) / a.ctx / 1024:.1f} KB per token), in use after +{(mx.get_active_memory() - base) / 2**30:.2f} GB; "
      f"full-attention KV {kv:.2f} GB ({kv * 2**20 / a.ctx:.1f} KB per token)", flush=True)
top = mx.argsort(-logits[0, -1])[:5].tolist()
print(f"last position's top tokens {top}", flush=True)
text = tok.encode(open(root / "NOTES.md").read())
ts = []
for s in range(24):
    blk = mx.array([text[3 * s:3 * s + 3]])
    t = time.perf_counter()
    mx.eval(bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0])
    if s >= 4:
        ts.append(time.perf_counter() - t)
print(f"then 3-row verify blocks: {1000 * st.median(ts):.2f} ms; peak overall +{(mx.get_peak_memory() - base) / 2**30:.2f} GB", flush=True)
