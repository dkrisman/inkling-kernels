#!/usr/bin/env python3
"""One uncached prompt in one process: where prefill time and peak memory go between MLX's command-buffer cap and
when a visit is evaluated (the two things prefillbuf.py changes).

  source tools/live_env.sh
  $OMLX_PY -I research/kvcore/prefill_arms.py [--sizes 24,96,384,1536,4096,12000] [--kernels LIST] [--clear]

A prompt of T tokens (this repository's sources) on a fresh cache, in 2,048-token chunks with the cache state
evaluated after each (as oMLX's scheduler does), then the last position's logits. The process runs under the caps
this repository sets (600 MB, 1,000 operations). Arms, alternating, median of 12 runs (T <= 600) or 5:
  off       nothing changed
  whole     one evaluation per chunk, MLX's own 50 MB cap in force for it
  visit     every visit evaluated as soon as it is built, under the 50 MB cap (what prefillbuf.py does)
  visit600  every visit evaluated as soon as it is built, caps unchanged
  every4    every 4th visit, under the 50 MB cap
--clear: MLX's buffer pool is cleared before every run and MLX's peak memory is reported (times then include
allocation and are not comparable with a run without it).
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "600")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1000")

import mlx.core as mx  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default="24,96,384,1536,4096,12000")
ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", ""))
ap.add_argument("--clear", action="store_true")
a = ap.parse_args()
ARMS, CHUNK, CAP = ["off", "whole", "visit", "visit600", "every4"], 2048, 50
model, tok = db.load()
if a.kernels:
    db.install_kernels(model, a.kernels)
ids = tok.encode("".join((HERE / f).read_text() for f in ("moe.py", "postmix.py", "attnfuse.py", "loopmix.py")))
state = {"arm": "off", "n": 0}
peak = {}
layer_call = M.Inkling2Layer.__call__


def layer(self, h, blocks, cache=None, bank=None, tau=None):
    out = layer_call(self, h, blocks, cache=cache, bank=bank, tau=tau)
    arm = state["arm"]
    if arm in ("visit", "visit600", "every4") and h.shape[-2] > M._COMPILED_MAX_TOKENS:
        state["n"] += 1
        if arm == "every4" and state["n"] % 4:
            return out
        if arm == "visit600":
            mx.async_eval(out)
        else:
            with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=CAP):
                mx.async_eval(out)
    return out


M.Inkling2Layer.__call__ = layer


def run(T, start):
    assert start + T <= len(ids), "the sources are too short for this size"
    cache = model.make_cache()
    x = mx.array([ids[start:start + T]])
    mx.eval(x)
    if a.clear:
        mx.clear_cache()
        mx.reset_peak_memory()
    t0 = time.perf_counter()
    for c in range(0, T, CHUNK):
        if state["arm"] == "whole":
            with mx.config.scoped_update(MLX_MAX_MB_PER_BUFFER=CAP):
                out = model(x[:, c:c + CHUNK], cache=cache)
                mx.eval([e.state for e in cache])
        else:
            out = model(x[:, c:c + CHUNK], cache=cache)
            mx.eval([e.state for e in cache])
    mx.eval(out[:, -1])
    dt = time.perf_counter() - t0
    peak[state["arm"]] = mx.get_peak_memory() / 2**30
    return dt


for T in [int(t) for t in a.sizes.split(",")]:
    reps = 12 if T <= 600 else 5
    for arm in ARMS:    # warm the shapes up
        state["arm"] = arm
        run(T, 0)
    res = {arm: [] for arm in ARMS}
    for r in range(reps):
        for arm in (ARMS if r % 2 == 0 else ARMS[::-1]):
            state["arm"] = arm
            res[arm].append(run(T, 100 * (r + 1)))
    line = f"T={T:5d}: " + "; ".join(f"{arm} {statistics.median(res[arm]) * 1000:.1f} ms" for arm in ARMS)
    if a.clear:
        line += " | MLX peak GB: " + ", ".join(f"{arm} {peak[arm]:.1f}" for arm in ARMS)
    print(line, flush=True)
