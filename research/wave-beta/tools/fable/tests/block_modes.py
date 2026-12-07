#!/usr/bin/env python3
"""N-row verify blocks in three submission modes, with time windows for joining a Metal trace.

  source ~/src/inkling-kernels/tools/live_env.sh
  ~/.local/share/uv/tools/omlx/bin/python -I tests/block_modes.py --rows 3 --seconds 3 --out DIR

Modes (each runs for --seconds after a warm-up, real-text tokens through oMLX's verify wrapper,
one token kept per block as in chaincost.py):
  synced     verify call, then mx.eval(logits): what decode_bench / inmodel_ab time
  prebuilt   overlap's submits off: the whole block is built, then evaluated in one mx.eval. The
             host is out of the way once the eval starts (it only encodes ahead of the GPU)
  pipelined  chaincost.py's pipe(): block s + 1 is built while block s runs, sync two blocks back
Prints ms per block per mode and writes DIR/windows.json: per mode the CLOCK_UPTIME_RAW window and
the block count, plus a wall/uptime pair, so tests/trace_blocks.py can report GPU busy time per
block (union and sum of command-buffer intervals) from an xctrace attached to this process.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(os.environ.get("FABLE_REPO") or Path.home() / "src/inkling-kernels")
sys.path.insert(0, str(REPO))
import decode_bench as db  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"))
ap.add_argument("--modes", default="synced,prebuilt,pipelined")
ap.add_argument("--out", default="")
ap.add_argument("--wait", type=float, default=0.0, help="sleep before the timed modes (time to attach a trace)")
a = ap.parse_args()

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, a.kernels)
text = (REPO / "NOTES.md").read_text()
toks = tok.encode(text) * 8
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:a.ctx]]), cache=cache))
pos = [a.ctx]
import overlap as OV  # noqa: E402

EVERY, EARLY = OV.EVERY, OV.EARLY
now = lambda: time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)  # noqa: E731


def verify():
    p = pos[0]
    out = bg._call_backbone_captured(model, mx.array([toks[p:p + a.rows]]), cache,
                                     n_confirmed=1, capture_layer_ids=None)[0]
    pos[0] = p + 1
    return out


def rollback():
    model.mtp_partial_rollback(cache, 0, a.rows - 1)


def run_synced(seconds):
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        mx.eval(verify())
        rollback()
        n += 1
    return n


def run_prebuilt(seconds):
    OV.EVERY, OV.EARLY = 10 ** 9, frozenset()            # no partial submits: build all, then eval
    try:
        return run_synced(seconds)
    finally:
        OV.EVERY, OV.EARLY = EVERY, EARLY


def run_pipelined(seconds):
    OV.EARLY = frozenset()                               # as chaincost's 9.96 ms figure (no early submits)
    try:
        n, outs, t0 = 0, [], time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            out = verify()
            mx.async_eval(out)
            rollback()
            outs.append(out)
            if len(outs) > 2:
                mx.eval(outs.pop(0))
            n += 1
        mx.eval(outs)
        return n
    finally:
        OV.EARLY = EARLY


RUN = {"synced": run_synced, "prebuilt": run_prebuilt, "pipelined": run_pipelined}
for m in a.modes.split(","):
    RUN[m](0.6)                                          # warm every mode (kernel variants, caches)
if a.wait:
    print(f"pid {os.getpid()} ready; waiting {a.wait:.0f} s", flush=True)
    time.sleep(a.wait)
windows = []
for m in a.modes.split(","):
    mx.synchronize()
    u0, t0 = now(), time.perf_counter()
    n = RUN[m](a.seconds)
    mx.synchronize()
    u1, t1 = now(), time.perf_counter()
    windows.append({"mode": m, "u0": u0, "u1": u1, "blocks": n, "ms_per_block": 1e3 * (t1 - t0) / n})
    print(f"{m:<10} {a.rows} rows: {1e3 * (t1 - t0) / n:6.2f} ms per block ({n} blocks, context {pos[0]})", flush=True)
    time.sleep(0.25)
if a.out:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"rows": a.rows, "windows": windows, "wall": time.time_ns(), "up": now(), "pid": os.getpid()},
              open(Path(a.out) / "windows.json", "w"), indent=1)
