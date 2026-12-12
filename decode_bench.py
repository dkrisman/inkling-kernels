#!/usr/bin/env python3
"""Standalone single-stream decode benchmark for Inkling 2 Mini (no server, no MTP).

Loads the model the way oMLX does (pre-load patches + mlx_lm.load), prefills a
prompt, then times N greedy decode steps. Reports ms/step and splits each step
into CPU graph-build time (Python + MLX op construction) and the wait for the
GPU, which tells us whether we are launch/CPU bound or kernel bound.

Run with oMLX's interpreter:
  $OMLX_PY -I decode_bench.py [--steps 200] [--ctx 1024]
"""

import argparse
import glob
import os
import statistics as st
import sys
import time

import mlx.core as mx

# INKLING_MODEL=Inkling-2-Small-oQ4e (an mlx-community repo name in the HF cache) or a folder: another model
_name = os.environ.get("INKLING_MODEL", "Inkling-2-Mini-oQ4e-mtp")
MODEL = _name if os.path.isdir(os.path.expanduser(_name)) else glob.glob(os.path.expanduser(
    f"~/.cache/huggingface/hub/models--mlx-community--{_name}/snapshots/*"))[0]


def load():
    # GPU turn lock (tools/gpulock.py): held until this process exits; re-entrant under GPULOCK_HELD
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import gpulock
    gpulock.hold_for_process()
    from omlx.utils.model_loading import lm_load_compat, maybe_apply_pre_load_patches
    if "INKLING_MODEL" in os.environ:
        # a model as large as Small (330 GB) must be wired, as oMLX's server does (mx.set_wired_limit): unwired,
        # the GPU driver paged it on every step (3.5 s per decode step) and pushed other processes' buffers,
        # production's included, into the compressor. INKLING_WIRED_GB, default 400, capped by iogpu.wired_limit_mb.
        import subprocess
        cap = int(subprocess.run(["/usr/sbin/sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True,
                                 text=True).stdout.strip() or 0) << 20
        want = int(float(os.environ.get("INKLING_WIRED_GB", "400")) * (1 << 30))
        if cap > 0:
            mx.set_wired_limit(min(want, cap))
    maybe_apply_pre_load_patches(MODEL)
    model, tok = lm_load_compat(MODEL)
    return model, tok


def prime(model):
    """One short stock forward. oMLX (0.8.5 on) builds per-layer state inside Inkling2Layer.__call__ (the FP32 norm
    stacks, `_omlx_norm_w`), so a test that calls a layer's `_pre` / `_post` directly needs every layer called once."""
    mx.eval(model(mx.array([[100, 101, 102]])))


def install_kernels(model, names):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    for name in filter(None, names.split(",")):
        mod = __import__(name)
        print(f"installed {name}: {mod.install(model)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--async-eval", action="store_true", help="pipeline steps like mlx-lm generate")
    ap.add_argument("--kernels", default="", help="comma list of custom kernels to install: loopmix")
    ap.add_argument("--rows", type=int, default=1, help="tokens per step (3 = an MTP depth-2 verify block)")
    ap.add_argument("--plain", action="store_true", help="with --rows: plain model() call, not the verify wrapper")
    ap.add_argument("--text", action="store_true",
                    help="with --rows: verify consecutive tokens of real text (NOTES.md), not synthetic ids")
    a = ap.parse_args()

    t = time.perf_counter()
    model, tok = load()
    print(f"loaded in {time.perf_counter() - t:.1f}s: {type(model).__module__}.{type(model).__name__}")
    install_kernels(model, a.kernels)

    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    prompt = mx.array([[(i * 7919) % 50000 + 100 for i in range(a.ctx)]])
    logits = model(prompt, cache=cache)
    mx.eval(logits, [c.state for c in cache if hasattr(c, "state")])
    y = mx.argmax(logits[:, -1, :], axis=-1)[:, None]
    mx.eval(y)

    # warm-up (compiles, kernel JIT)
    for _ in range(10):
        y = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
        mx.eval(y)

    build, wait, total = [], [], []
    if a.rows > 1:
        # An MTP verify block the way oMLX runs it: distinct tokens, through the server's
        # verify wrapper (n_confirmed=1 arms oMLX's multi-row verify kernels). A plain
        # model() call on repeated tokens overstates the stock cost by ~3 ms at 3 rows.
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
        toks = [(i * 7919) % 50000 + 100 for i in range(a.rows * (a.steps + 5))]
        if a.text:   # real routing: consecutive text tokens share experts like chat verify rows do
            text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "NOTES.md")).read()
            toks = tok.encode(text)[:a.rows * (a.steps + 5)]

        def block(s):
            blk = mx.array([toks[a.rows * s:a.rows * (s + 1)]])
            if a.plain:
                return model(blk, cache=cache)
            return bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]

        for s in range(5):
            mx.eval(block(s))
        ts = []
        for s in range(5, a.steps + 5):
            t0 = time.perf_counter()
            mx.eval(block(s))
            ts.append(time.perf_counter() - t0)
        print(f"{a.rows}-row blocks ({'plain call' if a.plain else 'oMLX verify wrapper'}): "
              f"{1000 * st.median(ts):.2f} ms/block (sync, median)")
        return
    if a.async_eval:
        t0 = time.perf_counter()
        nxt = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
        mx.async_eval(nxt)
        for _ in range(a.steps):
            y = nxt
            nxt = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
            mx.async_eval(nxt)
            y.item() if y.size == 1 else mx.eval(y)
        mx.eval(nxt)
        dt = time.perf_counter() - t0
        print(f"async pipeline: {1000 * dt / (a.steps + 1):.2f} ms/step -> {(a.steps + 1) / dt:.1f} tok/s")
        # CPU-side split: graph build, async_eval (encode + commit), wait for the previous token
        tb = te = tw = 0.0
        nxt = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
        mx.async_eval(nxt)
        for _ in range(a.steps):
            y = nxt
            t0 = time.perf_counter()
            nxt = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
            t1 = time.perf_counter()
            mx.async_eval(nxt)
            t2 = time.perf_counter()
            mx.eval(y)
            t3 = time.perf_counter()
            tb += t1 - t0; te += t2 - t1; tw += t3 - t2
        mx.eval(nxt)
        n = a.steps
        print(f"  per step: build {1000 * tb / n:.2f} ms, async_eval {1000 * te / n:.2f} ms, wait {1000 * tw / n:.2f} ms")
        return
    for _ in range(a.steps):
        t0 = time.perf_counter()
        out = mx.argmax(model(y, cache=cache)[:, -1, :], axis=-1)[:, None]
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        y = out
        build.append(t1 - t0)
        wait.append(t2 - t1)
        total.append(t2 - t0)
    ms = lambda xs: 1000 * st.median(xs)
    print(f"sync: {ms(total):.2f} ms/step ({1 / st.median(total):.1f} tok/s) "
          f"= build {ms(build):.2f} ms + eval/wait {ms(wait):.2f} ms  [ctx {a.ctx}, {a.steps} steps]")


if __name__ == "__main__":
    sys.exit(main())
