#!/usr/bin/env python3
"""What the kernels cache on a layer while serving must be usable from every thread.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_threadcache.py
  INKLING_PP_LAZY_DEBUG=1 $OMLX_PY -I tests/test_threadcache.py     (the behavior before the fix: must FAIL)

MLX gives each thread its own GPU stream. An array that has not been evaluated belongs to the stream of the thread
that built it: another thread that evaluates it fails with "There is no Stream(gpu, N) in current thread", and a
compiled function another thread traces while the array is still lazy keeps the lazy node and fails there for good.
The lanes (INKLING_CONC=cycles) run forwards on worker threads, so a per-layer cache built on first use has to be
evaluated where it is built (preproj's loop-controller slices were not).

The test takes an 11-token block through a fresh model on one thread, as the tail of a server's first prefill does:
blocks of up to 16 tokens run inside oMLX's compiled layer functions, and that is where preproj builds its cache.
Then, on a second thread:
  1. every array found in a layer's own attributes is used in a small computation;
  2. the same 11-token block, then the verify widths a lane runs (4, 3 and 2 tokens) and a single token go through
     the model on a cache filled there, each traced there;
  3. the logits of those blocks equal the first thread's for the same blocks.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"
WIDTHS = (4, 3, 2, 1)

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402

first = ThreadPoolExecutor(1, thread_name_prefix="first")
second = ThreadPoolExecutor(1, thread_name_prefix="second")
on = lambda pool, fn, *a: pool.submit(fn, *a).result()


def arrays(obj, path, out, seen, depth=0):
    """Arrays in a layer's own attributes (not its parameters or sub-modules), with where they were found."""
    if id(obj) in seen or depth > 4:
        return
    seen.add(id(obj))
    if isinstance(obj, mx.array):
        out.append((path, obj))
    elif isinstance(obj, (tuple, list)):
        for i, x in enumerate(obj):
            arrays(x, f"{path}[{i}]", out, seen, depth + 1)
    elif isinstance(obj, dict):
        for k, x in obj.items():
            arrays(x, f"{path}[{k!r}]", out, seen, depth + 1)


def layer_caches(model):
    out = []
    for layer in model.model.layers:
        for holder, tag in ((layer, ""), (layer.attn, ".attn"), (layer.mlp, ".mlp")):
            for k, v in list(holder.__dict__.items()):
                if k.startswith("_"):
                    arrays(v, f"layers[{layer.layer_idx}]{tag}.{k}", out, set())
    return out


def use(a):
    mx.eval(a.reshape(-1)[:1].astype(mx.float32) + 0.0)


def main():
    def setup():                                                     # loaded and installed on the thread that serves first, as in the server
        model, tok = db.load()
        mx.eval(model.parameters())
        db.install_kernels(model, KERNELS)
        return model, tok

    model, tok = on(first, setup)
    ids = tok.encode((HERE / "NOTES.md").read_text())[:64]
    fails = []

    def head():
        cache = make_prompt_cache(model)
        mx.eval(model(mx.array([ids[:11]]), cache=cache))          # the block that builds the per-layer caches
        return cache

    cache = on(first, head)
    found = layer_caches(model)
    lazy = 0
    for path, a in found:
        try:
            on(second, use, a)
        except Exception as e:                                       # noqa: BLE001
            lazy += 1
            if lazy <= 6:
                print(f"  not usable from a second thread: {path} {tuple(a.shape)}: {str(e)[:70]}")
    print(f"1. arrays cached on the layers after an 11-token block: {len(found)}, not usable from a second thread: {lazy}")
    if lazy:
        fails.append("cached arrays")

    def blocks(c):
        out, pos = [], 11
        for w in WIDTHS:
            lg = model(mx.array([ids[pos:pos + w]]), cache=c)
            lg = lg.logits if hasattr(lg, "logits") else lg
            mx.eval(lg)
            out.append(lg)
            pos += w
        return out

    try:                                                             # each thread on a cache it filled itself
        got = on(second, lambda: blocks(head()))
        print(f"2. blocks of {', '.join(map(str, WIDTHS))} tokens traced and run on the second thread: ok")
    except Exception as e:                                           # noqa: BLE001
        got = None
        print(f"2. blocks on the second thread FAILED: {str(e)[:120]}")
        fails.append("second-thread forward")
    if got is not None:
        want = on(first, blocks, cache)
        same = [bool(mx.array_equal(a, b)) for a, b in zip(want, got)]
        print(f"3. logits equal to the first thread's: {sum(same)} of {len(same)} blocks")
        if not all(same):
            fails.append("logits")
    print("FAIL: " + ", ".join(fails) if fails else "PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
