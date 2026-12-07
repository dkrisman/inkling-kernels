#!/usr/bin/env python3
"""fwd_host.py on oMLX 0.8.5 with the ragged sliding-window write in cache.append done as one scatter per tensor
(mx.put_along_axis) instead of one slice assignment per row. Timing experiment only (E93b)."""
import inspect, os, runpy, sys, textwrap
import mlx.core as mx
from omlx.patches.inkling2 import cache as C
src = textwrap.dedent(inspect.getsource(C.append))
old = """    if buffer.tails:
        for row, tail in enumerate(buffer.tails):
            start = buffer.n - tail
            buffer.keys[row, :, start : start + length] = keys[row]
            buffer.values[row, :, start : start + length] = values[row]
"""
new = """    if buffer.tails:
        idx = (mx.array([buffer.n - t for t in buffer.tails], dtype=mx.int32)[:, None]
               + mx.arange(length, dtype=mx.int32)[None, :])[:, None, :, None]
        idx = mx.broadcast_to(idx, keys.shape)
        buffer.keys = mx.put_along_axis(buffer.keys, idx, keys, axis=2)
        buffer.values = mx.put_along_axis(buffer.values, idx, values, axis=2)
"""
assert src.count(old) == 1
exec(compile(src.replace(old, new), "cache_append_fix", "exec"), C.__dict__)
print("cache.append: ragged write as one scatter per tensor", flush=True)
fwd = os.path.expanduser("~/src/inkling-kernels/research/batched/fwd_host.py")
sys.argv = [fwd] + sys.argv[1:]
runpy.run_path(fwd, run_name="__main__")
