# E93b: oMLX 0.8.5 side server with the ragged sliding-window write as one scatter per tensor (timing experiment).
import inspect, textwrap
import mlx.core as mx
from omlx.patches.inkling2 import cache as C
_src = textwrap.dedent(inspect.getsource(C.append))
_old = """    if buffer.tails:
        for row, tail in enumerate(buffer.tails):
            start = buffer.n - tail
            buffer.keys[row, :, start : start + length] = keys[row]
            buffer.values[row, :, start : start + length] = values[row]
"""
_new = """    if buffer.tails:
        idx = (mx.array([buffer.n - t for t in buffer.tails], dtype=mx.int32)[:, None]
               + mx.arange(length, dtype=mx.int32)[None, :])[:, None, :, None]
        idx = mx.broadcast_to(idx, keys.shape)
        buffer.keys = mx.put_along_axis(buffer.keys, idx, keys, axis=2)
        buffer.values = mx.put_along_axis(buffer.values, idx, values, axis=2)
"""
assert _src.count(_old) == 1
exec(compile(_src.replace(_old, _new), "cache_append_fix", "exec"), C.__dict__)
print("E93b fix: cache.append ragged write as one scatter", flush=True)
