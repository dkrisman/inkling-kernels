"""Ragged sliding-window rows written with one scatter (INKLING_RAGGED_WRITE=1; oMLX 0.8.5).

oMLX 0.8.5's batched MTP leaves a sliding-window state's rows ragged after a rollback with different accepted counts
(``tails``), and ``cache.append`` then writes each row's new keys and values with its own slice assignment: 2 x B
updates per sliding visit, ~2,700 per verify forward at 32 requests. This rebuilds ``append`` with that branch as one
``mx.put_along_axis`` per tensor at each row's own start: the same stored values (logits bit-identical), batched
forward at 32 requests 113 -> 70 ms. Upstream as jundot/omlx#6045; once that is in, the loop is gone and this steps
aside. oMLX 0.8.4 has no ragged rows (it shifts them at rollback), so it steps aside there too.
"""
from __future__ import annotations

import inspect
import logging
import textwrap

log = logging.getLogger("inkling_kernels")

_LOOP = """    if buffer.tails:
        for row, tail in enumerate(buffer.tails):
            start = buffer.n - tail
            buffer.keys[row, :, start : start + length] = keys[row]
            buffer.values[row, :, start : start + length] = values[row]
"""
_SCATTER = """    if buffer.tails:
        starts = mx.array([buffer.n - tail for tail in buffer.tails], dtype=mx.int32)
        slots = starts[:, None, None, None] + mx.arange(length, dtype=mx.int32)[:, None]
        slots = mx.broadcast_to(slots, keys.shape)
        buffer.keys = mx.put_along_axis(buffer.keys, slots, keys, axis=2)
        buffer.values = mx.put_along_axis(buffer.values, slots, values, axis=2)
"""


def install() -> bool:
    from omlx.patches.inkling2 import cache as C
    if getattr(C.append, "_ik_ragged", False):
        return True
    src = textwrap.dedent(inspect.getsource(C.append))
    if src.count(_LOOP) != 1:
        log.warning("inkling-kernels: ragged window write: oMLX's append has no per-row loop, left as is")
        return False
    # defined in the module's own namespace, so it sees later patches of its helpers as the original does
    exec(compile(src.replace(_LOOP, _SCATTER), "<raggedwin append>", "exec"), C.__dict__)
    C.append._ik_ragged = True
    log.warning("inkling-kernels: ragged window write: ragged sliding-window rows as one scatter per tensor")
    return True
