"""Fewer host ops in oMLX's batched rollback (INKLING_ROLLBACK_MEMO=1).

After a batched step's acceptance oMLX 0.8.4's `mtp_partial_rollback` trims every sliding-window visit's buffer
(`inkling2.cache.trim`): each of the ~40 visits builds its own per-request shift array, and each of its two rolls
(keys, values) broadcasts, reshapes and casts it again before oMLX's native `roll_rows` kernel. The shifts are the
same for every visit of a rollback, so here trim is oMLX's own (source asserted) with the shift array memoized per
shift pattern, and the native roll reuses one int32 row vector per (shift array, buffer shape). Same kernels, same
arguments, same results; only host calls drop.
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
ON = os.environ.get("INKLING_ROLLBACK_MEMO", "") not in ("", "0")
STATS = {"trims": 0, "shift_hit": 0, "rows_hit": 0}
_TRIM_SHA = None   # set on first install from oMLX 0.8.4's source; any other source refuses to install
_EXPECT = (
    "    buffer = _buffer(state)\n",
    "    state.cache[KEYS] = state.cache[VALUES] = buffer.view = None\n",
    "        shift = mx.array(extra, dtype=mx.int32)[:, None]\n",
    "        buffer.keys = _roll_logical_prefix(buffer.keys, shift, buffer.n, 2, most)\n",
    "        buffer.values = _roll_logical_prefix(buffer.values, shift, buffer.n, 2, most)\n",
    "        buffer.pads = [pad + more for pad, more in zip(buffer.pads, extra)]\n",
    "    _publish(state, buffer)\n",
)


def install() -> bool:
    if not ON:
        return False
    from omlx.patches import kv_roll as KR
    from omlx.patches.inkling2 import cache as W
    if getattr(W.trim, "_ik_rollfast", False):
        return True
    src = inspect.getsource(W.trim)
    if not all(src.count(line) == 1 for line in _EXPECT) or src.count("\n") > 22:
        log.warning("inkling-kernels: rollback memo: oMLX's cache.trim changed; not installed")
        return False
    shifts, rows = {}, {}

    def shift_for(extra):
        s = shifts.get(extra)
        if s is None:
            if len(shifts) > 256:
                shifts.clear()
                rows.clear()
            s = shifts[extra] = mx.array(list(extra), dtype=mx.int32)[:, None]
        else:
            STATS["shift_hit"] += 1
        return s

    def trim(state, counts):
        """oMLX 0.8.4's cache.trim with the shift array memoized."""
        buffer = W._buffer(state)
        if buffer.keys is None or min(counts) < 0 or max(counts) > buffer.n:
            return False
        state.cache[W.KEYS] = state.cache[W.VALUES] = buffer.view = None
        common = min(counts)
        buffer.n -= common
        extra = [count - common for count in counts]
        most = max(extra)
        if most:
            shift = shift_for(tuple(extra))
            buffer.keys = W._roll_logical_prefix(buffer.keys, shift, buffer.n, 2, most)
            buffer.values = W._roll_logical_prefix(buffer.values, shift, buffer.n, 2, most)
            buffer.pads = [pad + more for pad, more in zip(buffer.pads, extra)]
        W._publish(state, buffer)
        STATS["trims"] += 1
        return True

    orig_native = KR._native_roll

    def native_roll(x, s, length, axis, max_shift):
        """oMLX's _native_roll with the row vector reused for a memoized shift array."""
        if (not 0 < max_shift < length or max_shift > KR._NATIVE_ROLL_MAX_SHIFT or x.itemsize not in (1, 2, 4)
                or mx.default_device() != mx.gpu or not KR._attention_fast.has_symbol("roll_rows")):
            return None
        key = (id(s), tuple(x.shape[:axis]))
        hit = rows.get(key)
        if hit is None or hit[0] is not s:
            if not any(v is s for v in shifts.values()):
                return orig_native(x, s, length, axis, max_shift)
            hit = rows[key] = (s, mx.broadcast_to(s, x.shape[:axis]).reshape(-1).astype(mx.int32))
        else:
            STATS["rows_hit"] += 1
        return KR._attention_fast.roll_rows(x, hit[1], axis % x.ndim, length, max_shift)

    trim._ik_rollfast = True
    W.trim = trim
    KR._native_roll = native_roll
    log.warning("inkling-kernels: batched rollback shifts built once per pattern")
    return True
