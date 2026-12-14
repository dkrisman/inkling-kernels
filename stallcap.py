"""A prefill chunk sized by what it costs at this request's context (INKLING_STALL_MS=500; default off).

While other requests decode, oMLX cuts a prompt's prefill into chunks, and each chunk is a pause for everyone else:
the running requests stop streaming, and a request that arrives has to wait for the chunk to end before it is even
admitted. oMLX sizes the chunk in time, not tokens (its target is a 500 ms pause), from the prefill throughput it
has measured. But it keeps the best throughput it ever saw, which is a short context's: at a long context the same
number of tokens takes several times as long (2,048 tokens on top of 100k tokens: well over a second), so the
pause is several times the target exactly where prompts are long.

With this switch the scheduler's contended chunk is sized from the throughput measured at the context the chunk
will run at: every single-request chunk is timed and its rate kept per context range (powers of two), and a
request's next chunk is `INKLING_STALL_MS` worth of tokens at its own range's rate, on oMLX's 64-token grid, never
under oMLX's floor (256 tokens) and never over what oMLX would have chosen. A range with no measurement yet uses
the nearest measured range below it, else oMLX's size. Nothing changes without decode contention, and nothing in
the prefill arithmetic: the same tokens go through the same forward, in more chunks.

INKLING_STALL_MS=MS     the pause a chunk may cost, in milliseconds (oMLX's own target is 500)
`activate()` is called from omlx_hook/sitecustomize.py when INKLING_STALL_MS is set.
"""
from __future__ import annotations

import logging
import os
import threading
import time

log = logging.getLogger("inkling_kernels")
STALL_MS = float(os.environ.get("INKLING_STALL_MS", "0") or 0)
GRID, FLOOR, MIN_TIMED = 64, 256, 256
RATES: dict[int, float] = {}        # context range (bit length of the context in tokens) -> tokens per second, smoothed
STATS = {"timed": 0, "shortened": 0}
_TLS = threading.local()            # .ctx: the context of the request whose chunk is being planned
_ORIG = {}


def bucket(ctx: int) -> int:
    return max(int(ctx), 1).bit_length()


def rate_for(ctx: int):
    """The rate measured in this context's range, else in the nearest measured range below it."""
    b = bucket(ctx)
    known = [k for k in RATES if k <= b]
    return RATES[max(known)] if known else None


def chunk_for(ctx: int, cap: int) -> int:
    """Tokens for one contended chunk at this context: STALL_MS at the measured rate, within [FLOOR, cap]."""
    rate = rate_for(ctx)
    if rate is None or STALL_MS <= 0:
        return cap
    return max(min(FLOOR, cap), min(cap, int(STALL_MS / 1000.0 * rate) // GRID * GRID))


def note(ctx: int, tokens: int, seconds: float) -> None:
    if tokens < MIN_TIMED or seconds <= 0:
        return
    b, rate = bucket(ctx + tokens // 2), tokens / seconds
    RATES[b] = rate if b not in RATES else 0.7 * RATES[b] + 0.3 * rate
    STATS["timed"] += 1


def activate() -> bool:
    if "size" in _ORIG:
        return True
    if STALL_MS <= 0:
        raise ValueError("INKLING_STALL_MS must be a positive number of milliseconds")
    import omlx.scheduler as SCH

    size0 = SCH.Scheduler._contended_chunk_size
    plan0 = SCH.Scheduler._plan_prefill_chunk
    run0 = SCH.Scheduler._run_prefill_chunks

    def run(self, plans):
        if len(plans) != 1:                     # a packed forward is not one request's rate
            return run0(self, plans)
        state, tokens = plans[0].state, int(plans[0].tokens)
        ctx = int(state.base_size) + int(state.tokens_processed)
        t = time.perf_counter()
        try:
            return run0(self, plans)
        finally:
            note(ctx, tokens, time.perf_counter() - t)

    def plan(self, state, *args, **kwargs):
        prev = getattr(_TLS, "ctx", None)
        _TLS.ctx = int(state.base_size) + int(state.tokens_processed)
        try:
            return plan0(self, state, *args, **kwargs)
        finally:
            _TLS.ctx = prev

    def size(self):
        cap = size0(self)
        ctx = getattr(_TLS, "ctx", None)
        if ctx is None:
            return cap
        mine = chunk_for(ctx, cap)
        if mine < cap:
            STATS["shortened"] += 1
            if STATS["shortened"] <= 3 or STATS["shortened"] % 500 == 0:
                log.warning("inkling-kernels: stallcap: a chunk at %d tokens of context is %d tokens, not %d (%.0f tok/s measured "
                            "there; %d chunks shortened so far)", ctx, mine, cap, rate_for(ctx) or 0.0, STATS["shortened"])
        return mine

    _ORIG.update(size=size0, plan=plan0, run=run0)
    SCH.Scheduler._contended_chunk_size = size
    SCH.Scheduler._plan_prefill_chunk = plan
    SCH.Scheduler._run_prefill_chunks = run
    log.warning("inkling-kernels: stallcap on: while requests decode, a prefill chunk is sized for a %.0f ms pause at the rate "
                "measured at its own context", STALL_MS)
    return True
