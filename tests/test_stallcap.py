#!/usr/bin/env python3
"""stallcap (INKLING_STALL_MS): a contended prefill chunk is sized from the rate measured at the request's own
context. CPU only, on stand-ins for oMLX's scheduler methods:

- a chunk's time is kept per context range, a packed forward's and a sliver's are not;
- the chunk for a context is INKLING_STALL_MS at that range's rate, on the 64-token grid, never under 256 tokens
  and never over oMLX's own size; an unmeasured range uses the nearest measured one below it, else oMLX's size;
- the size is changed only while a request's chunk is being planned.

  $OMLX_PY -I tests/test_stallcap.py
"""
import os
import sys
import types
from pathlib import Path

os.environ["INKLING_STALL_MS"] = "500"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import omlx.scheduler as SCH  # noqa: E402

NS = types.SimpleNamespace
bad = total = 0
seen = []


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


clock = [0.0]
stock = {n: getattr(SCH.Scheduler, n) for n in ("_contended_chunk_size", "_plan_prefill_chunk", "_run_prefill_chunks")}
try:
    SCH.Scheduler._contended_chunk_size = lambda self: 2048
    SCH.Scheduler._plan_prefill_chunk = lambda self, state, *a, **k: seen.append(SCH.Scheduler._contended_chunk_size(self)) or "plan"

    def rec_run(self, plans):
        clock[0] += self.takes
        return [True] * len(plans)

    SCH.Scheduler._run_prefill_chunks = rec_run
    import stallcap  # noqa: E402

    stallcap.time = NS(perf_counter=lambda: clock[0])                # the chunks below take what `takes` says
    assert stallcap.activate()

    def state(base, done):
        return NS(base_size=base, tokens_processed=done)

    def run(base, done, tokens, seconds, rows=1):
        s = NS(takes=seconds)
        SCH.Scheduler._run_prefill_chunks(s, [NS(state=state(base, done), tokens=tokens)] * rows)

    def planned(base, done):
        seen.clear()
        out = SCH.Scheduler._plan_prefill_chunk(NS(), state(base, done))
        return seen[0] if out == "plan" else None

    check("nothing measured: oMLX's size", planned(100000, 0) == 2048 and not stallcap.RATES)
    run(0, 0, 2048, 0.25)                                            # 8,192 tok/s at a short context
    check("a short context's rate leaves oMLX's size alone there", planned(0, 0) == 2048)
    check("an unmeasured long context uses the nearest measured range below", planned(100000, 0) == 2048)
    run(100000, 2048, 2048, 1.6)                                     # 1,280 tok/s at 100k
    check("at the measured long context the chunk is 500 ms of tokens on the 64-token grid",
          planned(100000, 4096) == 640, f"({planned(100000, 4096)})")
    check("the short context still gets oMLX's size", planned(1000, 0) == 2048)
    check("a context between the two uses the range below it", planned(40000, 0) == 2048)
    check("a longer, unmeasured context uses the long range's rate", planned(400000, 0) == 640)
    run(400000, 0, 2048, 8.0)                                        # 256 tok/s: 500 ms would be 128 tokens
    check("never under 256 tokens", planned(400000, 2048) == 256)
    before = dict(stallcap.RATES)
    run(100000, 0, 2048, 0.1, rows=3)
    run(100000, 0, 100, 0.001)
    check("a packed forward and a sliver under 256 tokens are not timed", stallcap.RATES == before)
    run(100000, 0, 2048, 0.8)                                        # 2,560 tok/s: smoothed with 1,280
    check("a range's rate is smoothed over its chunks", 1280 < stallcap.RATES[stallcap.bucket(101024)] < 2560
          and planned(100000, 0) == 768, f"({planned(100000, 0)})")
    check("outside a chunk's planning the size is oMLX's", SCH.Scheduler._contended_chunk_size(NS()) == 2048)
finally:
    for n, fn in stock.items():
        setattr(SCH.Scheduler, n, fn)

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
