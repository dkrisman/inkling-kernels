#!/usr/bin/env python3
"""packfill's scheduler side (INKLING_PACK_PREFILL), CPU only, on stand-ins for oMLX's scheduler methods:

- the readiness check runs with a block drafter attached (oMLX's own returns False then), and nothing outside the
  check loses sight of the drafter; it is ready only while a request that could share a forward is waiting;
- a request with more than INKLING_PACK_MAX_ROW tokens to prefill is marked to run alone at admission unless a short
  request is around, and neither leads a packed forward nor joins one;
- oMLX's row planning sees no contended cap (so a request joins whole or not at all), while a chunk's own
  planning still does;
- the packed forward hands each request's chunk and cache to the model, asks for the drafter's layers once, and
  seeds the drafter per request with that request's slice at its own prompt position;
- the requests that can share a forward lead a step's prefills, and that step's first forward does not wait for the
  decode time an earlier prefill owes;
- another model family goes to oMLX's own methods untouched.

  $OMLX_PY -I tests/test_packfill_sched.py
"""
import os
import sys
import types
from pathlib import Path

os.environ["INKLING_PACK_MAX_ROW"] = "768"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
import omlx.scheduler as SCH  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.prefill import packed as PP  # noqa: E402

NS = types.SimpleNamespace
bad = total = 0
seen = []


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


if hasattr(M.Inkling2Layer, "_packed_call"):
    print("SKIP: this oMLX packs Inkling 2 prefill itself")
    sys.exit(0)

DRAFTER = NS(target_layer_ids=[3, 9], seeds=[])
DRAFTER.seed_request = lambda rid, layers, position: DRAFTER.seeds.append((rid, [tuple(x.shape) for x in layers], float(layers[0][0, 0, 0]), position))


def rec_drafter(model):
    return getattr(model, "drafter", None)


def rec_cap(self):
    return 512


def rec_chunk(self, state, *args, **kwargs):
    seen.append(("chunk", SCH.Scheduler._contended_prefill_cap(self)))
    return NS(state=state, tokens=int(state.tokens_remaining.shape[1]))


def rec_plan(self, state, candidates):
    seen.append(("plan", [r.request_id for r in candidates], SCH.Scheduler._contended_prefill_cap(self)))
    return [SCH.Scheduler._plan_prefill_chunk(self, state)]


def rec_forward(self, plans):
    seen.append(("stock forward", len(plans)))


def rec_prepare(self, request):
    request.remaining_tokens = request.after_lookup


def rec_gate(self):
    return False


def rec_advance(self, scheduled, rejected, first=frozenset()):
    seen.append(("advance", [r.request_id for r in self.prefilling], [SCH.Scheduler._prefill_gate_open(self) for _ in range(3)]))


stock = {name: getattr(SCH.Scheduler, name) for name in ("_plan_prefill_rows", "_plan_prefill_chunk", "_contended_prefill_cap",
                                                          "_forward_packed_prefill", "_prepare_prefix_cache_for_request", "_advance_chunked_prefills",
                                                          "_prefill_gate_open")}
stock_drafter, stock_model, stock_fams = SCH._block_drafter_for, M.Inkling2TextModel.__call__, (dict(PP._VLM_FAMILIES), dict(PP._MLX_LM_FAMILIES))
stock_min = SCH.packed_min_row_tokens
try:
    SCH._block_drafter_for = rec_drafter
    SCH.Scheduler._plan_prefill_rows = rec_plan
    SCH.Scheduler._plan_prefill_chunk = rec_chunk
    SCH.Scheduler._contended_prefill_cap = rec_cap
    SCH.Scheduler._forward_packed_prefill = rec_forward
    SCH.Scheduler._prepare_prefix_cache_for_request = rec_prepare
    SCH.Scheduler._advance_chunked_prefills = rec_advance
    SCH.Scheduler._prefill_gate_open = rec_gate
    import packfill  # noqa: E402

    assert packfill.activate()
    ink = NS(args=NS(model_type="inkling2_loop"), drafter=DRAFTER)
    other = NS(args=NS(model_type="qwen3_5_moe"), drafter=DRAFTER)

    def sched(model, waiting=(1,)):
        return NS(model=model, _packed_prefill_disabled=None, config=NS(moe_offload_active=False), _packed_prefill_family=None,
                  _packed_min_row_tokens=None, _prefill_states={}, waiting=list(waiting))

    def state(rid, left, processed=0, cached=0):
        return NS(tokens_remaining=mx.zeros((1, left), dtype=mx.int32), tokens_processed=processed, base_size=0, boundary_enabled=False,
                  request=NS(request_id=rid, rope_deltas=0.0, cached_tokens=cached, prompt_token_ids=[0] * (cached + processed + left)),
                  cache=[NS(state=mx.zeros((1,)))])

    # --- readiness
    s = sched(ink)
    check("the readiness check passes for Inkling 2 with a block drafter attached", SCH.Scheduler._packed_prefill_ready(s) is True)
    check("outside the check the drafter is still found", SCH._block_drafter_for(ink) is DRAFTER)
    check("the floor for a packed row is oMLX's or higher", s._packed_min_row_tokens is not None and s._packed_min_row_tokens >= 64,
          f"({s._packed_min_row_tokens})")
    check("another family with a block drafter stays unpacked, as in oMLX", SCH.Scheduler._packed_prefill_ready(sched(other)) is False)
    s = sched(ink, waiting=())
    check("not ready while nothing waits and nothing short is in prefill", SCH.Scheduler._packed_prefill_ready(s) is False)
    s._prefill_states = {"long": state("long", 3000)}
    check("not ready beside long prompts alone", SCH.Scheduler._packed_prefill_ready(s) is False)
    s._prefill_states["short"] = state("short", 500)
    check("ready once a request with no more than 768 tokens left is in prefill", SCH.Scheduler._packed_prefill_ready(s) is True)

    # --- admission
    def request(prompt, after_lookup):
        return NS(prompt_token_ids=[0] * prompt, after_lookup=None if after_lookup is None else [0] * after_lookup,
                  remaining_tokens=None, packed_prefill_excluded=False)

    marks = []
    for model in (ink, other):
        for r in (request(5000, None), request(5000, 300), request(5000, 900), request(500, None), request(5000, 0)):
            SCH.Scheduler._prepare_prefix_cache_for_request(sched(model, waiting=[request(4000, None)]), r)
            marks.append(r.packed_prefill_excluded)
    check("a request with more than 768 tokens to prefill is marked to run alone; a cached prompt with a short rest is not",
          marks[:5] == [True, False, True, False, False])
    check("another family's requests are not marked", marks[5:] == [False] * 5)
    beside = []
    s = sched(ink, waiting=[request(4000, None), request(500, None)])
    r = request(5000, None)
    SCH.Scheduler._prepare_prefix_cache_for_request(s, r)
    beside.append(r.packed_prefill_excluded)
    s = sched(ink, waiting=[r])                                    # itself in the queue does not count
    SCH.Scheduler._prepare_prefix_cache_for_request(s, r)
    beside.append(r.packed_prefill_excluded)
    s, r = sched(ink, waiting=()), request(5000, None)
    s._prefill_states = {"short": NS(tokens_remaining=mx.zeros((1, 400), dtype=mx.int32))}
    SCH.Scheduler._prepare_prefix_cache_for_request(s, r)
    beside.append(r.packed_prefill_excluded)
    check("beside a short request (waiting, or in prefill) a long one is not marked", beside == [False, True, False])

    # --- planning
    s = sched(ink)
    short, long_, mid = state("short", 300), state("long", 2000), state("mid", 700)
    s._prefill_states = {"short": short, "long": long_, "mid": mid}
    reqs = [short.request, long_.request, mid.request]
    seen.clear()
    SCH.Scheduler._plan_prefill_rows(s, state("head", 400), reqs)
    check("a request with more than 768 tokens left does not join", seen[0][1] == ["short", "mid"])
    check("oMLX's row planning sees no contended cap, a chunk's own planning does", seen[0][2] == 0 and seen[1] == ("chunk", 512))
    seen.clear()
    SCH.Scheduler._plan_prefill_rows(s, state("head", 900), reqs)
    check("a head with more than 768 tokens left runs alone", seen[0][1] == [])
    check("after planning the cap is seen again", SCH.Scheduler._contended_prefill_cap(s) == 512)
    seen.clear()
    SCH.Scheduler._plan_prefill_rows(sched(other), state("head", 900), reqs)
    check("another family is planned by oMLX as before", seen[0][1] == ["short", "long", "mid"] and seen[0][2] == 512)

    # --- the order of a step's prefills, and the decode debt
    from collections import deque

    def step(model, left):
        s = sched(model)
        s._prefill_states = {name: state(name, n) for name, n in left}
        s.prefilling = deque(st.request for st in s._prefill_states.values())
        seen.clear()
        SCH.Scheduler._advance_chunked_prefills(s, [], [])
        return seen[0][1], seen[0][2], type(s.prefilling) is deque

    order, gates, kept = step(ink, [("long1", 5000), ("s1", 300), ("long2", 900), ("s2", 768)])
    check("requests that can share a forward lead the step, each group in its own order",
          order == ["s1", "s2", "long1", "long2"] and kept)
    check("the step's first forward does not wait for the decode debt, later ones do", gates == [True, False, False])
    order, gates, _ = step(ink, [("long1", 5000), ("long2", 900)])
    check("long prompts alone: the order and the gate as in oMLX", order == ["long1", "long2"] and gates == [False] * 3)
    order, gates, _ = step(other, [("long1", 5000), ("s1", 300)])
    check("another family: the order and the gate as in oMLX", order == ["long1", "s1"] and gates == [False] * 3)
    check("outside a step the gate is oMLX's", SCH.Scheduler._prefill_gate_open(sched(ink)) is False)

    # --- the packed forward and the drafter's seeds
    calls = []

    def fake_run(model, rows, capture_layer_ids=None):
        calls.append(([(r.request_id, int(r.tokens.shape[1])) for r in rows], capture_layer_ids))
        total_tokens = sum(int(r.tokens.shape[1]) for r in rows)
        ramp = mx.arange(total_tokens).reshape(1, total_tokens, 1).astype(mx.float32)
        return NS(hidden_states=[ramp, ramp + 1000.0])

    def capture(self, request, prefill_model, start, n, kwargs, first_chunk=False):
        keep_from = len(request.prompt_token_ids) - 100           # a drafter window of 100 tokens
        if start + n <= keep_from:
            return None
        kwargs["capture_layer_ids"] = list(DRAFTER.target_layer_ids)
        return max(0, keep_from - start)

    packfill.run, real_run = fake_run, packfill.run
    try:
        s = sched(ink)
        s._dflash_prefill_capture = types.MethodType(capture, s)
        a, b, c = state("a", 300), state("b", 80, cached=50), state("c", 500, processed=1000)
        c.request.prompt_token_ids = [0] * 4000                    # c's chunk ends far before its prompt does
        plans = [NS(state=a, tokens=300), NS(state=b, tokens=80), NS(state=c, tokens=400)]
        DRAFTER.seeds.clear()
        SCH.Scheduler._forward_packed_prefill(s, plans)
        check("the model gets each request's chunk in order and the drafter's layer ids once",
              calls == [([("a", 300), ("b", 80), ("c", 400)], [3, 9])])
        check("each request's remaining tokens advance by its chunk",
              [int(x.tokens_remaining.shape[1]) for x in (a, b, c)] == [0, 0, 100])
        # a: 300 tokens from position 0, the window is its last 100 -> packed rows 200..299, seeded at 200
        # b: 80 tokens from position 50 (50 cached), prompt of 130 -> keeps from prompt position 30: all 80, packed rows 300..379, at 50
        # c: its chunk ends before the window starts -> no seed
        check("the drafter is seeded per request with that request's slice at its prompt position",
              DRAFTER.seeds == [("a", [(1, 100, 1), (1, 100, 1)], 200.0, 200), ("b", [(1, 80, 1), (1, 80, 1)], 300.0, 50)],
              f"({DRAFTER.seeds})")
        seen.clear()
        SCH.Scheduler._forward_packed_prefill(sched(other), plans)
        check("another family's packed forward is oMLX's own", seen == [("stock forward", 3)])
    finally:
        packfill.run = real_run
finally:
    for name, fn in stock.items():
        setattr(SCH.Scheduler, name, fn)
    SCH._block_drafter_for, SCH.packed_min_row_tokens, M.Inkling2TextModel.__call__ = stock_drafter, stock_min, stock_model
    PP._VLM_FAMILIES.clear(), PP._VLM_FAMILIES.update(stock_fams[0]), PP._MLX_LM_FAMILIES.clear(), PP._MLX_LM_FAMILIES.update(stock_fams[1])

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
