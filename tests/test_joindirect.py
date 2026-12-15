#!/usr/bin/env python3
"""joindirect (INKLING_JOIN_DIRECT): a request that joins requests decoding in the lanes is taken as
it is. No model: oMLX's own batch generator patches, conc's per-request caches, and stand-in cache layers on the CPU.

- a direct join keeps the running rows' draft state and their own caches, files the new row's cache beside them,
  joins nothing and calls no reconcile; the batch's per-row fields (ids, next tokens) line up;
- the joined cache is rebuilt from the rows, in the batch's order, the next time oMLX needs it (a flush);
- one running request: its draft state becomes a batch state of one row, its cache that row's own;
- a row removed between a direct join and the next step leaves the other rows' state in place (oMLX alone would
  drop it without bringing the rows back to its ordinary step); when the running rows are the ones removed, the
  state goes and the joined cache is rebuilt;
- taken the ordinary way: a batch that would enter oMLX's batched mode, a batch without a draft state, rows not
  held per request, a donor that already decodes;
- the two experimental words (batched, enter): a join to a batch in batched mode starts the new row on its own
  cache, joins that cache to the batch's and keeps every running row's state; the step after it hands out the
  new row's first tokens and touches nothing else; a second join in the next step has its first tokens handed
  out ahead of oMLX's step, which no row enters with tokens queued; a
  new row that ends on its first tokens leaves the batch; a join from the lanes joins the rows' own caches
  first; a row between two blocks or a new row that did not start: the ordinary join, the donor's cache as it was;
- an oMLX whose batch generator lacks one of the names the module wraps leaves it off (conc logs it); one whose
  `_emit_ragged_responses` reads differently leaves the two experimental words off and the rest on.

  $OMLX_PY -I tests/test_joindirect.py
"""
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/omlx_hook"]
import os  # noqa: E402

os.environ["INKLING_JOIN_DIRECT"] = "1"
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
import omlx.scheduler  # noqa: E402,F401  (its patches of mlx-lm's extend and filter)
from mlx_lm.generate import GenerationBatch as GB  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

import conc  # noqa: E402
import joindirect  # noqa: E402

bad = total = 0


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


class Layer:
    """A cache layer that only knows which requests' rows it holds."""

    def __init__(self, rows):
        self.rows = list(rows)

    def merge(self, layers):
        return Layer([r for layer in layers for r in layer.rows])

    def extract(self, idx):
        return Layer([self.rows[idx]])

    def filter(self, keep):
        self.rows = [self.rows[i] for i in keep]

    def extend(self, other):
        self.rows += other.rows

    @property
    def state(self):
        return []


CALLS = {"reconcile": 0, "cycle": 0, "detach": 0}
STARTS = []
MODEL = SimpleNamespace(_omlx_mtp_multi_request=True)


class Matcher:
    def advance(self, token):
        return False


def batch(uids, joined=True):
    b = GB.__new__(GB)
    b.model, b.uids = MODEL, list(uids)
    b.prompt_cache = [Layer(uids), Layer(uids)] if joined else []
    b.tokens = [[u] for u in uids]
    b.samplers, b.fallback_sampler = [None] * len(uids), None
    b.logits_processors, b.stop_sequences = [[] for _ in uids], [None] * len(uids)
    b.max_tokens = [100] * len(uids)
    b._current_tokens, b._current_logprobs = None, []
    b._next_tokens, b._next_logprobs = mx.array(list(uids)), [mx.zeros(4) for _ in uids]
    b._token_context, b._num_tokens, b._matchers = [None] * len(uids), [0] * len(uids), [Matcher() for _ in uids]
    return b


def state(uid, **kw):
    return SimpleNamespace(uid=uid, chain=True, queue=deque(), next_main=mx.array([1]), drafts=mx.array([1, 2]),
                           reentry_probe=False, stats=None, **kw)


def running(uids):
    """A batch decoding in the lanes: a draft state per row, each row's cache its own, the joined cache stale."""
    b = batch(uids)
    b._omlx_mtp_batch_state = bg._MtpBatchState(states={u: state(u) for u in uids})
    b.__dict__[conc.ROWS] = {u: [Layer([u]), Layer([u])] for u in uids}
    conc._wrap_class(GB)
    return b


bg.apply()
conc.MODE["cycles"] = (8, 2)
conc.BATCH_MIN = 5
conc._private_rows(bg)
orig_reconcile = bg._reconcile_mtp_batch_to_standard


def counted(gen_batch):
    CALLS["reconcile"] += 1
    return orig_reconcile(gen_batch)


bg._reconcile_mtp_batch_to_standard = counted


def fake_cycle(gen_batch, batch_state):          # oMLX's batched step (it needs a model): that it was reached is the point
    CALLS["cycle"] += 1
    CALLS["queued at the cycle"] = sum(len(st.queue) for st in batch_state.states.values())
    return ["oMLX's step"]


def fake_start(row, **kw):                       # oMLX's start of one row: a forward of the row, two tokens queued
    uid = row.uids[0]
    STARTS.append(uid)
    if uid == 99:
        return                                   # a row that does not start
    for layer in row.prompt_cache:
        layer.rows = [("started", r) for r in layer.rows]
    row._omlx_mtp_state = state(uid)
    row._omlx_mtp_state.stats = bg._MtpStats()
    row._omlx_mtp_state.queue.extend([(11, mx.zeros(4), "init"), (12, mx.zeros(4), "init")])


bg._run_verify_cycle_batched = fake_cycle
bg._post_init_mtp = fake_start
conc.CYCLES["detach_all"] = lambda: CALLS.__setitem__("detach", CALLS["detach"] + 1)
EXPERIMENT = {"batched", "enter"}
joindirect.ON.update(EXPERIMENT)                 # installed with the two experimental words; the checks below switch them
joindirect.install(bg, vars(conc))
joindirect.ON.difference_update(EXPERIMENT)
rows_of = lambda b: {u: [layer.rows for layer in c] for u, c in b.__dict__.get(conc.ROWS, {}).items()}  # noqa: E731

# --- a direct join ---------------------------------------------------------------------------------------------
b = running([1, 2])
kept = b._omlx_mtp_batch_state
flushes = conc.STATS.get("flushes", 0)
b.extend(batch([3]))
check("the new row is in the batch", b.uids == [1, 2, 3] and b._next_tokens.tolist() == [1, 2, 3] and len(b._next_logprobs) == 3)
check("the running rows keep their draft state", b._omlx_mtp_batch_state is kept and set(kept.states) == {1, 2})
check("every row's cache is its own", rows_of(b) == {1: [[1], [1]], 2: [[2], [2]], 3: [[3], [3]]}, str(rows_of(b)))
check("nothing was joined and no reconcile ran", b.prompt_cache == [] and CALLS["reconcile"] == 0
      and conc.STATS.get("flushes", 0) == flushes, f"reconcile {CALLS['reconcile']}")
check("the wrapped extract hands out the rows", [layer.rows for layer in b.extract_cache(2)] == [[3], [3]])
kept.states[3] = state(3)            # the step after the join starts the row
b.extend(batch([4]))
check("a second direct join", b.uids == [1, 2, 3, 4] and set(rows_of(b)) == {1, 2, 3, 4} and b._omlx_mtp_batch_state is kept)
conc.ORIG["flush"](b)
check("a flush rebuilds the joined cache in the batch's order", [layer.rows for layer in b.prompt_cache] == [[1, 2, 3, 4]] * 2
      and not b.__dict__[conc.ROWS], str([layer.rows for layer in b.prompt_cache]))

# --- a row removed before the next step --------------------------------------------------------------------------
b = running([1, 2])
kept = b._omlx_mtp_batch_state
b.extend(batch([3]))
b.filter([0, 2])                     # request 2 goes (a cancel between two steps)
check("a running row removed: the other keeps its state, the new row stays filed",
      b.uids == [1, 3] and b._omlx_mtp_batch_state is kept and set(kept.states) == {1} and set(rows_of(b)) == {1, 3}
      and b.prompt_cache == [], f"{b.uids} {set(kept.states)} {set(rows_of(b))}")
b = running([1, 2])
b.extend(batch([3]))
b.filter([0, 1])                     # the new row goes
check("the new row removed: the batch is as before the join",
      b.uids == [1, 2] and set(b._omlx_mtp_batch_state.states) == {1, 2} and set(rows_of(b)) == {1, 2})
b = running([1, 2])
b.extend(batch([3]))
b.filter([2])                        # both running rows go
check("the running rows removed: no draft state is left and the joined cache is the new row",
      b.uids == [3] and getattr(b, "_omlx_mtp_batch_state", None) is None
      and [layer.rows for layer in b.prompt_cache] == [[3], [3]], str(getattr(b, "prompt_cache", None)))
b = running([1, 2])
b.extend(batch([3]))
b.filter([0])                        # one running row is left alone
check("filtered to one running row: oMLX's own hand-over to a single request",
      b.uids == [1] and getattr(b, "_omlx_mtp_batch_state", None) is None and b._omlx_mtp_state.uid == 1
      and [layer.rows for layer in b.prompt_cache] == [[1], [1]])

# --- one running request ---------------------------------------------------------------------------------------
b = batch([7])
b._omlx_mtp_state = state(7)
single = b._omlx_mtp_state
before = CALLS["reconcile"]
b.extend(batch([8]))
check("one running request: its state becomes a batch state of one row",
      b.uids == [7, 8] and getattr(b, "_omlx_mtp_state", None) is None and b._omlx_mtp_batch_state.states == {7: single}
      and rows_of(b) == {7: [[7], [7]], 8: [[8], [8]]} and b.prompt_cache == [] and CALLS["reconcile"] == before)
batch_single = batch([9])
batch_single._omlx_mtp_state = state(9)
check("oMLX's hand-over of a single request is held back while it can join directly",
      bg._handoff_mtp_for_late_join(batch_single, batch_single._omlx_mtp_state) is False and batch_single._omlx_mtp_state is not None)

# --- taken the ordinary way ----------------------------------------------------------------------------------------
stats = dict(joindirect.STATS)


def stock(name, b, donor, reason):
    n = joindirect.STATS.get(reason, 0)
    try:
        b.extend(donor)
    except Exception as exc:  # noqa: BLE001  (oMLX's reconcile needs a model; that it was reached is the point)
        note = f"(oMLX's path raised {type(exc).__name__})"
    else:
        note = ""
    check(name, joindirect.STATS.get(reason, 0) == n + 1, f"{reason!r} {note}")


b = running([1, 2, 3, 4])
stock("four running requests and a fifth: oMLX's batched mode, the ordinary join", b, batch([5]), "stock: enters batched mode")
b = running([1, 2])
del b._omlx_mtp_batch_state
stock("no draft state (parked or calibrating)", b, batch([3]), "stock: no batch state")
b = running([1, 2])
del b.__dict__[conc.ROWS][2]
stock("a row not held per request", b, batch([3]), "stock: rows not private")
b = running([1, 2])
donor = batch([3])
donor._omlx_mtp_state = state(3)
stock("a donor that already decodes", b, donor, "stock: donor decodes already")
conc.BATCHED[0] = True
stock("oMLX's batched mode", running([1, 2]), batch([3]), "stock: batched mode")
conc.BATCHED[0] = False
check("the direct joins were counted", joindirect.STATS["direct"] == stats["direct"] and stats["direct"] >= 7 and stats["single"] == 1, str(stats))

# --- a join at INKLING_CONC_BATCH requests and more (batched, enter) ---------------------------------------------------
check("INKLING_JOIN_DIRECT=1 does not name the experimental words", joindirect.DEFAULT == {"rows", "lanes", "single"}
      and not joindirect.ON & EXPERIMENT)
check("this oMLX's _emit_ragged_responses is the text the module follows", joindirect.emit_digest(bg.__file__) in joindirect.EMIT_KNOWN,
      str(joindirect.emit_digest(bg.__file__)))
joindirect.ON.update(EXPERIMENT)


def batched_running(uids):
    """A batch decoding in oMLX's batched mode: a draft state per row, one joined cache."""
    b = batch(uids)
    b._omlx_mtp_batch_state = bg._MtpBatchState(states={u: state(u) for u in uids})
    conc._wrap_class(GB)
    return b


cache_rows = lambda b: [layer.rows for layer in b.prompt_cache]  # noqa: E731
conc.BATCHED[0] = True
b = batched_running([1, 2, 3, 4, 5])
kept, before, n = b._omlx_mtp_batch_state, CALLS["reconcile"], joindirect.STATS.get("direct: batched", 0)
del STARTS[:]
b.extend(batch([6]))
check("batched: the new row is started on its own and then joined; the running rows keep their state",
      b.uids == [1, 2, 3, 4, 5, 6] and STARTS == [6] and b._omlx_mtp_batch_state is kept and set(kept.states) == {1, 2, 3, 4, 5, 6}
      and cache_rows(b) == [[1, 2, 3, 4, 5, ("started", 6)]] * 2 and CALLS["reconcile"] == before
      and joindirect.STATS.get("direct: batched", 0) == n + 1 and not b.__dict__.get(conc.ROWS), f"{cache_rows(b)} starts {STARTS}")
check("batched: the new row's first two tokens are queued, the running rows' queues are empty",
      len(kept.states[6].queue) == 2 and not any(kept.states[u].queue for u in (1, 2, 3, 4, 5)) and b.__dict__.get(joindirect.FRESH) == {6})
conc.BATCHED[0] = True               # (oMLX's drop of the donor's state leaves conc's flag off until the next step)
cycles = CALLS["cycle"]
out = bg._run_verify_cycle_batched(b, kept)
check("the step after it hands out the new row's two tokens and nothing else",
      [(r.uid, r.token, r.finish_reason) for r in out] == [(6, 11, None), (6, 12, None)] and CALLS["cycle"] == cycles
      and b.tokens[5] == [6, 11, 12] and b._num_tokens == [0, 0, 0, 0, 0, 2] and not kept.states[6].queue
      and kept.states[6].stats.init_emits == 2 and b.uids == [1, 2, 3, 4, 5, 6], str([(r.uid, r.token) for r in out]))
check("the step after that is oMLX's", bg._run_verify_cycle_batched(b, kept) == ["oMLX's step"] and CALLS["cycle"] == cycles + 1
      and joindirect.FRESH not in b.__dict__ and joindirect.ALONE not in b.__dict__)

b = batched_running([1, 2, 3, 4, 5])
kept = b._omlx_mtp_batch_state
b.extend(batch([6]))
bg._run_verify_cycle_batched(b, kept)
b.extend(batch([7]))                 # a second request joins in the very next step
cycles = CALLS["cycle"]
out = bg._run_verify_cycle_batched(b, kept)
check("two joins in two successive steps: the second one's first tokens go out, then oMLX's step runs with no row's tokens queued",
      [(r.uid, r.token) for r in out[:2]] == [(7, 11), (7, 12)] and out[2:] == ["oMLX's step"] and CALLS["cycle"] == cycles + 1
      and CALLS["queued at the cycle"] == 0 and not kept.states[7].queue and b.tokens[6] == [7, 11, 12] and b.uids == [1, 2, 3, 4, 5, 6, 7]
      and joindirect.FRESH not in b.__dict__ and joindirect.ALONE not in b.__dict__, str(out))
check("... and the step after it is oMLX's alone", bg._run_verify_cycle_batched(b, kept) == ["oMLX's step"] and CALLS["cycle"] == cycles + 2)

b = batched_running([1, 2, 3, 4, 5])
kept = b._omlx_mtp_batch_state
b.extend(batch([6]))
bg._run_verify_cycle_batched(b, kept)
donor = batch([7])
donor.max_tokens = [1]
b.extend(donor)                      # ... and the second request ends on its first token
cycles = CALLS["cycle"]
out = bg._run_verify_cycle_batched(b, kept)
check("the same with a second row that ends on its first token: it leaves, oMLX's step runs on the others",
      [(r.uid, r.token, r.finish_reason) for r in out[:1]] == [(7, 11, "length")] and out[1:] == ["oMLX's step"] and CALLS["cycle"] == cycles + 1
      and b.uids == [1, 2, 3, 4, 5, 6] and set(kept.states) == {1, 2, 3, 4, 5, 6} and b._omlx_mtp_batch_state is kept, str(out))

b = batched_running([1, 2, 3, 4, 5])
kept = b._omlx_mtp_batch_state
donor = batch([6])
donor.max_tokens = [1]
b.extend(donor)
out = bg._run_verify_cycle_batched(b, kept)
check("a new row that ends on its first token leaves the batch with its cache; the others are as before",
      [(r.uid, r.token, r.finish_reason) for r in out] == [(6, 11, "length")] and [layer.rows for layer in out[0].prompt_cache] == [[("started", 6)]] * 2
      and b.uids == [1, 2, 3, 4, 5] and set(kept.states) == {1, 2, 3, 4, 5} and cache_rows(b) == [[1, 2, 3, 4, 5]] * 2
      and b._omlx_mtp_batch_state is kept, f"{b.uids} {cache_rows(b)}")

b = batched_running([1, 2, 3, 4, 5])
kept = b._omlx_mtp_batch_state
b.extend(batch([6]))
b.filter([0, 1, 2, 3, 5])            # a running request is cancelled before the next step
out = bg._run_verify_cycle_batched(b, kept)
check("a running row removed before the next step: the new row's tokens still go out, the state is kept",
      [(r.uid, r.token) for r in out] == [(6, 11), (6, 12)] and b.uids == [1, 2, 3, 4, 6] and b._omlx_mtp_batch_state is kept
      and set(kept.states) == {1, 2, 3, 4, 6}, f"{b.uids} {set(kept.states)}")

conc.BATCHED[0] = False
b = running([1, 2, 3, 4])            # in the lanes: every row's cache its own
kept, n, detach, before = b._omlx_mtp_batch_state, joindirect.STATS.get("direct: entering", 0), CALLS["detach"], CALLS["reconcile"]
b.extend(batch([5]))
check("enter: the rows' own caches are joined first, then the started row; every state is kept",
      b.uids == [1, 2, 3, 4, 5] and cache_rows(b) == [[1, 2, 3, 4, ("started", 5)]] * 2 and not b.__dict__.get(conc.ROWS)
      and b._omlx_mtp_batch_state is kept and set(kept.states) == {1, 2, 3, 4, 5} and CALLS["detach"] == detach + 1
      and CALLS["reconcile"] == before and joindirect.STATS.get("direct: entering", 0) == n + 1, f"{cache_rows(b)}")

conc.BATCHED[0] = True
b = batched_running([1, 2, 3, 4, 5])
b._omlx_mtp_batch_state.states[3].queue.append((1, None, "verify"))
stock("a running row with tokens still queued: the ordinary join", b, batch([6]), "stock: a row between two blocks")
b = batched_running([1, 2, 3, 4, 5])
donor = batch([99])
stock("a new row that does not start: the ordinary join", b, donor, "stock: a new row did not start")
check("... with the donor's cache as it was and no state added", cache_rows(donor) == [[99], [99]] and 99 not in b._omlx_mtp_batch_state.states
      if getattr(b, "_omlx_mtp_batch_state", None) is not None else cache_rows(donor) == [[99], [99]], str(cache_rows(donor)))
b = batched_running([1, 2, 3, 4, 5])
del b._omlx_mtp_batch_state
stock("batched mode without a draft state: the ordinary join", b, batch([6]), "stock: no batch state")
joindirect.ON.difference_update(EXPERIMENT)
conc.BATCHED[0] = True
stock("without the word: the ordinary join", batched_running([1, 2, 3, 4, 5]), batch([6]), "stock: batched mode")
conc.BATCHED[0] = False

# --- another oMLX ----------------------------------------------------------------------------------------------------
GB.extend = type("F", (), {"__call__": lambda self, *a: None, "_ik_join_direct": False})()      # as if not installed
fake = SimpleNamespace(**{k: v for k, v in vars(bg).items() if k != "_handoff_mtp_for_late_join"})
try:
    joindirect.install(fake, vars(conc))
    refused = False
except RuntimeError as exc:
    refused = "_handoff_mtp_for_late_join" in str(exc)
check("a batch generator without one of the wrapped names is refused before anything is patched",
      refused and not hasattr(fake, "_ik") and fake._reconcile_mtp_batch_to_standard is bg._reconcile_mtp_batch_to_standard)

joindirect.ON.update(EXPERIMENT)
joindirect.EMIT_KNOWN.clear()
joindirect.EMIT_KNOWN.add("another text")
other = SimpleNamespace(**vars(bg))
joindirect.install(other, vars(conc))
check("an oMLX whose _emit_ragged_responses reads differently: the two experimental words go off, the rest is installed",
      not joindirect.ON & EXPERIMENT and joindirect.ON == {"rows", "lanes", "single"} and other._run_verify_cycle_batched is bg._run_verify_cycle_batched
      and other._reconcile_mtp_batch_to_standard is not bg._reconcile_mtp_batch_to_standard and getattr(GB.extend, "_ik_join_direct", False))

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
