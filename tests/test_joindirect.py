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
- an oMLX whose batch generator lacks one of the names the module wraps leaves it off (conc logs it).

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


CALLS = {"reconcile": 0}
MODEL = SimpleNamespace(_omlx_mtp_multi_request=True)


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
    b._token_context, b._num_tokens, b._matchers = [None] * len(uids), [0] * len(uids), [None] * len(uids)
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
joindirect.install(bg, vars(conc))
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

print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
