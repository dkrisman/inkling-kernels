"""INKLING_WIN_APART=1 (default off; parked): the sliding-window states of a batch's rows stay one per request
until a forward reads them as a batch. It works and gains 0.02 s of a short request's first token beside four or
more running requests, nothing else.

Result. When a request joins, oMLX runs two batched forwards over the rows: one for the running rows inside its
batch reconcile (``_feed_batch_mains_to_standard``) and one for all rows when the batch state is prepared again
(``_initial_batch_forward``). Both read the joined state, so a join this module postpones is paid at the next of
them: the extend's own time falls (21 to 5 ms with two running requests, 46-52 to 5-28 ms with four) and the
step after it grows by most of that. On a 20-minute mixed load it holds (813 requests, none failed, the planted
codes named); the gain does not pay for patching three of oMLX's internals, so it is not in the launcher.

What it acts on. A sliding layer visit keeps its newest keys and values and its conv windows in one state per
visit (oMLX's inkling2 ``cache.ArraysCache``; about 168 MB per request over the model's sliding visits). oMLX
joins the rows' states into one array per slot whenever a batch's rows are merged or a row is added (``_join``:
a concatenation of every row), and cuts a row out again as a copy (``extract``). With this repository's lanes
(``INKLING_CONC=cycles``) every request of a batch of up to four decodes from its own single-request cache, so
the joined state is built at a join to be cut apart again one step later. When a request joins, oMLX reconciles the
running batch (the rows merged for one forward), extends it with the new row, and prepares it again (one forward
of all rows, then every row extracted): the rows' states are concatenated twice and cut apart once.

With the switch on, a merge of single-row states and an extend with one yield a batch state that holds its
pieces by reference (``Apart``): single-row states, and for an extend of a batch that a forward has already
joined, that joined state as one piece beside the new row. ``extract`` hands a single row back as it is and cuts a
row out of a joined piece as oMLX does, ``filter`` and ``extend`` edit the list. oMLX evaluates a layer right
after a merge or an extend (``scheduler._eval_cache_layer``); for a batch held apart the pieces are evaluated
instead, so the join's concatenation does not run there. The first read of the slots (a batched forward: oMLX's
batched MTP from five requests, the plain batched decode, the forward of oMLX's batch reconcile) joins the pieces
as oMLX would have and the object is an ordinary state from then on. So nothing changes in what a forward
computes: the same join, only when a forward asks for it. Inside oMLX's reconcile, which cuts each row out only
to merge it again, a single-row state's ``extract(0)`` returns the state itself.

Not covered: the four-slot conv state of a full-attention visit (mlx-lm's own class; a few kilobytes) and the
full-attention KV caches (``kvpack.py``, ``INKLING_KV_SPLIT=all``, already per row).
"""
import logging
import os
import threading

log = logging.getLogger("inkling_kernels")
STATS = {"apart": 0, "joined": 0, "rows_joined": 0, "extracts": 0, "cut": 0, "extends": 0, "self_extracts": 0, "evals": 0}
_ORIG = {}
_SCOPE = threading.local()          # .reconcile > 0 while oMLX's batch reconcile runs on this thread


_TRACE = int(os.environ.get("INKLING_WIN_APART_TRACE", "0") or 0)   # log the callers of the first N of each event
_TRACED = {}


def _trace(what):
    n = _TRACED[what] = _TRACED.get(what, 0) + 1
    if n <= _TRACE or (_TRACE and n in (300, 301, 302)):
        import traceback
        frames = traceback.extract_stack()[:-2][-30:]
        log.warning("inkling-kernels: winapart trace: %s #%d from %s", what, n, " < ".join(
            f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(frames)))


def _rows_of(states):
    """The pieces behind ``states`` (single-row states, and whatever a batch held apart holds), or None if one of
    them is a joined state of several rows."""
    rows = []
    for s in states:
        if type(s) is Apart:
            rows += s.__dict__["_rows"]
        elif type(s) is _ORIG["cls"] and s.batch_size == 1 and _tails(s) is None:
            rows.append(s)
        else:
            return None
    return rows


def _tails(state):
    return _ORIG["tails"](state)


def _become_joined(self):
    """Join the rows as oMLX's merge would have, and be that state from here on."""
    d = self.__dict__
    rows = d["_rows"]
    joined = _ORIG["join"](rows) if rows else _ORIG["cls"](_ORIG["slots"], window=d.get("window", 0))
    for name in ("left_padding", "lengths"):
        if d.get(name) is not None:
            setattr(joined, name, d[name])
    n = sum(p.batch_size for p in rows)
    STATS["joined"] += 1
    STATS["rows_joined"] += n
    if _TRACE:
        _trace("join")
    if STATS["joined"] in (1, 2, 3) or STATS["joined"] % 200 == 0:
        log.warning("inkling-kernels: winapart: %d rows joined for a batched forward (%d joins of %d batch states held "
                    "apart so far; %d rows handed out as they were, %d cut out of a joined piece, %d added by reference, "
                    "%d evaluated in pieces after a join)", n, STATS["joined"], STATS["apart"], STATS["extracts"],
                    STATS["cut"], STATS["extends"], STATS["evals"])
    self.__class__ = _ORIG["cls"]
    self.__dict__ = joined.__dict__


def _define(Base):
    class Apart(Base):
        """A batch's sliding-window state whose rows are still single-request states, held by reference."""

        def __init__(self, rows, window=0):          # no slots of its own: see ``cache``
            self.__dict__["_rows"] = list(rows)
            self.__dict__["window"] = window
            self.__dict__["left_padding"] = None
            self.__dict__["lengths"] = None
            STATS["apart"] += 1

        @property
        def cache(self):
            _become_joined(self)                     # the class changes here; the slots are an instance attribute now
            return self.__dict__["cache"]

        @cache.setter
        def cache(self, value):
            _become_joined(self)
            self.__dict__["cache"] = value

        @property
        def batch_size(self):
            return sum(p.batch_size for p in self.__dict__["_rows"])

        def empty(self):
            return all(p.empty() for p in self.__dict__["_rows"])

        @property
        def nbytes(self):
            return sum(p.nbytes for p in self.__dict__["_rows"])

        def _locate(self, idx):
            idx = int(idx)
            for piece in self.__dict__["_rows"]:
                n = piece.batch_size
                if idx < n:
                    return piece, idx
                idx -= n
            raise IndexError(idx)

        def extract(self, idx):
            piece, local = self._locate(idx)
            if piece.batch_size == 1:
                STATS["extracts"] += 1
                return piece
            STATS["cut"] += 1                        # a row of a joined piece: oMLX's copy, as before
            return _ORIG["extract"](piece, local)

        def filter(self, batch_indices):
            idx = [int(i) for i in (batch_indices.tolist() if hasattr(batch_indices, "tolist") else batch_indices)]
            if any(b <= a for a, b in zip(idx, idx[1:])):
                _become_joined(self)                 # a reordering: oMLX's own filter on the joined state
                return self.filter(batch_indices)
            kept, offset = [], 0
            for piece in self.__dict__["_rows"]:
                n = piece.batch_size
                local = [i - offset for i in idx if offset <= i < offset + n]
                offset += n
                if len(local) == n:
                    kept.append(piece)
                elif local:
                    import mlx.core as mx
                    _ORIG["filter"](piece, mx.array(local))
                    kept.append(piece)
            self.__dict__["_rows"] = kept

        def extend(self, other):
            more = _rows_of([other])
            if more is None:                         # a joined state of several rows: join ours and go on as oMLX does
                _become_joined(self)
                return self.extend(other)
            self.__dict__["_rows"] += more
            STATS["extends"] += len(more)

    Apart.__name__ = Apart.__qualname__ = "ArraysCache"   # oMLX picks its cache handlers by class name
    return Apart


Apart = None


def activate():
    """Patch oMLX's sliding-state class. Raises if it is not written the way this module expects."""
    global Apart
    from omlx.patches.inkling2 import cache as C

    Base = C.ArraysCache
    for name in ("_join", "realign", "tails", "SLOTS", "KEYS"):
        if not hasattr(C, name):
            raise RuntimeError(f"omlx.patches.inkling2.cache has no {name}")
    for name in ("merge", "extend", "extract", "filter"):
        if name not in Base.__dict__:
            raise RuntimeError(f"inkling2 ArraysCache has no {name} of its own")
    if "cls" in _ORIG:
        return
    _ORIG.update(cls=Base, join=C._join, tails=C.tails, slots=C.SLOTS, merge=Base.__dict__["merge"], extend=Base.extend,
                 extract=Base.extract, filter=Base.filter)
    Apart = _define(Base)
    merge0 = _ORIG["merge"]

    def merge(cls, caches):
        rows = _rows_of(caches) if cls is Base or cls is Apart else None
        if rows is None or len(rows) < 2 or any(r.cache[C.KEYS] is None for r in rows):
            if cls is Apart:
                cls = Base
            return merge0.__get__(None, cls)(caches)
        _hook_reconcile()
        if _TRACE:
            _trace("merge")
        return Apart(rows, window=rows[0].window)

    def extend(self, other):
        if type(self) is Base and self.cache[C.KEYS] is not None:
            more = _rows_of([other])
            if more is not None and all(r.cache[C.KEYS] is not None for r in more):
                C.realign(self)                      # as oMLX's extend does before it joins
                if _tails(self) is None:
                    # this object stays the batch's state; what it held moves to a new state, the first piece
                    piece = Base.__new__(Base)
                    piece.__dict__ = self.__dict__
                    self.__class__ = Apart
                    self.__dict__ = {"_rows": [piece] + more, "window": piece.window, "left_padding": None, "lengths": None}
                    STATS["apart"] += 1
                    STATS["extends"] += len(more)
                    _hook_reconcile()
                    if _TRACE:
                        _trace("extend")
                    return None
        return _ORIG["extend"](self, other)

    def extract(self, idx):
        if getattr(_SCOPE, "reconcile", 0) and type(self) is Base and int(idx) == 0 and len(self.cache) == C.SLOTS \
                and self.cache[C.KEYS] is not None and self.batch_size == 1 and _tails(self) is None:
            STATS["self_extracts"] += 1
            return self                              # reconcile merges this row straight back
        return _ORIG["extract"](self, idx)

    Base.merge = classmethod(merge)
    Base.extend = extend
    Base.extract = extract
    log.warning("inkling-kernels: winapart on: a batch's sliding-window states stay per request until a batched "
                "forward reads them (a join or a finish copies no row)")


_HOOKED = [False]


def _hook_reconcile():
    """Mark oMLX's batch reconcile on its thread, once the generator module is there (it is by the first merge)."""
    if _HOOKED[0]:
        return
    _HOOKED[0] = True
    import sys

    _hook_eval(sys.modules.get("omlx.scheduler"))
    bg = sys.modules.get("omlx.patches.mlx_lm_mtp.batch_generator")
    inner = getattr(bg, "_reconcile_mtp_batch_to_standard", None)
    if inner is None:
        log.warning("inkling-kernels: winapart: oMLX's batch reconcile not found; rows are still held apart, a "
                    "reconcile copies each row once")
        return

    def reconcile(gen_batch, *args, **kwargs):
        _SCOPE.reconcile = getattr(_SCOPE, "reconcile", 0) + 1
        try:
            return inner(gen_batch, *args, **kwargs)
        finally:
            _SCOPE.reconcile -= 1

    bg._reconcile_mtp_batch_to_standard = reconcile


def _hook_eval(sch):
    """oMLX evaluates a layer's state right after a merge or an extend (scheduler._eval_cache_layer), which would
    join a batch held apart at once. For such a layer, evaluate its pieces instead: the same arrays are computed,
    the concatenation is left for a forward that asks for it."""
    inner = getattr(sch, "_eval_cache_layer", None)
    pool = getattr(getattr(sch, "BlockAwarePrefixCache", None), "_flush_restore_pool_if_over", None)
    limit = getattr(sch, "_RESTORE_POOL_FLUSH_BYTES", None)
    if inner is None or pool is None or limit is None:
        log.warning("inkling-kernels: winapart: oMLX's layer evaluation after a join not found; a join copies the rows "
                    "once, as without the switch")
        return

    def eval_layer(layer):
        if type(layer) is not Apart:
            return inner(layer)
        import mlx.core as mx
        STATS["evals"] += 1
        mx.eval([p.state for p in layer.__dict__["_rows"]])
        pool(limit)
        return None

    sch._eval_cache_layer = eval_layer
