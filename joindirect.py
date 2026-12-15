"""INKLING_JOIN_DIRECT=1 (default off): a request that joins requests decoding in the lanes is taken as it is. oMLX's `GenerationBatch.extend` first brings the running batch back to its ordinary step (one forward
of every running row), drops the batch's draft state, joins the caches, and the next step starts every row again
with one more forward of all rows. With `INKLING_CONC=cycles` each running request already decodes from its own
cache and keeps its own draft state, so none of that is needed: here the running rows keep their state and their
caches, the new row's cache is filed beside them, and at the next step oMLX's own per-row start
(`_prepare_mtp_batch_state_for_next`, the branch for a row without a state) runs one forward of the new row
alone. What a forward computes does not change; the running rows skip two forwards and the new row's first token
no longer waits for them. Measured: first token 0.03-0.09 s sooner beside one to three running requests, replies
closer to a single request's; nothing beside four or more, where the join enters oMLX's batched mode.

Words (INKLING_JOIN_DIRECT=1 is all of them):
  rows    the extend as above, for a batch of two or more running requests below INKLING_CONC_BATCH
  lanes   at the step after it the running requests decode in the lanes while the new row only emits its first
          tokens (without it that one step verifies row by row, oMLX's fallback for a batch whose rows differ)
  single  the same for one running request: its draft state becomes a batch state of one row instead of being
          handed back to the ordinary step

A request removed between a direct join and the next step (a cancel) leaves the other rows' state in place.

Taken the ordinary way, counted by reason: a batch in oMLX's batched mode or about to enter it, a batch without a
draft state (parked, calibrating), rows not held per request, a donor that already decodes, grammar-constrained
rows. INKLING_JOIN_DIRECT_LOG=N logs the counters every N joins (default 200).
"""
import logging
import os

log = logging.getLogger("inkling_kernels")

WORDS = {"rows", "lanes", "single"}
_v = os.environ.get("INKLING_JOIN_DIRECT", "")
ON = set() if _v in ("", "0") else (set(WORDS) if _v == "1" else {w for w in _v.split(",") if w})
LOG_EVERY = int(os.environ.get("INKLING_JOIN_DIRECT_LOG", "200"))
STATS = {"direct": 0, "single": 0, "rows_added": 0}
ACTIVE = [None]          # the GenerationBatch whose extend is running the direct way
UNRECONCILED = ("batch-post-init-invalid", "filter", "extend")   # oMLX's drops of a batch state that no reconcile precedes
STOCK = [False]          # an extend taken the ordinary way is running (oMLX's handoff of one request applies)


def _count(reason):
    STATS[reason] = STATS.get(reason, 0) + 1
    n = sum(v for k, v in STATS.items() if k not in ("rows_added", "single"))     # joins: "single" is among "direct"
    if LOG_EVERY and n % LOG_EVERY == 0:
        log.warning("inkling-kernels: join direct: %s", ", ".join(f"{k} {v}" for k, v in sorted(STATS.items())))


def install(bg, conc):
    """Called by conc once oMLX's batch generator is patched (the wrappers below sit on top of conc's)."""
    from types import SimpleNamespace

    from mlx_lm.generate import GenerationBatch as GB

    if getattr(GB.extend, "_ik_join_direct", False):
        return
    # what the wrappers below lean on, as oMLX 0.8.6 names it: another release fails here, before anything is
    # patched, and conc logs the module as disabled
    missing = [n for n in ("_reconcile_mtp_batch_to_standard", "_drop_mtp_batch_state", "_drop_invalid_mtp_batch_state",
                           "_handoff_mtp_for_late_join", "_singleton_mtp_handoff_ready", "_mtp_state_valid_for_batch",
                           "_model_supports_batch_mtp", "_has_grammar_processors", "_MtpBatchState",
                           "_prepare_mtp_batch_state_for_next", "_post_init_mtp") if not hasattr(bg, n)]
    if missing:
        raise RuntimeError(f"oMLX's batch generator has no {', '.join(missing)}")
    # (read from the module's file: the function itself is wrapped by conc by now)
    with open(bg.__file__, encoding="utf-8") as f:
        per_row_start = "states = dict(batch_state.states) if batch_state is not None else {}" in f.read()
    if not per_row_start:
        raise RuntimeError("oMLX's _prepare_mtp_batch_state_for_next no longer starts a row beside rows that have a state")
    # conc hands over its globals: the lists and dicts below are the module's own objects
    conc = SimpleNamespace(**{k: conc[k] for k in ("ROWS", "BATCHED", "MODE", "BATCH_MIN", "SITOUT", "_wrap_class")})
    rows_attr = conc.ROWS
    omlx_extend = GB.extend
    reconcile_b, drop_b = bg._reconcile_mtp_batch_to_standard, bg._drop_mtp_batch_state
    drop_invalid_b = bg._drop_invalid_mtp_batch_state
    handoff, ready = bg._handoff_mtp_for_late_join, bg._singleton_mtp_handoff_ready

    def reconcile(gen_batch):
        if ACTIVE[0] is gen_batch:
            return True
        return reconcile_b(gen_batch)

    def drop(gen_batch, reason, **kw):
        if ACTIVE[0] is gen_batch:
            return None
        if reason in UNRECONCILED:
            # oMLX drops here without a reconcile, which is right only while every row has a state or none has:
            # with a row that joined directly still to start, bring the decoding rows back to the ordinary step first
            state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
            uids = list(getattr(gen_batch, "uids", None) or ())
            if state is not None and len(uids) > 1 and any(u in state.states for u in uids) \
                    and not all(u in state.states for u in uids):
                if not reconcile_b(gen_batch):
                    raise RuntimeError("join direct: could not restore the committed batch cache")
                _count("reconciled before a drop")
        return drop_b(gen_batch, reason, **kw)

    def drop_invalid(gen_batch, reason, *, old_uids=None, log_empty=False):
        """A row removed between a direct join and the next step (a cancel): the rows that decode keep their state
        and the row that joined still gets its own start. oMLX alone would drop the state here, since without
        this module a batch state never has a row missing."""
        state = getattr(gen_batch, "_omlx_mtp_batch_state", None)
        uids = list(getattr(gen_batch, "uids", None) or ())
        if (reason == "filter" and ACTIVE[0] is None and state is not None and len(uids) > 1
                and any(u in state.states for u in uids) and not all(u in state.states for u in uids)):
            ACTIVE[0] = gen_batch            # oMLX prunes the removed rows' states; its drop is held back
            try:
                drop_invalid_b(gen_batch, reason, old_uids=old_uids, log_empty=log_empty)
            finally:
                ACTIVE[0] = None
            _count("kept at a removal")
            return state
        return drop_invalid_b(gen_batch, reason, old_uids=old_uids, log_empty=log_empty)

    def single_ok(gen_batch):
        """One running request whose draft state can become a batch state of one row."""
        if "single" not in ON or conc.BATCHED[0] or not conc.MODE["cycles"]:
            return False
        if len(getattr(gen_batch, "uids", ()) or ()) != 1:
            return False
        if gen_batch.__dict__.get(rows_attr):
            return False
        if getattr(gen_batch, "_omlx_mtp_batch_state", None) is not None:
            return False
        state = getattr(gen_batch, "_omlx_mtp_state", None)
        if state is None or not bg._mtp_state_valid_for_batch(gen_batch, state):
            return False
        if not state.chain or getattr(state, "reentry_probe", False):
            return False
        if not bg._model_supports_batch_mtp(gen_batch.model) or bg._has_grammar_processors(gen_batch):
            return False
        return True

    def handoff_late(gen_batch, state):
        # inside GenerationBatch.next, before the arriving prompt is processed: leave the request decoding
        if ACTIVE[0] is None and not STOCK[0] and single_ok(gen_batch):
            return False
        return handoff(gen_batch, state)

    def why_not(self, batch):
        if conc.BATCHED[0]:
            return "stock: batched mode"
        if not conc.MODE["cycles"]:
            return "stock: no lanes"
        n = len(self.uids) + len(batch.uids)
        if conc.BATCH_MIN and n >= conc.BATCH_MIN:
            return "stock: enters batched mode"
        if not batch.uids or batch._next_tokens is None:
            return "stock: empty donor"
        if getattr(batch, "_omlx_mtp_state", None) is not None or getattr(batch, "_omlx_mtp_batch_state", None) is not None:
            return "stock: donor decodes already"
        if batch.__dict__.get(rows_attr):
            return "stock: donor decodes already"
        model = self.model
        if getattr(model, "_uses_mrope", False) and getattr(model, "_uid_rope_deltas", None):
            return "stock: mrope"
        if bg._has_grammar_processors(self) or bg._has_grammar_processors(batch):
            return "stock: grammar"
        if len(self.uids) == 1:
            return None if single_ok(self) else "stock: one running request"
        if "rows" not in ON:
            return "stock: rows off"
        state = getattr(self, "_omlx_mtp_batch_state", None)
        if state is None or not all(u in state.states for u in self.uids):
            return "stock: no batch state"
        rows = self.__dict__.get(rows_attr) or {}
        if not all(u in rows for u in self.uids):
            return "stock: rows not private"
        return None

    def extend(self, batch):
        if not self.uids:
            return omlx_extend(self, batch)
        reason = why_not(self, batch)
        if reason is not None:
            _count(reason)
            STOCK[0] = True
            try:
                return omlx_extend(self, batch)
            finally:
                STOCK[0] = False
        donor = {uid: batch.extract_cache(i) for i, uid in enumerate(batch.uids)}
        rows = self.__dict__.setdefault(rows_attr, {})
        if len(self.uids) == 1:
            # the running request's state as a batch state of one row, its cache as that row's own
            state = self._omlx_mtp_state
            uid = self.uids[0]
            rows[uid] = [c.extract(0) for c in self.prompt_cache]
            self._omlx_mtp_batch_state = bg._MtpBatchState(states={uid: state})
            del self._omlx_mtp_state
            conc._wrap_class(type(self))
            STATS["single"] += 1
        self.prompt_cache = []          # every row is held per request; the joined copy is not kept
        ACTIVE[0] = self
        try:
            result = omlx_extend(self, batch)
        finally:
            ACTIVE[0] = None
        self.prompt_cache = []          # mlx-lm put the donor's layers there: they are not the batch's
        rows.update(donor)
        STATS["rows_added"] += len(donor)
        _count("direct")
        return result

    extend._ik_join_direct = True
    bg._reconcile_mtp_batch_to_standard = reconcile
    bg._drop_mtp_batch_state = drop
    bg._drop_invalid_mtp_batch_state = drop_invalid
    if "single" in ON:
        bg._handoff_mtp_for_late_join = handoff_late
    GB.extend = extend
    if "lanes" in ON:
        conc.SITOUT[0] = True
    log.warning("inkling-kernels: join direct on (%s): a request joining the lanes keeps the running requests' state "
                "and caches", ",".join(sorted(ON)))


def activate() -> bool:
    if not ON:
        return False
    unknown = ON - WORDS
    if unknown:
        raise ValueError(f"INKLING_JOIN_DIRECT: unknown word(s) {sorted(unknown)}")
    import conc

    if install not in conc.POST_PATCH:
        conc.POST_PATCH.append(install)
    return True
