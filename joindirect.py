"""INKLING_JOIN_DIRECT=1 (default off): a request that joins requests decoding in the lanes is taken as it is. oMLX's `GenerationBatch.extend` first brings the running batch back to its ordinary step (one forward
of every running row), drops the batch's draft state, joins the caches, and the next step starts every row again
with one more forward of all rows. With `INKLING_CONC=cycles` each running request already decodes from its own
cache and keeps its own draft state, so none of that is needed: here the running rows keep their state and their
caches, the new row's cache is filed beside them, and at the next step oMLX's own per-row start
(`_prepare_mtp_batch_state_for_next`, the branch for a row without a state) runs one forward of the new row
alone. What a forward computes does not change; the running rows skip two forwards and the new row's first token
no longer waits for them. Measured: first token 0.03-0.09 s sooner beside one to three running requests, replies
closer to a single request's; nothing beside four or more, where the join enters oMLX's batched mode.

Words (INKLING_JOIN_DIRECT=1 is rows,lanes,single):
  rows    the extend as above, for a batch of two or more running requests below INKLING_CONC_BATCH
  lanes   at the step after it the running requests decode in the lanes while the new row only emits its first
          tokens (without it that one step verifies row by row, oMLX's fallback for a batch whose rows differ)
  single  the same for one running request: its draft state becomes a batch state of one row instead of being
          handed back to the ordinary step

Two more, off unless named (an experiment; INKLING_JOIN_DIRECT=all is all five): the same idea for a join at INKLING_CONC_BATCH requests and more,
where the batch decodes in oMLX's batched mode on one joined cache. There the running rows keep their draft
states as well; the new row is started on its own before its cache is joined to the batch's (oMLX's start of one
row: one forward of that row, its first two tokens queued, its first block drafted), and the step after the join
only hands out those two tokens. oMLX instead runs every running row once (its reconcile), drops all draft states,
joins the caches, and at the next step runs all rows together once more and starts each of them again.
  batched a join to a batch already in batched mode
  enter   a join that takes the batch from the lanes into batched mode (the rows' own caches are joined first, as
          on any entry into batched mode)
The step that only hands out the new row's first tokens follows oMLX's `_emit_ragged_responses` line by line for
those rows; the module checks that function's text at start and leaves both words off on an oMLX where it differs.
Two joins in two successive steps: the second one's first tokens are handed out the same way and oMLX's step
follows in the same scheduler step, so the running requests never wait through two steps without a cycle, and no
row enters oMLX's step with tokens still queued (with one such row oMLX verifies every row on a cache of its own:
about 300 ms for twelve rows against 55, which made a burst of five requests 0.4 s slower).

A request removed between a direct join and the next step (a cancel) leaves the other rows' state in place.

Taken the ordinary way, counted by reason: a batch in oMLX's batched mode or about to enter it (without the two
words above), a batch without a draft state (parked, calibrating), rows not held per request, a donor that
already decodes, grammar-constrained rows. INKLING_JOIN_DIRECT_LOG=N logs the counters every N joins (default 200).
"""
import logging
import os

log = logging.getLogger("inkling_kernels")

WORDS = {"rows", "lanes", "single", "batched", "enter"}
DEFAULT = {"rows", "lanes", "single"}
_v = os.environ.get("INKLING_JOIN_DIRECT", "")
ON = set() if _v in ("", "0") else (set(DEFAULT) if _v == "1" else set(WORDS) if _v == "all" else {w for w in _v.split(",") if w})
LOG_EVERY = int(os.environ.get("INKLING_JOIN_DIRECT_LOG", "200"))
STATS = {"direct": 0, "single": 0, "rows_added": 0, "first tokens alone": 0}
NOT_JOINS = ("rows_added", "single", "first tokens alone", "first tokens ahead of a cycle", "kept at a removal", "reconciled before a drop")
FRESH = "_ik_jd_fresh"   # on the GenerationBatch: rows started at a join into batched mode, their first tokens still queued
ALONE = "_ik_jd_alone"   # ... and whether the last step only handed out such tokens
# sha256 (first 16 hex digits) of oMLX's `_emit_ragged_responses` as the step that hands out a new row's first
# tokens follows it: 0.8.6rc1, 0.8.6rc2 and main at d1fe085c (14 Dec 2026) carry the same text
EMIT_KNOWN = {"a019511248dc0e4f"}
ACTIVE = [None]          # the GenerationBatch whose extend is running the direct way
UNRECONCILED = ("batch-post-init-invalid", "filter", "extend")   # oMLX's drops of a batch state that no reconcile precedes
STOCK = [False]          # an extend taken the ordinary way is running (oMLX's handoff of one request applies)


def _count(reason):
    STATS[reason] = STATS.get(reason, 0) + 1
    n = sum(v for k, v in STATS.items() if k not in NOT_JOINS)     # joins: "single" is among "direct"
    if LOG_EVERY and n % LOG_EVERY == 0:
        log.warning("inkling-kernels: join direct: %s", ", ".join(f"{k} {v}" for k, v in sorted(STATS.items())))


def source_of(path, name):
    """The text of a module-level function in a source file."""
    import ast

    with open(path, encoding="utf-8") as f:
        src = f.read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    return None


def emit_digest(path):
    import hashlib

    text = source_of(path, "_emit_ragged_responses")
    return hashlib.sha256(text.encode()).hexdigest()[:16] if text else None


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
    if ON & {"batched", "enter"}:
        # the two experimental words lean on more of oMLX; without it they stay off and the rest of the module runs
        lacking = [n for n in ("_make_row_batch", "_set_singleton_mrope_delta", "_merge_row_caches", "_bump_emit_stat",
                               "_log_mtp_stats", "_run_verify_cycle_batched", "_emit_ragged_responses", "_prompt_priming",
                               "_drafter_scope") if not hasattr(bg, n)]
        digest = None if lacking else emit_digest(bg.__file__)
        if lacking or digest not in EMIT_KNOWN:
            log.warning("inkling-kernels: join direct: batched,enter stay off: %s",
                        f"oMLX's batch generator has no {', '.join(lacking)}" if lacking
                        else f"oMLX's _emit_ragged_responses is not the text this module follows ({digest})")
            ON.difference_update({"batched", "enter"})
    # conc hands over its globals: the lists and dicts below are the module's own objects
    conc = SimpleNamespace(**{k: conc[k] for k in ("ROWS", "BATCHED", "MODE", "BATCH_MIN", "SITOUT", "_wrap_class", "CYCLES", "ORIG")})
    rows_attr = conc.ROWS
    omlx_extend = GB.extend
    reconcile_b, drop_b = bg._reconcile_mtp_batch_to_standard, bg._drop_mtp_batch_state
    drop_invalid_b = bg._drop_invalid_mtp_batch_state
    handoff, ready = bg._handoff_mtp_for_late_join, bg._singleton_mtp_handoff_ready
    cycle_b = bg._run_verify_cycle_batched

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

    def why_not_batched(self, batch):
        """A join into oMLX's batched mode taken directly: None, or the reason it is not."""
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
        if any(batch.logits_processors[i] for i in range(len(batch.uids))):
            return "stock: logits processors"
        if len(self.uids) < 2:
            return "stock: one running request"
        if not bg._model_supports_batch_mtp(model):
            return "stock: no batched mode for this model"
        state = getattr(self, "_omlx_mtp_batch_state", None)
        if state is None or not all(u in state.states for u in self.uids):
            return "stock: no batch state"
        if not all(s.chain and not s.queue and s.next_main is not None and s.drafts is not None
                   for s in (state.states[u] for u in self.uids)):
            return "stock: a row between two blocks"
        return None

    def why_not(self, batch):
        n = len(self.uids) + len(batch.uids)
        to_batched = bool(conc.BATCH_MIN) and n >= conc.BATCH_MIN
        if to_batched and conc.MODE["cycles"]:
            word = "enter" if self.__dict__.get(rows_attr) else "batched"
            if word in ON:
                reason = why_not_batched(self, batch)
                return word if reason is None else reason
        if conc.BATCHED[0]:
            return "stock: batched mode"
        if not conc.MODE["cycles"]:
            return "stock: no lanes"
        if to_batched:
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

    def start_rows(batch):
        """oMLX's own start of each new row, on that row's cache before it is joined to the batch's: one forward of
        the row, its first two tokens queued, its first block drafted. The donor's joined cache is left as it was
        until every row has started (the rows are worked on as extracted copies)."""
        started, caches, contexts = {}, [], []
        for i, uid in enumerate(batch.uids):
            row = bg._make_row_batch(batch, i)
            bg._set_singleton_mrope_delta(row)
            with bg._prompt_priming.decode_scope(batch.model, [uid]), bg._drafter_scope(batch.model, [uid]):
                bg._post_init_mtp(row)
            state = getattr(row, "_omlx_mtp_state", None)
            if not bg._mtp_state_valid_for_batch(row, state) or not state.chain or not state.queue:
                return None
            started[uid] = state
            caches.append(row.prompt_cache)
            contexts.append(row._token_context[0])
        return started, caches, contexts

    def extend_batched(self, batch, word):
        if word == "enter":
            # as on any entry into batched mode: the lane drafters' rows back to the drafter, the rows' own caches
            # joined into the batch's
            detach = conc.CYCLES.get("detach_all")
            if detach is not None:
                detach()
            conc.ORIG["flush"](self)
        got = start_rows(batch)
        if got is None:
            return None
        started, caches, contexts = got
        batch.prompt_cache = bg._merge_row_caches(caches)
        for i, context in enumerate(contexts):
            batch._token_context[i] = context
        state = self._omlx_mtp_batch_state
        state.states.update(started)
        ACTIVE[0] = self
        try:
            result = omlx_extend(self, batch)
        except BaseException:
            for uid in started:
                state.states.pop(uid, None)
            raise
        finally:
            ACTIVE[0] = None
        self.__dict__.setdefault(FRESH, set()).update(started)
        STATS["rows_added"] += len(started)
        _count("direct: batched" if word == "batched" else "direct: entering")
        return (result,)

    def emit_only(gen_batch, batch_state, only):
        """oMLX's `_emit_ragged_responses` for the rows in `only`: their queued tokens go out, in order, and a row
        that ends on one of them leaves the batch. The other rows are not touched."""
        Response = type(gen_batch).Response
        keep, responses, finished = [], [], []
        for idx, uid in enumerate(list(gen_batch.uids)):
            if uid not in only:
                keep.append(idx)
                continue
            state = batch_state.states[uid]
            toks = list(state.queue)
            state.queue.clear()
            row_finished = False
            for token_id, logprobs_1d, source in toks:
                bg._bump_emit_stat(state, source)
                finish_reason = None
                gen_batch.tokens[idx].append(token_id)
                gen_batch._num_tokens[idx] += 1
                if gen_batch._num_tokens[idx] >= gen_batch.max_tokens[idx]:
                    finish_reason = "length"
                if gen_batch._matchers[idx].advance(token_id):
                    finish_reason = "stop"
                if finish_reason is not None:
                    responses.append(Response(uid=uid, token=token_id, logprobs=logprobs_1d, finish_reason=finish_reason,
                                              prompt_cache=gen_batch.extract_cache(idx), all_tokens=gen_batch.tokens[idx]))
                    bg._log_mtp_stats(uid, state.stats, finish_reason)
                    finished.append(uid)
                    row_finished = True
                    break
                responses.append(Response(uid=uid, token=token_id, logprobs=logprobs_1d, finish_reason=None,
                                          prompt_cache=None, all_tokens=None))
            if not row_finished:
                keep.append(idx)
        for uid in finished:
            batch_state.states.pop(uid, None)
        if len(keep) < len(gen_batch.uids):
            gen_batch.filter(keep)
        return responses

    def cycle_batched(gen_batch, batch_state):
        d = gen_batch.__dict__
        fresh, alone = d.pop(FRESH, None), d.pop(ALONE, False)
        if fresh:
            only = {u for u in gen_batch.uids if u in fresh and getattr(batch_state.states.get(u), "queue", None)}
            if only and len(only) < len(gen_batch.uids):
                if not alone:
                    d[ALONE] = True        # the next step decodes, whatever joins meanwhile
                    STATS["first tokens alone"] += 1
                    return emit_only(gen_batch, batch_state, only)
                # the step before only handed out first tokens: this one decodes. The new rows' first tokens go out
                # ahead of it, so that every row enters oMLX's step with an empty queue (its shared forward)
                out = emit_only(gen_batch, batch_state, only)
                STATS["first tokens ahead of a cycle"] = STATS.get("first tokens ahead of a cycle", 0) + 1
                if not gen_batch.uids or getattr(gen_batch, "_omlx_mtp_batch_state", None) is not batch_state:
                    return out
                return out + list(cycle_b(gen_batch, batch_state))
        return cycle_b(gen_batch, batch_state)

    def extend(self, batch):
        if not self.uids:
            return omlx_extend(self, batch)
        reason = why_not(self, batch)
        if reason in ("batched", "enter"):
            done = extend_batched(self, batch, reason)
            if done is not None:
                return done[0]
            reason = "stock: a new row did not start"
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
    if ON & {"batched", "enter"}:
        bg._run_verify_cycle_batched = cycle_batched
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
