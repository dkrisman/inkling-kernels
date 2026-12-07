"""Batched predraft for oMLX's batched MTP step (INKLING_CONC_BATCH_PREDRAFT=1; off by default).

From INKLING_CONC_BATCH requests production hands each step to oMLX's batched MTP: one [B, depth + 1]
verify forward, then one host read of every request's acceptance, then per-request cycle code and rollback,
and only then DFlashDrafter.draft, which builds and submits the drafter forward for all rows (profile at 16
requests: ~9 ms of host per step, on the serial path while the GPU idles).

A single-request cycle already avoids this (oMLX's predraft): the next block is drafted from the lazy count
and the lazy last emitted token before the host reads them. This does the same for the whole batch. Right
after the acceptance graph is built (before its host read), the drafter's batched forward is built for every
row with lazy committed counts and anchors (DFlashDrafter._draft_batched(..., counts, commit=False), the call
oMLX's predraft makes for one row) and submitted behind the acceptance. Its host build then overlaps the
verify forward on the GPU, and its GPU work overlaps the host's cycle code. At the end of the step the queued
block is adopted only if every request drafted and committed exactly the count and token it was drafted from;
otherwise (a dense redraw changed a count, a request finished or hit a stop or a clamp) it is dropped and the
step drafts as before. Whether it is adopted depends only on the committed count and token, never on the
draft's own draws, so outputs keep the target distribution; without redraws the RNG is consumed in the
baseline's order (acceptance draws, then draft draws).

_advance_group below is oMLX 0.8.4's fused_batch._advance_group with three insertions marked "predraft". oMLX 0.8.5's
_advance_group differs from 0.8.4's only by its own batched predraft, which this replaces on batched steps.
That native predraft never runs for Inkling 2's DSpark drafter (its context_copy gate); lifted, it was ~3% faster than
this at 6-16 requests.
"""
from __future__ import annotations

import copy
import logging
import os
import time

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
ON = os.environ.get("INKLING_CONC_BATCH_PREDRAFT", "") == "1"
VEC = os.environ.get("INKLING_DRAFT_VEC", "") not in ("", "0")   # batched adopt (draftvec.py)
ACCEPT_BATCH = os.environ.get("INKLING_ACCEPT_BATCH", "") not in ("", "0")   # accept.verify_packets
HOST = os.environ.get("INKLING_DRAFT_HOST", "") not in ("", "0")   # batched predraft inputs
DIAG_SLEEP = float(os.environ.get("INKLING_PREDRAFT_DIAG_SLEEP_MS", "0") or 0) / 1000.0   # diagnostic
ACC = {"batched": 0, "fallback": 0}


def _accept_batched(bg, logits, rows, samplers):
    """All requests' acceptance packets in one batched call (accept.verify_packets), or (None, None) when a request is
    not eligible for accept.py's kernels (then each request takes bg._verify_stochastic as before)."""
    import accept
    if not accept.ACTIVE[0]:
        return None, None
    lp_all = bg._logprobs(logits)
    lps = [lp_all[i] for i in range(len(rows))]
    states = [state for _, _, state in rows]
    k = int(states[0].drafts.shape[0])
    for sampler, lp, st in zip(samplers, lps, states):
        if (int(st.drafts.shape[0]) != k or not accept.eligible(sampler, lp, st.drafts, st.draft_accept_lps)
                or int(st.draft_accept_lps.ids.shape[-1]) != int(states[0].draft_accept_lps.ids.shape[-1])):
            ACC["fallback"] += 1
            return None, None
    packet = accept.verify_packets(
        lp_all, mx.stack([st.drafts for st in states]), mx.stack([st.draft_accept_lps.ids for st in states]),
        mx.stack([st.draft_accept_lps.logq for st in states]), [float(s.top_p) for s in samplers],
        [float(s.temp) for s in samplers])
    ACC["batched"] += 1
    if (ACC["batched"] + ACC["fallback"]) % 2000 == 0:
        log.warning("inkling-kernels: batched acceptance: %d steps batched, %d per request", ACC["batched"],
                    ACC["fallback"])
    return packet, lps
STATS = {"steps": 0, "queued": 0, "adopted": 0, "dropped": 0, "why": {}}
# diagnostic: INKLING_PREDRAFT_PROF=1 syncs the GPU at each phase of a batched step and logs ms per phase
PROF_ON = os.environ.get("INKLING_PREDRAFT_PROF") == "1"
PROF = {"t": 0.0, "steps": 0, "rows": 0, "ms": {}}


def _mark(name):
    if not PROF_ON:
        return
    mx.synchronize()
    t = time.perf_counter()
    if name != "start":
        PROF["ms"][name] = PROF["ms"].get(name, 0.0) + (t - PROF["t"]) * 1000
    PROF["t"] = t


def _host(name, t0):
    """Host time (no sync) of a phase's graph building, counted inside the phase that follows."""
    if PROF_ON:
        PROF["ms"][name] = PROF["ms"].get(name, 0.0) + (time.perf_counter() - t0) * 1000


def _prof_log(rows):
    if not PROF_ON:
        return
    PROF["steps"] += 1
    PROF["rows"] += rows
    n = PROF["steps"]
    if n % 200 == 0:
        parts = ", ".join(f"{k} {v / n:.1f}" for k, v in PROF["ms"].items())
        log.warning("inkling-kernels: predraft profile: %d steps, %.1f requests; ms per step (synced): %s, total %.1f",
                    n, PROF["rows"] / n, parts, sum(PROF["ms"].values()) / n)


def _drop(why):
    STATS["dropped"] += 1
    STATS["why"][why] = STATS["why"].get(why, 0) + 1


def _log():
    n = STATS["steps"]
    if n and n % 200 == 0:
        log.warning("inkling-kernels: batched predraft: %d steps, queued %d, adopted %d, dropped %d %s",
                    n, STATS["queued"], STATS["adopted"], STATS["dropped"], STATS["why"])


def _queue(drafter, rows, captured, counts, anchors, greedy):
    """Draft every row's next block from lazy counts (committed verify rows, (1,) each) and anchors."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.speculative.dflash import drafter as DR
    from omlx.speculative.dflash import selection

    jobs, unfed, cnts = [], [], []
    if HOST:   # one batched capture join and one split per array instead of slices per request
        b = len(rows)
        ctx_rows = mx.split(DR._concat_captured(captured), b)
        anc_rows = mx.split(anchors.reshape(-1).astype(mx.int32), b)
        cnt_rows = mx.split(counts.reshape(-1), b)
        for i, (_index, row_batch, state) in enumerate(rows):
            ctx = drafter._rows.get(state.uid)
            if ctx is None or ctx.restored is not None:
                return None, "restored"
            context = ctx_rows[i] if not ctx.pending else mx.concatenate([*ctx.pending, ctx_rows[i]], axis=1)
            if int(context.shape[1]) > drafter.ring_slots:
                return None, "long"
            sampler = None if greedy else bg._resolve_draft_sampler(row_batch, state)
            jobs.append((state, ctx, context, anc_rows[i], sampler))
            unfed.append(ctx.pending_len)
            cnts.append(cnt_rows[i] + ctx.pending_len if ctx.pending_len else cnt_rows[i])
    for i, (_index, row_batch, state) in enumerate([] if HOST else rows):
        ctx = drafter._rows.get(state.uid)
        if ctx is None or ctx.restored is not None:
            return None, "restored"
        cap = bg._slice_captured(captured, i)
        context = mx.concatenate([*ctx.pending, DR._concat_captured(cap)], axis=1)
        if int(context.shape[1]) > drafter.ring_slots:
            return None, "long"
        sampler = None if greedy else bg._resolve_draft_sampler(row_batch, state)
        jobs.append((state, ctx, context, anchors[i].reshape(1).astype(mx.int32), sampler))
        unfed.append(ctx.pending_len)
        cnts.append(counts[i].reshape(1) + ctx.pending_len)
    DR.set_verify_qmm_armed(True)
    try:
        proposals = drafter._draft_batched(jobs, counts=cnts, commit=False)
    finally:
        DR.set_verify_qmm_armed(False)
    pre, drafter._predraft = drafter._predraft, None
    if pre is None:
        return None, "none"
    pre.unfed = unfed
    out = []
    for (state, *_), (tokens, accept_lps) in zip(jobs, proposals):
        if isinstance(tokens, list):
            n = drafter._proposal_count(state)
            tokens, accept_lps = tokens[:n], accept_lps[:n]
        out.extend([tokens] if not isinstance(tokens, list) else tokens)
        out.extend(selection.q_arrays(accept_lps))
    mx.async_eval(*[a for a in out if isinstance(a, mx.array)])
    return pre, None


def _adopt(drafter, pre, predicted, jobs) -> bool:
    """Commit the queued blocks if every job is the predicted (uid, count, anchor); else False."""
    if len(jobs) != len(pre.uids):
        _drop("rows")
        return False
    if VEC:   # one host read for every request's committed anchor
        for (_gb, state, _cap, committed, _pb), uid, (m, _anchor) in zip(jobs, pre.uids, predicted):
            if state.uid != uid or int(committed.shape[0]) != m + 1:
                _drop("count" if state.uid == uid else "order")
                return False
        tails = mx.concatenate([j[3][-1:].astype(mx.int64) for j in jobs]).tolist()
        if any(int(t) != a for t, (_m, a) in zip(tails, predicted)):
            _drop("count")
            return False
    else:
        for (_gb, state, _cap, committed, _pb), uid, (m, anchor) in zip(jobs, pre.uids, predicted):
            if state.uid != uid or int(committed.shape[0]) != m + 1 or int(committed[-1].item()) != anchor:
                _drop("count" if state.uid == uid else "order")
                return False
    cohort = drafter._cohort
    if cohort is None or cohort.uids != pre.uids:
        _drop("cohort")
        return False
    rows_d = getattr(pre, "_ik_rows", None)
    if rows_d is None:
        cohort.keys, cohort.values, cohort.pos = pre.keys, pre.values, pre.pos
    else:   # a deferred predraft's rows written into the cohort's rings in place (nothing else holds them)
        ck, cv, wf, wr, wj = rows_d
        pre.keys = pre.values = None
        for store, src in ((cohort.keys, ck), (cohort.values, cv)):
            for li in range(len(store)):
                ring = store[li]
                store[li] = None
                shape, d = ring.shape, ring.shape[-1]
                flat = ring.reshape(-1, d)
                del ring
                flat[wf] = src[li][wr, :, wj, :].reshape(-1, d)
                store[li] = flat.reshape(shape)
        cohort.pos = pre.pos
    pending = []
    for i, ((_gb, state, _cap, _committed, _pb), (m, _a)) in enumerate(zip(jobs, predicted)):
        row = drafter._row(state.uid)
        n = m + 1
        row.fed = pre.bases[i] + pre.unfed[i] + n
        drafter._take_pending(row)
        if row.end is not None:
            row.end += n
        drafter._remember(row, pre.contexts[i][:, : pre.unfed[i] + n])
        tokens, accept_lps = pre.proposals[i]
        drafter._commit_proposals(state, tokens, accept_lps)
        if VEC:
            pending.append(state.drafts)
        else:
            mx.async_eval(state.drafts)
    if pending:
        mx.async_eval(*pending)
    STATS["adopted"] += 1
    return True


def _advance_group(batch, depth, rows, replacements, *, cache=None):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import batched_head
    from omlx.patches.mlx_lm_mtp import fused_batch as fb

    batch_state = getattr(batch, "_omlx_mtp_batch_state", None)
    drafter = bg._drafter_for(batch.model)
    use_head_batch = (
        drafter is None and cache is not None and batched_head.eligible(batch, rows)
    )
    if not use_head_batch:
        batched_head.flush(batch_state)
    draft_jobs = [] if use_head_batch or drafter is not None else None
    if len(rows) == 1:
        index, row, state = rows[0]
        bg._set_singleton_mrope_delta(row)
        bg._run_verify_cycle_chain(row, state)
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
        return

    whole_batch = cache is not None
    if cache is None:
        cache = bg._merge_row_caches([row.prompt_cache for _, row, _ in rows])
    if whole_batch and fb._ragged_mixed_with_plain_kv(cache):
        fb._align_mixed_rows_if_needed(cache)
    uids = [state.uid for _, _, state in rows]
    bg._set_batched_mrope_deltas(batch, uids)
    inputs = mx.stack(
        [mx.concatenate([state.next_main, state.drafts]) for _, _, state in rows]
    )
    _mark("start")
    started = time.perf_counter()
    logits, hidden, gdn, captured = bg._call_backbone_captured(
        batch.model,
        inputs,
        cache,
        n_confirmed=1,
        capture_layer_ids=bg._drafter_capture_ids(batch.model),
    )
    if PROF_ON:
        mx.eval([a for a in (logits, hidden) if a is not None])
    _mark("forward")
    # predraft (1/3): only for a block drafter in a plain step
    can_pre = (
        drafter is not None
        and depth > 0
        and captured is not None
        and hasattr(drafter, "_draft_batched")
        and bg._cluster_mtp(batch.model) is None
    )
    pre = None
    predicted = None
    STATS["steps"] += 1
    greedy_results = None
    stochastic_results = None
    if depth > 0 and all(
        bg._is_greedy(row) and bg._proc_list(row) is None for _, row, _ in rows
    ):
        targets = bg._greedy_targets(bg._logprobs(logits))
        drafts = inputs[:, 1:].astype(mx.int32)
        matches = (targets[:, :-1] == drafts).astype(mx.int32)
        accepted = mx.cumprod(matches, axis=1).sum(axis=1, keepdims=True)
        packet = mx.concatenate([accepted, targets, drafts], axis=1)
        if can_pre:
            # predraft (2/3), greedy: the anchor is the target at the first rejected (or bonus) row
            mx.async_eval(packet)
            anchors = mx.take_along_axis(targets, accepted, axis=1).reshape(-1)
            pre, why = _queue(drafter, rows, captured, accepted.reshape(-1) + 1, anchors, True)
            if pre is None:
                _drop(why)
        greedy_results = packet.tolist()
        if pre is not None:
            predicted = [(int(r[0]), int(r[1 + int(r[0])])) for r in greedy_results]
    elif depth > 0 and all(
        not bg._is_greedy(row) and bg._proc_list(row) is None for _, row, _ in rows
    ):
        t_host = time.perf_counter()
        samplers = [bg._resolve_sampler(row) for _, row, _ in rows]
        if PROF_ON and STATS["steps"] in (50, 51):
            import accept
            st0, q0 = rows[0][2], rows[0][2].draft_accept_lps
            lp0 = bg._logprobs(logits[0])
            log.warning("inkling-kernels: predraft profile: acceptance path for row 0: drafts %s, q %s ids %s, "
                        "lp %s, nucleus %s, accept kernel %s; batch depth %s, policy %s, request depth %s",
                        tuple(st0.drafts.shape), type(q0).__name__,
                        tuple(getattr(q0, "ids", mx.zeros((0,))).shape), tuple(lp0.shape),
                        bg._nucleus_verify_eligible(samplers[0], lp0.shape[-1]),
                        accept.eligible(samplers[0], lp0, st0.drafts, q0), depth,
                        (lambda pol: None if pol is None else (pol.max_depth, pol.cur, pol.uids == tuple(batch.uids)))(
                            getattr(batch, "_omlx_mtp_batch_policy", None)), getattr(st0, "depth", None))
        packet, lps = _accept_batched(bg, logits, rows, samplers) if ACCEPT_BATCH else (None, None)
        if packet is None:
            lps = [bg._logprobs(logits[index]) for index in range(len(rows))]
            packet = mx.stack(
                [
                    bg._verify_stochastic(
                        samplers[index], lps[index], state.drafts, state.draft_accept_lps
                    )
                    for index, (_, _, state) in enumerate(rows)
                ]
            )
        _host("(acceptance host)", t_host)
        if PROF_ON:
            mx.eval(packet)
        _mark("acceptance")
        if can_pre:
            # predraft (2/3), stochastic: packet rows are [m, drafts(k), residuals(k), bonus, exact]
            mx.async_eval(packet)
            k = depth
            m_arr = packet[:, 0]
            res_at = mx.take_along_axis(packet[:, k + 1 : 2 * k + 1], mx.minimum(m_arr, k - 1)[:, None], axis=1)
            anchors = mx.where(m_arr < k, res_at[:, 0], packet[:, 2 * k + 1])
            t_host = time.perf_counter()
            pre, why = _queue(drafter, rows, captured, m_arr + 1, anchors, False)
            _host("(draft host)", t_host)
            if pre is None:
                _drop(why)
            _mark("draft")
        raw = packet.tolist()
        if pre is not None:
            k = depth
            predicted = [(int(r[0]), int(r[k + 1 + r[0]] if r[0] < k else r[2 * k + 1])) for r in raw]
        stochastic_results = [
            bg._settled_verify(
                host, samplers[index], lps[index], state.drafts, state.draft_accept_lps
            )
            for index, (host, (_, _, state)) in enumerate(zip(raw, rows))
        ]
    else:
        mx.eval(logits, hidden)
    _mark("settle")
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
    vector_rollback = isinstance(gdn, fb.SpeculativeCacheTransaction) or (
        whole_batch
        and gdn is not None
        and all(fb._supports_batch_rollback(layer) for layer in cache)
        and any(
            getattr(host, "_omlx_mtp_batch_rollback", False)
            for host in (batch.model, getattr(batch.model, "_language_model", None))
            if host is not None
        )
    )
    deferred = []
    committed = {depth: cache}

    def commit(accepted, row_index):
        if accepted not in committed:
            view = copy.deepcopy(cache)
            if not bg._chain_rollback(batch.model, view, accepted, depth, gdn):
                raise bg._MtpStepFallback("batched cache rejects scalar rollback")
            committed[accepted] = view
        result = [layer.extract(row_index) for layer in committed[accepted]]
        bg._clear_rollback(result)
        return result

    for row_index, (index, row, state) in enumerate(rows):
        row.prompt_cache = cache
        bg._set_singleton_mrope_delta(row)
        result = bg._run_verify_cycle_chain(
            row,
            state,
            verify_result=(
                logits[row_index : row_index + 1],
                hidden[row_index : row_index + 1],
                None,
                bg._slice_captured(captured, row_index),
            ),
            commit_cache=(
                (
                    lambda accepted, i=row_index, s=state: (
                        cache
                        if whole_batch and not s.boundary_emit_pending
                        else [c.extract(i) for c in cache]
                    )
                )
                if vector_rollback
                else (lambda accepted, i=row_index: commit(accepted, i))
            ),
            verify_ms=verify_ms,
            defer_commit=vector_rollback,
            draft_jobs=draft_jobs,
            greedy_result=None if greedy_results is None else greedy_results[row_index],
            stochastic_result=(
                None if stochastic_results is None else stochastic_results[row_index]
            ),
        )
        if vector_rollback:
            deferred.append(result)
            continue
        replacements[index] = row.prompt_cache
        batch._token_context[index] = row._token_context[0]
    _mark("row cycles")
    if vector_rollback:
        t_c = time.perf_counter()
        accepted_rows = [accepted for accepted, _ in deferred]
        with fb._ragged_trim_rows(cache, accepted_rows, depth):
            batch.model.rollback_speculative_cache(cache, gdn, accepted_rows, depth + 1)
        if fb._ragged_mixed_with_plain_kv(cache):
            fb._align_mixed_rows_if_needed(cache)
        commit_ms = (time.perf_counter() - t_c) * 1000 / len(rows)
        for (index, row, _), (_, finish) in zip(rows, deferred):
            bg._set_singleton_mrope_delta(row)
            finish(commit_ms)
            if not whole_batch or row.prompt_cache is not cache:
                replacements[index] = row.prompt_cache
                batch._token_context[index] = row._token_context[0]
        if whole_batch:
            batch.prompt_cache = cache
    if DIAG_SLEEP:   # diagnostic: host time added after rollback (is this window hidden behind the predraft?)
        time.sleep(DIAG_SLEEP)
    _mark("rollback")
    if draft_jobs is not None:
        if drafter is not None:
            # predraft (3/3): adopt the queued blocks, or draft from what was committed
            if pre is not None:
                STATS["queued"] += 1
            if pre is None or not _adopt(drafter, pre, predicted, draft_jobs):
                drafter.draft(draft_jobs)
        else:
            batched_head.draft(batch, draft_jobs)
    bg._clear_rollback(cache)
    _mark("adopt")
    _prof_log(len(rows))
    _log()
    return vector_rollback and whole_batch and not replacements


def install(batched) -> bool:
    """batched: conc.BATCHED (a one-item list, true while a step runs oMLX's batched MTP)."""
    if not ON:
        return False
    from omlx.patches.mlx_lm_mtp import fused_batch as fb
    if getattr(fb._advance_group, "_ik_pre", False):
        return True
    orig = fb._advance_group

    def advance_group(batch, depth, rows, replacements, *, cache=None):
        if not batched[0]:
            return orig(batch, depth, rows, replacements, cache=cache)
        return _advance_group(batch, depth, rows, replacements, cache=cache)

    advance_group._ik_pre = True
    fb._advance_group = advance_group
    log.warning("inkling-kernels: batched predraft: the next blocks are drafted before the host reads acceptance")
    return True
