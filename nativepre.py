"""oMLX's own batched predraft for Inkling 2's DSpark drafter (INKLING_NATIVE_PREDRAFT=1; off by default).

oMLX 0.8.5's batched MTP step (``fused_batch._advance_group``) queues each request's next draft block before the host
reads acceptance (``DFlashDrafter.predraft_batch``), the idea of bpredraft.py, but only for a drafter without
``context_copy``, and ``inkling2/dspark.py`` sets ``context_copy = True`` on the DSpark drafter. The batched step never
copies drafts from context (the copy runs in the single-row path, which still reads the flag), so for Inkling 2 the gate
only turns the predraft off. This rebuilds ``_advance_group`` from its own source without that one condition, in the
module's namespace (so it sees later patches of its helpers as the original does). With it, bpredraft is not
installed (conc.py): it would replace this ``_advance_group`` on batched steps. On a 0.8.5 side server the native
predraft ran ~3% faster than bpredraft at 6-16 requests and level at 32. oMLX 0.8.4 has no native batched
predraft: the condition is absent and this steps aside.

oMLX main after 0.8.5 relaxes the gate itself (#5941): a context-copy drafter predrafts between copies; this then
keeps that gate (INKLING_NATIVE_PREDRAFT_LIFT=1 lifts it too, research). jundot/omlx#6074 as opened would have
made that opt-in through ``predraft_between_copies``; as merged it keeps the gate and the nucleus verify instead, so
the opt-in branch below only fires if such a flag ever appears.

Two pieces of bpredraft's step that 0.8.5's own step lacks (each off by default, and each only with native
predraft installed):
  INKLING_NATIVE_ACCEPT=1  every request's stochastic acceptance in one batched call (accept.verify_packets;
                           needs the acceptance kernels, INKLING_DRAFT=...,accept) instead of one call per request;
                           a batch with a request the kernels can't take keeps oMLX's per-request path.
  INKLING_NATIVE_HOST=1    the predraft's inputs as one capture join and one split per array (bpredraft's ``_queue``)
                           instead of slices and a concatenation per request; same drafter call, same drafts.

  INKLING_NATIVE_MIXED=1   a batch that holds greedy and sampled requests together keeps the one host read and the
                           predraft (off by default). oMLX's batched step has one branch for a batch of greedy
                           requests and one for a batch of sampled ones; a batch of both falls to the row path:
                           every request's acceptance read by the host on its own and the drafts made after the
                           last, with the GPU idle meanwhile. One request at temperature 0 among eight sampled
                           ones costs every one of them 49-54 ms a cycle instead of 36 for as long as it is
                           there. Here each row's packet is built by its own rule (the greedy packet of oMLX's
                           greedy branch, ``_verify_stochastic`` for a sampled row), all are read at once, and
                           the predraft is queued before the read. Rows with logits processors keep the row path.
"""
from __future__ import annotations

import inspect
import logging
import os
import textwrap

import mlx.core as mx

log = logging.getLogger("inkling_kernels")

ACCEPT = os.environ.get("INKLING_NATIVE_ACCEPT", "") not in ("", "0")
HOST = os.environ.get("INKLING_NATIVE_HOST", "") not in ("", "0")
# research: on oMLX main's relaxed gate (#5941), lift it too, as on 0.8.5 (predraft on every batched step)
LIFT = os.environ.get("INKLING_NATIVE_PREDRAFT_LIFT", "") not in ("", "0")
MIXED = os.environ.get("INKLING_NATIVE_MIXED", "") not in ("", "0")
MIXED_STATS = {"blocks": 0, "predrafted": 0, "redrawn": 0}

_GATE = """        and not getattr(drafter, "context_copy", False)
"""
_RELAXED = """        and (
            not getattr(drafter, "context_copy", False)
            or not any(
                state.copy_drafts or 0 < bg._tokens_to_commit_boundary(row) <= depth + 1
                for _, row, state in rows
            )
        )
"""
_DRAFTER = """    drafter = bg._drafter_for(batch.model)
"""
_OPT_IN = """    drafter = bg._drafter_for(batch.model)
    if drafter is not None and getattr(drafter, "context_copy", False):
        drafter.predraft_between_copies = True
"""
_LPS = """        lps = [bg._logprobs(logits[index]) for index in range(len(rows))]
        host_arr = mx.stack(
"""
_LPS_END = """
        )
"""


_ROW_PATH = """    else:
        mx.eval(logits, hidden)
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
"""
_ROW_PATH_MIXED = """    elif depth > 0 and all(bg._proc_list(row) is None for _, row, _ in rows):
        # greedy and sampled requests in one block (INKLING_NATIVE_MIXED): one host read and the predraft
        greedy_results, stochastic_results, batch_predrafted = _ik_mixed_verify(
            drafter if can_batch_predraft else None, rows, logits, inputs, captured, depth
        )
    else:
        mx.eval(logits, hidden)
    verify_ms = (time.perf_counter() - started) * 1000 / len(rows)
"""
_RESULTS = """            results = greedy_results if greedy_results is not None else stochastic_results
"""
_RESULTS_MIXED = """            results = greedy_results if greedy_results is not None else stochastic_results
            if greedy_results is not None and stochastic_results is not None:
                results = [g if g is not None else s for g, s in zip(greedy_results, stochastic_results)]
"""
_ROW_ARGS = ("greedy_result=None if greedy_results is None else greedy_results[row_index]",
             "None if stochastic_results is None else stochastic_results[row_index]")


def _mixed_rewrite(src: str) -> str | None:
    """The batched step with a branch for a block of greedy and sampled rows, or None where its text differs."""
    if src.count(_ROW_PATH) != 1 or src.count(_RESULTS) != 1 or any(src.count(a) != 1 for a in _ROW_ARGS):
        return None
    return src.replace(_ROW_PATH, _ROW_PATH_MIXED).replace(_RESULTS, _RESULTS_MIXED)


def _mixed_verify(drafter, rows, logits, inputs, captured, depth):
    """Acceptance for a verify block whose rows are greedy and sampled requests. Each row's packet is built by its
    own rule, as oMLX builds it for a block of one kind (a greedy row: accepted count, targets, drafts; a sampled
    row: ``_verify_stochastic``), and the host reads all of them once. With a ``drafter`` every row's next block is
    queued before that read. Returns (greedy results, sampled results, predrafted); per row one of the first two
    is None, which is how ``_run_verify_cycle_chain`` takes them."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import fused_batch as fb

    greedy = [bool(bg._is_greedy(row)) for _, row, _ in rows]
    samplers = [None if g else bg._resolve_sampler(row) for g, (_, row, _) in zip(greedy, rows)]
    lps = [bg._logprobs(logits[index]) for index in range(len(rows))]
    one = mx.ones((1,), dtype=mx.int32)
    packets = []
    for index, (_, _, state) in enumerate(rows):
        if greedy[index]:
            targets = bg._greedy_targets(lps[index]).astype(mx.int32)
            drafts = inputs[index, 1:].astype(mx.int32)
            accepted = mx.cumprod((targets[:-1] == drafts).astype(mx.int32)).sum().reshape(1)
            # oMLX's greedy packet and a trailing 1, so that it is as long as a sampled row's
            packets.append(mx.concatenate([accepted.astype(mx.int32), targets, drafts, one]))
        else:
            packets.append(bg._verify_stochastic(samplers[index], lps[index], state.drafts, state.draft_accept_lps).astype(mx.int32))
    host_arr = mx.stack(packets)
    predrafted = False
    if drafter is not None:
        m_arr = host_arr[:, :1]
        greedy_anchor = mx.take_along_axis(host_arr[:, 1 : depth + 2], m_arr, axis=1)
        sampled_anchor = mx.where(
            m_arr < depth,
            mx.take_along_axis(host_arr[:, depth + 1 : 2 * depth + 1], mx.minimum(m_arr, depth - 1), axis=1),
            host_arr[:, 2 * depth + 1 : 2 * depth + 2],
        )
        anchors = mx.where(mx.array(greedy)[:, None], greedy_anchor, sampled_anchor)
        predrafted = fb._predraft_rows(drafter, rows, captured, host_arr, m_arr + 1, anchors)
    host = host_arr.tolist()
    MIXED_STATS["blocks"] += 1
    if predrafted and not all(row[-1] for row in host):
        drafter.discard_predraft()           # a sampled row is drawn again densely: its count may differ
        predrafted = False
        MIXED_STATS["redrawn"] += 1
    MIXED_STATS["predrafted"] += bool(predrafted)
    greedy_results = [row[:-1] if g else None for g, row in zip(greedy, host)]
    sampled_results = [
        None if g else bg._settled_verify(row, samplers[index], lps[index], state.drafts, state.draft_accept_lps)
        for index, (g, row, (_, _, state)) in enumerate(zip(greedy, host, rows))
    ]
    return greedy_results, sampled_results, predrafted


def _accept_rewrite(src: str) -> str | None:
    """The stochastic branch's per-request acceptance stack, tried after one batched call."""
    if src.count(_LPS) != 1:
        return None
    i = src.index(_LPS)
    j = src.index(_LPS_END, i) + len(_LPS_END)
    block = src[i:j]
    if block.count("bg._verify_stochastic(") != 1:
        return None
    new = ("        host_arr, lps = _ik_accept_batched(bg, logits, rows, samplers)\n"
           "        if host_arr is None:\n" + textwrap.indent(block, "    "))
    return src[:i] + new + src[j:]


def _predraft_rows_host(drafter, rows, captured, host_arr, counts, anchors) -> bool:
    """fused_batch._predraft_rows + DFlashDrafter.predraft_batch with one capture join and one split per array."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.speculative.dflash import drafter as DR
    from omlx.speculative.dflash import selection

    mx.async_eval(host_arr)
    if not captured:
        return False
    b = len(rows)
    ctx_rows = mx.split(DR._concat_captured(captured), b)
    anc_rows = mx.split(anchors.reshape(-1).astype(mx.int32), b)
    cnt_rows = mx.split(counts.reshape(-1), b)
    draft_rows, cnts, unfed = [], [], []
    for i, (_index, gen_batch, state) in enumerate(rows):
        row = drafter._row(state.uid)
        if row.restored is not None:
            return False
        u = row.pending_len
        context = ctx_rows[i] if not row.pending else mx.concatenate([*row.pending, ctx_rows[i]], axis=1)
        if int(context.shape[1]) > drafter.ring_slots:
            return False
        sampler = None
        if gen_batch is not None and not bg._is_greedy(gen_batch):
            sampler = bg._resolve_draft_sampler(gen_batch, state)
        draft_rows.append((state, row, context, anc_rows[i], sampler))
        cnts.append(cnt_rows[i] + u if u else cnt_rows[i])
        unfed.append(u)
    DR.set_verify_qmm_armed(True)
    try:
        proposals = drafter._draft_batched(draft_rows, counts=cnts, commit=False)
    finally:
        DR.set_verify_qmm_armed(False)
    if drafter._predraft is None:
        return False
    drafter._predraft.unfed = unfed
    to_eval = []
    for (state, *_), (tokens, accept_lps) in zip(draft_rows, proposals):
        if isinstance(tokens, list):
            n = drafter._proposal_count(state)
            tokens, accept_lps = tokens[:n], accept_lps[:n]
        to_eval.append(tokens)
        to_eval.extend(selection.q_arrays(accept_lps))
    mx.async_eval(*to_eval)
    return True


def install() -> bool:
    from omlx.patches.mlx_lm_mtp import fused_batch as fb
    if getattr(fb._advance_group, "_ik_native_pre", False):
        return True
    src = textwrap.dedent(inspect.getsource(fb._advance_group))
    if "def _predraft_rows" not in inspect.getsource(fb):
        log.warning("inkling-kernels: native predraft: oMLX's batched step has no batched predraft, left as is")
        return False
    if "predraft_between_copies" in src and src.count(_DRAFTER) == 1:
        # jundot/omlx#6074: context-copy drafters predraft between copies only when they opt in
        src, how = src.replace(_DRAFTER, _OPT_IN), "opted in between copies (predraft_between_copies)"
    elif "context_copy" in src and "_tokens_to_commit_boundary(row)" in src:
        # oMLX main after 0.8.5 (#5941): a context-copy drafter already predrafts between copies
        how = "already on for context-copy drafters between copies"
        if LIFT and src.count(_RELAXED) == 1:
            src, how = src.replace(_RELAXED, ""), "on for the DSpark drafter on every batched step (main's relaxed gate lifted)"
    elif src.count(_GATE) == 1 and "context_copy" not in src.replace(_GATE, ""):
        src, how = src.replace(_GATE, ""), "on for the DSpark drafter (context_copy gate lifted on batched steps)"
    else:
        log.warning("inkling-kernels: native predraft: oMLX's batched step has no context_copy predraft gate, left as is")
        return False
    extras = []
    if ACCEPT:
        new = _accept_rewrite(src)
        if new is None:
            log.warning("inkling-kernels: native predraft: batched acceptance: no per-request acceptance stack, left as is")
        else:
            import bpredraft
            fb._ik_accept_batched = bpredraft._accept_batched
            src = new
            extras.append("batched acceptance")
    if MIXED:
        new = _mixed_rewrite(src)
        if new is None:
            log.warning("inkling-kernels: native predraft: mixed batches: the batched step's row path reads differently, left as is")
        else:
            fb._ik_mixed_verify = _mixed_verify
            src = new
            extras.append("greedy and sampled requests in one block share the host read and the predraft")
    exec(compile(src, "<nativepre _advance_group>", "exec"), fb.__dict__)
    fb._advance_group._ik_native_pre = True
    if HOST:
        fb._predraft_rows = _predraft_rows_host
        extras.append("one-split predraft inputs")
    log.warning("inkling-kernels: native predraft: oMLX's batched predraft %s%s", how,
                "; " + ", ".join(extras) if extras else "")
    return True
