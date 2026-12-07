"""Start the next verify before the tokens are emitted (FABLE, wave beta; prototype).

Between a cycle's host sync and the first commit of the next verify the host does, in order:
settle + cache rollback + adopt the predraft, return the m + 1 tokens to the scheduler one by one
(``_mtp_next``: detokenize, stream), set the next cycle up, build layer visit 1 and submit it. The
GPU meanwhile has only the queued predraft, and that stretch is fully exposed (A/B ``ab-head1``).
The emits and the setup do not need to come first: after the rollback the next verify's inputs
(``state.next_main``, ``state.drafts``) and the caches are final.

So right after the cycle function returns, this module runs the first V layer visits of the next
verify forward (through the real ``_call_backbone_captured``, so every arming flag and kernel
wrapper is the usual one) and lets overlap's early submit commit them. The forward is cut there
by an exception carrying ``(h, blocks)``; when the next cycle makes its verify call with the same
state arrays and cache, the text model resumes at visit V. Same ops in the same order, so the
result is bit-identical; only the host order changes (tokens reach the scheduler ~0.3 ms later).

A prestart is skipped unless the next cycle is certain to be a plain gated DSpark cycle on these
inputs, and never when one of the queued tokens ends the request. If the next verify call does
not match (or something else forwards first), the prestarted visits are undone: their key rows
trimmed, their conv states and verify stashes restored.

FABLE_PRESTART=V (1: one visit; V must be below INKLING_GATE_VISIT so the gate still decides in
the resumed part). Prototype limits are listed in RESEARCH-FABLE.md (abnormal request ends).
"""
from __future__ import annotations

import logging
import os
from copy import copy

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
V = int(os.environ.get("FABLE_PRESTART", "1") or 1)
_PRE = {"mode": None, "cont": None}     # plus "text": the text model, set at its first forward
STATS = {"started": 0, "resumed": 0, "aborted": 0, "skipped": 0}
_ORIG = {}


class _Prestarted(Exception):
    """Carries the continuation out of the prefix forward."""


def install_inner() -> None:
    """Replace Inkling2TextModel.__call__ innermost (before the kernel hook and overlap wrap it)
    with a copy of the stock loop that can stop after visit V and resume there."""
    from omlx.patches.inkling2 import model as M

    if "model" in _ORIG:
        return
    stock = _ORIG["model"] = M.Inkling2TextModel.__call__

    def model_call(self, inputs, cache=None, input_embeddings=None, capture=None):
        _PRE.setdefault("text", self)                    # the text model: owner of visit_caches
        mode = _PRE["mode"]
        if mode is None or cache is None:
            if _PRE["cont"] is not None and cache is not None:
                abort("another forward came first")
            return stock(self, inputs, cache, input_embeddings, capture)
        visits = self.visit_caches(cache)
        if mode == "prefix":
            h = input_embeddings if input_embeddings is not None else self.embed_norm(self.embed(inputs))
            blocks: list = []
            start, stop = 0, V
        else:
            cont, _PRE["cont"] = _PRE["cont"], None
            h, blocks = cont["h"], cont["blocks"]
            start, stop = V, self.num_visits
            _sync_counters(V)
            STATS["resumed"] += 1
        prelude = bank = tau = None
        for visit in range(start, stop):                 # Inkling2TextModel.__call__, statement for statement
            (idx, loop_pass), c = self._schedule[visit], visits[visit]
            layer = self.layers[idx]
            if idx == self._core_start and prelude is None:
                prelude = (h, list(blocks))
            elif idx == self._core_start:
                bank = (blocks[len(prelude[1]) + 1:], M._unit_rms(h.astype(mx.float32)))
                h, blocks = prelude[0], list(prelude[1])
            if capture is not None and visit in capture:
                capture[visit] = h
            if not layer.sliding and tau is None:
                tau = layer.attn.log_tau(c[0] if c is not None else None, h.shape[1])
            h = layer(h, blocks, cache=c, bank=bank if loop_pass else None,
                      tau=None if layer.sliding else tau)
        if mode == "prefix":
            raise _Prestarted({"h": h, "blocks": blocks})
        x = self.final_input(blocks, M._unit_rms(h.astype(mx.float32)))[:, :, 0]
        M._keep_fp32_weight(self.norm)
        out = M._norm(self.norm, x).astype(h.dtype)
        if capture is not None and self.num_visits in capture:
            capture[self.num_visits] = out
        return out

    M.Inkling2TextModel.__call__ = model_call


def _sync_counters(v: int) -> None:
    """The gate and overlap count layer visits from the start of the forward."""
    try:
        import depthgate as G

        c = G._CYC
        if c is not None and c.get("active"):
            c["visit"] = v
    except ImportError:
        pass
    try:
        import overlap as OV

        if OV._STATE["visit"] >= 0:
            OV._STATE["visit"] = v
    except ImportError:
        pass


def _snapshot(cache, rows: int):
    from omlx.patches.inkling2 import cache as windows

    text = _PRE.get("text")
    if text is None:
        return None                                       # no forward seen yet
    snap = []
    for kv, conv in text.visit_caches(cache)[:V]:
        if kv is not None:
            return None                                   # a full-attention visit: not prestarted
        snap.append((conv, [conv.cache[windows.CONV + s] for s in range(4)],
                     getattr(conv, "_omlx_verify_xp", None), rows))
    return snap


def abort(why: str = "") -> None:
    """Undo the prestarted visits: drop their rows, restore conv states and verify stashes."""
    from omlx.patches.inkling2 import cache as windows

    cont, _PRE["cont"] = _PRE["cont"], None
    if cont is None:
        return
    for conv, slots, xp, rows in cont["snap"]:
        if not windows.trim(conv, rows):
            raise RuntimeError("prestart: could not drop the prestarted rows")
        for s, value in enumerate(slots):
            conv[windows.CONV + s] = value
        conv._omlx_verify_xp = xp
    STATS["aborted"] += 1
    if STATS["aborted"] <= 5:
        log.warning("fable prestart: aborted (%s)", why)


def install_outer() -> None:
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    import depthgate as G

    if "cycle" in _ORIG:
        return
    if V >= G.GATE_VISIT:
        raise RuntimeError("FABLE_PRESTART must be below INKLING_GATE_VISIT")
    orig_cycle = _ORIG["cycle"] = bg._run_verify_cycle_chain
    orig_bb = _ORIG["bb"] = bg._call_backbone_captured

    def eligible(gen_batch, state) -> bool:
        drafts, q = getattr(state, "drafts", None), getattr(state, "draft_accept_lps", None)
        if drafts is None or state.next_main is None or int(drafts.shape[0]) != G.K:
            return False
        if getattr(state, "copy_drafts", False) or getattr(state, "controller", None) is not None:
            return False
        if not G._gateable_q(q) or int(getattr(state, "depth", 0) or 0) != 2:
            return False
        if len(getattr(gen_batch, "uids", ())) != 1 or bg._is_greedy(gen_batch):
            return False
        if bg._proc_list(gen_batch) is not None or bg._cluster_mtp(gen_batch.model) is not None:
            return False
        if bg._drafter_for(gen_batch.model) is None or getattr(state, "boundary_emit_pending", False):
            return False
        if not state.queue:
            return False
        # the queued tokens must not end the request (length or stop): nothing would resume
        if gen_batch._num_tokens[0] + len(state.queue) >= gen_batch.max_tokens[0]:
            return False
        matcher = copy(gen_batch._matchers[0])
        for token, _, _ in state.queue:
            if matcher.advance(int(token)):
                return False
        return True

    def cycle(gen_batch, state, **kw):
        out = orig_cycle(gen_batch, state, **kw)
        STATS["cycles"] = STATS.get("cycles", 0) + 1
        if STATS["cycles"] % 2000 == 0:
            log.warning("fable prestart: %s", STATS)
        if out is not None or any(v is not None and v is not False and v != 0.0 for v in kw.values()):
            return out                                    # deferred / shared verifies: not ours
        try:
            if _PRE["cont"] is not None:
                abort("a cycle ended with a prestart pending")
            if not eligible(gen_batch, state):
                STATS["skipped"] += 1
                return out
            model, cache = gen_batch.model, gen_batch.prompt_cache
            snap = _snapshot(cache, G.K + 1)
            if snap is None:
                STATS["skipped"] += 1
                return out
            inputs = mx.concatenate([state.next_main, state.drafts])[None, :]
            _PRE["mode"] = "prefix"
            try:
                bg._call_backbone_captured(model, inputs, cache, n_confirmed=1,
                                           capture_layer_ids=bg._drafter_capture_ids(model))
            except _Prestarted as exc:
                cont = exc.args[0]
            else:
                raise RuntimeError("prestart: the prefix forward ran to the end")
            finally:
                _PRE["mode"] = None
            cont.update(state=state, next_main=state.next_main, drafts=state.drafts, cache=cache,
                        snap=snap, shape=(1, G.K + 1))
            _PRE["cont"] = cont
            STATS["started"] += 1
        except Exception as exc:  # noqa: BLE001
            _PRE["mode"] = None
            log.warning("fable prestart: disabled for this cycle: %r", exc)
        return out

    def backbone(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
        cont = _PRE["cont"]
        if cont is None or _PRE["mode"] == "prefix":
            return orig_bb(model, inputs, cache, n_confirmed=n_confirmed, capture_layer_ids=capture_layer_ids)
        st = cont["state"]
        if (cache is cont["cache"] and tuple(inputs.shape) == cont["shape"] and n_confirmed == 1
                and capture_layer_ids and st.next_main is cont["next_main"] and st.drafts is cont["drafts"]):
            _PRE["mode"] = "resume"
            try:
                return orig_bb(model, inputs, cache, n_confirmed=n_confirmed,
                               capture_layer_ids=capture_layer_ids)
            finally:
                _PRE["mode"] = None
        abort("the next verify call did not match")
        return orig_bb(model, inputs, cache, n_confirmed=n_confirmed, capture_layer_ids=capture_layer_ids)

    bg._run_verify_cycle_chain = cycle
    bg._call_backbone_captured = backbone
    log.warning("fable prestart: first %d verify visit(s) start before the emits", V)
