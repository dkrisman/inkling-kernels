"""Concurrent Inkling 2 requests that keep MTP (wave gamma, question A; FABLE). slice is live;
lanes:2 measured on 0.8.4.

INKLING_CONC=slice     cycle-level time slicing: each request of a batch runs its own single-request MTP
                       cycle in turn (batch-1 kernels, gate, two-stage head, copies), from a cache that
                       stays a single-request cache between cycles
INKLING_CONC=cycles:N[:K]  whole-cycle lanes: each request's entire cycle (draft, verify, acceptance,
                       rollback) runs on one of N worker threads with its own MLX stream, up to K cycles per
                       scheduler step, so one request's host work overlaps another's verify on the GPU
INKLING_CONC=lanes:N   slicing, plus: the verify forwards of the requests in a cycle run on N worker
                       threads, each with its own MLX stream (Metal command queue). The depth gate is
                       decided before the forward (a plain narrower block, bit-identical to the block the
                       gate narrows), the two-stage head runs in the lane; acceptance, rollback and
                       drafting stay on the generation thread.
Knobs: INKLING_CONC_PLAIN=1 (lanes without gate and two-stage head), INKLING_CONC_SIDE=0,
INKLING_CONC_ASYNC=1 (lanes hand back scheduled arrays).

How it hooks oMLX 0.8.3: the adapter sets _omlx_drafter_single_row ("rows that accept different counts
would need a ragged conv rollback"), so a batch of 2+ decodes without MTP. oMLX's batch generator
has a mode that needs no ragged rollback: an "independent verify" host (fused_batch.advance) runs
each request's own cycle on that request's cache. This module opts Inkling into it:
  - Model._omlx_drafter_single_row = False  -> attach_drafter sets _omlx_mtp_multi_request
  - Model._omlx_mtp_independent_verify = True
  - the batch path's pre-clips (drafts cut to the policy depth and to the shortest row) are skipped:
    rows are never verified in one forward here, the gate needs its third draft and copies their length
  - private row caches: oMLX's generic path extracts every request's cache from the merged batch cache
    and merges it back each cycle (measured: 31 ms of verify per cycle instead of 12.6). Here the
    request's cache stays a single-request cache (kept on the batch, keyed by uid); the merged cache is
    rebuilt only when the batch leaves MTP (reconcile, join, park).
Measured (side server, research/wave-gamma RESEARCH-FABLE.md): 2 requests 116 -> 170 (slice) -> 189
(lanes:2) tok/s aggregate; a short request issued during two long ones finishes in 0.5-0.6 s.
"""
import logging
import os

log = logging.getLogger("inkling_kernels")
STATS = {"batched_cycles": 0, "rows": 0}
MODE = {"private": True, "lanes": 0, "cycles": None}


def install(mode: str = "slice"):
    from omlx.patches.inkling2 import model as M

    if mode.startswith("lanes"):
        MODE["lanes"] = int(mode.split(":")[1]) if ":" in mode else 2
    elif mode.startswith("cycles"):
        parts = mode.split(":")
        MODE["cycles"] = (int(parts[1]) if len(parts) > 1 else 2, int(parts[2]) if len(parts) > 2 else 2)
    elif mode == "slice-merge":      # oMLX's own extract / merge per cycle (the slow path, for A/Bs)
        MODE["private"] = False
    elif mode != "slice":
        raise ValueError(f"INKLING_CONC={mode!r}: slice | lanes:N | cycles:N[:K]")

    M.Model._omlx_drafter_single_row = False
    M.Model._omlx_mtp_independent_verify = True
    if os.environ.get("INKLING_EXPERT_PAD"):     # mid-sized batched expert blocks on oMLX's batched path
        import exppad
        exppad.install()
    if os.environ.get("INKLING_BATCH_KERNELS"):  # batch-aware pieces of oMLX's batched forward
        import batchkern
        batchkern.install()
    if os.environ.get("INKLING_EXPERT_SPLITK"):  # one pass over each expert's weights, split K
        import expsplit
        expsplit.install()
    if os.environ.get("INKLING_ROWMM_SPLITK"):  # FP32 router / loop-message matmuls with K split
        import rowsplit
        rowsplit.install()
    if os.environ.get("INKLING_PROJ_FUSE"):  # loop-mixed in_proj slices and q/k/v in one 8-bit launch
        import projfuse
        projfuse.install()
    if os.environ.get("INKLING_RAGGED_WRITE"):  # oMLX 0.8.5's ragged window rows written with one scatter
        import raggedwin
        raggedwin.install()
    orig = M.Inkling2TextModel.__call__
    done = []

    def call(self, *args, **kwargs):
        if not done:
            done.append(1)
            _patch_bg()
        return orig(self, *args, **kwargs)

    M.Inkling2TextModel.__call__ = call
    log.warning("inkling-kernels: conc: Inkling 2 opted into independent-verify batch MTP")


def _patch_bg():
    import time
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import fused_batch as fb

    pre = [False]
    if MODE["private"]:
        _private_rows(bg)
    orig_clip, orig_batched, orig_advance = bg._clip_block_drafts, bg._run_verify_cycle_batched, fb.advance
    orig_sw, orig_iv = bg._clip_to_shared_window, fb._independent_verify
    ORIG["clip"] = orig_clip

    def clip(state, limit):
        if pre[0] and not BATCHED[0]:
            return None
        return orig_clip(state, limit)

    def shared_window(states):
        return orig_sw(states) if BATCHED[0] else None

    def independent_verify(model):
        return False if BATCHED[0] else orig_iv(model)

    PROF_ON = os.environ.get("INKLING_CONC_BATCH_PROF") == "1"   # diagnostic: split a batched step's time
    PROF = {"steps": 0, "rows": 0, "step": 0.0, "fwd": 0.0}
    # diagnostic: cProfile the engine thread over INKLING_CONC_BATCH_CPROF_STEPS batched steps (after the first 100)
    CPROF = {"path": os.environ.get("INKLING_CONC_BATCH_CPROF", ""), "n": -100,
             "steps": int(os.environ.get("INKLING_CONC_BATCH_CPROF_STEPS", "300")), "rows": 0}
    if PROF_ON:
        orig_cbc = bg._call_backbone_captured

        def call_backbone_captured(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
            if not (BATCHED[0] and inputs.ndim == 2 and inputs.shape[0] > 1):
                return orig_cbc(model, inputs, cache, n_confirmed, capture_layer_ids)
            import mlx.core as mx
            t0 = time.perf_counter()
            res = orig_cbc(model, inputs, cache, n_confirmed, capture_layer_ids)
            mx.eval([a for a in (res[0], res[1]) if a is not None])     # forward done (diagnostic sync)
            PROF["fwd"] += (time.perf_counter() - t0) * 1000
            return res

        bg._call_backbone_captured = call_backbone_captured

    def advance(batch, batch_state):
        pre[0] = False
        if BATCHED[0]:
            BATCH_STATS["steps"] += 1
            if CPROF["path"] and CPROF["n"] < 0:
                CPROF["n"] += 1                       # warm-up steps, not profiled
            elif CPROF["path"] and CPROF["n"] < CPROF["steps"]:
                import cProfile
                pr = CPROF.setdefault("pr", cProfile.Profile())
                pr.enable()
                try:
                    return orig_advance(batch, batch_state)
                finally:
                    pr.disable()
                    CPROF["n"] += 1
                    CPROF["rows"] += len(batch.uids)
                    if CPROF["n"] == CPROF["steps"]:
                        pr.dump_stats(CPROF["path"])
                        log.warning("inkling-kernels: conc batched cProfile: %d steps, %.1f requests per step -> %s",
                                    CPROF["n"], CPROF["rows"] / CPROF["n"], CPROF["path"])
            if not PROF_ON:
                return orig_advance(batch, batch_state)
            t0 = time.perf_counter()
            try:
                return orig_advance(batch, batch_state)
            finally:
                PROF["steps"] += 1
                PROF["rows"] += len(batch.uids)
                PROF["step"] += (time.perf_counter() - t0) * 1000
                if PROF["steps"] % 200 == 0:
                    n_ = PROF["steps"]
                    log.warning("inkling-kernels: conc batched profile: %d steps, %.1f requests; ms per step: whole %.1f, "
                                "forward %.1f, the rest (acceptance, rollback, drafting, host) %.1f",
                                n_, PROF["rows"] / n_, PROF["step"] / n_, PROF["fwd"] / n_,
                                (PROF["step"] - PROF["fwd"]) / n_)
        if MODE["cycles"] and CYCLES["run"](batch, batch_state):
            return None
        return orig_advance(batch, batch_state)

    def batched(gen_batch, batch_state):
        _batch_mode(gen_batch)
        pre[0] = True
        STATS["batched_cycles"] += 1
        STATS["rows"] += len(gen_batch.uids)
        if STATS["batched_cycles"] % 2000 == 1:
            log.warning("inkling-kernels: conc: %d sliced batch cycles, %.2f requests per cycle",
                        STATS["batched_cycles"], STATS["rows"] / STATS["batched_cycles"])
        try:
            return orig_batched(gen_batch, batch_state)
        finally:
            pre[0] = False

    # the gate verifies 3 drafts where the (fixed) batch policy expects its depth of 2
    from omlx.patches.mlx_lm_mtp import batch_policy as bp
    orig_observe = bp.BatchPolicy.observe_mtp

    def observe_mtp(self, depth, accepted, milliseconds, *, stable):
        return orig_observe(self, min(depth, self.max_depth), accepted, milliseconds, stable=stable)

    bp.BatchPolicy.observe_mtp = observe_mtp

    # in oMLX's batched mode extra verify rows are cheap (one weight pass for the whole batch), so verify
    # INKLING_CONC_BATCH_DEPTH drafts per request instead of the model's fixed depth (the drafter makes 3 for the
    # depth gate anyway). Policies are made per batch membership, inside the batched step.
    BATCH_DEPTH = int(os.environ.get("INKLING_CONC_BATCH_DEPTH", "0"))
    if BATCH_DEPTH:
        orig_pinit = bp.BatchPolicy.__init__

        def policy_init(self, uids, max_depth, *, fixed=False):
            # by batch size, not BATCHED (oMLX builds the policy before the batched step sets it; before, the policies
            # kept depth 2)
            if BATCHED[0] or (BATCH_MIN and len(tuple(uids)) >= BATCH_MIN):
                max_depth, fixed = BATCH_DEPTH, True
            orig_pinit(self, uids, max_depth, fixed=fixed)

        bp.BatchPolicy.__init__ = policy_init
        # the batch's next blocks are drafted inside the step (bpredraft), where oMLX has already restored each
        # request's own depth (2): without this the predraft made 2 drafts and the clip to BATCH_DEPTH kept 2 (
        # 2.08 drafts verified per request). Batched steps draft BATCH_DEPTH positions.
        from omlx.speculative.dflash import drafter as _DR
        orig_count = _DR.DFlashDrafter._proposal_count

        def proposal_count(self, state):
            if BATCHED[0]:
                return max(1, min(BATCH_DEPTH, self.block_size - 1))
            return orig_count(self, state)

        _DR.DFlashDrafter._proposal_count = proposal_count
    if os.environ.get("INKLING_BATCH_DRAFT_COUNT") and not BATCH_DEPTH:
        # batched steps verify the batch policy's depth (2); the depth gate's proposal count (3 positions, for its
        # own widening, idle in batched mode) only made the drafter compute a position nobody verifies
        from omlx.speculative.dflash import drafter as _DRC
        orig_count2 = _DRC.DFlashDrafter._proposal_count

        def proposal_count_batched(self, state):
            if BATCHED[0]:
                return max(1, min(self.depth, int(getattr(state, "depth", 0) or self.depth)))
            return orig_count2(self, state)

        _DRC.DFlashDrafter._proposal_count = proposal_count_batched
    native_pre = False
    if os.environ.get("INKLING_NATIVE_PREDRAFT"):   # oMLX 0.8.5's own batched predraft, its DSpark gate lifted
        import nativepre
        native_pre = nativepre.install()
    if os.environ.get("INKLING_CONC_BATCH_PREDRAFT") == "1" and not native_pre:   # draft the batch before reading acceptance
        import bpredraft
        bpredraft.install(BATCHED)
    if os.environ.get("INKLING_ROLLBACK_MEMO"):   # rollback shifts built once per pattern
        import rollfast
        rollfast.install()
    if os.environ.get("INKLING_DRAFT_BATCH"):   # draftfuse's sparse draft tail for oMLX's batched drafts
        import draftbatch
        draftbatch.install()
    bg._clip_block_drafts = clip
    bg._clip_to_shared_window = shared_window
    bg._run_verify_cycle_batched = batched
    fb.advance = advance
    fb._independent_verify = independent_verify
    if MODE["lanes"]:
        install_lanes(MODE["lanes"])
    if MODE["cycles"]:
        install_cycles(*MODE["cycles"])
    log.warning("inkling-kernels: conc: batch generator patched")
    for fn in POST_PATCH:
        try:
            fn(bg, globals())
        except Exception as exc:        # the batch generator runs as conc left it
            log.warning("inkling-kernels: conc: %s disabled: %r", getattr(fn, "__module__", fn), exc)


ORIG = {}
# at INKLING_CONC_BATCH=N or more requests a step goes to oMLX's own batched MTP (one [B, depth + 1]
# forward on the merged batch cache, ragged rollback), which scales past ~12 requests where cycles and shared
# rounds stay flat. Below N: cycles (and shared rounds) on private row caches, as before. 0: off.
BATCH_MIN = int(os.environ.get("INKLING_CONC_BATCH", "0"))
BATCHED = [False]
BATCH_STATS = {"steps": 0, "enter": 0, "leave": 0}


def _batch_mode(gen_batch) -> bool:
    """Whether this step runs oMLX's batched MTP; on entering it, merge the private row caches back into the
    batch cache and write the lane drafter clones' cohorts back to their rows."""
    on = bool(BATCH_MIN) and len(getattr(gen_batch, "uids", ()) or ()) >= BATCH_MIN
    if on and not BATCHED[0]:
        BATCH_STATS["enter"] += 1
        detach = CYCLES.get("detach_all")
        if detach is not None:
            detach()
        flush = ORIG.get("flush")
        if flush is not None:
            flush(gen_batch)
        if BATCH_STATS["enter"] <= 3 or BATCH_STATS["enter"] % 100 == 0:
            log.warning("inkling-kernels: conc: %d requests: oMLX batched MTP (entered %d times, left %d)",
                        len(gen_batch.uids), BATCH_STATS["enter"], BATCH_STATS["leave"])
    elif BATCHED[0] and not on:
        BATCH_STATS["leave"] += 1
    BATCHED[0] = on
    return on


ROWS = "_ik_conc_rows"       # on the GenerationBatch: uid -> that request's single-request cache list
POST_PATCH = []              # called with (the batch generator module, this module) once it is patched (joindirect)
SITOUT = [False]             # joindirect: a row that still has tokens to emit sits a lanes step out instead of ending it
SAVE = [False]
WRAPPED = set()


def _wrap_class(cls):
    if cls in WRAPPED:
        return
    WRAPPED.add(cls)
    orig_extract, orig_filter = cls.extract_cache, cls.filter

    def extract_cache(self, idx):
        rows = self.__dict__.get(ROWS)
        if rows:
            cache = rows.get(self.uids[idx])
            if cache is not None:
                return cache
        return orig_extract(self, idx)

    def filter(self, keep):
        result = orig_filter(self, keep)       # the merged cache is stale but shaped right
        rows = self.__dict__.get(ROWS)
        if rows:
            live = set(self.uids)
            for uid in [u for u in rows if u not in live]:
                del rows[uid]
        return result

    cls.extract_cache = extract_cache
    cls.filter = filter


def _private_rows(bg):
    orig_replace = bg._replace_cache_rows
    orig_prepare = bg._prepare_mtp_batch_state_for_next
    orig_reconcile = bg._reconcile_mtp_batch_to_standard
    orig_drop = bg._drop_mtp_batch_state
    orig_batched = bg._run_verify_cycle_batched

    def replace(gen_batch, replacements):
        if not replacements:
            return None
        if SAVE[0] and hasattr(gen_batch, "__dict__") and hasattr(type(gen_batch), "extract_cache"):
            rows = gen_batch.__dict__.setdefault(ROWS, {})
            for idx, cache in replacements.items():
                rows[gen_batch.uids[idx]] = cache
            _wrap_class(type(gen_batch))
            return None
        return orig_replace(gen_batch, replacements)

    def flush(gen_batch):
        rows = getattr(gen_batch, "__dict__", {}).get(ROWS)
        if not rows:
            return
        gen_batch.__dict__[ROWS] = {}
        repl = {i: rows[u] for i, u in enumerate(gen_batch.uids) if u in rows}
        if repl:
            orig_replace(gen_batch, repl)
        STATS["flushes"] = STATS.get("flushes", 0) + 1

    def scoped(fn, save):
        def run(gen_batch, *a, **kw):
            bm = _batch_mode(gen_batch)
            prev, SAVE[0] = SAVE[0], save and not bm
            try:
                if not save or bm:
                    flush(gen_batch)
                return fn(gen_batch, *a, **kw)
            finally:
                SAVE[0] = prev
        return run

    ORIG["flush"] = flush

    bg._replace_cache_rows = replace
    bg._prepare_mtp_batch_state_for_next = scoped(orig_prepare, True)
    bg._run_verify_cycle_batched = scoped(orig_batched, True)
    bg._reconcile_mtp_batch_to_standard = scoped(orig_reconcile, False)
    bg._drop_mtp_batch_state = scoped(orig_drop, False)
    log.warning("inkling-kernels: conc: private row caches on")


# ---------------------------------------------------------------------------------------------
# INKLING_CONC=lanes:N: the verify forwards of the requests in a sliced cycle run on N worker threads, each
# with its own MLX stream (its own Metal command queue), so the GPU overlaps them the way it overlaps
# two server copies; one process, one copy of the weights. Acceptance, rollback and drafting stay on
# the generation thread. Everything handed between threads is evaluated first: an unevaluated array
# is bound to its thread's stream and cannot be evaluated from another thread.
# The worker forwards run outside the cycle wrappers: the depth gate is decided before the forward (a
# plain narrower block) and the two-stage head runs in the lane, so neither module's per-cycle global is
# touched off the generation thread. overlap.py's visit counter is thread-local. INKLING_CONC_PLAIN=1
# gives 4-row blocks and the stock head instead.
# ---------------------------------------------------------------------------------------------
LANE_STATS = {"groups": 0, "rows": 0, "ms": 0.0}


def _arrays(tree, out):
    import mlx.core as mx

    if isinstance(tree, mx.array):
        out.append(tree)
    elif isinstance(tree, (list, tuple)):
        for t in tree:
            _arrays(t, out)
    elif isinstance(tree, dict):
        for t in tree.values():
            _arrays(t, out)
    return out


def _cache_arrays(cache, out):
    for c in cache:
        inner = c
        while not hasattr(inner, "state") and hasattr(inner, "_inner"):
            inner = inner._inner
        try:
            _arrays(inner.state, out)
        except Exception:  # noqa: BLE001
            pass
        _arrays(getattr(inner, "cache", None), out)
        _arrays(getattr(inner, "_omlx_verify_xp", None), out)
        buf = getattr(inner, "__dict__", {})
        for v in buf.values():                       # window buffers and other per-cache arrays
            if hasattr(v, "__dict__") and not isinstance(v, type):
                _arrays(list(getattr(v, "__dict__", {}).values()), out)
    return out


def install_lanes(n):
    import concurrent.futures
    import contextlib
    import threading
    import time

    import mlx.core as mx
    from omlx.patches.inkling2 import model as M

    lanes = [concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"inkling-lane-{i}")
             for i in range(n)]
    tls = threading.local()

    full = os.environ.get("INKLING_CONC_PLAIN", "0") != "1"   # 0/unset: gate before the forward + two-stage head
    side = os.environ.get("INKLING_CONC_SIDE", "1") == "1"
    side_streams = []
    handoff_async = os.environ.get("INKLING_CONC_ASYNC", "0") == "1"
    inject = [None]
    hooked = []
    gate_kept = {}

    def job(bg, model, inp, cache, cap, head):
        st = getattr(tls, "stream", None)
        if st is None:
            st = tls.stream = mx.new_stream(mx.gpu)
        with mx.stream(st):
            res = bg._call_backbone_captured(model, inp, cache, n_confirmed=1, capture_layer_ids=cap)
            logits, extra = res[0], None
            if head is not None:
                # the two-stage head as head2's wrapper computes it, without its per-cycle global:
                # the screen threshold goes back to the generation thread with the logits
                H, owner = head
                h = res[1]
                if int(h.shape[-2]) in H.ROWS_OK and H.supported(owner.lm_head, h):
                    y, _, thr = H.two_stage(owner, h, parts=True)
                    logits = M._logit_tail_compiled(y, owner._softcap, owner._vocab_bias)
                    extra = thr
                    H.STATS["two_stage"] += 1
                    H.STATS[int(h.shape[-2])] = H.STATS.get(int(h.shape[-2]), 0) + 1
            out = _cache_arrays(cache, _arrays([logits, extra, res[1], res[3]], []))
            if handoff_async:
                # scheduled, not waited for: the generation thread builds the first request's acceptance
                # and next draft while the forwards run (it may wait on a scheduled array of another
                # thread's stream, it may not evaluate an unscheduled one)
                mx.async_eval(out)
            else:
                mx.eval(out)
        return (logits, res[1], res[2], res[3]), extra

    def hook_once(bg, H):
        # after every kernel module is active: the two-stage head's per-cycle state (threshold, exact
        # logits) is made by the head call, which here happens before the cycle wrapper resets it
        if hooked:
            return
        hooked.append(1)
        orig_vs = bg._verify_stochastic

        def verify_stochastic(sampler, combined_lp, drafts, draft_accept_lps, **kw):
            if inject[0] is not None and H is not None:
                H._CYCLE["ts"], inject[0] = inject[0], None
            return orig_vs(sampler, combined_lp, drafts, draft_accept_lps, **kw)

        bg._verify_stochastic = verify_stochastic

    def together(batch, batch_state, host, indices, replacements):
        import sys

        from omlx.patches.mlx_lm_mtp import batch_generator as bg

        D, H = sys.modules.get("depthgate"), sys.modules.get("head2")
        hook_once(bg, H)
        t_in = time.perf_counter()
        if LANE_STATS.get("t_out"):
            LANE_STATS["gap"] = LANE_STATS.get("gap", 0.0) + (t_in - LANE_STATS["t_out"]) * 1000
        rows = [(i, bg._make_row_batch(batch, i, state=batch_state.states[batch.uids[i]])) for i in indices]
        states = [batch_state.states[batch.uids[i]] for i in indices]
        model = batch.model
        cap = bg._drafter_capture_ids(model)
        gate = full and D is not None and D._STATE.get("on") and D.K > 2
        drafter = bg._drafter_for(model)
        for (_, row), state in zip(rows, states):
            c = None
            if gate:
                # The depth gate's decision reads the drafter only, so it is taken before the forward
                # and the block is a plain (kept + 1)-row block: bit-identical to the block the gate
                # narrows after visit 2 (test_depthgate.py), minus its two wide visits.
                if not hasattr(state, "_ik_nogate"):
                    state._ik_nogate = bool(bg._is_greedy(row) or bg._proc_list(row) is not None)
                c = D._arm(bg, row, state, {})
            if c is None:
                # what the cycle itself does when it runs the verify: clip the block to the row's depth
                # (a 4-row block is not bit-identical to the 3-row block a single request would run)
                if drafter is not None and not (state.copy_drafts and int(state.drafts.shape[0]) > drafter.depth):
                    ORIG["clip"](state, state.controller.cur if state.controller is not None else state.depth)
                continue
            j = D.FORCE or D.kept_drafts(c["score"].tolist())
            gate_kept[j] = gate_kept.get(j, 0) + 1
            if j < D.K:
                ORIG["clip"](state, j)
        owner = model
        seen = set()
        while not hasattr(owner, "logits_from_hidden") and id(owner) not in seen:   # e.g. oMLX's VLMModelAdapter
            seen.add(id(owner))
            for attr in ("_language_model", "language_model", "_vlm_model", "model", "_model"):
                inner = getattr(owner, attr, None)
                if inner is not None and inner is not owner:
                    owner = inner
                    break
        inputs = [mx.concatenate([s.next_main, s.drafts])[None, :] for s in states]
        pre = list(inputs)
        for _, row in rows:
            _cache_arrays(row.prompt_cache, pre)
        mx.eval(pre)
        started = time.perf_counter()
        LANE_STATS["pre"] = LANE_STATS.get("pre", 0.0) + (started - t_in) * 1000
        heads2 = [None] * len(rows)
        if full and H is not None and getattr(M.Model.logits_from_hidden, "_ik_head2", False) \
                and float(owner._softcap or 0.0) > 0.0:
            vocab = int(owner.lm_head.weight.shape[0])
            heads2 = [(H, owner) if H._eligible(bg, row, vocab) else None for _, row in rows]
        futs = [lanes[j % n].submit(job, bg, model, inputs[j], rows[j][1].prompt_cache, cap, heads2[j])
                for j in range(len(rows))]
        results = [f.result() for f in futs]
        ms = (time.perf_counter() - started) * 1000
        LANE_STATS["groups"] += 1
        LANE_STATS["rows"] += len(rows)
        LANE_STATS["ms"] += ms
        g = LANE_STATS["groups"]
        if g % 200 == 0:
            log.warning("inkling-kernels: conc lanes: %d lane groups, %.2f requests per group; ms per group: before the forwards "
                        "(gate read, drafts) %.2f, forwards %.2f, heads + cycles %.2f, between groups %.2f; gate kept %s",
                        g, LANE_STATS["rows"] / g, LANE_STATS.get("pre", 0) / g, LANE_STATS["ms"] / g,
                        LANE_STATS.get("post", 0) / g, LANE_STATS.get("gap", 0) / g, dict(sorted(gate_kept.items())))
        # Each request's head, acceptance and next draft go to a stream of its own on this thread, so
        # one request's drafter does not queue behind another's on one Metal command queue.
        if side and len(side_streams) < len(rows):
            side_streams.extend(mx.new_stream(mx.gpu) for _ in range(len(rows) - len(side_streams)))
        heads = []
        for pos, ((index, row), state, (res, thr)) in enumerate(zip(rows, states, results)):
            logits, hidden, gdn, captured = res
            ts = None
            if thr is not None:
                # the exact head's logits for the same rows, lazy, built on this thread inside an armed
                # verify scope as head2 builds them: evaluated only if the cycle is redrawn
                exact = bool(bg._exact_verify_host(model) is not None)
                bg._set_verify_qmm_armed(not exact, row_exact=bg._row_exact_verify(model))
                try:
                    lazy = M._logit_tail_compiled(owner.lm_head(hidden), owner._softcap, owner._vocab_bias)
                finally:
                    bg._set_verify_qmm_armed(False)
                ts = (logits, thr, lazy, float(owner._softcap))
            heads.append((logits, ts))
        for pos, ((index, row), state, (res, _thr)) in enumerate(zip(rows, states, results)):
            bg._set_singleton_mrope_delta(row)
            _, hidden, gdn, captured = res
            logits, inject[0] = heads[pos]
            try:
                with (mx.stream(side_streams[pos]) if side else contextlib.nullcontext()):
                    bg._run_verify_cycle_chain(row, state, verify_result=(logits, hidden, gdn, captured),
                                               verify_ms=ms / len(rows))
            finally:
                inject[0] = None
            replacements[index] = row.prompt_cache
            batch._token_context[index] = row._token_context[0]
        LANE_STATS["t_out"] = time.perf_counter()
        LANE_STATS["post"] = LANE_STATS.get("post", 0.0) + (LANE_STATS["t_out"] - started) * 1000 - ms
        return True

    M.Model.mtp_shared_verify_rows = lambda self: 64
    M.Model.mtp_verify_rows_ok = lambda self, row_caches, width: len(row_caches) > 1
    M.Model.mtp_verify_rows = lambda self, inputs, row_caches: (_ for _ in ()).throw(
        RuntimeError("inkling-kernels: conc lanes replaces fused_batch._verify_rows_together"))
    from omlx.patches.mlx_lm_mtp import fused_batch as fb

    fb._verify_rows_together = together
    log.warning("inkling-kernels: conc lanes: %d verify lanes", n)


# ---------------------------------------------------------------------------------------------
# INKLING_CONC=cycles:N[:K]: whole-cycle lanes. In a scheduler step with 2+ requests, each
# request runs its own single-request cycles, unchanged, on a worker thread pinned to it (its own MLX
# stream, its own copy of the drafter's module tree and cohort, its own shortlist and random key), up to
# K cycles in a row, then the engine thread emits the tokens as before. Lanes drift apart inside a step,
# so one request's acceptance, rollback and drafting run while another's verify is on the GPU.
#
# MLX 0.32.5: an array that is built but not yet scheduled can only be evaluated on the thread that
# built it; scheduled or evaluated arrays can be read from any thread. So every handoff schedules what
# the other side may touch: the engine thread before a step (the request's state, cache, drafter row),
# the lane after its cycles (the same, plus its cohort). Between in-lane cycles the row carries its own
# token list, token count and stop matcher, advanced as emission would, so the cycle's clamps (token
# limit, stop sequences, commit alignment) see what they would see between sequential cycles.
# ---------------------------------------------------------------------------------------------
CYC_STATS = {"rounds": 0, "rows": 0, "cycles": 0, "ms": 0.0, "fallback": 0, "lane_ms": 0.0}
CYCLES = {}


def install_cycles(n, k):
    import concurrent.futures
    import copy
    import sys
    import threading
    import time
    from collections import defaultdict, deque

    import mlx.core as mx
    import mlx.nn as nn
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import fused_batch as fb
    from omlx.speculative.dflash import drafter as DR

    TLS = threading.local()
    try:    # joinfast.py ('cycle'): while a request is arriving a step ends after the cycle it is in
        import joinfast as _jf
        JOIN = _jf.arriving if "cycle" in _jf.ON else None
    except ImportError:
        JOIN = None

    def init_lane(i):
        TLS.lane = i
        TLS.stream = mx.new_stream(mx.gpu)
        TLS.key = mx.random.key(int.from_bytes(os.urandom(4), "little"))
        ds = sys.modules.get("draftshort")
        if ds is not None:
            ds._TS.lane = True

    pools = [concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"inkling-cycles-{i}",
                                                   initializer=init_lane, initargs=(i,)) for i in range(n)]

    # MLX's default random key is one global, split lazily: two threads drawing from it would build on
    # each other's unscheduled keys. Lane threads draw from their own key (oMLX's dense fallbacks and
    # plain draft selection use mx.random; the fused draft sampler and acceptance kernels seed on the host).
    def lane_key():
        TLS.key, sub = mx.random.split(TLS.key)
        return sub

    for name in ("categorical", "uniform", "normal", "gumbel", "bernoulli", "randint", "truncated_normal",
                 "permutation", "multivariate_normal", "laplace"):
        f = getattr(mx.random, name, None)
        if f is None or getattr(f, "_ik_lane", False):
            continue

        def wrapped(*a, _f=f, **kw):
            if kw.get("key") is None and getattr(TLS, "lane", None) is not None:
                kw["key"] = lane_key()
            return _f(*a, **kw)

        wrapped._ik_lane = True
        setattr(mx.random, name, wrapped)
    orig_seed = mx.random.seed

    def seed(s):
        if getattr(TLS, "lane", None) is not None:
            TLS.key = mx.random.key(int(s))
            return None
        return orig_seed(s)

    mx.random.seed = seed

    # --- drafter clones: one per lane, sharing weights, rows and request contexts ---------------------
    CLONES = []

    def clone_tree(x, memo):
        got = memo.get(id(x))
        if got is not None:
            return got
        if isinstance(x, nn.Module):
            c = copy.copy(x)
            memo[id(x)] = c
            for key, v in list(x.items()):
                if isinstance(v, (nn.Module, list, tuple)):
                    dict.__setitem__(c, key, clone_tree(v, memo))
            return c
        if isinstance(x, list):
            out = []
            memo[id(x)] = out
            out.extend(clone_tree(v, memo) if isinstance(v, (nn.Module, list, tuple)) else v for v in x)
            return out
        if isinstance(x, tuple):
            out = tuple(clone_tree(v, memo) if isinstance(v, (nn.Module, list, tuple)) else v for v in x)
            memo[id(x)] = out
            return out
        return x

    def clone_drafter(d):
        c = copy.copy(d)
        memo = {}
        c.model = clone_tree(d.model, memo)
        c._cohort = None
        c._predraft = None
        c.scope_uids = None
        trunks = d.__dict__.get("_ik_trunks")
        if trunks is not None:          # draftw's long-context trunk swap sets layers on the (cloned) model
            c._ik_trunks = tuple(tuple(clone_tree(x, memo) if isinstance(x, (nn.Module, list, tuple)) else x
                                       for x in t) for t in trunks)
        c._ik_base = d
        c._ik_lane = TLS.lane
        CLONES.append(c)
        log.warning("inkling-kernels: conc cycles: drafter clone for lane %d", TLS.lane)
        return c

    orig_for = bg._drafter_for

    def drafter_for(model):
        d = orig_for(model)
        if d is None or getattr(TLS, "lane", None) is None:
            return d
        mine = TLS.__dict__.setdefault("drafters", {})
        c = mine.get(id(d))
        if c is None or c._ik_base is not d:
            c = mine[id(d)] = clone_drafter(d)
        return c

    bg._drafter_for = drafter_for

    # --- scheduling what crosses threads ------------------------------------------------------------
    def collect(x, out, depth, seen):
        if x is None or depth < 0 or isinstance(x, (str, bytes, int, float, bool, type)):
            return
        if isinstance(x, mx.array):
            out.append(x)
            return
        i = id(x)
        if i in seen or isinstance(x, (nn.Module, DR.DFlashDrafter)):
            return
        seen.add(i)
        if isinstance(x, (list, tuple, deque)):
            if isinstance(x, list) and len(x) > 16 and isinstance(x[0], int):      # token id lists
                return
            for v in x:
                collect(v, out, depth - 1, seen)
        elif isinstance(x, dict):
            for v in x.values():
                collect(v, out, depth - 1, seen)
        elif hasattr(x, "__dict__") and not callable(x):
            for v in vars(x).values():
                collect(v, out, depth - 1, seen)

    def row_arrays(d, uid, out):
        r = d._rows.get(uid)
        if r is not None:
            _arrays([r.pending, r.keys, r.values, r.pos, r.restored, r.history], out)
        mk = getattr(d.model, "markov_head", None)
        f = getattr(mk, "_f_rnn", None) if mk is not None else None
        if isinstance(f, dict) and uid in f:
            out.append(f[uid])
        return out

    def sched(out):
        out = [a for a in out if a is not None]
        if out:
            mx.async_eval(out)

    STATE_FIELDS = ("queue", "mtp_cache", "next_main", "draft_tok", "draft_lp", "draft_accept_lp", "drafts",
                    "draft_lps", "draft_accept_lps")

    def request_arrays(row, state, d, out):
        seen = set()
        for f in STATE_FIELDS:
            collect(getattr(state, f, None), out, 3, seen)
        for v in vars(state).values():
            if isinstance(v, mx.array):
                out.append(v)
        _cache_arrays(row.prompt_cache, out)
        if d is not None:
            row_arrays(d, state.uid, out)
        return out

    def detach_host(d):
        """Write a drafter's cohort back to its rows on the engine thread and schedule the rows."""
        coh = d._cohort
        if coh is None:
            return
        d._detach_cohort()
        out = []
        for uid in coh.uids:
            row_arrays(d, uid, out)
        sched(out)

    def holders(base):
        return [base] + [c for c in CLONES if c._ik_base is base]

    def detach_all():
        """Before oMLX's batched MTP takes the batch: every lane clone's cohort back to its rows."""
        for c in list(CLONES):
            if c._cohort is not None:
                detach_host(c)

    CYCLES["detach_all"] = detach_all

    # cycles the engine thread runs itself (a lone request, a fallback step) see rows a lane may hold
    orig_rvc = bg._run_verify_cycle

    def run_verify_cycle(gen_batch, state):
        if getattr(TLS, "lane", None) is None and CLONES:
            base = orig_for(gen_batch.model)
            if base is not None:
                for c in holders(base)[1:]:
                    if c._cohort is not None and state.uid in c._cohort.uids:
                        detach_host(c)
        return orig_rvc(gen_batch, state)

    bg._run_verify_cycle = run_verify_cycle

    orig_release, orig_reset = DR.DFlashDrafter.release, DR.DFlashDrafter.reset_rows

    def release(self, uids):
        uids = list(uids)
        if "_ik_base" not in self.__dict__:
            gone = set(uids)
            for c in list(CLONES):
                if c._ik_base is self and c._cohort is not None and gone & set(c._cohort.uids):
                    detach_host(c)
        return orig_release(self, uids)

    def reset_rows(self):
        if "_ik_base" not in self.__dict__:      # a new generator numbers rows from 0 again
            for c in CLONES:
                if c._ik_base is self:
                    c._cohort, c._predraft = None, None
            LANE_OF.clear()
        return orig_reset(self)

    DR.DFlashDrafter.release = release
    DR.DFlashDrafter.reset_rows = reset_rows

    # --- the lane job ------------------------------------------------------------------------------
    def job(items):
        t0 = time.perf_counter()
        ncyc = 0
        with mx.stream(TLS.stream):
            live = list(items)
            step = 0
            while live:
                for it in list(live):
                    row, state = it["row"], it["state"]
                    bg._set_singleton_mrope_delta(row)
                    bg._run_verify_cycle(row, state)
                    ncyc += 1
                    new = list(state.queue)
                    state.queue.clear()
                    it["out"].extend(new)
                    # what emission does between two sequential cycles, on the row's own copies
                    stop = False
                    for tok, _lp, _src in new:
                        row.tokens[0].append(int(tok))
                        row._num_tokens[0] += 1
                        if row._matchers[0].advance(int(tok)) or row._num_tokens[0] >= row.max_tokens[0]:
                            stop = True
                            break
                    if (stop or step + 1 >= it["k"] or not state.chain or state.next_main is None
                            or state.drafts is None or getattr(state, "boundary_emit_pending", False)):
                        live.remove(it)
                    elif JOIN is not None and JOIN():   # a request is arriving: the step ends after this cycle
                        CYC_STATS["join_cut"] = CYC_STATS.get("join_cut", 0) + 1
                        live.remove(it)
                step += 1
            d = bg._drafter_for(items[0]["row"].model)
            out = []
            for it in items:
                it["state"].queue.extend(it["out"])
                request_arrays(it["row"], it["state"], d, out)
            if d is not None and d._cohort is not None:
                _arrays([d._cohort.keys, d._cohort.values, d._cohort.pos], out)
            sched(out)
        return ncyc, (time.perf_counter() - t0) * 1000

    # --- shared rounds (INKLING_CONC_SHARED=N, 0 = off) -----------------------------------------
    # In a step with N+ requests whose next blocks can be given one width, those requests' verifies run
    # as ONE forward on the engine thread (sharedfwd.verify, each request on its own private cache), then
    # each request's acceptance, rollback and next draft run in its own lane, in parallel, through oMLX's
    # _run_verify_cycle_chain(verify_result=...) (what lanes did per request). The width: the depth
    # gate is decided before the forward (as lanes:2 does) and the group verifies the widest block any
    # member's gate asks for (a member verifying more drafts than its gate asked for is the ungated
    # cycle). Copy cycles and requests with too few drafts keep their own lane cycles beside it. The LM
    # head is the exact head (no two-stage head: its certificate is per cycle).
    SHARED_MIN = int(os.environ.get("INKLING_CONC_SHARED", "0"))
    # group width: "max" (the widest block a member's gate asks for), "min" (the narrowest), "mode" (the most
    # asked for, ties to the wider), or a number: at most that many rows per request
    SHARED_W = os.environ.get("INKLING_CONC_SHARED_W", "own")   # own: each request its own width (ragged)
    SHARED_ROWS = int(os.environ.get("INKLING_CONC_SHARED_ROWS", "16"))   # rows per shared forward at most
    SH_STATS = {"rounds": 0, "rows": 0, "ms": 0.0, "post_ms": 0.0, "pre_ms": 0.0, "widths": defaultdict(int),
                "members": 0, "skipped": 0, "h2": 0, "h2_injected": 0}

    def desired_width(row, state, model):
        """(width the request's next cycle would verify, drafts available + 1), or None: not shareable."""
        D = sys.modules.get("depthgate")
        drafter = orig_for(model)
        if drafter is None or state.drafts is None or state.next_main is None:
            return None
        n_d = int(state.drafts.shape[0])
        if state.copy_drafts and n_d > drafter.depth:
            return None
        if bg._proc_list(row) is not None:
            return None
        c = None
        if D is not None and D._STATE.get("on") and D.K > 2:
            if not hasattr(state, "_ik_nogate"):
                state._ik_nogate = bool(bg._is_greedy(row) or bg._proc_list(row) is not None)
            c = D._arm(bg, row, state, {})
        if c is None:
            cur = state.controller.cur if state.controller is not None else state.depth
            return min(n_d, int(cur)) + 1, n_d + 1
        j = D.FORCE or D.kept_drafts(c["score"].tolist())
        return int(j) + 1, n_d + 1

    def pick(items, model, minimum=None):
        """The members of a shared round and their width (members verify width - 1 drafts), or ([], 0).
        SHARED_W "own": each member verifies its own width (2-4 rows: wider blocks split their full-attention
        projection 4 + 1 when alone, which the shared forward would not reproduce); width returned 0."""
        cand = []
        for it in items:
            w = desired_width(it["row"], it["state"], model)
            if w is not None:
                cand.append((it, w[0], w[1]))
        if SHARED_W == "own":
            cand = [c for c in cand if 2 <= c[1] <= 4]
            cand.sort(key=lambda c: c[1])
            while cand and sum(c[1] for c in cand) > SHARED_ROWS:
                cand.pop()                            # the widest go to their own lane cycles
            if len(cand) < (SHARED_MIN if minimum is None else minimum):
                return [], 0
            for it, w, _ in cand:
                if int(it["state"].drafts.shape[0]) > w - 1:
                    ORIG["clip"](it["state"], w - 1)
            return [c[0] for c in cand], 0
        width = 0
        members = []
        if len(cand) < SHARED_MIN:
            return [], 0
        want = [c[1] for c in cand]
        if SHARED_W == "min":
            target = min(want)
        elif SHARED_W == "mode":
            target = max(set(want), key=lambda x: (want.count(x), x))
        elif SHARED_W.isdigit():
            target = min(max(want), int(SHARED_W))
        else:
            target = max(want)
        for w in sorted({c[1] for c in cand if c[1] <= target} | {target}, reverse=True):
            m = [c[0] for c in cand if c[2] >= w]
            if len(m) >= SHARED_MIN:
                width, members = w, m
                break
        for it in members:
            if int(it["state"].drafts.shape[0]) > width - 1:
                ORIG["clip"](it["state"], width - 1)
        return members, width

    SH_PROF = {"chain": 0.0, "sched": 0.0, "n": 0}

    # The two-stage head's certificate for a shared round's request: K-cert reads head2's per-thread cycle
    # state, which the cycle wrapper resets when the request's cycle starts in its lane; the lane hands it
    # (two-stage logits, thresholds, lazy exact logits) over at the cycle's acceptance (as lanes:2 does).
    def hook_inject():
        if getattr(bg._verify_stochastic, "_ik_shared_inject", False):
            return
        orig_vs = bg._verify_stochastic

        def verify_stochastic(sampler, combined_lp, drafts, draft_accept_lps, **kw):
            inj = getattr(TLS, "inject", None)
            if inj is not None:
                H = sys.modules.get("head2")
                if H is not None:
                    H._CYCLE["ts"] = inj
                    SH_STATS["h2_injected"] += 1
                TLS.inject = None
            return orig_vs(sampler, combined_lp, drafts, draft_accept_lps, **kw)

        verify_stochastic._ik_shared_inject = True
        bg._verify_stochastic = verify_stochastic

    def post_job(it, res, ms, head=None):
        """One request's cycle after its shared verify, in its lane: acceptance, rollback, next draft.
        head: (owner, thresholds) when its logits are the two-stage head's."""
        t0 = time.perf_counter()
        with mx.stream(TLS.stream):
            row, state = it["row"], it["state"]
            bg._set_singleton_mrope_delta(row)
            TLS.inject = None
            if head is not None:
                from omlx.patches.inkling2 import model as M
                owner, thr = head
                # the exact head's logits for these rows, lazy (evaluated only on a redraw), built here in an
                # armed verify scope as head2 builds them
                bg._set_verify_qmm_armed(True, row_exact=bg._row_exact_verify(row.model))
                try:
                    lazy = M._logit_tail_compiled(owner.lm_head(res[1]), owner._softcap, owner._vocab_bias)
                finally:
                    bg._set_verify_qmm_armed(False)
                TLS.inject = (res[0], thr, lazy, float(owner._softcap))
                SH_STATS["h2"] += 1
            try:
                bg._run_verify_cycle_chain(row, state, verify_result=res, verify_ms=ms)
            finally:
                TLS.inject = None
            t_chain = time.perf_counter()
            new = list(state.queue)
            state.queue.clear()
            it["out"].extend(new)
            stop = False
            for tok, _lp, _src in new:
                row.tokens[0].append(int(tok))
                row._num_tokens[0] += 1
                if row._matchers[0].advance(int(tok)) or row._num_tokens[0] >= row.max_tokens[0]:
                    stop = True
                    break
            it["live"] = not (stop or not state.chain or state.next_main is None or state.drafts is None
                              or getattr(state, "boundary_emit_pending", False))
        t_end = time.perf_counter()
        SH_PROF["chain"] += (t_chain - t0) * 1000
        SH_PROF["sched"] += (t_end - t_chain) * 1000
        SH_PROF["n"] += 1
        return (t_end - t0) * 1000

    SHARED_HEAD2 = os.environ.get("INKLING_CONC_SHARED_HEAD2", "1") == "1"

    def shared_head(model, live, res, h_all, seg):
        """LM head for a shared round: the two-stage head's screen over all rows once, K-res per request
        (requests head2 serves: sampled, top-p only); the exact head for the others. Returns the results with
        logits filled in, and per request (owner, thresholds) or None."""
        from omlx.patches.inkling2 import model as M
        import sharedfwd
        H = sys.modules.get("head2")
        owner = sharedfwd.owner_of(model)
        vocab = int(owner.lm_head.weight.shape[0])
        ok = (H is not None and getattr(M.Model.logits_from_hidden, "_ik_head2", False)
              and float(owner._softcap or 0.0) > 0.0 and H.supported(owner.lm_head, h_all))
        elig = [bool(ok and H._eligible(bg, it["row"], vocab)) for it in live]
        heads = [None] * len(live)
        z = None
        if any(elig):
            y, _, thr = H.two_stage(owner, h_all, parts=True, segs=seg)
            z = M._logit_tail_compiled(y, owner._softcap, owner._vocab_bias)
            H.STATS["two_stage"] += sum(elig)
        out = []
        for b, ((r0, w), r) in enumerate(zip(seg, res)):
            if elig[b]:
                logits = z[:, r0:r0 + w]
                heads[b] = (owner, thr[r0:r0 + w])
            else:
                bg._set_verify_qmm_armed(True, row_exact=bg._row_exact_verify(model))
                try:
                    logits = owner.logits_from_hidden(r[1])
                finally:
                    bg._set_verify_qmm_armed(False)
            out.append((logits, r[1], r[2], r[3]))
        return out, heads

    SHARED_GROUPS = int(os.environ.get("INKLING_CONC_SHARED_GROUPS", "4"))   # shared groups per step at most

    def plan_groups(by_lane, model):
        """Shared groups for this step, each made of whole lanes (a lane's drafter clone then serves members
        only, or non-members only): every request of the lane shareable (width 2-4), at most SHARED_ROWS rows
        and at least SHARED_MIN requests per group, at most SHARED_GROUPS groups. Members' drafts are clipped
        to their widths. Returns [[item, ...], ...]."""
        units = []
        for j, its in by_lane.items():
            ws = [desired_width(it["row"], it["state"], model) for it in its]
            if any(w is None or not 2 <= w[0] <= 4 for w in ws):
                continue
            units.append((sum(w[0] for w in ws), j, its, [w[0] for w in ws]))
        units.sort(key=lambda u: u[0])
        groups, cur, rows = [], [], 0
        for u in units:
            if cur and rows + u[0] > SHARED_ROWS:
                groups.append(cur)
                cur, rows = [], 0
            if u[0] <= SHARED_ROWS:
                cur.append(u)
                rows += u[0]
        if cur:
            groups.append(cur)
        out = []
        for g in groups:
            items = [(it, w) for u in g for it, w in zip(u[2], u[3])]
            if len(items) >= SHARED_MIN and len(out) < SHARED_GROUPS:
                for it, w in items:
                    if int(it["state"].drafts.shape[0]) > w - 1:
                        ORIG["clip"](it["state"], w - 1)
                out.append([it for it, _ in items])
        return out

    def shared_forward(live, model, cap):
        """One shared round's forward for `live`: (results, heads, forward ms, before ms), outputs evaluated."""
        import sharedfwd
        t0 = time.perf_counter()
        states = [it["state"] for it in live]
        inputs = [mx.concatenate([st.next_main, st.drafts]) for st in states]
        for x in inputs:
            SH_STATS["widths"][int(x.shape[0])] += 1
        # everything the lanes will read, made or clipped on this thread (the clips, the gate's scores), is
        # evaluated before they run: a lane may not evaluate this thread's unscheduled arrays
        pre = list(inputs)
        base = orig_for(model)
        for it in live:
            request_arrays(it["row"], it["state"], base, pre)
        mx.eval(pre)
        t1 = time.perf_counter()
        heads = [None] * len(live)
        if SHARED_HEAD2:
            res, h_all, seg = sharedfwd.verify(model, inputs, [it["row"].prompt_cache for it in live], cap,
                                               head=False)
            res, heads = shared_head(model, live, res, h_all, seg)
        else:
            res = sharedfwd.verify(model, inputs, [it["row"].prompt_cache for it in live], cap)
        out = []
        for it, r, hd in zip(live, res, heads):
            _arrays(list(r), out)
            if hd is not None:
                out.append(hd[1])
            _cache_arrays(it["row"].prompt_cache, out)
        mx.eval(out)
        t2 = time.perf_counter()
        return res, heads, (t2 - t1) * 1000, (t1 - t0) * 1000

    def log_shared():
        r = SH_STATS["rounds"]
        if r % 500 == 0 or r in (1, 100):
            log.warning("inkling-kernels: conc shared: %d rounds, %.2f requests per round, request widths %s; ms per "
                        "round: before %.2f, shared forward %.2f, waiting for cycles after %.2f; members %d, skipped %d, "
                        "groups per step %.2f", r, SH_STATS["rows"] / r, dict(sorted(SH_STATS["widths"].items())),
                        SH_STATS["pre_ms"] / r, SH_STATS["ms"] / r, SH_STATS["post_ms"] / r, SH_STATS["members"],
                        SH_STATS["skipped"], SH_STATS.get("groups", 0) / max(SH_STATS.get("steps", 1), 1))
            n_ = max(SH_PROF["n"], 1)
            log.warning("inkling-kernels: conc shared: per request cycle after the forward: chain %.2f ms, "
                        "emission + scheduling %.2f ms (wall, in its lane); two-stage head on %d request-cycles, "
                        "certificate handed over in %d", SH_PROF["chain"] / n_, SH_PROF["sched"] / n_,
                        SH_STATS["h2"], SH_STATS["h2_injected"])

    def post_lane(batch):
        """A lane's share of a shared round: each request's cycle after the forward, then (as job() does) every
        array the engine thread may touch next is scheduled, after the last request: a later request's draft
        can switch the lane clone's cohort and rewrite an earlier request's drafter rows."""
        with mx.stream(TLS.stream):
            d = bg._drafter_for(batch[0][0]["row"].model)
            before = tuple(d._cohort.uids) if d is not None and d._cohort is not None else ()
            for it, r, ms, hd in batch:
                post_job(it, r, ms, hd)
            out = []
            for it, *_ in batch:
                request_arrays(it["row"], it["state"], d, out)
            mine = {it["state"].uid for it, *_ in batch}
            for uid in before:               # a request that left the group: its rows were rewritten at the switch
                if uid not in mine and d is not None:
                    row_arrays(d, uid, out)
                _arrays([list(x) if isinstance(x, tuple) else x for x in it["out"]], out)   # emitted tokens' logprobs
            if d is not None and d._cohort is not None:
                _arrays([d._cohort.keys, d._cohort.values, d._cohort.pos], out)
            sched(out)

    def shared_rounds(groups, model, k):
        """Up to k shared rounds per group. Groups take turns: while one group's forward runs on the GPU, the
        previous group's acceptance, rollback and next draft run in its lanes (whole-lane groups, so the two
        never share a lane or a drafter clone)."""
        hook_inject()
        cap = bg._drafter_capture_ids(model)
        live = [list(g) for g in groups]
        pend = [None] * len(groups)
        try:
            for rnd in range(k):
                if rnd and JOIN is not None and JOIN():   # a request is arriving: no further round this step
                    CYC_STATS["join_cut"] = CYC_STATS.get("join_cut", 0) + 1
                    break
                for g in range(len(groups)):
                    if pend[g] is not None:
                        tw = time.perf_counter()
                        concurrent.futures.wait(pend[g])
                        for f in pend[g]:
                            f.result()
                        pend[g] = None
                        SH_STATS["post_ms"] += (time.perf_counter() - tw) * 1000
                        live[g] = [it for it in live[g] if it["live"]]
                        if live[g]:
                            live[g], _ = pick(live[g], model, minimum=2)
                    if not live[g]:
                        continue
                    res, heads, ms, pre_ms = shared_forward(live[g], model, cap)
                    by_lane = defaultdict(list)
                    for it, r, hd in zip(live[g], res, heads):
                        by_lane[LANE_OF.get(it["row"].uids[0], 0)].append((it, r, ms / len(live[g]), hd))
                    pend[g] = [pools[j].submit(post_lane, b) for j, b in by_lane.items()]
                    SH_STATS["rounds"] += 1
                    SH_STATS["rows"] += len(live[g])
                    SH_STATS["pre_ms"] += pre_ms
                    SH_STATS["ms"] += ms
                    log_shared()
        finally:
            for p in pend:
                if p is not None:
                    tw = time.perf_counter()
                    concurrent.futures.wait(p)
                    SH_STATS["post_ms"] += (time.perf_counter() - tw) * 1000
            for p in pend:
                if p is not None:
                    for f in p:
                        f.result()

    LANE_OF = {}

    def run(batch, batch_state):
        uids = list(batch.uids)
        if len(uids) < 2:
            return False
        model = batch.model
        if getattr(model, "_uses_mrope", False) and getattr(model, "_uid_rope_deltas", None):
            return False
        states = [batch_state.states.get(u) for u in uids]
        # a row that joined directly has its first tokens queued and no cycle to run this step (SITOUT, joindirect)
        wait = [bool(SITOUT[0] and s is not None and s.chain and s.queue) for s in states]
        if all(wait) or not all(w or (s is not None and s.chain and not s.queue and s.next_main is not None
                                      and s.drafts is not None) for s, w in zip(states, wait)):
            CYC_STATS["fallback"] += 1
            return False
        if any(wait):
            CYC_STATS["sat_out"] = CYC_STATS.get("sat_out", 0) + sum(wait)
        t_in = time.perf_counter()
        flush = getattr(fb.batched_head, "flush", None)
        if flush is not None:
            flush(batch_state)
        for u in [u for u in LANE_OF if u not in uids]:
            del LANE_OF[u]
        load = [0] * n
        for u in uids:
            if u in LANE_OF:
                load[LANE_OF[u]] += 1
        for u in uids:
            if u not in LANE_OF:
                j = min(range(n), key=lambda i: load[i])
                LANE_OF[u] = j
                load[j] += 1
        base = orig_for(model)
        if base is not None:
            for d in holders(base):
                coh = d._cohort
                if coh is None:
                    continue
                mine = d.__dict__.get("_ik_lane")
                if any(u in LANE_OF and LANE_OF[u] != mine for u in coh.uids):
                    detach_host(d)
        groups = defaultdict(list)
        out = []
        for i, (u, s) in enumerate(zip(uids, states)):
            if wait[i]:
                continue
            row = bg._make_row_batch(batch, i, state=s)
            row.tokens = [list(batch.tokens[i])]
            row._matchers = [copy.copy(batch._matchers[i])]
            request_arrays(row, s, base, out)
            # one cycle while a row that joined waits with its first tokens: they go out at the end of this step
            groups[LANE_OF[u]].append({"index": i, "row": row, "state": s, "out": [],
                                       "k": 1 if bg._proc_list(row) is not None or any(wait) else k})
        try:
            sched(out)
        except RuntimeError:
            if SHARED_MIN:          # diagnose which of a request's arrays was left unscheduled by a lane
                for items in groups.values():
                    for it in items:
                        st = it["state"]
                        parts = {f: [] for f in STATE_FIELDS}
                        for f in STATE_FIELDS:
                            collect(getattr(st, f, None), parts[f], 3, set())
                        parts["vars"] = [v for v in vars(st).values() if isinstance(v, mx.array)]
                        parts["cache"] = _cache_arrays(it["row"].prompt_cache, [])
                        parts["drafter_row"] = row_arrays(base, st.uid, []) if base is not None else []
                        bad = []
                        for name, arrs in parts.items():
                            for a in arrs:
                                try:
                                    mx.async_eval([a])
                                except RuntimeError:
                                    bad.append(name)
                                    break
                        if bad:
                            fields = []
                            r_ = base._rows.get(st.uid) if base is not None else None
                            if r_ is not None:
                                for fn in ("pending", "keys", "values", "pos", "restored", "history"):
                                    try:
                                        mx.async_eval(_arrays([getattr(r_, fn, None)], []))
                                    except RuntimeError:
                                        fields.append(fn)
                            mk = getattr(base.model, "markov_head", None) if base is not None else None
                            f_ = getattr(mk, "_f_rnn", None) if mk is not None else None
                            if isinstance(f_, dict) and st.uid in f_:
                                try:
                                    mx.async_eval([f_[st.uid]])
                                except RuntimeError:
                                    fields.append("markov _f_rnn")
                            log.warning("inkling-kernels: conc shared DEBUG: uid %s lane %s member-last-step %s: "
                                        "unscheduled in %s, row fields %s; clone rows shared %s",
                                        st.uid, LANE_OF.get(st.uid), st.uid in SH_STATS.get("last_members", ()), bad,
                                        fields, [c._rows is base._rows for c in CLONES])
            raise
        started = time.perf_counter()
        shared, members = [], []
        if SHARED_MIN and len(uids) >= SHARED_MIN:
            shared = plan_groups(groups, model)
            members = [it for g in shared for it in g]
            SH_STATS["steps"] = SH_STATS.get("steps", 0) + 1
            SH_STATS["groups"] = SH_STATS.get("groups", 0) + len(shared)
            SH_STATS["last_members"] = {it["state"].uid for it in members}
            if members:
                SH_STATS["members"] += len(members)
                ids = {id(it) for it in members}
                for j in list(groups):
                    groups[j] = [it for it in groups[j] if id(it) not in ids]
                    if not groups[j]:
                        del groups[j]
            else:
                SH_STATS["skipped"] += 1
        futs = [pools[j].submit(job, items) for j, items in groups.items()]
        if members:
            shared_rounds(shared, model, 1 if any(wait) else k)
            for it in members:
                it["state"].queue.extend(it["out"])
                groups.setdefault(-1, []).append(it)
        concurrent.futures.wait(futs)
        results = [f.result() for f in futs]               # a lane's exception surfaces here
        if members:
            results.append((sum(1 for _ in members), 0.0))
        ms = (time.perf_counter() - started) * 1000
        replacements = {}
        for items in groups.values():
            for it in items:
                replacements[it["index"]] = it["row"].prompt_cache
                batch._token_context[it["index"]] = it["row"]._token_context[0]
        bg._replace_cache_rows(batch, replacements)
        CYC_STATS["rounds"] += 1
        CYC_STATS["rows"] += len(uids)
        CYC_STATS["cycles"] += sum(r[0] for r in results)
        CYC_STATS["ms"] += ms
        CYC_STATS["lane_ms"] += sum(r[1] for r in results)
        CYC_STATS["host"] = CYC_STATS.get("host", 0.0) + (started - t_in) * 1000 + (time.perf_counter() - started) * 1000 - ms
        r = CYC_STATS["rounds"]
        if r % 500 == 0:
            log.warning("inkling-kernels: conc cycles: %d steps, %.2f requests and %.2f cycles per step; ms per step: "
                        "lanes %.2f (busy %.2f summed), engine-side %.2f; fallback steps %d%s",
                        r, CYC_STATS["rows"] / r, CYC_STATS["cycles"] / r, CYC_STATS["ms"] / r,
                        CYC_STATS["lane_ms"] / r, CYC_STATS["host"] / r, CYC_STATS["fallback"],
                        f"; ended early for an arriving request {CYC_STATS['join_cut']}" if "join_cut" in CYC_STATS else "")
        return True

    CYCLES["run"] = run
    log.warning("inkling-kernels: conc cycles: %d lanes, up to %d cycles per step%s", n, k,
                f"; shared forward for {SHARED_MIN}+ requests of one width" if SHARED_MIN else "")
