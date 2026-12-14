"""Several requests' prefill chunks in one forward (INKLING_PACK_PREFILL=1; default off).

oMLX can prefill the chunks of several waiting requests in one forward ("packed prefill", omlx/prefill/packed.py):
the layers that work token by token see one sequence that holds every request's chunk, and the steps that carry a
request's own state run once per request. oMLX registers some model families for it; Inkling 2 is not among them in
the release this repository runs on. (An oMLX pull request that adds it inside the model was open when this was
written; where oMLX has it, this module does nothing.) The gain is in short prompts that arrive together: a
forward reads every expert's weights once per layer visit however few tokens it holds, about 40 ms of a 470-token
forward's 95, and requests that share a forward pay that once.

What this module adds, without copying oMLX's layer code: a packed forward runs oMLX's own `Inkling2Layer.__call__`
once per visit over the packed sequence, and for the length of that forward the steps that carry state or pick
their kernel by the row count are switched to run per request, each on its own cache and state and with exactly
the arguments its chunk gets alone:

- the attention projections with their convolutions (`Inkling2Attention.project`), the attention (`attend`), its
  output projection (`output`) and the position scaling (`log_tau`);
- the router (`Inkling2MoE.route`), the convolution after the experts (`kernels.moe_short_conv`) and the one after
  the attention (`kernels.short_conv`);
- the FP32 row matmuls of the loop messages (`_row_matmul`).

Shared by all requests: the embedding, the residual mixes over the block list, the norms, the loop-message
kernels, the readout, and the routed experts for every request whose routes alone already go through oMLX's
sorted gather (from 64 tokens; from 129 with this repository's split-K expert kernel loaded, which takes smaller
blocks). The other requests' experts run per request. The per-request steps take whatever kernel a chunk takes
alone, this repository's included, so a row of a packed forward leaves the cache its chunk leaves alone:
tests/test_packfill.py compares every cache array, bit for bit.

The scheduler side is oMLX's own (which requests share a forward, the fallback when one fails); `activate()` adds
this model to it, lets it run with a block drafter attached by capturing the drafter's layers per request, and
keeps out the chunks that gain nothing: those too short to share the experts, long ones (two requests of 1,024
tokens are 4% slower together than one after the other; of 520 and below, 17-32% faster), and parts of a request
(while decodes wait oMLX would cut requests to share a capped chunk; here a request joins whole or not at all).
While no request that could share a forward is waiting, the scheduler runs as without this module. Requests that
can share one lead a step's prefills and do not wait for the decode time an earlier prefill owes.

When to use it: a burst of short uncached prompts on a server that is doing little else gets its slowest first
token 13% sooner. Beside long conversations in prefill it costs a few tenths of a second per request instead (the
resumable path such requests take is slower there than a short prompt's own prefill at admission).

INKLING_PACK_PREFILL=1          on (omlx_hook/sitecustomize.py calls activate())
INKLING_PACK_MIN_ROW=64         shortest chunk that joins a packed forward (oMLX's own floor is 64: shorter chunks
                                alone take other kernels). The scheduler's floor is this or the size from which
                                a chunk's experts can be shared, whichever is larger.
INKLING_PACK_MAX_ROW=768        a request with more than this left to prefill runs alone
"""
from __future__ import annotations

import logging
import os
import sys
import threading

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
MIN_ROW = int(os.environ.get("INKLING_PACK_MIN_ROW", "64") or 64)
MAX_ROW = int(os.environ.get("INKLING_PACK_MAX_ROW", "768") or 768)
TRACE = os.environ.get("INKLING_PACK_TRACE", "") not in ("", "0")       # debugging: a log line for every packed forward
FAMILIES = ("inkling2", "inkling2_loop")
STATS = {"forwards": 0, "rows": 0, "tokens": 0, "shared_expert_rows": 0, "seeded": 0}
_CTX = threading.local()    # .spans: (begin, end) of every request in the packed forward being built; .row: inside one
                            # request's step; .gate: inside the scheduler's readiness check; .plan / .chunk: inside its row planning; .lead: a short request leads this step
_ORIG = {}


class RowVals:
    """One value per request of a packed forward (a convolution's state or padded window, a request's expert
    outputs; an entry may be None)."""

    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = list(rows)

    def __getitem__(self, key):
        return RowVals([x[key] for x in self.rows])

    def __mul__(self, c):
        return RowVals([x * c for x in self.rows])


class ConvRows:
    """The requests' state caches of one layer visit, in place of one request's: `Inkling2Layer.__call__` reads and
    writes its slots, and a sliding visit's attention appends to it."""

    __slots__ = ("caches",)

    def __init__(self, caches):
        self.caches = list(caches)

    def __getitem__(self, slot):
        vals = [c[slot] for c in self.caches]
        return None if all(v is None for v in vals) else RowVals(vals)

    def __setitem__(self, slot, value):
        for c, v in zip(self.caches, value.rows):
            c[slot] = v


class KVRows:
    """The requests' KV caches of one full-attention visit."""

    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = list(rows)


def _spans():
    """The spans of the packed forward being built, unless the caller is already inside one request's step."""
    return None if getattr(_CTX, "row", False) else getattr(_CTX, "spans", None)


class _row:
    def __enter__(self):
        _CTX.row = True

    def __exit__(self, *exc):
        _CTX.row = False


def _state(state, r, taps, width):
    """Request r's convolution state: its own, or zeros where it has none yet (a plain array is oMLX's fresh state)."""
    if isinstance(state, RowVals):
        s = state.rows[r]
        return mx.zeros((1, taps - 1, width), dtype=mx.float32) if s is None else s
    return state


def expert_floor(moe, dtype) -> int:
    """Routes from which a request's expert block alone goes through oMLX's sorted gather, the kernel a shared
    block takes. Below it `Inkling2Experts.routes` runs pair by pair (under four routes per expert), its mid-sized
    kernel where that applies, or this repository's split-K block (expsplit.py)."""
    from omlx.patches.inkling2 import expert_mma, verify_experts

    ex = moe.experts
    floor = max(64, verify_experts.PAIRS_PER_EXPERT * ex.w13.weight.shape[0])
    if expert_mma.supported(ex.w13, dtype) and expert_mma.supported(ex.w2, dtype):
        floor = max(floor, expert_mma.MAX_PAIRS + 1)
    split = sys.modules.get("expsplit")
    if split is not None and getattr(split, "ON", False):
        floor = max(floor, int(split.MAX_PAIRS) + 1)
    return floor


def _wrappers(M):
    """name -> (owner, make(original)): the steps that run per request while a packed forward is built."""
    KN = M.kernels
    cat = mx.concatenate

    def attend(orig):
        def attend(self, q, k, v, rel, sink, kv, state=None):
            spans = _spans()
            if spans is None or not (isinstance(kv, KVRows) or isinstance(state, ConvRows)):
                return orig(self, q, k, v, rel, sink, kv, state)
            outs = []
            for r, (b, e) in enumerate(spans):
                with _row():
                    outs.append(orig(self, q[:, :, b:e], k[:, :, b:e], v[:, :, b:e], rel[:, b:e], sink[:, b:e],
                                     kv.rows[r] if kv is not None else None,
                                     state.caches[r] if state is not None else None))
            return cat(outs, axis=2)
        return attend

    def log_tau(orig):
        def log_tau(self, kv, length):
            spans = _spans()
            if spans is None or not isinstance(kv, KVRows):
                return orig(self, kv, length)
            taus = [orig(self, kv.rows[r], e - b) for r, (b, e) in enumerate(spans)]
            return None if taus[0] is None else cat(taus, axis=1)
        return log_tau

    def project(orig):
        def project(self, xq, xk, xv, ks, vs, tau):
            spans = _spans()
            if spans is None or xq.shape[1] != spans[-1][1]:
                return orig(self, xq, xk, xv, ks, vs, tau)
            dkv, taps, outs = self.dkv, _CTX.taps, []
            for r, (b, e) in enumerate(spans):
                with _row():
                    outs.append(orig(self, xq[:, b:e], None if xk is None else xk[:, b:e], None if xv is None else xv[:, b:e],
                                     _state(ks, r, taps, dkv), _state(vs, r, taps, dkv), None if tau is None else tau[:, b:e]))
            q, k, v, rel, gate, sink, ks, vs = zip(*outs)
            return (cat(q, axis=2), cat(k, axis=2), cat(v, axis=2), cat(rel, axis=1), cat(gate, axis=1), cat(sink, axis=1),
                    RowVals(ks), RowVals(vs))
        return project

    def output(orig):
        def output(self, out, gate):
            spans = _spans()
            if spans is None or out.shape[2] != spans[-1][1]:
                return orig(self, out, gate)
            parts = []
            for b, e in spans:
                with _row():
                    parts.append(orig(self, out[:, :, b:e], gate[:, b:e]))
            return cat(parts, axis=1)
        return output

    def unreduced(orig):
        def unreduced(self, x, x32=None, sorted_rows=False):
            spans = _spans()
            if spans is None or x.ndim != 3 or x.shape[1] != spans[-1][1]:
                return orig(self, x, x32, sorted_rows)
            hidden, floor = x.shape[-1], expert_floor(self, x.dtype)
            shared = [r for r, (b, e) in enumerate(spans) if (e - b) * self.top_k >= floor]
            outs = [None] * len(spans)
            if len(shared) > 1:
                # Routed per request (the FP32 router matmul's kernel goes by the row count), then one pass over
                # the experts for these requests' routes together: each alone would take the same sorted gather.
                xs, routed = [], []
                for r in shared:
                    b, e = spans[r]
                    xs.append(x[:, b:e].reshape(-1, hidden))
                    with _row():
                        routed.append(self.route(xs[-1], None if x32 is None else x32[:, b:e].reshape(-1, hidden)))
                with _row():
                    z, w = self.experts.unreduced(cat(xs, axis=0), cat([i for i, _ in routed], axis=0),
                                                  cat([w for _, w in routed], axis=0))
                at = 0
                for r in shared:
                    n = spans[r][1] - spans[r][0]
                    outs[r] = (z[at:at + n][None], w[at:at + n][None], None)        # route order: [1, tokens, K, H]
                    at += n
                STATS["shared_expert_rows"] += len(shared)
            for r, (b, e) in enumerate(spans):
                if outs[r] is None:
                    with _row():
                        outs[r] = orig(self, x[:, b:e], None if x32 is None else x32[:, b:e], True)
            if sorted_rows:                                         # each request's routes stay in its own order
                return RowVals(o[0] for o in outs), RowVals(o[1] for o in outs), RowVals(o[2] for o in outs)
            zs = [o[0] if o[2] is None else M._scatter_unsort(o[0], o[2], o[1].shape).squeeze(-2) for o in outs]
            return cat(zs, axis=1), cat([o[1] for o in outs], axis=1)
        return unreduced

    def moe_short_conv(orig):
        def moe_short_conv(z, weights, w, state, scale, residual, dtype, rows=None):
            spans = _spans()
            if spans is None or not isinstance(z, RowVals):
                return orig(z, weights, w, state, scale, residual, dtype, rows)
            outs, wins = [], []
            for r, (b, e) in enumerate(spans):
                st = _state(state, r, w.shape[-1], residual.shape[-1])
                zr, wr, rr, res = z.rows[r], weights.rows[r], None if rows is None else rows.rows[r], residual[:, b:e]
                with _row():
                    conv = orig(zr, wr, w, st, scale, res, dtype, rr)
                    if conv is None:                                # as Inkling2Layer._post_mlp falls back
                        if rr is not None:
                            zr = M._scatter_unsort(zr, rr, wr.shape).squeeze(-2)
                        conv = KN.short_conv(M.moe_sum(zr, wr), w, st, scale, residual=res, dtype=dtype)
                outs.append(conv[0])
                wins.append(conv[1])
            return cat(outs, axis=1), RowVals(wins)
        return moe_short_conv

    def short_conv(orig):
        def short_conv(x, w, state, scale, residual=None, out_dtype=None, dtype=None):
            spans = _spans()
            if spans is None or x.shape[1] != spans[-1][1]:
                return orig(x, w, state, scale, residual, out_dtype, dtype)
            outs, wins = [], []
            for r, (b, e) in enumerate(spans):
                with _row():
                    o, win = orig(x[:, b:e], w, _state(state, r, w.shape[-1], x.shape[-1]), scale,
                                  None if residual is None else residual[:, b:e], out_dtype, dtype)
                outs.append(o)
                wins.append(win)
            return cat(outs, axis=1), RowVals(wins)
        return short_conv

    def row_matmul(orig):
        def _row_matmul(x, w):
            spans = _spans()
            if spans is None or x.ndim < 2 or x.shape[-2] != spans[-1][1]:
                return orig(x, w)
            parts = []
            for b, e in spans:
                with _row():
                    parts.append(orig(x[..., b:e, :], w))
            return cat(parts, axis=-2)
        return _row_matmul

    return {
        "attend": (M.Inkling2Attention, attend), "log_tau": (M.Inkling2Attention, log_tau),
        "project": (M.Inkling2Attention, project), "output": (M.Inkling2Attention, output),
        "unreduced": (M.Inkling2MoE, unreduced), "moe_short_conv": (KN, moe_short_conv),
        "short_conv": (KN, short_conv), "_row_matmul": (M, row_matmul),
    }


class _packed:
    """For the length of one packed forward: the per-request steps in place, over whatever is installed now (this
    repository's kernels replace some of the same attributes when the model first runs), and put back after."""

    def __init__(self, M, spans, taps):
        self.M, self.spans, self.taps, self.saved = M, tuple(spans), taps, []

    def __enter__(self):
        for name, (owner, make) in _wrappers(self.M).items():
            orig = getattr(owner, name)
            self.saved.append((owner, name, orig))
            setattr(owner, name, make(orig))
        _CTX.spans, _CTX.row, _CTX.taps = self.spans, False, self.taps

    def __exit__(self, *exc):
        _CTX.spans, _CTX.row = None, False
        for owner, name, orig in reversed(self.saved):
            setattr(owner, name, orig)


def supported(text_model) -> bool:
    """A packed forward follows the plain visit order: not the loop-contrast reference visits or their flags."""
    return not getattr(text_model, "_reference_visits", ()) and not getattr(text_model, "_caches_thinking_flags", 0)


def forward(self, inputs, cache, batch, capture):
    """`Inkling2TextModel.__call__` for a packed batch: the same visit order, every visit one call of the layer over
    the packed sequence with the requests' caches side by side. `cache` holds oMLX's PackedRows stand-ins."""
    from omlx.patches.inkling2 import model as M

    if not supported(self):
        raise ValueError("packed prefill does not run the loop-contrast reference visits")
    spans = batch.spans
    n = len(spans)
    visits = [self.visit_caches([entry.caches[r] for entry in cache]) for r in range(n)]
    capture = {} if capture is None else capture
    h = self.embed_norm(self.embed(inputs))
    blocks: list = []
    prelude = bank = tau = None
    STATS["forwards"] += 1
    STATS["rows"] += n
    STATS["tokens"] += spans[-1][1]
    with _packed(M, spans, int(self.layers[0]._conv_k)):
        for visit, (idx, loop_pass) in enumerate(self._visit_order()):
            layer = self.layers[idx]
            if idx == self._core_start and prelude is None:
                prelude = (h, list(blocks))
            elif idx == self._core_start:                           # the next pass restarts from the prelude output
                bank = (blocks[len(prelude[1]) + 1:], M._unit_rms(h.astype(mx.float32)))
                h, blocks = prelude[0], list(prelude[1])
            if visit in capture:
                capture[visit] = h
            kvs = [visits[r][visit][0] for r in range(n)]
            c = (None if kvs[0] is None else KVRows(kvs), ConvRows(visits[r][visit][1] for r in range(n)))
            if not layer.sliding and tau is None:
                tau = layer.attn.log_tau(c[0], h.shape[1])
            h = layer(h, blocks, cache=c, bank=bank if loop_pass else None, tau=None if layer.sliding else tau)
        out = self._readout(h, blocks)
    if self.num_visits in capture:
        capture[self.num_visits] = out
    return out


def install_model() -> bool:
    """The text model's forward takes a packed batch, and oMLX's registry knows the family. Idempotent; False where
    oMLX packs this model itself."""
    from omlx.patches.inkling2 import model as M
    from omlx.prefill import packed as PP

    if "model" in _ORIG:
        return True
    if hasattr(M.Inkling2Layer, "_packed_call") or any(f in PP._VLM_FAMILIES or f in PP._MLX_LM_FAMILIES for f in FAMILIES):
        log.warning("inkling-kernels: packed prefill left to oMLX: this oMLX packs Inkling 2 prefill itself")
        return False
    _ORIG["model"] = model_call = M.Inkling2TextModel.__call__
    batch_of = PP.packed_batch_of

    def call(self, inputs, cache=None, input_embeddings=None, capture=None, **kw):
        batch = batch_of(cache) if cache is not None else None
        if batch is None:
            return model_call(self, inputs, cache, input_embeddings, capture, **kw)
        return forward(self, inputs, cache, batch, capture)

    M.Inkling2TextModel.__call__ = call
    for fams in (PP._VLM_FAMILIES, PP._MLX_LM_FAMILIES):            # no mixers of oMLX's to wrap: `forward` splits the steps
        for name in FAMILIES:
            fams[name] = list
    return True


def run(model, rows, capture_layer_ids=None):
    """oMLX's `run_packed_prefill`, with the block drafter's layer captures asked for."""
    from omlx.prefill import packed as PP

    batch = PP.PackedBatch(rows)
    caches = [PP.PackedRows(batch, [row.cache[i] for row in batch.rows]) for i in range(len(batch.rows[0].cache))]
    inputs = mx.concatenate([row.tokens for row in batch.rows], axis=1)
    kw = {"capture_layer_ids": capture_layer_ids} if capture_layer_ids else {}
    token = PP._active_batch.set(batch)
    try:
        return (model._language_model if PP._is_vlm_adapter(model) else model)(inputs, cache=caches, **kw)
    finally:
        PP._active_batch.reset(token)


def activate() -> bool:
    """`install_model`, and the scheduler: this family may share a forward with a block drafter attached (its
    layers are captured per request, as a chunk alone does), long chunks stay out. Idempotent."""
    if not install_model():
        return False
    if "ready" in _ORIG:
        return True
    import omlx.scheduler as SCH
    from omlx.prefill import packed as PP

    ready0 = SCH.Scheduler._packed_prefill_ready
    plan0 = SCH.Scheduler._plan_prefill_rows
    fwd0 = SCH.Scheduler._forward_packed_prefill
    min0 = SCH.packed_min_row_tokens
    cap0 = SCH.Scheduler._contended_prefill_cap
    prepare0 = SCH.Scheduler._prepare_prefix_cache_for_request
    advance0 = SCH.Scheduler._advance_chunked_prefills
    gate0 = SCH.Scheduler._prefill_gate_open
    chunk0 = SCH.Scheduler._plan_prefill_chunk
    drafter0 = SCH._block_drafter_for
    family = PP.packed_prefill_family

    def ours(model) -> bool:
        return family(model) in FAMILIES

    # oMLX keeps models with a block drafter out of packed prefill: a forward's hidden-state capture is one
    # request's. `forward_packed` below slices the capture per request, so the readiness check alone sees no drafter.
    def drafter_for(model):
        return None if getattr(_CTX, "gate", False) else drafter0(model)

    # With packing ready oMLX's scheduler also paces every prefill differently while decodes wait, long prompts
    # included (8 prompts of 3,900 tokens: the mean first token 9% sooner, the slowest 9% later). So it is ready
    # only while a request that can share a forward is there: one waiting for admission, or one in prefill with
    # no more than MAX_ROW tokens left. Otherwise, and for long prompts among themselves (`prepare`), as without
    # this module.
    def ready(self):
        if not ours(self.model):
            return ready0(self)
        if not getattr(self, "waiting", None) and not any(
                0 < int(st.tokens_remaining.shape[1]) <= MAX_ROW for st in (getattr(self, "_prefill_states", None) or {}).values()):
            return False
        _CTX.gate = True
        try:
            return ready0(self)
        finally:
            _CTX.gate = False

    def short_around(self, request) -> bool:
        """A request that could share a forward is in prefill, or one with a short prompt waits for admission."""
        if any(0 < int(st.tokens_remaining.shape[1]) <= MAX_ROW for st in (getattr(self, "_prefill_states", None) or {}).values()):
            return True
        return any(r is not request and 0 < len(getattr(r, "prompt_token_ids", None) or ()) <= MAX_ROW
                   for r in (getattr(self, "waiting", None) or ()))

    # A request with more than MAX_ROW tokens to prefill, with no short one around, is marked the way oMLX marks
    # one it retries alone: it then takes the scheduler's ordinary path at admission, as without this module
    # (measured: prompts of 1,000 to 3,900 tokens started together read the same with and without the switch).
    # Beside short requests it stays on the resumable path, where the scheduler lets the short ones go first;
    # marked, it would prefill whole before them (one of 4,000 tokens with three of 500: the mean first token
    # 1.14 s against 0.98 s).
    def prepare(self, request, *args, **kwargs):
        out = prepare0(self, request, *args, **kwargs)
        if ours(self.model):
            left = request.remaining_tokens if request.remaining_tokens is not None else request.prompt_token_ids
            if left is not None and len(left) > MAX_ROW and not short_around(self, request):
                request.packed_prefill_excluded = True
        return out

    def min_row(model):
        n = min0(model)
        if not ours(model):
            return n
        n = max(n, MIN_ROW)
        try:                                                        # every row of a pack shares the experts
            text = getattr(getattr(model, "_language_model", model), "model", None)
            moe = text.layers[0].mlp
            n = max(n, -(-expert_floor(moe, mx.bfloat16) // int(moe.top_k)))
        except Exception as exc:  # noqa: BLE001
            log.warning("inkling-kernels: packed prefill: expert floor not read (%r); rows from %d tokens", exc, n)
        return n

    # While decodes wait, oMLX shares one capped chunk between the rows and cuts them on a 64-token grid. A forward
    # of this model costs the same 40 ms whatever it holds, so a cut request only adds forwards: here a request
    # joins with all it has left or not at all. `_plan_prefill_rows` plans that way when it sees no cap, so it
    # sees none; the head's own chunk is still sized under the cap (inside `_plan_prefill_chunk`).
    def cap(self):
        if getattr(_CTX, "plan", False) and not getattr(_CTX, "chunk", 0):
            return 0
        return cap0(self)

    def plan_chunk(self, state, *args, **kwargs):
        _CTX.chunk = getattr(_CTX, "chunk", 0) + 1
        try:
            return chunk0(self, state, *args, **kwargs)
        finally:
            _CTX.chunk -= 1

    def plan(self, state, candidates):
        if not ours(self.model):
            return plan0(self, state, candidates)
        if candidates:
            if int(state.tokens_remaining.shape[1]) > MAX_ROW:
                candidates = []
            else:
                left = {r.request_id: self._prefill_states.get(r.request_id) for r in candidates}
                candidates = [r for r in candidates
                              if left[r.request_id] is None or int(left[r.request_id].tokens_remaining.shape[1]) <= MAX_ROW]
        _CTX.plan, _CTX.chunk = True, 0
        try:
            return plan0(self, state, candidates)
        finally:
            _CTX.plan = False

    def short_left(self, request) -> bool:
        st = self._prefill_states.get(request.request_id)
        return st is not None and 0 < int(st.tokens_remaining.shape[1]) <= MAX_ROW

    # Without this module a short prompt is prefilled at admission, at once: before the next chunk of a long
    # prompt in prefill and without waiting for the decode time that prefill owes. On the resumable path, which a
    # request must take to share a forward, oMLX runs prefills in arrival order and one forward per step behind
    # that debt; under a mixed load (growing conversations, cold prompts of 107k-128k tokens) the short requests'
    # first token came later than without the switch (median 1.98 s against 1.79 s, the worst 44 s against 8 s). So
    # the requests that can share a forward lead the step, and its first forward does not wait for the debt.
    def advance(self, scheduled, rejected, *args, **kwargs):
        if ours(self.model) and self.prefilling:
            pending = list(self.prefilling)
            short = [r for r in pending if short_left(self, r)]
            if short:
                if len(short) < len(pending):
                    self.prefilling = type(self.prefilling)(short + [r for r in pending if not short_left(self, r)])
                _CTX.lead = True
        try:
            return advance0(self, scheduled, rejected, *args, **kwargs)
        finally:
            _CTX.lead = False

    def gate(self):
        if getattr(_CTX, "lead", False):
            _CTX.lead = False
            return True
        return gate0(self)

    def forward_packed(self, plans):
        if not ours(self.model):
            return fwd0(self, plans)
        drafter = drafter0(self.model)
        prefill_model = getattr(self.model, "_omlx_prefill", self.model)
        rows, taps, layer_ids, at = [], [], None, 0
        for p in plans:
            state, n = p.state, p.tokens
            chunk = state.tokens_remaining[:, :n]
            state.tokens_remaining = state.tokens_remaining[:, n:]
            state.request.text_positions_proven = True
            # prompt position of the chunk and the drafter's capture, as the scheduler's single-chunk step has them
            start = state.tokens_processed + (state.base_size if state.boundary_enabled
                                              else max(int(getattr(state.request, "cached_tokens", 0) or 0), 0))
            keep = None
            if drafter is not None:
                kw = {}
                keep = self._dflash_prefill_capture(state.request, prefill_model, start, n, kw,
                                                    first_chunk=state.tokens_processed == 0)
                if keep is not None:
                    layer_ids = kw["capture_layer_ids"]
            taps.append((state.request.request_id, at, at + n, keep, start))
            at += n
            rows.append(PP.PackedRow(request_id=state.request.request_id, tokens=chunk, cache=state.cache,
                                     rope_delta=getattr(state.request, "rope_deltas", 0.0) or 0.0))
        out = run(self.model, rows, layer_ids)
        hidden = getattr(out, "hidden_states", None)
        if drafter is not None and hidden:
            for rid, b, e, keep, start in taps:
                if keep is not None:
                    drafter.seed_request(rid, [layer[:, b + keep:e] for layer in hidden], start + keep)
                    STATS["seeded"] += 1
        mx.eval([c.state for p in plans for c in p.state.cache])
        if TRACE or STATS["forwards"] <= 3 or STATS["forwards"] % 200 == 0:
            log.warning("inkling-kernels: packed prefill: %d requests' chunks (%s tokens) in one forward (%d forwards so far)",
                        len(plans), "+".join(str(p.tokens) for p in plans), STATS["forwards"])

    _ORIG.update(ready=ready0, plan=plan0, forward=fwd0, min_row=min0, drafter=drafter0, cap=cap0, chunk=chunk0, prepare=prepare0, advance=advance0, gate=gate0)
    SCH.Scheduler._contended_prefill_cap = cap
    SCH.Scheduler._prepare_prefix_cache_for_request = prepare
    SCH.Scheduler._advance_chunked_prefills = advance
    SCH.Scheduler._prefill_gate_open = gate
    SCH.Scheduler._plan_prefill_chunk = plan_chunk
    SCH._block_drafter_for = drafter_for
    SCH.packed_min_row_tokens = min_row
    SCH.Scheduler._packed_prefill_ready = ready
    SCH.Scheduler._plan_prefill_rows = plan
    SCH.Scheduler._forward_packed_prefill = forward_packed
    log.warning("inkling-kernels: packed prefill on: waiting requests' chunks of up to %d tokens share a forward", MAX_ROW)
    return True
