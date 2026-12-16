"""Batched DSpark draft tail for oMLX's batched MTP step (INKLING_DRAFT_BATCH=1; needs INKLING_DRAFT=fuse).

draftfuse.py (single requests) runs the drafter's LM head only on the positions a cycle verifies, samples each
position from its 64 best candidates and reports that sparse distribution as q. It takes one request at a time
(``hidden.shape[0] == 1``), so oMLX's batched draft (``DFlashDrafter._draft_batched``, every batched step) kept the
stock tail: the head on all mask positions, full-vocabulary top-p per position, and a dense q per draft, which also
kept accept.py's acceptance kernels out (they need a sparse q) and left each request on oMLX's dense nucleus verify
(drafting 40.6 ms and acceptance 16 ms of a ~118 ms step at 32 requests).

Here a batched draft gets the same tail for all B rows at once: lazy per-position head rows (draftfuse._RowLogits),
draftfuse's compiled Markov step on [B, ...], and draftfuse's two candidate kernels with a row index (one launch each
per position for the whole batch; per-row top-p, temperature and seed). Each request gets its own sparse q (32
candidates per position), exactly the distribution its draft was sampled from, so acceptance keeps the target
distribution; only the proposals change (from the nucleus' best 32 tokens instead of the full nucleus), as
draftfuse changed them for one request. The full vocabulary is used (draftshort's shortlist keeps per-request
history slots). Rows whose samplers differ in top-k (the kernel's KEEP) or mix greedy and sampled requests take
oMLX's path. The batched q is kept out of the depth gate's scoring (batched steps run a fixed depth).

INKLING_NATIVE_MIXED=1 (off by default; nativepre.py has the batched step's side of it): a batch of greedy and
sampled requests keeps this tail. Every position is drawn for all rows by the candidate kernels (a greedy row with
a sampled neighbor's parameters, its draw unused) and a greedy row takes the argmax of its own logits instead, which
is what the tail does for a batch of greedy requests; a sampled row's tokens and q are what they are in a batch of
sampled requests with the same seeds. oMLX's path for such a batch computes the head on the whole vocabulary and
draws row by row: 8-22 ms of host time per draft beside eight requests against 2.
"""
from __future__ import annotations

import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
ON = os.environ.get("INKLING_DRAFT_BATCH", "") not in ("", "0")
STATS = {"drafts": 0, "rows": 0, "fallback": 0}
FLAT = os.environ.get("INKLING_DRAFT_VEC", "") not in ("", "0")   # the batched head as one 2-D matmul
# fewer host ops per batched draft: only the positions the requests verify, each request's tokens and q as one
# array (one mx.split per output instead of a slice per request and position), the Markov head's per-request taps
# normalized in one call. Batched steps run a fixed depth, so no request reads a position past its count.
HOST = os.environ.get("INKLING_DRAFT_HOST", "") not in ("", "0")
MIXED = os.environ.get("INKLING_NATIVE_MIXED", "") not in ("", "0")

_SRC = {}


def _sources():
    if not _SRC:
        import draftfuse as F
        a = F._CAND_A
        for old, new in (("    uint tg = threadgroup_position_in_grid.x;\n",
                          "    uint tg = threadgroup_position_in_grid.x;\n    uint row = threadgroup_position_in_grid.y;\n"
                          "    const device float* xr = x + ulong(row) * V;\n"),
                         ("        float v = x[i];\n", "        float v = xr[i];\n"),
                         ("cv[tg * PER_TG + t] = sv[t]; ci[tg * PER_TG + t] = si[t];",
                          "cv[(row * NBA + tg) * PER_TG + t] = sv[t]; ci[(row * NBA + tg) * PER_TG + t] = si[t];")):
            assert a.count(old) == 1, old
            a = a.replace(old, new)
        b = F._CAND_B
        for old, new in (("    uint tid = thread_position_in_threadgroup.x;\n",
                          "    uint tid = thread_position_in_threadgroup.x;\n    uint row = threadgroup_position_in_grid.y;\n"),
                         ("sv[t] = t < NC ? cv[t] : -INFINITY;", "sv[t] = t < NC ? cv[row * NC + t] : -INFINITY;"),
                         ("si[t] = t < NC ? ci[t] : 0x7fffffff;", "si[t] = t < NC ? ci[row * NC + t] : 0x7fffffff;"),
                         ("float top_p = params[0], inv_t = params[1];",
                          "float top_p = params[2 * row], inv_t = params[2 * row + 1];"),
                         ("uint h = triple32(triple32(seed[0]) ^ seed[1]);",
                          "uint h = triple32(triple32(seed[2 * row]) ^ seed[2 * row + 1]);"),
                         ("sv[tid] - lse[0]", "sv[tid] - lse[row]"),
                         ("ids[tid] = id < V ? id : 0;", "ids[row * 32 + tid] = id < V ? id : 0;"),
                         ("logq[tid] = q;", "logq[row * 32 + tid] = q;"),
                         ("if (tid == 0) token[0] = chosen;", "if (tid == 0) token[row] = chosen;")):
            assert b.count(old) == 1, old
            b = b.replace(old, new)
        _SRC["a"] = mx.fast.metal_kernel(name="ik_draftbatch_cand_a", input_names=["x"], output_names=["cv", "ci"],
                                         source=a, header=F._CAND_HEADER)
        _SRC["b"] = mx.fast.metal_kernel(name="ik_draftbatch_cand_b", input_names=["cv", "ci", "lse", "params", "seed"],
                                         output_names=["token", "ids", "logq"], source=b, header=F._CAND_HEADER)
    return _SRC


def _keep(sampler) -> int:
    import draftfuse as F
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    return top_k if 0 < top_k < F.KEEP else F.KEEP


def sample_rows(samplers, logits, lse, seeds=None):
    """One draft token per row from each row's best KEEP candidates of ``logits`` (B, V) float32, with q.

    Returns token (B,), ids (B, 32), logq (B, 32): row r is draftfuse._sample(samplers[r], logits[r:r+1],
    lse[r]) with that row's seed (``seeds`` (B, 2) uint32, else fresh)."""
    import draftfuse as F
    b, vocab = int(logits.shape[0]), int(logits.shape[-1])
    keep = _keep(samplers[0])
    params = []
    for s in samplers:
        top_p = float(getattr(s, "top_p", 0.0) or 0.0)
        temp = float(s.temp)
        if F.TUNE["temp_scale"] != 1.0:
            temp *= F.TUNE["temp_scale"]
        if F.TUNE["top_p"] is not None:
            top_p = F.TUNE["top_p"]
        params += [top_p if 0.0 < top_p < 1.0 else 2.0, 1.0 / temp]   # 2.0: top-p never cuts (TOP_P_ON is uniform)
    if seeds is None:
        r = os.urandom(8 * b)
        seeds = mx.array([int.from_bytes(r[4 * i:4 * i + 4], "little") for i in range(2 * b)], dtype=mx.uint32)
    K = _sources()
    nt = 256
    cv, ci = K["a"](inputs=[logits], template=[("V", vocab), ("NBA", F.NBA), ("NT", nt), ("PER_TG", F.PER_TG)],
                    grid=(F.NBA * nt, b, 1), threadgroup=(nt, 1, 1),
                    output_shapes=[(b * F.NBA * F.PER_TG,), (b * F.NBA * F.PER_TG,)],
                    output_dtypes=[mx.float32, mx.int32])
    nc = F.NBA * F.PER_TG
    ns = 1 << (nc - 1).bit_length()
    token, ids, logq = K["b"](
        inputs=[cv, ci, lse.reshape(-1), mx.array(params, dtype=mx.float32), seeds.reshape(-1)],
        template=[("V", vocab), ("NC", nc), ("NS", ns), ("NT", 1024), ("KEEPN", keep), ("TOP_P_ON", 1)],
        grid=(1024, b, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(b,), (b, F.KEEP), (b, F.KEEP)], output_dtypes=[mx.int32, mx.int32, mx.float32])
    return token, ids, logq


def eligible(samplers) -> bool:
    import draftfuse as F
    if all(s is None for s in samplers):
        return True
    if any(s is None for s in samplers) and not MIXED:
        return False
    drawn = [s for s in samplers if s is not None]
    keep = _keep(drawn[0])
    return all(_keep(s) == keep and float(s.temp) > 0.0 for s in drawn) and keep <= F.KEEP


def install() -> bool:
    if not ON:
        return False
    import draftfuse as F
    from omlx.patches.inkling2 import dspark as D
    from omlx.speculative.dflash import drafter as DR
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    if not F._STATE["on"]:
        log.warning("inkling-kernels: INKLING_DRAFT_BATCH needs INKLING_DRAFT=fuse; batched draft tail off")
        return False
    if getattr(DR.DFlashDrafter._draft_batched, "_ik_batch", False):
        return True
    Sparse = F._STATE["sparse"]

    class BatchSparse(Sparse):
        """A batched request's q: draftfuse's per-position sparse q, kept out of the depth gate's scoring
        (its _logq is a tuple)."""

        def __init__(self, ids, logq, vocab):
            self._ids, self._logq, self.vocab = list(ids), tuple(logq), int(vocab)

        def __getitem__(self, index):
            if isinstance(index, slice):
                return BatchSparse(self._ids[index], self._logq[index], self.vocab)
            return super().__getitem__(index)

    def flat(head):
        """The head on [B, P, H] as one 2-D matmul: a 3-D strided slice made MLX's quantized matmul run per request
        (each re-reading the 201k-row head; 6.3 ms of a 32-request draft, 0.9 ms flat)."""
        def run(h):
            return head(mx.contiguous(h).reshape(-1, h.shape[-1])).reshape(*h.shape[:-1], -1)
        return run

    class BatchQ(bg.SparseDraftQ):
        """A request's sparse q as two (n, C) arrays: ids, logq; slices stay sparse."""

        def __getitem__(self, index):
            if isinstance(index, slice):
                return BatchQ(self.ids[index], self.logq[index], self.vocab)
            return super().__getitem__(index)

    class BatchRows(F._RowLogits):
        """Lazy per-position head rows for B > 1 (not a _RowLogits by type, so draftshort leaves it alone)."""

    orig_logits = D.Inkling2DSparkModel._logits

    def _logits(self, hidden):
        rows = self.__dict__.get("_draft_rows")
        if rows and int(hidden.shape[0]) > 1:
            out = BatchRows(hidden, flat(self._lm_head_fn) if FLAT else self._lm_head_fn, rows)
            out.all_steps = self.__dict__.get("_draft_all", True)
            out.counts = self.__dict__.get("_draft_counts")
            return out
        return orig_logits(self, hidden)

    D.Inkling2DSparkModel._logits = _logits

    orig_db = DR.DFlashDrafter._draft_batched

    def _draft_batched(self, rows, *a, **k):
        m = self.model
        if m.__dict__.get("_draft_rows"):
            return orig_db(self, rows, *a, **k)
        counts = [self._proposal_count(r[0]) for r in rows]
        object.__setattr__(m, "_draft_rows", max(counts or [self.depth]))
        object.__setattr__(m, "_draft_all", bool(self.adaptive))
        object.__setattr__(m, "_draft_counts", counts)
        try:
            return orig_db(self, rows, *a, **k)
        finally:
            object.__setattr__(m, "_draft_rows", None)
            object.__setattr__(m, "_draft_counts", None)

    _draft_batched._ik_batch = True
    DR.DFlashDrafter._draft_batched = _draft_batched

    inner = F.select_markov   # draftshort's (or draftfuse's) single-request selection

    def select_markov(markov, logits, anchors, samplers, _orig=None):
        if not isinstance(logits, BatchRows):
            return inner(markov, logits, anchors, samplers, _orig=_orig)
        if markov._step != 0 or not eligible(samplers):
            STATS["fallback"] += 1
            return _orig(markov, logits.dense(), anchors, samplers)
        b = len(samplers)
        greedy = all(s is None for s in samplers)
        mixed = not greedy and any(s is None for s in samplers)
        if mixed:
            # a greedy row among sampled ones: drawn like its neighbors, and its argmax taken instead
            fill = next(s for s in samplers if s is not None)
            drawn = [fill if s is None else s for s in samplers]
            argmax_rows = mx.array([s is None for s in samplers])
            STATS["mixed"] = STATS.get("mixed", 0) + 1
        else:
            drawn = samplers
        fn, args = F._markov_args(markov)
        steps = logits.first if HOST else (logits.length if logits.__dict__.get("all_steps", True) else logits.first)
        prev = anchors.reshape(-1)
        state = markov._state
        tokens, ids, logq = [], [], []
        vocab = None
        for step in range(steps):
            emb = markov.markov_w1(prev)
            state, lg, lse = fn(state, emb, markov._hidden[:, step], markov._rows_f, logits.row(step), *args)
            vocab = int(lg.shape[-1])
            if greedy:
                prev = mx.argmax(lg, axis=-1)
            else:
                prev, cid, lq = sample_rows(drawn, lg, lse)
                if mixed:
                    prev = mx.where(argmax_rows, mx.argmax(lg, axis=-1).astype(prev.dtype), prev)
                ids.append(cid)
                logq.append(lq)
            tokens.append(prev)
        markov._state = state
        markov._step += steps
        STATS["drafts"] += 1
        STATS["rows"] += b
        if STATS["drafts"] % 2000 == 0:
            log.warning("inkling-kernels: batched draft tail: %d drafts, %.1f rows each, %d fallbacks",
                        STATS["drafts"], STATS["rows"] / STATS["drafts"], STATS["fallback"])
        counts = logits.__dict__.get("counts")
        if HOST and counts is not None and len(counts) == b and all(c == steps for c in counts):
            # every request verifies all `steps` positions: one split per output
            toks = mx.split(mx.stack(tokens, axis=1).reshape(-1), b)
            if greedy:
                return [(t, []) for t in toks]
            ids_r = mx.split(mx.stack(ids, axis=1).reshape(b * steps, -1), b)
            lq_r = mx.split(mx.stack(logq, axis=1).reshape(b * steps, -1), b)
            return [(t, []) if s is None else (t, BatchQ(i_, l_, vocab)) for s, t, i_, l_ in zip(samplers, toks, ids_r, lq_r)]
        out = []
        for i in range(b):
            toks = [t[i:i + 1] for t in tokens]
            if greedy or samplers[i] is None:
                out.append((toks, []))
            else:
                q = BatchSparse([c[i] for c in ids], [l[i] for l in logq], vocab)
                q._tokens = list(toks)
                out.append((toks, q))
        return out

    F.select_markov = select_markov

    if HOST:   # the Markov head's per-request taps in one call when every request feeds rows
        orig_prep = D.Inkling2MarkovHead.prepare_block

        def prepare_block(self, draft_hidden, context, lengths, uids):
            b = len(uids)
            if b < 2 or int(context.shape[0]) != b or int(context.shape[1]) != 1 or any(int(n) != 1 for n in lengths):
                return orig_prep(self, draft_hidden, context, lengths, uids)
            f = D.mix_rmsnorm(context, self._alpha, self.dflare_norm.weight, self._eps).reshape(b, -1)
            for uid, row in zip(uids, mx.split(f, b)):
                self._f_rnn[uid] = row
            self._rows_f = f
            self._hidden = draft_hidden
            self._state = mx.zeros((b, self.rank), dtype=draft_hidden.dtype)
            self._step = 0

        D.Inkling2MarkovHead.prepare_block = prepare_block
    log.warning("inkling-kernels: batched draft tail: head on the verified positions, 32-candidate sampling and "
                "sparse q for oMLX's batched drafts")
    return True
