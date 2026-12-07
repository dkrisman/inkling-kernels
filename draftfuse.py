"""Shorter DSpark draft path for Inkling 2 (opt-in: INKLING_DRAFT=fuse).

Every MTP cycle oMLX's DSpark drafter runs between two verify forwards, and its GPU time sits
on the critical path (~2 ms of a ~17 ms cycle at fixed depth 2). The stock tail of the draft
forward does more than the cycle uses:

- it computes LM-head logits for all 7 mask positions although a predraft only evaluates the
  ``count`` positions the depth controller verifies next (2 at fixed depth 2), and the 7-row
  head runs a slower kernel than a 2-row one;
- each draft position samples with full-vocabulary top-p (a 201k sort) and keeps a dense q.

Here the head runs on the needed prefix of positions (the rest stay lazy and are computed
only if the controller asks for them), the Markov RNN step is one compiled function, and
each position samples from its 64 best candidates (64-wide chunked top-k, then oMLX's
one-simdgroup candidate sampler: top-k <= 32, top-p, temperature) and reports that sparse
distribution as q (``SparseDraftQ``). Acceptance reads q exactly as sampled, so the output
distribution stays exact; only the proposals change (a draft restricted to the nucleus' best
32 tokens).

Applied at interpreter start (before the drafter loads) via omlx_hook/sitecustomize.py.
"""

from __future__ import annotations

import logging

import mlx.core as mx

log = logging.getLogger("inkling_kernels")

CANDIDATES = 64   # per draft position, from a 64-wide chunked top-k over the vocabulary
KEEP = 32         # kept by the candidate sampler before top-p (its kernel limit)

_STATE = {"on": False}
# Draft-distribution experiments (INKLING_DRAFT_TEMP_SCALE, INKLING_DRAFT_TOP_P): the draft may
# sample from any distribution as long as it reports it; these change only proposal quality.
import os as _os
TUNE = {"temp_scale": float(_os.environ.get("INKLING_DRAFT_TEMP_SCALE", "1.0")),
        "top_p": float(_os.environ["INKLING_DRAFT_TOP_P"]) if _os.environ.get("INKLING_DRAFT_TOP_P") else None}


class _RowLogits:
    """Draft logits per position: the first ``first`` positions in one head pass, the rest
    in a second pass that is only evaluated if a position past ``first`` is read."""

    def __init__(self, hidden, head, first):
        self.hidden, self.head = hidden, head
        self.length = int(hidden.shape[1])
        self.first = max(1, min(int(first), self.length))
        self._a = head(hidden[:, : self.first])
        self._b = None

    def row(self, i):
        if i < self.first:
            return self._a[:, i]
        if self._b is None:
            self._b = self.head(self.hidden[:, self.first :])
        return self._b[:, i - self.first]

    def dense(self):
        if self.first == self.length:
            return self._a
        return mx.concatenate([self._a, self.head(self.hidden[:, self.first :])], axis=1)


def _sparse_steps_class():
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    class SparseSteps(bg.SparseDraftQ):
        """``SparseDraftQ`` kept as per-position arrays, so a prefix slice never touches the
        lazy positions behind it."""

        def __init__(self, ids, logq, vocab):   # noqa: D401 (no super().__init__: ids is a property)
            self._ids, self._logq, self.vocab = list(ids), list(logq), int(vocab)

        @property
        def ids(self):
            return mx.stack(self._ids)

        @property
        def logq(self):
            return mx.stack(self._logq)

        def __len__(self):
            return len(self._ids)

        def __getitem__(self, index):
            if isinstance(index, slice):
                return SparseSteps(self._ids[index], self._logq[index], self.vocab)
            row = mx.full((self.vocab,), -float("inf"), dtype=mx.float32)
            return mx.put_along_axis(row, self._ids[index], self._logq[index], axis=-1)

        def arrays(self):
            return [*self._ids, *self._logq]

    return SparseSteps


def _markov_step_fn(rank, softcap, quant):
    """One RNN Markov step plus logits post-processing, compiled. Same math and casts as
    Inkling2MarkovHead.apply_step_logits; also returns the logsumexp of the final logits."""

    def step(state, emb, hid, rows_f, base, w, b, fold_w, fold_s, fold_b, fold_bias, vocab_bias):
        dtype = state.dtype
        inputs = mx.concatenate([state, emb.astype(dtype), hid.astype(dtype), rows_f.astype(dtype)], axis=-1)
        proj = mx.addmm(b, inputs, w.T).astype(mx.float32)
        gate = mx.sigmoid(proj[:, :rank]).astype(dtype)
        kept = (gate * state).astype(dtype)
        blend = ((1.0 - gate) * mx.tanh(proj[:, rank: 2 * rank]).astype(dtype)).astype(dtype)
        new_state = kept + blend
        latent = mx.tanh(proj[:, 2 * rank:]).astype(dtype)
        if quant:
            bias = mx.quantized_matmul(latent, fold_w, fold_s, fold_b, transpose=True,
                                       group_size=64, bits=8) + fold_bias
        else:
            bias = latent @ fold_w.T + fold_bias
        logits = base.astype(mx.float32) + bias.astype(mx.float32)
        if softcap:
            logits = mx.tanh(logits / softcap) * softcap
        logits = logits + vocab_bias
        return new_state, logits, mx.logsumexp(logits, axis=-1, keepdims=True)

    return mx.compile(step)


_STEP_FNS = {}


def _markov_args(markov):
    q = getattr(markov, "_fold_q", None)   # draftq fold8
    if q is not None:
        fold = (q[0], q[1], q[2])
    else:
        z = mx.zeros((1,), dtype=mx.bfloat16)
        fold = (markov._fold_weight, z, z)
    vb = markov._vocab_bias
    if vb is None:
        vb = mx.zeros((1,), dtype=mx.float32)
    key = (markov.rank, float(markov._softcap or 0.0), q is not None)
    fn = _STEP_FNS.get(key)
    if fn is None:
        fn = _STEP_FNS[key] = _markov_step_fn(*key)
    return fn, (markov.rnn_proj.weight, markov.rnn_proj.bias, *fold, markov._fold_bias, vb)


_CAND_HEADER = """
static inline bool better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}
static inline uint triple32(uint x) {
    x ^= x >> 17; x *= 0xed5ad4bbu; x ^= x >> 11; x *= 0xac4c1b51u;
    x ^= x >> 15; x *= 0x31848babu; x ^= x >> 14; return x;
}
"""

# bitonic sort, descending by (value, then lower index), N entries, N/2 threads
_BITONIC = """
    for (uint k = 2; k <= N; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint t = tid; t < N / 2; t += NT) {
                uint a = 2 * j * (t / j) + (t % j), b = a + j;
                bool desc = (a & k) == 0;
                float va = sv[a], vb = sv[b]; int ia = si[a], ib = si[b];
                if (better(va, ia, vb, ib) != desc) { sv[a] = vb; sv[b] = va; si[a] = ib; si[b] = ia; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

# K_a: per slice, each thread's best 2, sorted per threadgroup, best PER_TG written
_CAND_A = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    const uint N = 2 * NT;
    uint span = (V + NBA - 1) / NBA;
    uint lo = tg * span, hi = min((uint)V, lo + span);
    float v1 = -INFINITY, v2 = -INFINITY; int i1 = 0x7fffffff, i2 = 0x7fffffff;
    for (uint i = lo + tid; i < hi; i += NT) {
        float v = x[i];
        if (better(v, int(i), v1, i1)) { v2 = v1; i2 = i1; v1 = v; i1 = int(i); }
        else if (better(v, int(i), v2, i2)) { v2 = v; i2 = int(i); }
    }
    threadgroup float sv[2 * NT];
    threadgroup int si[2 * NT];
    sv[2 * tid] = v1; si[2 * tid] = i1; sv[2 * tid + 1] = v2; si[2 * tid + 1] = i2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _BITONIC + """
    for (uint t = tid; t < PER_TG; t += NT) { cv[tg * PER_TG + t] = sv[t]; ci[tg * PER_TG + t] = si[t]; }
"""

# K_b: sort the survivors, then oMLX's candidate sampling on the best KEEPN (top-p, temp, CDF)
_CAND_B = """
    uint tid = thread_position_in_threadgroup.x;
    const uint N = NS;
    threadgroup float sv[NS];
    threadgroup int si[NS];
    for (uint t = tid; t < NS; t += NT) {
        sv[t] = t < NC ? cv[t] : -INFINITY;
        si[t] = t < NC ? ci[t] : 0x7fffffff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _BITONIC + """
    if (tid < 32) {
        float top_p = params[0], inv_t = params[1];
        uint h = triple32(triple32(seed[0]) ^ seed[1]);
        float u = (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
        int id = si[tid];
        bool live = tid < KEEPN && sv[tid] > -INFINITY && id < V;
        float xv = live ? sv[tid] - lse[0] : -INFINITY;
        if (TOP_P_ON) {
            float p = live ? exp(xv) : 0.0f;
            if (!(simd_prefix_exclusive_sum(p) < top_p)) xv = -INFINITY;
        }
        float scaled = xv * inv_t;
        float m = simd_max(scaled);
        float e = scaled == -INFINITY ? 0.0f : exp(scaled - m);
        float total = simd_sum(e);
        float q = scaled == -INFINITY ? -INFINITY : scaled - m - log(total);
        float cdf = simd_prefix_inclusive_sum(e) / total;
        int first = simd_min((e > 0.0f && cdf > u) ? int(tid) : 32);
        int last = simd_max(e > 0.0f ? int(tid) : -1);
        int pick = first < 32 ? first : last;
        ids[tid] = id < V ? id : 0;
        logq[tid] = q;
        int chosen = simd_shuffle(id, ushort(pick));
        if (tid == 0) token[0] = chosen;
    }
"""

_CK = {}
NBA = 48          # threadgroups over the vocabulary in K_a
PER_TG = 32       # survivors per threadgroup (each a top-32 of its slice's per-thread best 2)


def _cand_kernels():
    if not _CK:
        _CK["a"] = mx.fast.metal_kernel(name="ik_draft_cand_a", input_names=["x"],
                                        output_names=["cv", "ci"], source=_CAND_A,
                                        header=_CAND_HEADER)
        _CK["b"] = mx.fast.metal_kernel(name="ik_draft_cand_b",
                                        input_names=["cv", "ci", "lse", "params", "seed"],
                                        output_names=["token", "ids", "logq"], source=_CAND_B,
                                        header=_CAND_HEADER)
    return _CK


def _sample(sampler, logits, lse):
    """One draft token from the best KEEP candidates of ``logits`` (1, V), with their q.

    Two kernels: the survivors of per-thread top-2 / per-threadgroup top-32 selection, then a
    sort and oMLX's candidate sampling rule (top-k <= 32, top-p on the true probabilities,
    temperature, inverse CDF). The candidate set is the row's best 32 except in the rare case
    where one thread holds 3+ of them; q is always exactly the distribution sampled from."""
    import os
    vocab = int(logits.shape[-1])
    if vocab < NBA * 512:
        return _sample_chunked(sampler, logits, lse)
    keep = KEEP
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if 0 < top_k < keep:
        keep = top_k
    top_p = float(getattr(sampler, "top_p", 0.0) or 0.0)
    temp = float(sampler.temp)
    if TUNE["temp_scale"] != 1.0:   # experiments only: q stays exactly what is sampled
        temp *= TUNE["temp_scale"]
    if TUNE["top_p"] is not None:
        top_p = TUNE["top_p"]
    K = _cand_kernels()
    nt = 256
    cv, ci = K["a"](inputs=[logits.reshape(-1)], template=[("V", vocab), ("NBA", NBA), ("NT", nt), ("PER_TG", PER_TG)],
                    grid=(NBA * nt, 1, 1), threadgroup=(nt, 1, 1),
                    output_shapes=[(NBA * PER_TG,), (NBA * PER_TG,)],
                    output_dtypes=[mx.float32, mx.int32])
    nc = NBA * PER_TG
    ns = 1 << (nc - 1).bit_length()
    params = mx.array([top_p, 1.0 / temp], dtype=mx.float32)
    r = os.urandom(8)
    seed = mx.array([int.from_bytes(r[:4], "little"), int.from_bytes(r[4:], "little")], dtype=mx.uint32)
    token, ids, logq = K["b"](
        inputs=[cv, ci, lse.reshape(-1), params, seed],
        template=[("V", vocab), ("NC", nc), ("NS", ns), ("NT", 1024), ("KEEPN", keep),
                  ("TOP_P_ON", int(0.0 < top_p < 1.0))],
        grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(1,), (KEEP,), (KEEP,)], output_dtypes=[mx.int32, mx.int32, mx.float32])
    return token, ids, logq


def _sample_chunked(sampler, logits, lse):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import _chunked_top_k

    cand = _chunked_top_k(logits, CANDIDATES, 64).reshape(-1)          # (C,) vocab ids
    vals = mx.take(logits.reshape(-1), cand)[None] - lse.reshape(1, 1)  # true log-probs
    keep = KEEP
    top_k = int(getattr(sampler, "top_k", 0) or 0)
    if 0 < top_k < keep:
        keep = top_k
    pick, ids, logq = bg._sample_candidates_fused(sampler, vals, keep)
    return mx.take(cand, pick), mx.take(cand, ids), logq.reshape(-1)


def select_markov(markov, logits, anchors, samplers, _orig=None):
    """selection.select_markov for one row with ``_RowLogits``."""
    if not isinstance(logits, _RowLogits):
        return _orig(markov, logits, anchors, samplers)
    if len(samplers) != 1 or markov._step != 0:
        return _orig(markov, logits.dense(), anchors, samplers)
    sampler = samplers[0]
    fn, args = _markov_args(markov)
    steps = logits.length if logits.__dict__.get("all_steps", True) else logits.first
    prev = anchors.reshape(-1)
    state = markov._state
    tokens, ids, logq = [], [], []
    vocab = None
    for step in range(steps):
        emb = markov.markov_w1(prev)
        state, lg, lse = fn(state, emb, markov._hidden[:, step], markov._rows_f, logits.row(step), *args)
        vocab = int(lg.shape[-1])
        if sampler is None:
            prev = mx.argmax(lg, axis=-1)
        else:
            prev, cid, lq = _sample(sampler, lg, lse)
            ids.append(cid)
            logq.append(lq)
        tokens.append(prev)
    markov._state = state
    markov._step += steps
    if sampler is None:
        accept = []
    else:
        accept = _STATE["sparse"](ids, logq, vocab)
        accept._tokens = list(tokens)
    return [(tokens, accept)]


def activate() -> list[str]:
    from omlx.patches.inkling2 import dspark as D
    from omlx.speculative.dflash import drafter as DR
    from omlx.speculative.dflash import selection as SEL

    if _STATE["on"]:
        return []
    _STATE["on"] = True
    _STATE["sparse"] = _sparse_steps_class()

    # predraft/draft tell the model how many positions the cycle evaluates
    def rows_scope(orig, rows_of):
        def wrapped(self, *a, **k):
            m = self.model
            object.__setattr__(m, "_draft_rows", rows_of(self, *a, **k))
            object.__setattr__(m, "_draft_all", bool(self.adaptive))
            try:
                return orig(self, *a, **k)
            finally:
                object.__setattr__(m, "_draft_rows", None)
        return wrapped

    DR.DFlashDrafter.predraft = rows_scope(
        DR.DFlashDrafter.predraft, lambda self, gb, state, *a, **k: self._proposal_count(state))
    DR.DFlashDrafter.draft = rows_scope(
        DR.DFlashDrafter.draft,
        lambda self, jobs, *a, **k: max([self._proposal_count(j[1]) for j in jobs] or [self.depth]))

    orig_logits = D.Inkling2DSparkModel._logits

    def _logits(self, hidden):
        rows = self.__dict__.get("_draft_rows")
        if not rows or int(hidden.shape[0]) != 1:
            return orig_logits(self, hidden)
        out = _RowLogits(hidden, self._lm_head_fn, rows)
        out.all_steps = self.__dict__.get("_draft_all", True)
        return out

    D.Inkling2DSparkModel._logits = _logits
    orig_select = SEL.select_markov
    SEL.select_markov = lambda markov, logits, anchors, samplers: select_markov(
        markov, logits, anchors, samplers, _orig=orig_select)
    log.warning("inkling-kernels: fused DSpark draft tail active")
    return ["fuse"]


def activate_nucleus() -> None:
    """INKLING_DRAFT=nucleus: let oMLX's stochastic verify use its nucleus fast path (top-p on
    each row's 512 likeliest tokens) during predraft cycles too. oMLX turns it off there
    because a miss (a nucleus wider than 512 tokens) also spoils the queued predraft; output
    stays exact either way, since _settled_verify redraws densely on a miss. Logs the miss
    rate every 2000 verifies."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    import compat
    orig_verify = compat.verify_caller(bg._verify_stochastic)   # main drops allow_nucleus
    orig_settle = bg._settled_verify
    stats = {"n": 0, "miss": 0}

    def verify(sampler, combined_lp, drafts, draft_accept_lps, *, allow_nucleus=True):
        return orig_verify(sampler, combined_lp, drafts, draft_accept_lps, allow_nucleus=True)

    def settle(host, *a, **k):
        stats["n"] += 1
        stats["miss"] += 0 if host[-1] else 1
        if stats["n"] % 2000 == 0:
            log.warning("inkling-kernels: nucleus verify misses %d of %d (%.2f%%)",
                        stats["miss"], stats["n"], 100.0 * stats["miss"] / stats["n"])
        return orig_settle(host, *a, **k)

    bg._verify_stochastic = verify
    bg._settled_verify = settle
    log.warning("inkling-kernels: nucleus verify in predraft cycles active")
