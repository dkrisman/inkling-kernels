"""Drafter vocabulary shortlist for Inkling 2's DSpark draft path (INKLING_DRAFT_SHORTLIST=ids.npy[,EXTRA]).

Each draft position runs the drafter's LM head (4-bit, 201k rows), the Markov fold matmul (8-bit,
201k rows) and the candidate kernels over the whole vocabulary, although almost all of the
target's probability lands on a few tens of thousands of tokens. Here those three run over a
compact vocabulary instead (FR-Spec, Zhao et al. 2025):

- a static list (``ids.npy``: int token ids, e.g. tools/make_shortlist.py --mass), plus
- up to EXTRA (default 2048) tokens of the current request's history (prompt and output so far)
  that the static list misses: names, identifiers and foreign-script tokens the request uses.

Tables are row gathers of the full ones (head, fold matrix and biases), rebuilt when the
history adds a token outside the set; unused slots get logit -inf. Drafts and their q are
mapped back to vocabulary ids, so the verifier sees an ordinary sparse q with q = 0 outside the
set: the output distribution stays exact, only the proposals change. The target's own LM head
is untouched. Needs draftfuse (INKLING_DRAFT=fuse); history comes from context copy
(INKLING_COPY_K), without it only the static list is used. Single-stream (batch-1) drafts only;
anything else takes the full-vocabulary path.
"""

from __future__ import annotations

import copy
import logging
import os
import threading

import mlx.core as mx
import numpy as np

log = logging.getLogger("inkling_kernels")

_S: dict = {"short": None}


class Shortlist:
    """Static ids plus a per-request set of extra history tokens, as compact-vocabulary tables."""

    def __init__(self, ids, vocab: int, extra: int):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        self.vocab = int(vocab)
        self.static = np.unique(ids[(ids >= 0) & (ids < vocab)]).astype(np.int32)
        self.cap = int(extra)
        self.member = np.zeros(self.vocab, dtype=bool)
        self.member[self.static] = True
        self.extra: list[int] = []
        self.ctx_key = None
        self.ctx_len = 0
        self.version = 0
        self.size = len(self.static) + self.cap
        self._built = -1
        self._tab = None
        self.rebuilds = 0

    def reset(self) -> None:
        if self.extra:
            self.member[np.asarray(self.extra, dtype=np.int64)] = False
            self.extra = []
            self.version += 1
        self.ctx_len = 0

    def note_history(self, key, ids) -> None:
        """Add the request's history tokens (prompt + committed output) missing from the set."""
        if key != self.ctx_key or len(ids) < self.ctx_len:
            self.reset()
            self.ctx_key = key
        new = ids[self.ctx_len:]
        self.ctx_len = len(ids)
        if not len(new) or len(self.extra) >= self.cap:
            return
        a = np.asarray(new, dtype=np.int64)
        a = a[(a >= 0) & (a < self.vocab)]
        a = a[~self.member[a]]
        if not a.size:
            return
        _, first = np.unique(a, return_index=True)       # first occurrences, in history order
        a = a[np.sort(first)][: self.cap - len(self.extra)]
        self.extra.extend(a.tolist())
        self.member[a] = True
        self.version += 1

    def cmap(self) -> tuple[np.ndarray, np.ndarray]:
        n_e = len(self.extra)
        m = np.zeros(self.size, dtype=np.int32)
        m[: len(self.static)] = self.static
        m[len(self.static): len(self.static) + n_e] = self.extra
        live = np.zeros(self.size, dtype=bool)
        live[: len(self.static) + n_e] = True
        return m, live

    def tables(self, head_q, markov):
        """(cmap, head params, Markov step args) on the compact vocabulary, rebuilt on change."""
        if self._built == self.version and self._tab is not None and self._tab[0] is markov:
            return self._tab[1]
        m, live = self.cmap()
        cm = mx.array(m)
        w, s, b, gs, bits, mode = head_q
        head = (w[cm], None if s is None else s[cm], None if b is None else b[cm], gs, bits, mode)
        fq = getattr(markov, "_fold_q", None)
        if fq is not None:
            fold = (fq[0][cm], fq[1][cm], fq[2][cm])
        else:
            z = mx.zeros((1,), dtype=mx.bfloat16)
            fold = (markov._fold_weight[cm], z, z)
        fbias = markov._fold_bias
        fbias = fbias[cm] if fbias.ndim and fbias.shape[-1] == self.vocab else fbias
        vb = markov._vocab_bias
        vb = mx.zeros((self.size,), dtype=mx.float32) if vb is None else (
            vb.astype(mx.float32)[cm] if vb.ndim and vb.shape[-1] == self.vocab else
            mx.broadcast_to(vb.astype(mx.float32), (self.size,)))
        vb = mx.where(mx.array(live), vb, -mx.inf)
        key = (markov.rank, float(markov._softcap or 0.0), fq is not None)
        from draftfuse import _STEP_FNS, _markov_step_fn
        fn = _STEP_FNS.get(key)
        if fn is None:
            fn = _STEP_FNS[key] = _markov_step_fn(*key)
        args = (markov.rnn_proj.weight, markov.rnn_proj.bias, *fold, fbias, vb)
        mx.eval(cm, [x for x in head[:3] if x is not None], fold, fbias, vb)
        tab = (cm, head, fn, args)
        self._tab = (markov, tab)
        self._built = self.version
        self.rebuilds += 1
        return tab


def _head_fn(head):
    w, s, b, gs, bits, mode = head
    if s is None:
        return lambda h: h @ w.T
    if mode == "affine":
        return lambda h: mx.quantized_matmul(h, w, s, b, transpose=True, group_size=gs, bits=bits)
    return lambda h: mx.quantized_matmul(h, w, s, b, transpose=True, group_size=gs, bits=bits, mode=mode)


def _head_params(model):
    """The drafter's LM head as (w, scales, biases, group_size, bits, mode)."""
    q = model.__dict__.get("_head_q")      # draftq head4
    if q is not None:
        return q
    head = model.__dict__.get("_ik_target_head")
    if head is None:
        return None
    if hasattr(head, "scales"):
        return (head.weight, head.scales, head.get("biases"), head.group_size, head.bits,
                getattr(head, "mode", "affine"))
    return (head.weight, None, None, 0, 0, "")


_TS = threading.local()


def _short():
    """The shortlist for this thread. With whole-cycle lanes (conc.py marks its threads ``_TS.lane``) each
    lane thread drafts from its own copy: the history slots and compact tables follow the requests that
    lane runs instead of being rebuilt whenever another thread's request drafts. Other threads
    (oMLX's engine thread) use the shared one, as before."""
    base = _S["short"]
    if base is None or not getattr(_TS, "lane", False):
        return base
    mine = getattr(_TS, "short", None)
    if mine is None or mine[0] is not base:
        clone = copy.copy(base)
        clone.member = base.member.copy()
        clone.extra = list(base.extra)
        clone._tab, clone._built, clone.rebuilds = None, -1, 0
        mine = _TS.short = (base, clone)
    return mine[1]


MAP_HOOK = None   # called as (compact ids, vocabulary ids, compact->vocab map, V) per sampled step


def activate(spec: str) -> list[str]:
    from omlx.patches.inkling2 import dspark as D
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    import draftfuse as F

    if not F._STATE["on"]:
        raise RuntimeError("INKLING_DRAFT_SHORTLIST needs INKLING_DRAFT=fuse")
    path, _, extra = spec.partition(",")
    ids = np.load(os.path.expanduser(path))
    extra = int(extra or os.environ.get("INKLING_DRAFT_SHORTLIST_EXTRA", "2048"))
    M = D.Inkling2DSparkModel

    orig_bind = M.bind

    def bind(self, target):
        out = orig_bind(self, target)
        object.__setattr__(self, "_ik_target_head", target.lm_head)
        vocab = int(target.lm_head.weight.shape[0])
        if _S["short"] is None or _S["short"].vocab != vocab:
            _S["short"] = Shortlist(ids, vocab, extra)
            log.warning("inkling-kernels: drafter shortlist %d static + %d history slots of %d",
                        len(_S["short"].static), extra, vocab)
        return out

    M.bind = bind

    class ShortRows(F._RowLogits):
        """Compact-vocabulary rows for the fused draft; ``dense`` gives full-vocabulary logits
        (the fallback path)."""

        def __init__(self, hidden, first, model, short, tab):
            self.tab, self.full_head = tab, model._lm_head_fn
            super().__init__(hidden, _head_fn(tab[1]), first)

        def dense(self):
            return self.full_head(self.hidden)

    orig_logits = M._logits

    def _logits(self, hidden):
        out = orig_logits(self, hidden)
        short = _short()
        if short is None or type(out) is not F._RowLogits:
            return out
        hq = _head_params(self)
        markov = getattr(self, "markov_head", None)
        if hq is None or markov is None:
            return out
        tab = short.tables(hq, markov)
        rows = ShortRows(out.hidden, out.first, self, short, tab)
        rows.all_steps = out.__dict__.get("all_steps", True)
        rows.markov = markov
        return rows

    M._logits = _logits

    orig_select = F.select_markov

    def select_markov(markov, logits, anchors, samplers, _orig=None):
        if not isinstance(logits, ShortRows):
            return orig_select(markov, logits, anchors, samplers, _orig=_orig)
        if len(samplers) != 1 or markov._step != 0 or logits.markov is not markov:
            return _orig(markov, logits.dense(), anchors, samplers)
        sampler = samplers[0]
        cm, _, fn, args = logits.tab
        steps = logits.length if logits.__dict__.get("all_steps", True) else logits.first
        prev = anchors.reshape(-1)
        state = markov._state
        tokens, ids, logq = [], [], []
        for step in range(steps):
            emb = markov.markov_w1(prev)
            state, lg, lse = fn(state, emb, markov._hidden[:, step], markov._rows_f, logits.row(step), *args)
            if sampler is None:
                prev = mx.take(cm, mx.argmax(lg, axis=-1))
            else:
                c, cid, lq = F._sample(sampler, lg, lse)
                prev = mx.take(cm, c)
                ids.append(mx.take(cm, cid))
                if MAP_HOOK is not None:          # replaycap: the candidates' vocabulary ids
                    MAP_HOOK(cid, ids[-1], cm, _short().vocab)
                logq.append(lq)
            tokens.append(prev)
        markov._state = state
        markov._step += steps
        if sampler is None:
            accept = []
        else:
            accept = F._STATE["sparse"](ids, logq, _short().vocab)
            accept._tokens = list(tokens)
        return [(tokens, accept)]

    F.select_markov = select_markov   # draftfuse's selection hook looks this name up per call

    orig_cycle = bg._run_verify_cycle_chain

    def cycle(gen_batch, state, **kw):
        short = _short()
        cc = getattr(state, "context_copy", None)
        if short is not None and cc is not None:
            h = getattr(cc, "_ids", None)
            if h is not None:
                short.note_history(id(cc), h)
        return orig_cycle(gen_batch, state, **kw)

    bg._run_verify_cycle_chain = cycle
    log.warning("inkling-kernels: drafter shortlist from %s (+%d history slots)", path, extra)
    return ["shortlist"]
