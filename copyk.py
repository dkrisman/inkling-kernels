"""Copy-aware draft depth for DSpark cycles (``INKLING_COPY_K``).

oMLX's DSpark cycle lets a context copy (prompt lookup: the tokens that followed the longest
earlier match, >= 12 tokens, of the context tail) replace the drafter's block only when the copy
fills the block exactly: at fixed depth 2, two copied tokens. Copies of repeated text are long and
nearly always accepted (85-91% per token on an edit task), so a cycle that has a copy can afford a
deeper verify window than a DSpark cycle: a 4th verify row costs ~2.06 ms (a token is worth ~6.6 ms
of cycle), and a copy's third token lands ~60-70% of the time.

Here a cycle with a copy match proposes up to ``K`` copied tokens (any copy of 2..K tokens replaces
the block; verbatim wide copies keep oMLX's rule). DSpark cycles are unchanged. A copy is a draft
whose q puts all its mass on the copied token, verified by the same exact acceptance rule, so the
output distribution is unchanged. ``STATS`` counts copy cycles by length and accepted tokens.

Live with K=7 (8-row copy windows) on top of the wide verify fast path (INKLING_WIDE_ROWS=16: an
8-row block is 23 ms instead of 33): edit task +6.7% (176.3 -> 188.1 tok/s), copy cycles take 6.5
of 8 drafts. With the old 4-row limits K=3 was the most that fit and gained ~0.7% (noise).
"""

from __future__ import annotations

import collections
import logging
import os

log = logging.getLogger("inkling_kernels")
K = int(os.environ.get("INKLING_COPY_K", "3"))
STATS = {"by_len": collections.Counter(), "acc_by_len": collections.Counter(), "cycles": 0}
_DONE = False
# INKLING_COPY_TIERS="12:7,6:3": a match of >= 12 tokens copies up to 7, >= 6 up to 3 (oMLX: >= 12 -> 7).
# Verbatim wide copies (64-token match after a copy accepted whole) keep oMLX's rule.
TIERS = sorted(((int(a), int(b)) for a, b in (t.split(":") for t in os.environ.get("INKLING_COPY_TIERS", "").split(",") if t)),
               reverse=True)


def _tiered_propose(cc) -> None:
    """ContextCopy.propose with the entry threshold and copy length set by match length (TIERS);
    the matching itself is oMLX's (3-gram index, 32 most recent occurrences, up to 64 tokens)."""
    import numpy as np
    enter = TIERS[-1][0]

    def propose(self, limit, wide_limit=None):
        if self._quiet:
            self._quiet -= 1
            return []
        ids = self._ids
        n = len(ids)
        if limit < cc._MIN_COPY or n <= enter:
            return []
        key = cc._key(ids[-3], ids[-2], ids[-1])
        candidates = list(reversed(self._recent.get(key, ())))
        if len(candidates) < cc._CANDIDATES:
            lo = int(np.searchsorted(self._sorted_keys, key, "left"))
            hi = int(np.searchsorted(self._sorted_keys, key, "right"))
            lo = max(lo, hi - (cc._CANDIDATES - len(candidates)))
            candidates.extend(reversed(self._sorted_ends[lo:hi].tolist()))
        best_end, best_len = -1, 0
        tail = n - 1
        for end in candidates[:cc._CANDIDATES]:
            if end >= tail:
                continue
            length = 3
            cap = min(cc._MAX_MATCH, end + 1)
            while length < cap and ids[end - length] == ids[tail - length]:
                length += 1
            if length > best_len:
                best_end, best_len = end, length
                if length == cc._MAX_MATCH:
                    break
        tier = next((take for lo_, take in TIERS if best_len >= lo_), 0)
        if not tier:
            return []
        if self._wide_window and self._wide and best_len == cc._MAX_MATCH:
            take = min(limit if wide_limit is None else wide_limit, cc.MAX_COPY)
        else:
            take = min(limit, tier)
        copied = ids[best_end + 1: best_end + 1 + take]
        return copied if len(copied) >= cc._MIN_COPY else []

    cc.ContextCopy.propose = propose
    log.warning("inkling-kernels: context copy tiers %s", TIERS)


def activate(k: int | None = None) -> None:
    global _DONE, K
    if k is not None:
        K = k
    if _DONE or K <= 2:
        return
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.patches.mlx_lm_mtp import context_copy as cc

    orig = bg._context_copy_drafts

    def drafts(gen_batch, state, committed_ids, block=None):
        # block is given only on block-drafter (DSpark) cycles; chain cycles keep oMLX's rule
        if block is None or block >= K:
            return orig(gen_batch, state, committed_ids, block)
        # as oMLX's _context_copy_drafts with a DSpark block, but a copy of 2..K tokens is used
        if state.context_copy is None:
            cap = bg._max_verify_rows(gen_batch.model)
            state.context_copy = cc.ContextCopy(
                wide_window=(cap > cc.MAX_COPY if cap is not None else bg._row_exact_verify(gen_batch.model)))
        copier = state.context_copy
        state.copy_untimed = copier.extend(gen_batch.tokens[0], committed_ids)
        room = gen_batch.max_tokens[0] - gen_batch._num_tokens[0] - len(committed_ids) - 1
        if copier.wide_window:
            copied = copier.propose(min(room, K), wide_limit=room)
            if len(copied) > K:
                return copied
        else:
            copied = copier.propose(min(room, K))
        return copied if block <= len(copied) <= K else []

    bg._context_copy_drafts = drafts

    orig_observe = cc.ContextCopy.observe

    def observe(self, accepted, drafted):
        STATS["cycles"] += 1
        STATS["by_len"][drafted] += 1
        STATS["acc_by_len"][drafted] += accepted
        if STATS["cycles"] % 500 == 0:
            parts = ", ".join(f"{n}: {STATS['by_len'][n]} cycles, {STATS['acc_by_len'][n] / STATS['by_len'][n]:.2f} accepted"
                              for n in sorted(STATS["by_len"]))
            log.warning("inkling-kernels: copy cycles by length (K=%d): %s", K, parts)
        return orig_observe(self, accepted, drafted)

    cc.ContextCopy.observe = observe
    if TIERS:
        _tiered_propose(cc)
    dump =os.environ.get("INKLING_COPY_DUMP")
    if dump:   # offline analysis: save each request's committed token history (tools/copy_sim.py)
        import numpy as np
        orig_extend = cc.ContextCopy.extend

        def extend(self, history, committed):
            r = orig_extend(self, history, committed)
            n = len(self._ids)
            if n - self.__dict__.get("_dumped", 0) >= 256:
                self._dumped = n
                np.save(os.path.join(dump, f"seq_{os.getpid()}_{id(self):x}.npy"), np.asarray(self._ids, dtype=np.int32))
            return r

        cc.ContextCopy.extend = extend
    _DONE = True
