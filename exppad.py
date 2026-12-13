"""Pad mid-sized batched expert blocks onto oMLX's batched expert path (INKLING_EXPERT_PAD=MIN_PAIRS).

oMLX's Inkling2Experts.routes runs the routed (row, expert) pairs one pair at a time below
verify_experts.PAIRS_PER_EXPERT * experts pairs (512 for 128 experts), and through its batched (sorted)
path from there. In a batched verify forward (oMLX's batched MTP, INKLING_CONC_BATCH) 36-63 rows touch
nearly every expert, and the per-pair path costs up to ~1.4 ms per layer visit where the batched path costs
~0.95 (research/batched/expert_bench.py). Here a block of MIN_PAIRS..511 pairs is padded to 512 pairs with
dummy rows that repeat already-routed rows (same experts, so no new expert weights are read) and zero
weights; the dummy rows' outputs are dropped. Each real row then gets the arithmetic oMLX's batched path
gives it at 22+ requests. Row-exact (armed) verify blocks and decode steps are left alone.
"""
from __future__ import annotations

import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
MIN_PAIRS = int(os.environ.get("INKLING_EXPERT_PAD", "0") or 0)
STATS = {"padded": 0, "rows": 0}
HINTS = frozenset(("batched", "s13"))   # keywords of oMLX's routes this replacement knows how to treat


def install() -> bool:
    if MIN_PAIRS <= 0:
        return False
    from omlx.patches.inkling2 import model as M
    from omlx.patches.inkling2 import verify_experts as VE
    if getattr(M.Inkling2Experts.routes, "_ik_pad", False):
        return True
    orig = M.Inkling2Experts.routes

    # oMLX 0.8.5: sorted_rows=True asks for (z, rows); the padded block is returned in route order (rows None).
    # Keywords a later oMLX adds: `batched` (which of its kernels) goes on with the padded block; `s13` (the w13
    # tensor scale per route, computed ahead) is per row, so the padded call leaves it out and oMLX computes it
    # for the padded routes. Any other new keyword leaves the whole call to oMLX.
    def routes(self, x, inds, call=None, sorted_rows=False, **kw):
        if kw.keys() <= HINTS and call is None and inds.ndim == 2 and not M.is_row_exact_armed():
            rows, k = int(inds.shape[0]), int(inds.shape[1])
            target = VE.PAIRS_PER_EXPERT * int(self.w13.weight.shape[0])
            if MIN_PAIRS <= rows * k < target and x.shape[0] == rows:
                need = -(-target // k) - rows
                reps = -(-need // rows)
                xp = mx.concatenate([x] * (reps + 1), axis=0)[:rows + need]
                ip = mx.concatenate([inds] * (reps + 1), axis=0)[:rows + need]
                STATS["padded"] += 1
                STATS["rows"] += rows
                z = orig(self, xp, ip, **{name: v for name, v in kw.items() if name != "s13"})[:rows]
                return (z, None) if sorted_rows else z
        return orig(self, x, inds, call, **(dict(kw, sorted_rows=True) if sorted_rows else kw))

    routes._ik_pad = True
    M.Inkling2Experts.routes = routes
    log.warning("inkling-kernels: expert pad: batched expert blocks of %d-%d pairs padded onto oMLX's batched path",
                MIN_PAIRS, 4 * 128 - 1)
    return True
