#!/usr/bin/env python3
"""Predraft GPU time of the DSpark drafter with a shorter mask block (Fable 7, wave alpha).

  source ~/src/inkling-kernels/tools/live_env.sh
  FABLE_DRAFT_BLOCK=N ~/.local/share/uv/tools/omlx/bin/python -I tests/draft_block_bench.py \
      --kernels $LIVE_KERNELS --draft fuse,head4,fold8,layers4 [--n 150]

FABLE_DRAFT_BLOCK=N builds the drafter with block_size N (anchor + N - 2 masks; the trained block
is 8) instead of the checkpoint's; unset = stock. The repo's draft_bench.py does the timing; this
wrapper only swaps the block size, loads the Intuit drafter weights (INKLING_DSPARK_WEIGHTS) and
the vocabulary shortlist (INKLING_DRAFT_SHORTLIST) as the server does. DSpark's block attention is
bidirectional, so a shorter block changes the proposals (acceptance must be checked by a capture).
"""
import os
import sys
from pathlib import Path

REPO = Path(os.environ.get("FABLE_REPO") or Path.home() / "src/inkling-kernels")
sys.path.insert(0, str(REPO))
N = int(os.environ.get("FABLE_DRAFT_BLOCK", "0") or 0)

import omlx.patches.inkling2.dspark as DS  # noqa: E402

if N:
    def wrap(model, source_path, depth=None, fixed=False):
        from omlx.speculative.dflash import DFlashDrafter

        d = DFlashDrafter(model, block_size=N, source_path=source_path, adaptive=not fixed,
                          mask_embedding=model.mask_embed)
        if depth:
            d.depth = max(1, min(d.depth, int(depth)))
        d.context_copy = True
        print(f"drafter block_size {N} (trained {model.config.block_size}), depth {d.depth}", flush=True)
        return d

    DS.wrap_inkling2_dspark = wrap

if os.environ.get("INKLING_DSPARK_WEIGHTS"):
    import draftw

    draftw.activate()

import draft_bench  # noqa: E402

_orig = draft_bench.activate_draft


def activate_draft(opts):
    _orig(opts)
    if os.environ.get("INKLING_DRAFT_SHORTLIST"):
        import draftshort

        draftshort.activate(os.environ["INKLING_DRAFT_SHORTLIST"])


draft_bench.activate_draft = activate_draft
draft_bench.main()
