#!/usr/bin/env python3
"""Cost of one batched draft (bpredraft._queue -> DFlashDrafter._draft_batched) for B requests (E83).

  source tools/live_env.sh
  $OMLX_PY -I research/batched/draft_cost.py [B ...]        (default 8 16 32)

oMLX's real DSpark drafter (INKLING_DRAFT options and INKLING_DRAFT_BATCH as set) seeded with B requests'
prefill captures (as test_bpredraft.py; INKLING_DRAFT_VEC too); then the predraft of a 3-row verify block for every request, sampled
(top-p 0.95, temperature 1), timed: host graph building (the _queue call), GPU (the sync after it). commit=False
leaves the drafter unchanged, so every repetition drafts the same block.
"""
import os
import sys
import time
import types
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import bpredraft  # noqa: E402
import decode_bench as db  # noqa: E402
import draft_bench  # noqa: E402

BS = [int(b) for b in sys.argv[1:]] or [8, 16, 32]
K, CTX = 2, 600
TEXTS = ["NOTES.md", "moe.py", "postmix.py", "preproj.py", "attnfuse.py", "head2.py", "fullproj.py", "loopmix.py"]
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
if os.environ.get("INKLING_DRAFT"):
    draft_bench.activate_draft(os.environ["INKLING_DRAFT"])
# draftvec replaces the method: before draftbatch wraps it (production: sitecustomize, then conc.py)
if os.environ.get("INKLING_DRAFT_VEC"):
    import draftvec
    draftvec.install()
if os.environ.get("INKLING_DRAFT_BATCH"):
    import draftbatch
    draftbatch.install()
from mlx_lm.sample_utils import make_sampler  # noqa: E402


class _Sampler:
    """mlx_lm's top-p sampler (oMLX's stock draft tail calls it) with the attributes the fused tails read."""
    top_p, temp, top_k, min_p, xtc_probability = 0.95, 1.0, 0, 0.0, 0.0
    _fn = staticmethod(make_sampler(temp=1.0, top_p=0.95))

    def __call__(self, lp):
        return self._fn(lp)


SAMPLER = _Sampler()
bg._resolve_draft_sampler = lambda row_batch, state: SAMPLER
drafter = load_inkling2_dspark_drafter(db.MODEL, model, depth=K, fixed=True)
NB = max(BS)
ids, caps = [], []
for b in range(NB):
    t = tok.encode((HERE / TEXTS[b % len(TEXTS)]).read_text())[(b // len(TEXTS)) * 997:]
    while len(t) < CTX + 41 * b + K + 9:
        t = t + t
    t = t[:CTX + 41 * b + K + 9]
    res = bg._call_backbone_captured(model, mx.array([t]), make_prompt_cache(model),
                                     capture_layer_ids=drafter.target_layer_ids)
    mx.eval(res[3])
    ids.append(t)
    caps.append(res[3])
start = [CTX + 41 * b for b in range(NB)]


def timed(fn, reps=15):
    host, total = [], []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        mx.synchronize()
        t2 = time.perf_counter()
        host.append(t1 - t0)
        total.append(t2 - t0)
    return sorted(total)[reps // 2], sorted(host)[reps // 2]


for B in BS:
    states = [types.SimpleNamespace(uid=1000 * B + b, draft_sampler=SAMPLER, depth=K, controller=None, stats=None,
                                    drafts=None, draft_accept_lps=None) for b in range(B)]
    for b, s in enumerate(states):
        drafter.seed(s.uid, [c[:, :start[b]] for c in caps[b]])
    drafter.draft([(None, s, None, mx.array([ids[b][start[b] - 1]]), None) for b, s in enumerate(states)])
    mx.eval([s.drafts for s in states])
    blocks = [[c[:, start[b]:start[b] + K + 1] for c in caps[b]] for b in range(B)]
    captured = [mx.concatenate([blocks[b][li] for b in range(B)], axis=0) for li in range(len(caps[0]))]
    rows = [(b, None, states[b]) for b in range(B)]
    counts = mx.array([1 + b % (K + 1) for b in range(B)], dtype=mx.int32)
    anchors = mx.array([ids[b][start[b] + 1] for b in range(B)], dtype=mx.int32)
    mx.eval(captured, counts, anchors)

    def one():
        pre, why = bpredraft._queue(drafter, rows, captured, counts, anchors, False)
        assert pre is not None, why
        drafter._predraft = None

    t, h = timed(one)
    print(f"{B} requests: batched predraft {1e3 * t:.2f} ms (host graph {1e3 * h:.2f}; GPU after it {1e3 * (t - h):.2f})",
          flush=True)
    drafter.release([s.uid for s in states]) if hasattr(drafter, "release") else None
