#!/usr/bin/env python3
"""INKLING_NATIVE_MIXED in the batched draft tail (draftbatch.py): a batched predraft whose rows are greedy and
sampled requests, against the same predraft with every row sampled and with every row greedy (same seeds).

- a sampled row's drafts and sparse q are bit-identical to its drafts in the batch of sampled requests;
- a greedy row's drafts are those of the batch of greedy requests, and it has no q;
- the mixed batch is taken by the batched tail (no fallback to oMLX's dense path), and with the switch off it is not.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_draftmixed.py [B ...]        (default 8 9 13)
"""
import os
import random
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
BS = [int(b) for b in sys.argv[1:]] or [8, 9, 13]
os.environ["INKLING_NATIVE_MIXED"] = "1"
import mlx.core as mx  # noqa: E402

sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
_rng = [random.Random(1234)]
os.urandom = lambda n: bytes(_rng[0].getrandbits(8) for _ in range(n))   # the same seeds in every run
import bpredraft  # noqa: E402
import decode_bench as db  # noqa: E402
import draft_bench  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402
from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
draft_bench.activate_draft(os.environ["INKLING_DRAFT"])
import draftvec  # noqa: E402
draftvec.install()
import draftbatch  # noqa: E402
draftbatch.install()


class _Sampler:
    top_p, temp, top_k, min_p, xtc_probability = 0.95, 1.0, 0, 0.0, 0.0
    _fn = staticmethod(make_sampler(temp=1.0, top_p=0.95))

    def __call__(self, lp):
        return self._fn(lp)


SAMPLER = _Sampler()
bg._resolve_draft_sampler = lambda row_batch, state: state.draft_sampler
K, CTX = 2, 500
drafter = load_inkling2_dspark_drafter(db.MODEL, model, depth=K, fixed=True)
TEXTS = ["NOTES.md", "moe.py", "postmix.py", "preproj.py", "attnfuse.py", "head2.py", "fullproj.py", "loopmix.py"]
PASSED = FAILED = 0


def check(name, ok, note=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
    else:
        FAILED += 1
        print(f"FAIL {name} {note}")


def run(states, captured, counts, anchors, kinds, read=True):
    """One batched predraft with each row greedy (kinds[b] true) or sampled; the drafter is left as it was."""
    for s, g in zip(states, kinds):
        s.draft_sampler = None if g else SAMPLER
    _rng[0] = random.Random(1234)
    pre, why = bpredraft._queue(drafter, [(b, None, s) for b, s in enumerate(states)], captured, counts, anchors, False)
    assert pre is not None, why
    out = []
    for b, (tokens, q) in enumerate(pre.proposals if read else ()):
        n = drafter._proposal_count(states[b])
        t = mx.concatenate(tokens[:n]) if isinstance(tokens, list) else tokens
        mx.eval(t)
        row = [np.array(t.reshape(-1))]
        if not kinds[b]:
            qi, ql = q[:n].ids, q[:n].logq
            mx.eval(qi, ql)
            row += [np.array(qi), np.array(ql.astype(mx.float32))]
        else:
            row.append(q)
        out.append(row)
    drafter._predraft = None
    return out


for B in BS:
    states, caps, ids, start = [], [], [], []
    for b in range(B):
        t = tok.encode((HERE / TEXTS[b % len(TEXTS)]).read_text())[(b // len(TEXTS)) * 997:]
        while len(t) < CTX + 37 * b + K + 9:
            t = t + t
        t = t[:CTX + 37 * b + K + 9]
        res = bg._call_backbone_captured(model, mx.array([t]), make_prompt_cache(model),
                                         capture_layer_ids=drafter.target_layer_ids)
        mx.eval(res[3])
        caps.append(res[3]); ids.append(t); start.append(CTX + 37 * b)
        st = types.SimpleNamespace(uid=1000 * B + b, draft_sampler=SAMPLER, depth=K, controller=None, stats=None,
                                   drafts=None, draft_accept_lps=None)
        states.append(st)
        drafter.seed(st.uid, [c[:, :start[b]] for c in caps[b]])
    drafter.draft([(None, s, None, mx.array([ids[b][start[b] - 1]]), None) for b, s in enumerate(states)])
    mx.eval([s.drafts for s in states])
    captured = [mx.concatenate([caps[b][li][:, start[b]:start[b] + K + 1] for b in range(B)], axis=0)
                for li in range(len(caps[0]))]
    counts = mx.array([1 + b % (K + 1) for b in range(B)], dtype=mx.int32)
    anchors = mx.array([ids[b][start[b] + 1] for b in range(B)], dtype=mx.int32)
    sampled = run(states, captured, counts, anchors, [False] * B)
    greedy = run(states, captured, counts, anchors, [True] * B)
    for name, kinds in (("every third row greedy", [b % 3 == 1 for b in range(B)]), ("one greedy row", [b == B - 1 for b in range(B)]),
                        ("one sampled row", [b != 0 for b in range(B)])):
        fallbacks = draftbatch.STATS["fallback"]
        mixed = run(states, captured, counts, anchors, kinds)
        check(f"B={B}, {name}: taken by the batched tail", draftbatch.STATS["fallback"] == fallbacks)
        for b, g in enumerate(kinds):
            if g:
                check(f"B={B}, {name}: greedy row {b} as in the greedy batch", np.array_equal(mixed[b][0], greedy[b][0]) and mixed[b][1] == [],
                      (mixed[b][0], greedy[b][0]))
            else:
                check(f"B={B}, {name}: sampled row {b} as in the sampled batch",
                      all(np.array_equal(x, y) for x, y in zip(mixed[b], sampled[b])), (mixed[b][0], sampled[b][0]))
    check(f"B={B}: sampled and greedy drafts differ somewhere (the comparison says something)",
          any(not np.array_equal(sampled[b][0], greedy[b][0]) for b in range(B)))
    draftbatch.MIXED = False
    fallbacks = draftbatch.STATS["fallback"]
    run(states, captured, counts, anchors, [b % 3 == 1 for b in range(B)], read=False)
    check(f"B={B}: with the switch off a mixed batch is oMLX's", draftbatch.STATS["fallback"] == fallbacks + 1)
    draftbatch.MIXED = True
    drafter.release([s.uid for s in states])
print(f"{PASSED} passed, {FAILED} failed")
print("PASS" if FAILED == 0 else "FAIL")
sys.exit(1 if FAILED else 0)
