#!/usr/bin/env python3
"""draftvec: oMLX's batched draft with vectorized ring writes against oMLX's own, at the drafter.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_draftvec.py [B] [rounds]        (defaults 12 requests, 16 rounds)

Two copies of oMLX's real DSpark drafter (INKLING_DRAFT options applied), seeded with the same B requests' prefill
captures (as test_bpredraft.py); copy 0 drafts with oMLX's _draft_batched, copy 1 with draftvec's. Every round each
request commits a scripted count m + 1 (m = 0..2) of real captured rows ending in an anchor, both copies draft
(greedy), then the predraft path (bpredraft._queue, commit=False) runs on both too. Compared every round: drafts,
per-request bookkeeping, the cohort's positions and ring keys/values (all slots), and the predraft's drafts.
INKLING_DRAFT_ATTN is held off here (its kernel differs from SDPA by design; test_draftattn.py).
"""
import os
import sys
import types
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import bpredraft  # noqa: E402
import decode_bench as db  # noqa: E402
import draft_bench  # noqa: E402

B = int(sys.argv[1]) if len(sys.argv) > 1 else 12
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
K = 2
CTX = 600
TEXTS = ["NOTES.md", "moe.py", "postmix.py", "preproj.py", "attnfuse.py", "head2.py", "fullproj.py", "loopmix.py"]
KERNELS = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2.dspark import load_inkling2_dspark_drafter  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, KERNELS)
if os.environ.get("INKLING_DRAFT"):
    draft_bench.activate_draft(os.environ["INKLING_DRAFT"])
bg._is_greedy = lambda gb: True
drafters = [load_inkling2_dspark_drafter(db.MODEL, model, depth=K, fixed=True) for _ in range(2)]
import draftvec  # noqa: E402
drafters[1]._draft_batched = types.MethodType(draftvec.build(), drafters[1])
# the comparison is of the vectorized writes alone: draftattn's kernel (INKLING_DRAFT_ATTN, in live_env) is not
# bit-identical to SDPA by design (test_draftattn.py checks it), so the rebuilt function keeps oMLX's SDPA here
from omlx.speculative.dflash import drafter as _DR  # noqa: E402
_DR._IK_ATTN = False

ids, caps = [], []
for b in range(B):
    t = tok.encode((HERE / TEXTS[b % len(TEXTS)]).read_text())[(b // len(TEXTS)) * 997:]
    n = CTX + 41 * b + ROUNDS * (K + 1) + 8
    while len(t) < n:
        t = t + t
    t = t[:n]
    res = bg._call_backbone_captured(model, mx.array([t]), make_prompt_cache(model),
                                     capture_layer_ids=drafters[0].target_layer_ids)
    mx.eval(res[3])
    ids.append(t)
    caps.append(res[3])
start = [CTX + 41 * b for b in range(B)]


def new_state(b):
    return types.SimpleNamespace(uid=b, draft_sampler=None, depth=K, controller=None, stats=None,
                                 drafts=None, draft_accept_lps=None)


states = [[new_state(b) for b in range(B)] for _ in range(2)]
for d, sts in zip(drafters, states):
    for b in range(B):
        d.seed(b, [c[:, :start[b]] for c in caps[b]])
    d.draft([(None, sts[b], None, mx.array([ids[b][start[b] - 1]]), None) for b in range(B)])
    mx.eval([s.drafts for s in sts])

pos = list(start)
bad, checks, first = 0, 0, None


def check(name, ok, rnd):
    global bad, checks, first
    checks += 1
    if not ok:
        bad += 1
        if first is None:
            first = (rnd, name)


def same(a, b):
    mx.eval(a, b)
    return a.shape == b.shape and bool(mx.array_equal(a, b).item())


for rnd in range(ROUNDS):
    ms = [(rnd * 3 + b * 5 + rnd // 2) % (K + 1) for b in range(B)]
    blocks = [[c[:, pos[b]:pos[b] + K + 1] for c in caps[b]] for b in range(B)]
    anchors = [ids[b][pos[b] + ms[b] + 1] for b in range(B)]
    committed = [mx.array(ids[b][pos[b] + 1:pos[b] + ms[b] + 1] + [anchors[b]], dtype=mx.uint32) for b in range(B)]
    # predraft on both copies first (commit=False must leave both unchanged)
    captured = [mx.concatenate([blocks[b][li] for b in range(B)], axis=0) for li in range(len(caps[0]))]
    counts = mx.array(ms, dtype=mx.int32) + 1
    pres = []
    for d, sts in zip(drafters, states):
        pre, why = bpredraft._queue(d, [(b, None, sts[b]) for b in range(B)], captured, counts,
                                    mx.array(anchors, dtype=mx.int32), True)
        assert pre is not None, why
        d._predraft = None
        pres.append(pre)
    for (ta, _), (tb, _) in zip(pres[0].proposals, pres[1].proposals):
        check("predraft drafts", same(mx.concatenate(ta) if isinstance(ta, list) else ta,
                                      mx.concatenate(tb) if isinstance(tb, list) else tb), rnd)
    check("predraft pos", same(pres[0].pos, pres[1].pos), rnd)
    for ka, kb in zip(pres[0].keys + pres[0].values, pres[1].keys + pres[1].values):
        check("predraft rings", same(ka, kb), rnd)
    for d, sts in zip(drafters, states):
        d.draft([(None, sts[b], [c[:, :ms[b] + 1] for c in blocks[b]], committed[b], None) for b in range(B)])
    for b in range(B):
        check("drafts", same(states[0][b].drafts, states[1][b].drafts), rnd)
        ra, rb = drafters[0]._rows[b], drafters[1]._rows[b]
        check("rows", (ra.fed, ra.end, ra.pending_len, ra.history_len) == (rb.fed, rb.end, rb.pending_len, rb.history_len), rnd)
    ca, cb = drafters[0]._cohort, drafters[1]._cohort
    check("pos", same(ca.pos, cb.pos), rnd)
    for ka, kb in zip(ca.keys + ca.values, cb.keys + cb.values):
        check("rings", same(ka, kb), rnd)
    for b in range(B):
        pos[b] += ms[b] + 1

print(f"{B} requests, {ROUNDS} rounds: {checks - bad} of {checks} checks equal")
if first:
    print(f"first difference: round {first[0]}, {first[1]}")
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
