#!/usr/bin/env python3
"""Batched predraft (bpredraft.py) against oMLX's own batched draft, at the drafter.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_bpredraft.py [B] [rounds]        (defaults 12 requests, 16 rounds)

Two copies of oMLX's real DSpark drafter (INKLING_DRAFT options applied), each seeded with the same B
requests' prefill captures (different texts and lengths). Every round each request "verifies" a 3-row block
(real captures of the following text) and commits a scripted, request-dependent count m + 1 (m = 0..2) ending
in an anchor token:
  reference  DFlashDrafter.draft on the committed rows (what oMLX's batched step runs after the host read)
  predraft   bpredraft._queue from all 3 rows with lazy counts and anchors, then bpredraft._adopt
Greedy drafts (no sampler), so both are deterministic. Compared every round: each request's drafts, the
drafter's per-request bookkeeping (fed, end, pending, history), the cohort's ring positions and keys. One
round is predicted wrong on purpose: the predraft must be dropped and the normal draft run, leaving both
copies in step.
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
if os.environ.get("INKLING_DRAFT_VEC"):   # draftvec's _draft_batched (and draftattn with INKLING_DRAFT_ATTN)
    import draftvec
    draftvec.install()
drafters = [load_inkling2_dspark_drafter(db.MODEL, model, depth=K, fixed=True) for _ in range(2)]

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
bad, checks, adopted, dropped = 0, 0, 0, 0
first = None


def check(name, ok, rnd):
    global bad, checks, first
    checks += 1
    if not ok:
        bad += 1
        if first is None:
            first = (rnd, name)


WRONG = ROUNDS // 2
for rnd in range(ROUNDS):
    ms = [(rnd * 3 + b * 5 + rnd // 2) % (K + 1) for b in range(B)]
    blocks = [[c[:, pos[b]:pos[b] + K + 1] for c in caps[b]] for b in range(B)]
    anchors = [ids[b][pos[b] + ms[b] + 1] for b in range(B)]
    committed = [mx.array(ids[b][pos[b] + 1:pos[b] + ms[b] + 1] + [anchors[b]], dtype=mx.uint32) for b in range(B)]
    jobs = [[(None, sts[b], [c[:, :ms[b] + 1] for c in blocks[b]], committed[b], None) for b in range(B)]
            for sts in states]
    # reference
    drafters[0].draft(jobs[0])
    # predraft: all K + 1 rows, lazy counts and anchors
    captured = [mx.concatenate([blocks[b][li] for b in range(B)], axis=0) for li in range(len(caps[0]))]
    rows = [(b, None, states[1][b]) for b in range(B)]
    counts = mx.array(ms, dtype=mx.int32) + 1
    pre, why = bpredraft._queue(drafters[1], rows, captured, counts, mx.array(anchors, dtype=mx.int32), True)
    assert pre is not None, why
    predicted = [(m, a) for m, a in zip(ms, anchors)]
    if rnd == WRONG:
        predicted[0] = (predicted[0][0], predicted[0][1] + 1)        # a redraw changed request 0's token
    if bpredraft._adopt(drafters[1], pre, predicted, jobs[1]):
        adopted += 1
    else:
        dropped += 1
        drafters[1].draft(jobs[1])
    for b in range(B):
        x, y = states[0][b].drafts, states[1][b].drafts
        mx.eval(x, y)
        check("drafts", x.shape == y.shape and bool(mx.array_equal(x, y).item()), rnd)
        ra, rb = drafters[0]._rows[b], drafters[1]._rows[b]
        check("rows", (ra.fed, ra.end, ra.pending_len, ra.history_len) == (rb.fed, rb.end, rb.pending_len, rb.history_len), rnd)
    ca, cb = drafters[0]._cohort, drafters[1]._cohort
    # slots of the attended window (the newest ring_slots positions below fed) must match; a predraft also writes the
    # rejected verify rows past them, which are never attended and are overwritten as positions advance
    fed = mx.array([drafters[0]._rows[u].fed for u in ca.uids], dtype=mx.int32)[:, None]
    lo = fed - drafters[0].ring_slots                       # the window a draft attends
    la = (ca.pos >= 0) & (ca.pos >= lo) & (ca.pos < fed)
    lb = (cb.pos >= 0) & (cb.pos >= lo) & (cb.pos < fed)
    check("pos", bool(mx.array_equal(la, lb).item()) and bool(mx.array_equal(mx.where(la, ca.pos, -1), mx.where(lb, cb.pos, -1)).item()), rnd)
    if os.environ.get("TEST_DEBUG") and not bool(mx.array_equal(la, lb).item()):
        d = mx.logical_xor(la, lb)
        r, c = [int(v) for v in mx.argmax(d.reshape(-1)).reshape(1).tolist()[0:1]][0] // la.shape[1], None
        row = d[r].tolist().index(True)
        print(f"round {rnd} req {r} slot {row}: ref pos {ca.pos[r, row].item()} pre pos {cb.pos[r, row].item()} "
              f"fed {fed[r, 0].item()} ring_slots {drafters[0].ring_slots} capacity {drafters[0].capacity}")
    live = la[:, None, :, None]
    kd = max(float(mx.max(mx.abs(mx.where(live, ka.astype(mx.float32) - kb.astype(mx.float32), 0))).item())
             for ka, kb in zip(ca.keys + ca.values, cb.keys + cb.values))
    check("keys", kd == 0.0, rnd)
    if kd and first and first[1] == "keys":
        print(f"round {rnd}: ring keys max |diff| {kd:.3g}")
    for b in range(B):
        pos[b] += ms[b] + 1

print(f"{B} requests, {ROUNDS} rounds: {checks - bad} of {checks} checks equal; predraft adopted {adopted}, "
      f"dropped {dropped} (expected {ROUNDS - 1} / 1)")
if first:
    print(f"first difference: round {first[0]}, {first[1]}")
ok = bad == 0 and dropped == 1
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
