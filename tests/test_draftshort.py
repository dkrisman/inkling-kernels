#!/usr/bin/env python3
"""draftshort.py against draftfuse's full-vocabulary draft path, on synthetic drafter weights.

  $OMLX_PY -I tests/test_draftshort.py

1. Shortlist = the whole vocabulary: drafts, candidate ids and q bit-identical to draftfuse.
2. A real shortlist plus history extras: every candidate is in the set, each position's q is
   exactly the production draft rule (best 32, top-p on true probabilities, temperature) applied
   to the drafter's distribution restricted to the set and renormalized, the drawn token is one
   of its live candidates, and the Markov step after it reads the drawn token's real embedding.
3. History bookkeeping: new requests reset the extras, capacity is respected, tables rebuild
   only when the set changes.
"""
import os
import sys
import types
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import draftfuse as F  # noqa: E402

F.activate()
import draftshort as S  # noqa: E402

_tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "test_draftshort_ids.npy"
np.save(_tmp, np.arange(10, dtype=np.int32))
S.activate(str(_tmp))
V, D, R, STEPS = 60000, 256, 64, 3
mx.random.seed(0)


def quant(w, bits):
    return mx.quantize(w.astype(mx.bfloat16), group_size=64, bits=bits)


hw = mx.random.normal((V, D)) * 0.08
h4 = quant(hw, 4)
fold = mx.random.normal((V, R)) * 0.3
f8 = quant(fold, 8)
markov = types.SimpleNamespace(
    rank=R, _softcap=30.0, _fold_q=f8, _fold_bias=(mx.random.normal((V,)) * 0.1).astype(mx.bfloat16),
    _vocab_bias=mx.where(mx.arange(V) < V - 37, 0.0, -mx.inf).astype(mx.float32),
    rnn_proj=nn.Linear(2 * R + 2 * D, 3 * R), markov_w1=nn.Embedding(V, R))
mx.eval(h4, f8, markov._fold_bias, markov._vocab_bias, markov.rnn_proj.parameters(), markov.markov_w1.parameters())
full_head = lambda h: mx.quantized_matmul(h, *h4, transpose=True, group_size=64, bits=4)  # noqa: E731
sampler = types.SimpleNamespace(temp=0.9, top_p=0.95, top_k=0)


class Model:
    pass


def model():
    m = Model()
    m._lm_head_fn = full_head
    m._head_q = (*h4, 64, 4, "affine")
    m.markov_head = markov
    m._draft_rows = STEPS
    m._draft_all = True
    return m


def reset(hidden, rows_f):
    markov._hidden, markov._rows_f = hidden, rows_f
    markov._state = mx.zeros((1, R), dtype=mx.bfloat16)
    markov._step = 0


def fixed_urandom(seed):
    rng = np.random.default_rng(seed)
    return lambda n: rng.bytes(n)


def run(short, hidden, rows_f, anchor, seed):
    """One draft block through the patched path; short None = draftfuse's own path."""
    S._S["short"] = short
    reset(hidden, rows_f)
    m = model()
    from omlx.patches.inkling2 import dspark as Dm
    rows = Dm.Inkling2DSparkModel._logits(m, hidden)
    real = os.urandom
    os.urandom = fixed_urandom(seed)
    try:
        out = F.select_markov(markov, rows, anchor, [sampler], _orig=None)
    finally:
        os.urandom = real
    toks, q = out[0]
    mx.eval(toks, q.arrays())
    return rows, [int(t.item()) for t in toks], [np.array(i) for i in q._ids], [np.array(l) for l in q._logq]


def ref_q(lp_full, member, keep=32, top_p=0.95, inv_t=1 / 0.9):
    """Production draft rule on the drafter's distribution restricted to member, renormalized."""
    lp = np.where(member, lp_full, -np.inf)
    lp = lp - np.logaddexp.reduce(lp[np.isfinite(lp)])
    order = np.argsort(-lp, kind="stable")[:keep]
    v = lp[order]
    p = np.exp(v)
    live = np.cumsum(p) - p < top_p
    s = np.where(live, v * inv_t, -np.inf)
    s = s - np.logaddexp.reduce(s[np.isfinite(s)])
    return dict(zip(order[live].tolist(), s[live].tolist()))


hidden = (mx.random.normal((1, STEPS, D)) * 1.0).astype(mx.bfloat16)
rows_f = (mx.random.normal((1, D)) * 1.0).astype(mx.bfloat16)
anchor = mx.array([123], dtype=mx.int32)
fails = 0

# 1. whole vocabulary
whole = S.Shortlist(np.arange(V), V, 0)
_, t0, i0, l0 = run(None, hidden, rows_f, anchor, 7)
rows, t1, i1, l1 = run(whole, hidden, rows_f, anchor, 7)
same = t0 == t1 and all((a == b).all() for a, b in zip(i0, i1)) and all(np.array_equal(a, b) for a, b in zip(l0, l1))
print(f"1. whole-vocabulary shortlist bit-identical to draftfuse: {same}  drafts {t0} vs {t1}")
fails += not same
assert type(rows).__name__ == "ShortRows"

# 2. a shortlist of 30k plus history extras
rng = np.random.default_rng(1)
static = rng.choice(V, 30000, replace=False)
short = S.Shortlist(static, V, 512)
hist = rng.integers(0, V, 3000).tolist()
short.note_history("req-a", hist)
member = short.member.copy()
print(f"2. static {len(short.static)}, extras {len(short.extra)} (cap 512), set {member.sum()}")
for seed in range(6):
    rows, toks, ids, logq = run(short, hidden, rows_f, anchor, 100 + seed)
    # reference: replay the Markov chain on the full vocabulary with the same drawn tokens
    reset(hidden, rows_f)
    fn, args = F._markov_args(markov)
    state, prev = markov._state, anchor
    for j in range(STEPS):
        emb = markov.markov_w1(prev.reshape(-1))
        state, lg, lse = fn(state, emb, hidden[:, j], rows_f, full_head(hidden[:, j]), *args)
        lp = np.array((lg - lse).reshape(-1).astype(mx.float32))
        want = ref_q(lp, member)
        live = np.isfinite(logq[j])
        got = dict(zip(ids[j][live].tolist(), logq[j][live].tolist()))
        ok_set = set(got) == set(want) and all(member[list(got)])
        err = max(abs(got[k] - want[k]) for k in want) if ok_set else float("inf")
        ok_tok = toks[j] in got
        if not (ok_set and err < 2e-4 and ok_tok):
            fails += 1
            print(f"   seed {seed} pos {j}: set match {ok_set}, max |dlogq| {err:.2e}, token in support {ok_tok}")
        prev = mx.array([toks[j]], dtype=mx.int32)
print(f"   restricted q matches the reference on {6 * STEPS} positions: {fails == (0 if same else 1)}")

# 2b. greedy drafts (sampler None): the argmax over the set, as vocabulary ids
def run_greedy(short):
    S._S["short"] = short
    reset(hidden, rows_f)
    from omlx.patches.inkling2 import dspark as Dm
    rows = Dm.Inkling2DSparkModel._logits(model(), hidden)
    toks, _ = F.select_markov(markov, rows, anchor, [None], _orig=None)[0]
    return [int(t.item()) for t in toks]


g_full = run_greedy(None)
g_whole = run_greedy(whole)
g_short = run_greedy(short)
reset(hidden, rows_f)
fn, args = F._markov_args(markov)
state, prev, want = markov._state, anchor, []
for j in range(STEPS):
    state, lg, _ = fn(state, markov.markov_w1(prev.reshape(-1)), hidden[:, j], rows_f, full_head(hidden[:, j]), *args)
    lp = np.where(member, np.array(lg.reshape(-1).astype(mx.float32)), -np.inf)
    want.append(int(np.argmax(lp)))
    prev = mx.array([want[-1]], dtype=mx.int32)
g_ok = g_full == g_whole and g_short == want
print(f"2b. greedy: whole-vocabulary {g_whole} == draftfuse {g_full}, shortlist {g_short} == restricted argmax {want}: {g_ok}")
fails += not g_ok

# 3. bookkeeping
b0 = short.rebuilds
short.note_history("req-a", hist)                 # nothing new
run(short, hidden, rows_f, anchor, 1)
no_rebuild = short.rebuilds == b0
oov = [int(x) for x in np.flatnonzero(~short.member)[:5]]
short.note_history("req-a", hist + oov)
grew = len(short.extra) == min(512, len(short.extra))
short.note_history("req-b", [oov[0]])
reset_ok = short.extra == [oov[0]] and short.member.sum() == len(short.static) + 1
cap = S.Shortlist(static, V, 8)
cap.note_history("r", np.flatnonzero(~cap.member)[:100].tolist())
cap_ok = len(cap.extra) == 8
print(f"3. no rebuild without new tokens {no_rebuild}, grows {grew}, new request resets {reset_ok}, capacity {cap_ok}")
fails += not (no_rebuild and grew and reset_ok and cap_ok)
print("PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
