#!/usr/bin/env python3
"""CPU-device unit tests for depthgate.py (no model, no GPU), for the mode in INKLING_GATE
(1: narrow-only, blocks start 3 rows wide; full: 4 rows). Run both:

  INKLING_GATE=1    $OMLX_PY -I tests/test_depthgate_unit.py
  INKLING_GATE=full $OMLX_PY -I tests/test_depthgate_unit.py

1. entropies against numpy; pad_rows shapes; kept_drafts thresholds.
2. A cycle narrowed to j < K drafts: oMLX's own j-draft verify on rows 0..j, re-laid as the
   K-draft packet and read the way _run_verify_cycle_chain reads it, emits the target's
   distribution at every position (Monte Carlo against the sampler's filtered rows), never accepts
   more than j drafts and never reads rows past j.
3. Cache rollback: visits that appended K + 1 rows (before the gate) plus visits that appended
   j + 1, rolled back through unwiden + oMLX's mtp_partial_rollback as a j-draft verify, end in
   the same state as a plain (j + 1)-row verify, for every accepted count.
4. The installed wrappers, driven with a stand-in forward (fake layers, real oMLX acceptance and
   rollback functions): pass-through when no cycle is armed; an armed block narrows after
   GATE_VISIT, slices the completed attention-residual block, comes back padded to K + 1 rows;
   the verify/settle wrappers (including a dense redraw) keep m <= j; the rollback wrapper
   consumes the pending narrow; the scores ride along with the draft's q arrays.
"""
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("INKLING_GATE", "1")
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

mx.set_default_device(mx.cpu)
HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import compat  # noqa: E402
import depthgate as G  # noqa: E402
import draftfuse  # noqa: E402
from omlx.patches.inkling2 import cache as windows  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402
from omlx.utils.sampling import make_sampler  # noqa: E402

K = G.K
rng = np.random.default_rng(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'ok  ' if cond else 'FAIL'} {name} {detail}")


print(f"mode {G.MODE!r}: blocks start {K + 1} rows wide")

# 1 ---------------------------------------------------------------------------------------------
def sparse_logq(n_live):
    v = np.full(32, -np.inf, dtype=np.float32)
    p = rng.dirichlet(np.ones(n_live))
    v[:n_live] = np.log(p)
    return v


qs_np = [sparse_logq(5), sparse_logq(32), sparse_logq(9)]
ref = [-(np.exp(x[np.isfinite(x)]) * x[np.isfinite(x)]).sum() for x in qs_np]
got = G.entropies([mx.array(x) for x in qs_np]).tolist()
check("entropies", max(abs(a - b) for a, b in zip(got, ref)) < 1e-4, f"{[round(x, 4) for x in got]}")
one_hot = np.full(32, -np.inf, dtype=np.float32); one_hot[0] = 0.0
check("entropy of a one-hot draft is 0", abs(G.entropies([mx.array(one_hot)]).tolist()[0]) < 1e-6)
x = mx.arange(2 * 5, dtype=mx.float32).reshape(1, 2, 5)
check("pad_rows", G.pad_rows(x, 2).shape == (1, 4, 5) and mx.array_equal(G.pad_rows(x, 2)[:, 3], x[:, 1]).item()
      and G.pad_rows(x, 0) is x)
check("kept_drafts", G.kept_drafts([G.HMAX, 0.1, 0.0]) == 1 and G.kept_drafts([0.0, 0.0, 0.0]) == K
      and (K < 3 or G.kept_drafts([0.0, 0.0, G.H3MAX + 0.1]) == 2))

# 2 ---------------------------------------------------------------------------------------------
V, C = 24, 8
SparseSteps = draftfuse._sparse_steps_class()
sampler = make_sampler(temp=1.0, top_p=0.95)
lp = rng.normal(size=(K, V)) * 2.0
lp = (lp - np.log(np.exp(lp).sum(-1, keepdims=True))).astype(np.float32)
lp_full = np.concatenate([lp, np.full((1, V), np.nan, dtype=np.float32)])   # row K: poison
target = np.exp(np.array(bg._accept_lp_for(sampler, mx.array(lp))))
qs, ids = [], []
for j in range(K):
    cand = rng.choice(V, size=C, replace=False).astype(np.int32)
    w = np.exp(lp[j][cand] + rng.normal(size=C)); w /= w.sum()
    ids.append(cand); qs.append(w)
q = SparseSteps([mx.array(i) for i in ids], [mx.array(np.log(w).astype(np.float32)) for w in qs], V)
lp_mx = mx.array(lp_full)
N = 5000
for j in range(1, K):
    poisoned = mx.array(np.concatenate([lp[:j + 1], np.full((K - j, V), np.nan, dtype=np.float32)]))
    emitted = [np.zeros(V) for _ in range(j + 1)]
    counts = np.zeros(j + 1)
    m_hist = np.zeros(K + 1)
    for _ in range(N):
        d = np.array([rng.choice(ids[i], p=qs[i]) for i in range(K)], dtype=np.uint32)
        drafts = mx.array(d)
        pk = compat.verify_caller(bg._verify_stochastic)(sampler, poisoned[:j + 1], drafts[:j], q[:j], allow_nucleus=False)
        host = G.relay_packet(pk, drafts, j).tolist()
        *packet, exact = host
        m = int(packet[0])
        draft_ids, res_ids, bonus = packet[1:K + 1], packet[K + 1:2 * K + 1], packet[2 * K + 1]
        last = res_ids[m] if m < K else bonus
        m_hist[m] += 1
        seq = [int(t) for t in draft_ids[:m]] + [int(last)]
        for pos, t in enumerate(seq):
            emitted[pos][t] += 1
            counts[pos] += 1
    check(f"j={j}: never accepts more than {j} drafts", m_hist[j + 1:].sum() == 0, f"m histogram {m_hist.astype(int).tolist()}")
    for pos in range(j + 1):
        tv = 0.5 * np.abs(emitted[pos] / counts[pos] - target[pos]).sum()
        n = int(counts[pos])
        noise = 0.5 * np.abs(rng.multinomial(n, target[pos]) / n - target[pos]).sum()
        check(f"j={j}: token {pos} ~ target row {pos}", tv < 3 * noise + 0.01, f"TV {tv:.4f} (noise {noise:.4f}, n {n})")
    check(f"j={j}: packet layout", len(host) == 2 * K + 3 and host[1:K + 1] == [int(t) for t in d])

# 3 ---------------------------------------------------------------------------------------------
KW, DKV, HID, HEADS, DIM, WIN = 4, 6, 10, 2, 4, 64      # conv kernel 4 -> 3 state rows


def run_visits(rows_per_visit, accepted, drafts_verified, drop):
    r = np.random.default_rng(7)
    states = []
    for v, L in enumerate(rows_per_visit):
        st = windows.ArraysCache(window=WIN)
        k0 = r.normal(size=(1, HEADS, 20, DIM)).astype(np.float32)
        windows.append(st, mx.array(k0), mx.array(k0 + 1))
        old = [r.normal(size=(1, KW - 1, w)).astype(np.float32) for w in (DKV, DKV, HID, HID)]
        new = [r.normal(size=(1, K + 1, w)).astype(np.float32) for w in (DKV, DKV, HID, HID)]
        kn = r.normal(size=(1, HEADS, K + 1, DIM)).astype(np.float32)
        windows.append(st, mx.array(kn[:, :, :L]), mx.array(kn[:, :, :L] + 1))
        padded = [mx.array(np.concatenate([o, n[:, :L]], axis=1)) for o, n in zip(old, new)]
        st._omlx_verify_xp = dict(enumerate(padded))
        for slot, win in enumerate(padded):
            st[windows.CONV + slot] = win[:, -(KW - 1):]
        states.append((None, st))
    fake = types.SimpleNamespace(args=types.SimpleNamespace(text=types.SimpleNamespace(sconv_kernel_size=KW)),
                                 model=types.SimpleNamespace(visit_caches=lambda cache: cache, _caches_thinking_flags=False))
    if drop:
        G.unwiden(states, sum(1 for L in rows_per_visit if L == K + 1), KW - 1, windows, drop)
    assert M.Model.mtp_partial_rollback(fake, states, accepted, drafts_verified)
    out = []
    for _, st in states:
        buf = windows._buffer(st)
        out.append((buf.n, np.array(st.cache[windows.KEYS]), np.array(st.cache[windows.VALUES]),
                    [np.array(st[windows.CONV + s]) for s in range(4)]))
    return out


for j in range(1, K):
    for accepted in range(j):     # accepted == j: oMLX clears the rollback instead (no partial rollback)
        ref_state = run_visits([j + 1] * 4, accepted, j, 0)
        got_state = run_visits([K + 1, K + 1, j + 1, j + 1], accepted, j, K - j)
        same = all(a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
                   and all(np.array_equal(x_, y_) for x_, y_ in zip(a[3], b[3])) for a, b in zip(ref_state, got_state))
        check(f"rollback narrowed {K + 1}->{j + 1} rows == plain {j + 1}-row verify (accepted {accepted})", same,
              f"key rows {[s[0] for s in got_state]}")

# 4 ---------------------------------------------------------------------------------------------
from omlx.speculative.dflash import selection as SEL  # noqa: E402

HID2, calls = 6, []


def fake_layer(self, h, blocks, cache=None, bank=None, tau=None):
    calls.append(int(h.shape[1]))
    if len(calls) == 1:                             # "layer 0" completes a block, as the real one does
        blocks.append(h.astype(mx.float32) * 2)
    for b in blocks:
        assert b.shape[1] == h.shape[1], "a carried block kept the old row count"
    return h + 1


def fake_backbone(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
    calls.clear()
    h = mx.zeros((1, int(inputs.shape[1]), HID2)) + mx.arange(int(inputs.shape[1]))[None, :, None]
    blocks, caps = [], []
    for visit in range(8):
        if visit == 5:
            caps.append(h)
        h = M.Inkling2Layer.__call__(None, h, blocks)
    logits = mx.broadcast_to(h[..., :1], (1, int(h.shape[1]), V)) * 1.0
    return logits, h, None, caps


M.Inkling2Layer.__call__ = fake_layer
bg._call_backbone_captured = fake_backbone
G.FORCE = 1
G.activate()
G._install_layer_hook()
inp = mx.zeros((1, K + 1), dtype=mx.int32)
res = bg._call_backbone_captured(None, inp, [], n_confirmed=1, capture_layer_ids=[5])
check("no armed cycle: forward untouched", res[0].shape == (1, K + 1, V) and calls == [K + 1] * 8 and not G._PENDING)
drafts = mx.array(np.array([ids[i][0] for i in range(K)], dtype=np.uint32))
for j in range(1, K):
    G.FORCE = j
    st = types.SimpleNamespace(depth=2)
    c = G._T.cyc = {"score": None, "active": False, "used": False, "visit": 0, "j": K, "h": None, "m": None,
                  "cache": [], "state": st, "depth": None}
    res = bg._call_backbone_captured(None, inp, [], n_confirmed=1, capture_layer_ids=[5])
    want = [K + 1] * G.GATE_VISIT + [j + 1] * (8 - G.GATE_VISIT)
    check(f"j={j}: armed cycle narrows after the gate visit", calls == want and c["j"] == j
          and G._PENDING.get("wide") == G.GATE_VISIT and G._PENDING.get("drop") == K - j, f"rows per visit {calls}")
    check(f"j={j}: result padded to {K + 1} rows", res[0].shape == (1, K + 1, V) and res[1].shape == (1, K + 1, HID2)
          and res[3][0].shape == (1, K + 1, HID2) and mx.array_equal(res[0][:, K], res[0][:, j]).item()
          and mx.array_equal(res[1][:, :j + 1], 8.0 + mx.arange(j + 1)[None, :, None] * mx.ones((1, 1, HID2))).item())
    packet = compat.verify_caller(bg._verify_stochastic)(sampler, lp_mx, drafts, q, allow_nucleus=False).tolist()
    check(f"j={j}: verify wrapper keeps the K-draft layout, m <= j", len(packet) == 2 * K + 3 and packet[0] <= j
          and packet[1:K + 1] == [int(t) for t in np.array(drafts)])
    miss = G.STATS["miss"]
    out = bg._settled_verify(packet[:-1] + [0], sampler, lp_mx, drafts, q)   # exact = 0: dense redraw
    check(f"j={j}: settle wrapper, dense redraw keeps the layout", len(out) == 2 * K + 2 and out[0] <= j
          and out[1:K + 1] == [int(t) for t in np.array(drafts)] and out[K + 1 + j] == out[-1] and G.STATS["miss"] == miss + 1)
    G._T.cyc = None
    states = []
    r7 = np.random.default_rng(3)
    for L in want[:4]:
        st_ = windows.ArraysCache(window=WIN)
        k0 = r7.normal(size=(1, HEADS, 20 + L, DIM)).astype(np.float32)
        windows.append(st_, mx.array(k0), mx.array(k0))
        st_._omlx_verify_xp = {s_: mx.array(r7.normal(size=(1, KW - 1 + L, 5)).astype(np.float32)) for s_ in range(4)}
        states.append((None, st_))
    fake = types.SimpleNamespace(args=types.SimpleNamespace(text=types.SimpleNamespace(sconv_kernel_size=KW)),
                                 model=types.SimpleNamespace(visit_caches=lambda cache: cache, _caches_thinking_flags=False))
    assert M.Model.mtp_partial_rollback(fake, states, 0, K)
    check(f"j={j}: rollback wrapper consumes the pending narrow", not G._PENDING
          and [windows._buffer(s).n for _, s in states] == [21] * 4, f"key rows {[windows._buffer(s).n for _, s in states]}")
arrs = SEL.q_arrays(q)
check("scores are scheduled with the draft's q arrays", len(arrs) == len(q.arrays()) + 1
      and np.allclose(np.array(arrs[-1]), np.array(G.entropies(q._logq[:K])), atol=1e-6))

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
