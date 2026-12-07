#!/usr/bin/env python3
"""Price suffix evidence mixed into the second draft, offline, on an INKLING_REPLAY_SFX capture.

usage: sfx_price.py CAPDIR [--folds 4] [--lmax 24]

For a cycle with first draft d1 (drawn from q1) and second-draft distribution q2 = q(. | d1), the
second position's expected contribution to the emitted tokens under block verification is
    E2(q2) = sum_v min(q2(v), a * p2(v)),    a = min(1, p1(d1) / q1(d1)),
p2 the target's filtered row-1 distribution (captured on its 64 most likely tokens). A mixture
q2' = (1 - w) q2 + w s, s the empirical next-token distribution after the earlier occurrences of the
longest suffix of (history up to the anchor, d1), keeps the output exact if d2 is drawn from it
and q2' is what the verifier is given. Only draft-time information enters s and w: the committed
history, d1, and q2 (an entropy gate). Policy grid: minimum match length Lmin, weight w (constant,
or w * purity of s's top continuation), entropy gate Hmin (mix only when H(q2) >= Hmin).
Reports the mean gain in tokens per cycle (and relative to the prompt's tokens per cycle) per
prompt, with the policy chosen on held-out requests.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("capdir")
ap.add_argument("--folds", type=int, default=4)
ap.add_argument("--lmax", type=int, default=24)
a = ap.parse_args()

recs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.capdir, "cap_*.npz"))):
    try:
        d = np.load(f)
        n = len(d["req"])
    except Exception:  # noqa: BLE001 (a truncated last chunk)
        continue
    pid = os.path.basename(f).split("_")[1]
    for i in range(n):
        if int(d["k"][i]) < 2 or int(d["hlen"][i]) < 2:
            continue
        recs[(pid, int(d["req"][i]))].append({k: d[k][i] for k in ("t", "hlen", "x0", "d0", "r0", "q1ids", "q1lq", "p1ids", "p1pr", "a320")})
hist = {}
for key in recs:
    path = os.path.join(a.capdir, f"hist_{key[0]}_{key[1]}.npy")
    if os.path.exists(path):
        hist[key] = np.load(path).astype(np.int64)
# prompt of each request, from the driver's request log (times)
reqlog = json.load(open(os.path.join(a.capdir, "requests.json")))


def prompt_of(rs):
    t = float(rs[len(rs) // 2]["t"])
    for q in reqlog:
        if q["t0"] - 1 <= t <= q["t1"] + 1:
            return q["prompt"]
    return "?"


def suffix_stats(ctx, lmax):
    """Longest L (<= lmax) whose suffix of ctx occurs earlier with a next token; counts of those."""
    n = len(ctx)
    cand = np.flatnonzero(ctx[: n - 1] == ctx[n - 1])         # match ends at i, next token ctx[i + 1]
    best_l, best = 0, None
    l = 1
    while cand.size and l <= lmax:
        best_l, best = l, cand
        cand = cand[cand - l >= 0]
        cand = cand[ctx[cand - l] == ctx[n - 1 - l]] if cand.size else cand
        l += 1
    if best is None:
        return 0, {}
    nxt, cnt = np.unique(ctx[best + 1], return_counts=True)
    return best_l, dict(zip(nxt.tolist(), cnt.tolist()))


rows = []   # per cycle: prompt, request, a, q2 dict, p2 dict, L, s dict, H(q2)
for key, rs in recs.items():
    if key not in hist:
        continue
    h = hist[key]
    pr = prompt_of(rs)
    for r in rs:
        hl = int(r["hlen"])
        if hl > len(h) or int(h[hl - 1]) != int(r["x0"]):
            continue
        ctx = np.concatenate([h[:hl], [int(r["d0"])]])
        L, s = suffix_stats(ctx, a.lmax)
        qi, ql = r["q1ids"], r["q1lq"]
        live = qi >= 0
        q2 = dict(zip(qi[live].tolist(), np.exp(ql[live]).tolist()))
        pi, pp = r["p1ids"], r["p1pr"]
        p2 = dict(zip(pi[pi >= 0].tolist(), pp[pi >= 0].tolist()))
        qv = np.exp(ql[live])
        H = float(-(qv * np.where(qv > 0, ql[live], 0)).sum())
        rows.append((pr, key, min(1.0, float(r["r0"])), q2, p2, L, s, H, float(r["a320"])))
print(f"{len(rows)} cycles from {len({r[1] for r in rows})} requests: " +
      ", ".join(f"{p} {sum(1 for r in rows if r[0] == p)}" for p in sorted({r[0] for r in rows})))


WS = (0.1, 0.2, 0.3, 0.5, 0.7, 0.9)


def vecs(r):
    """q2, s, p2 on the union of their supports (numpy), and the acceptance weight a."""
    q2, p2, s = r[3], r[4], r[6]
    keys = list(set(q2) | set(p2) | set(s))
    ix = {v: i for i, v in enumerate(keys)}
    qv, pv, sv = np.zeros(len(keys)), np.zeros(len(keys)), np.zeros(len(keys))
    for v, x in q2.items():
        qv[ix[v]] = x
    for v, x in p2.items():
        pv[ix[v]] = x
    tot = sum(s.values()) if s else 1
    for v, x in s.items():
        sv[ix[v]] = x / tot
    return qv, sv, pv * r[2]


base = np.zeros(len(rows))
mix = np.zeros((len(rows), 2, len(WS)))          # gain at weight w (constant / times purity)
oracle = np.zeros(len(rows))
for i, r in enumerate(rows):
    qv, sv, ap_ = vecs(r)
    base[i] = np.minimum(qv, ap_).sum()
    if not r[6]:
        continue
    pur = sv.max()
    for j, w in enumerate(WS):
        for k, ww in enumerate((w, w * pur)):
            mix[i, k, j] = np.minimum((1 - ww) * qv + ww * sv, ap_).sum() - base[i]
    # bound: a one-hot draft on the best suffix token, when that beats q2
    keys = list(set(r[3]) | set(r[4]) | set(r[6]))
    oracle[i] = max(0.0, max(min(1.0, ap_[keys.index(v)]) for v in r[6]) - base[i])


def gain_vec(lmin, wj, hmin, purity):
    L = np.array([r[5] for r in rows]); H = np.array([r[7] for r in rows])
    on = (L >= lmin) & (H >= hmin)
    return np.where(on, mix[:, int(purity), wj], 0.0)


prompts = sorted({r[0] for r in rows})
P = np.array([r[0] for r in rows])
tpc = {p: 1 + np.mean([r[8] for r in rows if r[0] == p]) + base[P == p].mean() for p in prompts}
print("matched suffix length share: " + ", ".join(f"L>={l} {np.mean([r[5] >= l for r in rows]):.2f}" for l in (2, 4, 8, 16)))
print("depth-2 tokens per cycle (model): " + ", ".join(f"{p} {tpc[p]:.3f}" for p in prompts))
grid = [(lmin, wj, hmin, pur) for lmin in (2, 3, 4, 6, 8, 12) for wj in range(len(WS))
        for hmin in (0.0, 0.5, 1.0, 2.0) for pur in (False, True)]
G = {c: gain_vec(*c) for c in grid}
req = np.array([hash(r[1]) for r in rows])
ureq = np.unique(req)
fold_of = {u: i % a.folds for i, u in enumerate(ureq)}
fold = np.array([fold_of[x] for x in req])


def objective(sel, g):
    return np.mean([g[sel & (P == p)].mean() / tpc[p] for p in prompts if (sel & (P == p)).any()])


held = np.zeros(len(rows))
picks = []
for f in range(a.folds):
    tr = fold != f
    best = max(grid, key=lambda c: objective(tr, G[c]))
    picks.append(best)
    held[fold == f] = G[best][fold == f]
print("held-out gain per prompt (tokens/cycle, relative):")
for p in prompts:
    m = P == p
    print(f"  {p:<8} {held[m].mean():+.4f}  ({100 * held[m].mean() / tpc[p]:+.2f}%)   in-sample best "
          f"{max(G[c][m].mean() for c in grid):+.4f}")
print(f"  mean     {100 * np.mean([held[P == p].mean() / tpc[p] for p in prompts]):+.2f}%   fold picks (Lmin, w, Hmin, purity): "
      f"{[(c[0], WS[c[1]], c[2], c[3]) for c in picks]}")
print("bound, one suffix token at w = 1 when it helps (oracle choice): " +
      ", ".join(f"{p} {100 * oracle[P == p].mean() / tpc[p]:+.2f}%" for p in prompts))
