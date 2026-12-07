#!/usr/bin/env python3
"""How much a better depth-gate signal could earn, on the depth-3 replay capture (CPU only).

usage: gate_signal.py CAPDIR [--costs JSON] [--folds 5] [--trees 150]

Same model as tools/gate_fit.py (tokens per cycle under block verification from the capture's
ratios, in-server ms per cycle by drafts kept, objective = mean over prompts of the throughput
ratio against fixed depth 2, cross-validated by request). On top of the threshold families it
scores:

  hindsight   depth chosen knowing each cycle's realized block weights P2, P3 (not attainable:
              the weights depend on the drawn tokens' target probabilities)
  overlap     a gradient-boosted regression of P2 / P3 on the true overlaps a32_j = sum min(p, q)
              of the positions involved: the best any signal could do that knew the target's
              rows but not the draws (an upper bound for every legal q-only signal)
  legal:<set> the same regression on legal inputs only (functions of q_1..q_i and of tokens drawn
              before position i; never q_i(d_i) for the position being decided):
                H        the entropies (what the live rule sums)
                q        + top-1 probabilities
                full     + full-vocabulary drafter entropy / top-1 (dent, dmax), nucleus size nq
                draw     + q_j(d_j) of EARLIER positions (pq0 for d2; pq0, pq1 for d3)
                lag      + the previous cycle of the request: kept-relevant entropies, realized m,
                           and its first overlap (known after its verify)
Rules: keep d2 iff u2 >= t2, keep d3 iff also u3 >= t3, thresholds fit on the training folds.
"""
import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

REPO = os.path.expanduser("~/src/inkling-kernels")
sys.path.insert(0, os.path.join(REPO, "tools"))
import gate_sim as G  # noqa: E402

COSTS = {"base": {"code": 11.92, "prose": 11.78, "explain": 11.79, "longctx": 12.85, "edit": 12.42},
         "d3": 0.105, "r4": {"code": 1.49, "prose": 1.49, "explain": 1.46, "longctx": 1.45, "edit": 1.49},
         "s1": {"code": 1.05, "prose": 1.04, "explain": 1.09, "longctx": 1.37, "edit": 1.05}}

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--costs", default="")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--trees", type=int, default=150)
ap.add_argument("--depth0", type=float, default=0.0, help="ms saved by verifying no draft (0 = off)")
a = ap.parse_args()
cost = json.loads(a.costs) if a.costs else COSTS
with contextlib.redirect_stdout(io.StringIO()):
    r, _, _ = G.prepare(G.load(a.dirs), 0.2)
g, prompt = r["_g"], r["_p"]
keep = np.isin(prompt, list(cost["base"]))
r = {k: v[keep] for k, v in r.items()}
g, prompt = g[keep], prompt[keep]
prompts = [p for p in cost["base"] if (prompt == p).any()]
n = len(g)
H = [np.maximum(r[f"qent{j}"], 0) for j in range(3)]
QM = [np.clip(r[f"qmax{j}"], 0, 1) for j in range(3)]
A = [np.clip(r[f"a32{j}"], 0, 1) for j in range(3)]
P2 = np.minimum(1, np.minimum(1, r["r0"]) * r["r1"])
P3 = np.minimum(1, P2 * r["r2"])
tok = np.stack([1 + A[0], 1 + A[0] + P2, 1 + A[0] + P2 + P3], axis=1)
base = np.array([cost["base"][p] for p in prompt])
r4 = np.array([cost["r4"][p] for p in prompt])
s1 = np.array([cost["s1"][p] for p in prompt])
ms_d = np.stack([base + cost["d3"] + 2 / 48 * r4 - s1, base + cost["d3"] + 2 / 48 * r4,
                 base + cost["d3"] + r4], axis=1)
ones = np.ones(n, bool)

fold = np.zeros(n, dtype=int)
for p in prompts:
    for i, gid in enumerate(np.unique(g[prompt == p])):
        fold[g == gid] = i % a.folds


def per_prompt(sel, d):
    out = {}
    for p in prompts:
        m = sel & (prompt == p)
        if not m.any():
            continue
        t, ms = tok[m, d[m] - 1].sum(), ms_d[m, d[m] - 1].sum()
        t2, ms2 = tok[m, 1].sum(), base[m].sum()
        out[p] = (t / ms) / (t2 / ms2) - 1
    return out


def score(sel, d):
    return float(np.mean(list(per_prompt(sel, d).values())))


def depth_from(u2, u3, t2, t3):
    v2 = u2 >= t2
    return 1 + v2.astype(int) + (v2 & (u3 >= t3)).astype(int)


def fit_thresholds(sel, u2, u3):
    """Coordinate search of (t2, t3) on quantile grids (the objective is flat near its optimum)."""
    g2 = np.unique(np.quantile(u2[sel], np.linspace(0.0, 0.8, 41)))
    g3 = np.unique(np.quantile(u3[sel], np.linspace(0.1, 1.0, 46)))
    best = (-1e9, g2[0], g3[-1])
    for t2 in g2:
        v2 = u2 >= t2
        for t3 in g3:
            d = 1 + v2.astype(int) + (v2 & (u3 >= t3)).astype(int)
            s = score(sel, d)
            if s > best[0]:
                best = (s, t2, t3)
    return best


def report(name, u2, u3, cv=True):
    """u2 / u3: per-cycle scores (higher = keep). Thresholds from the training folds."""
    d = np.zeros(n, dtype=int)
    for f in range(a.folds):
        tr = fold != f
        _, t2, t3 = fit_thresholds(tr, u2[f] if isinstance(u2, list) else u2, u3[f] if isinstance(u3, list) else u3)
        uu2 = u2[f] if isinstance(u2, list) else u2
        uu3 = u3[f] if isinstance(u3, list) else u3
        d[fold == f] = depth_from(uu2, uu3, t2, t3)[fold == f]
    pp = per_prompt(ones, d)
    mix = " / ".join(f"{100 * np.mean(d == k):.0f}" for k in (1, 2, 3))
    print(f"{name:<22} {100 * np.mean(list(pp.values())):+6.2f}%   " +
          "  ".join(f"{p} {100 * v:+5.1f}" for p, v in pp.items()) + f"   kept 1/2/3: {mix}%")
    return d


# ---- a small histogram gradient-boosted regressor (numpy only) ----
class GBR:
    def __init__(self, trees=150, lr=0.08, depth=3, bins=32, min_leaf=60):
        self.trees, self.lr, self.depth, self.bins, self.min_leaf = trees, lr, depth, bins, min_leaf

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.bins + 1)[1:-1])) for j in range(X.shape[1])]
        B = np.stack([np.searchsorted(e, X[:, j]) for j, e in enumerate(self.edges)], axis=1)
        self.f0 = float(y.mean())
        pred = np.full(len(y), self.f0)
        self.model = []
        for _ in range(self.trees):
            res = y - pred
            tree = self._tree(B, res)
            self.model.append(tree)
            pred += self.lr * self._apply(tree, B)
        return self

    def _tree(self, B, res):
        return self._build(B, res, np.arange(len(res)), 0)

    def _build(self, B, res, idx, d):
        val = float(res[idx].mean()) if len(idx) else 0.0
        if d >= self.depth or len(idx) < 2 * self.min_leaf:
            return {"leaf": True, "val": val}
        tot, cnt = res[idx].sum(), len(idx)
        best = None
        for j in range(B.shape[1]):
            nb = len(self.edges[j]) + 1
            s = np.bincount(B[idx, j], weights=res[idx], minlength=nb).cumsum()[:-1]
            c = np.bincount(B[idx, j], minlength=nb).cumsum()[:-1]
            ok = (c >= self.min_leaf) & (cnt - c >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, s ** 2 / np.maximum(c, 1) + (tot - s) ** 2 / np.maximum(cnt - c, 1), -np.inf)
            k = int(np.argmax(gain))
            if best is None or gain[k] > best[0]:
                best = (gain[k], j, k)
        if best is None:
            return {"leaf": True, "val": val}
        _, j, k = best
        left = B[idx, j] <= k
        return {"leaf": False, "j": j, "k": k,
                "child": [self._build(B, res, idx[left], d + 1), self._build(B, res, idx[~left], d + 1)]}

    def _apply(self, tree, B):
        out = np.zeros(len(B))
        stack = [(tree, np.arange(len(B)))]
        while stack:
            nd, idx = stack.pop()
            if nd["leaf"]:
                out[idx] = nd["val"]
                continue
            left = B[idx, nd["j"]] <= nd["k"]
            stack.append((nd["child"][0], idx[left]))
            stack.append((nd["child"][1], idx[~left]))
        return out

    def predict(self, X):
        X = np.asarray(X, float)
        B = np.stack([np.searchsorted(e, X[:, j]) for j, e in enumerate(self.edges)], axis=1)
        pred = np.full(len(X), self.f0)
        for tree in self.model:
            pred += self.lr * self._apply(tree, B)
        return pred


def cv_predict(F2, F3):
    """Out-of-fold predictions of P2 from F2 and P3 from F3 (per-fold models, so thresholds fitted on
    a training fold never see a model trained on the held-out requests)."""
    u2, u3 = [], []
    for f in range(a.folds):
        tr = fold != f
        m2 = GBR(a.trees).fit(F2[tr], P2[tr])
        m3 = GBR(a.trees).fit(F3[tr], P3[tr])
        u2.append(m2.predict(F2))
        u3.append(m3.predict(F3))
    return u2, u3


# lagged features: previous cycle of the same request, in capture order
order = np.lexsort((r["t"], g))
prev = np.full(n, -1)
same = g[order][1:] == g[order][:-1]
prev[order[1:][same]] = order[:-1][same]
has = prev >= 0


def lag(x, fill):
    out = np.full(n, fill, float)
    out[has] = x[prev[has]]
    return out


m_real = r["m"].astype(float)
col = lambda *xs: np.stack(xs, axis=1)  # noqa: E731
sets = {}
sets["H"] = (col(H[0], H[1]), col(H[0], H[1], H[2]))
sets["q"] = (col(H[0], H[1], QM[0], QM[1]), col(H[0], H[1], H[2], QM[0], QM[1], QM[2]))
if "dent0" in r:
    DE = [np.maximum(r[f"dent{j}"], 0) for j in range(3)]
    DM = [np.clip(r[f"dmax{j}"], 0, 1) for j in range(3)]
    NQ = [np.log1p(np.maximum(r[f"nq{j}"], 0)) for j in range(3)]
    f2 = col(H[0], H[1], QM[0], QM[1], DE[0], DE[1], DM[0], DM[1], NQ[0], NQ[1])
    f3 = col(H[0], H[1], H[2], QM[0], QM[1], QM[2], DE[0], DE[1], DE[2], DM[0], DM[1], DM[2], NQ[0], NQ[1], NQ[2])
    sets["full"] = (f2, f3)
    PQ = [np.clip(r[f"pq{j}"], 1e-6, 1) for j in range(3)]
    f2d = np.concatenate([f2, col(np.log(PQ[0]), np.log(PQ[0]) - np.log(np.maximum(QM[0], 1e-6)))], axis=1)
    f3d = np.concatenate([f3, col(np.log(PQ[0]), np.log(PQ[0]) - np.log(np.maximum(QM[0], 1e-6)),
                                  np.log(PQ[1]), np.log(PQ[1]) - np.log(np.maximum(QM[1], 1e-6)))], axis=1)
    sets["draw"] = (f2d, f3d)
    lg = col(lag(H[0] + H[1], 2.0), lag(m_real, 1.0), lag(A[0], 0.6), lag(H[0], 1.0), has.astype(float))
    sets["lag"] = (np.concatenate([f2d, lg], axis=1), np.concatenate([f3d, lg], axis=1))

print(f"{n} cycles, {len(np.unique(g))} requests: " + ", ".join(f"{p} {int((prompt == p).sum())}" for p in prompts))
print(f"mean P(d1) {A[0].mean():.3f}, block weight P2 {P2.mean():.3f}, P3 {P3.mean():.3f}; "
      f"lagged cycles available for {100 * has.mean():.0f}%")
print("policy                 held-out  per prompt")
live = depth_from(-(H[0] + H[1]), -(H[0] + H[1] + H[2]), -2.8, -1.7)
pp = per_prompt(ones, live)
print(f"{'live sum (2.8, 1.7)':<22} {100 * np.mean(list(pp.values())):+6.2f}%   " +
      "  ".join(f"{p} {100 * v:+5.1f}" for p, v in pp.items()) +
      "   kept 1/2/3: " + " / ".join(f"{100 * np.mean(live == k):.0f}" for k in (1, 2, 3)) + "%")
report("sum rule, refit", -(H[0] + H[1]), -(H[0] + H[1] + H[2]))
report("hindsight (bound)", P2, P3)
r2 = lambda y, q: 1 - ((y - q) ** 2).sum() / ((y - y.mean()) ** 2).sum()  # noqa: E731
rows = []


def run_set(name, F2, F3, label):
    u2, u3 = cv_predict(F2, F3)
    d = report(label, u2, u3)
    p2, p3 = np.zeros(n), np.zeros(n)
    for f in range(a.folds):
        p2[fold == f] = u2[f][fold == f]
        p3[fold == f] = u3[f][fold == f]
    rows.append((name, r2(P2, p2), r2(P3, p3)))
    return d


run_set("overlap", col(A[0], A[1]), col(A[0], A[1], A[2]), "overlap (bound)")
for name, (F2, F3) in sets.items():
    d = run_set(name, F2, F3, f"legal:{name}")
    if name == "draw":
        tab = [[int(((live == i + 1) & (d == j + 1)).sum()) for j in range(3)] for i in range(3)]
        print("    live depth (rows) vs legal:draw depth (cols), cycles:", tab)
print("out-of-fold R^2 of the block weights P2 / P3 by input set:")
for name, a2, a3 in rows:
    print(f"  {name:<8} P2 {a2:.3f}   P3 {a3:.3f}")
