#!/usr/bin/env python3
"""Fit the depth gate's thresholds on depth-3 replay captures (tools/capture_depth3.sh), scored with
block verification and in-server cycle costs, cross-validated by request.

usage: gate_fit.py CAPDIR [CAPDIR ...] [--costs JSON] [--folds 5] [--check H2,H3]

Tokens per cycle with j drafts under block verification: 1 + P_1 + .. + P_j, P_i = min(1, P_{i-1} r_i)
(P_1 is the overlap sum, its expectation over d1). Cycle ms of a gated cycle that keeps j drafts:
base + d3 + r4 * [j == 3] + (2/48) r4 * [j < 3] - s1 * [j == 1] (the block starts 4 rows wide and
narrows after visit 2; the third draft is produced every cycle). Rule families (legal inputs only:
the entropies / top-1 probabilities of q_1..q_i):
  sum   keep d2 iff H0 + H1 <= a, d3 iff also H0 + H1 + H2 <= b   (live)
  own   keep d2 iff H0 + H1 <= a, d3 iff also H2 <= b
  qmax  keep d2 iff qmax0 * qmax1 >= a, d3 iff also * qmax2 >= b
The objective is the mean over prompts of the per-prompt throughput ratio against fixed depth 2.
--check prints the predicted per-prompt tokens/cycle and ms/cycle changes for given sum thresholds.
"""
import argparse
import io
import contextlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_sim as G  # noqa: E402

# in-server ms per cycle, measured with the gate forced to keep 1 / 2 / 3 drafts
# (data/gate-costs-e21.json). Earlier figures: base 12.31-13.31, r4 1.97-2.08, s1 1.32 (1.12 by A/B).
COSTS = {"base": {"code": 11.92, "prose": 11.78, "explain": 11.79, "longctx": 12.85, "edit": 12.42},
         "d3": 0.105, "r4": {"code": 1.49, "prose": 1.49, "explain": 1.46, "longctx": 1.45, "edit": 1.49},
         "s1": {"code": 1.05, "prose": 1.04, "explain": 1.09, "longctx": 1.37, "edit": 1.05}}

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--costs", default="")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--check", default="")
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
P2 = np.minimum(1, np.minimum(1, r["r0"]) * r["r1"])
P3 = np.minimum(1, P2 * r["r2"])
tok = np.stack([1 + r["a320"], 1 + r["a320"] + P2, 1 + r["a320"] + P2 + P3], axis=1)
base = np.array([cost["base"][p] for p in prompt])
r4 = np.array([cost["r4"][p] for p in prompt])
s1 = np.array([cost["s1"][p] for p in prompt]) if isinstance(cost["s1"], dict) else cost["s1"]   # per prompt or one value
ms_d = np.stack([base + cost["d3"] + 2 / 48 * r4 - s1, base + cost["d3"] + 2 / 48 * r4,
                 base + cost["d3"] + r4], axis=1)
# -log q_i(d_i): the drafter's surprise at the token it drew at position i (legal for deciding
# draft j only for i < j - 1: d2 may read NL0, d3 may read NL0 and NL1; research wave beta)
NL = [-np.log(np.clip(r[f"pq{j}"], 1e-6, 1.0)) for j in range(3)] if "pq0" in r else None
FAM = {
    "sum": (H[0] + H[1], H[0] + H[1] + H[2], "le"),
    "own": (H[0] + H[1], H[2], "le"),
    "qmax": (QM[0] * QM[1], QM[0] * QM[1] * QM[2], "ge"),
}
if NL is not None:   # Carbon's rule (depthgate INKLING_GATE_SCORE=lpq): u_i = (H_i + NL_i) / 2 on the prefix
    U0, U1 = 0.5 * (H[0] + NL[0]), 0.5 * (H[1] + NL[1])
    FAM["lpq"] = (U0 + H[1], U0 + U1 + H[2], "le")
# lin: linear scores fitted per fold (ridge regression of the block weights P2, P3 on the legal
# inputs, sign flipped so that "le" keeps): d2 on (H0, H1, NL0), d3 on (H0, H1, H2, NL0, NL1)
X2 = np.stack([H[0], H[1], NL[0]], 1) if NL is not None else None
X3 = np.stack([H[0], H[1], H[2], NL[0], NL[1]], 1) if NL is not None else None


def ridge(X, y, lam=1e-3):
    A = np.hstack([X, np.ones((len(X), 1))])
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
    return w[:-1], w[-1]


def lin_scores(tr):
    """-(predicted P2), -(predicted P3) from weights fitted on the cycles in tr (the threshold grid
    absorbs the intercept); also the weights, for deployment."""
    w2, _ = ridge(X2[tr], P2[tr])
    w3, _ = ridge(X3[tr], P3[tr])
    return -(X2 @ w2), -(X3 @ w3), w2, w3


def depth(fam, t2, t3):
    s2, s3, how = FAM[fam] if isinstance(fam, str) else fam
    v2 = s2 <= t2 if how == "le" else s2 >= t2
    v3 = v2 & (s3 <= t3 if how == "le" else s3 >= t3)
    return 1 + v2.astype(int) + v3.astype(int)


def per_prompt(sel, d):
    out = {}
    for p in prompts:
        m = sel & (prompt == p)
        if not m.any():
            continue
        t = tok[m, d[m] - 1].sum(); ms = ms_d[m, d[m] - 1].sum()
        t2, ms2 = tok[m, 1].sum(), base[m].sum()
        out[p] = (t / ms) / (t2 / ms2) - 1, t / t2 - 1, ms / ms2 - 1
    return out


def score(sel, d):
    return np.mean([v[0] for v in per_prompt(sel, d).values()])


def grid(fam):
    s2, s3, _ = FAM[fam] if isinstance(fam, str) else fam
    return (np.unique(np.quantile(s2, np.linspace(0.2, 1, 41))), np.unique(np.quantile(s3, np.linspace(0, 0.9, 46))))


fold = np.zeros(n, dtype=int)
for p in prompts:
    for i, gid in enumerate(np.unique(g[prompt == p])):
        fold[g == gid] = i % a.folds
print(f"{n} cycles, {len(np.unique(g))} requests: " + ", ".join(f"{p} {int((prompt == p).sum())}" for p in prompts))
for chk in filter(None, a.check.split(";")):   # "a,b" (sum rule) or "fam:a,b"; several separated by ";"
    fam, _, th = chk.rpartition(":")
    fam = fam or "sum"
    t2, t3 = (float(x) for x in th.split(","))
    d = depth(fam, t2, t3)
    print(f"{fam} rule ({t2}, {t3}): depth 1/2/3 share " + " / ".join(f"{np.mean(d == k):.2f}" for k in (1, 2, 3)))
    for p, (rate, t, ms) in per_prompt(np.ones(n, bool), d).items():
        print(f"  {p:<8} throughput {100 * rate:+.2f}%  tokens/cycle {100 * t:+.2f}%  ms/cycle {100 * ms:+.2f}%")
for fam in list(FAM) + (["lin"] if X2 is not None else []):
    d_cv = np.zeros(n, dtype=int)
    picks = []
    for f in range(a.folds):
        tr = fold != f
        F = fam
        if fam == "lin":
            s2, s3, _, _ = lin_scores(tr)
            F = (s2, s3, "le")
        g2, g3 = grid(F)
        best = max(((score(tr, depth(F, t2, t3)), t2, t3) for t2 in g2 for t3 in g3))
        picks.append(best[1:])
        d_cv[fold == f] = depth(F, *best[1:])[fold == f]
    F = fam
    if fam == "lin":
        s2, s3, w2, w3 = lin_scores(np.ones(n, bool))
        F = (s2, s3, "le")
    g2, g3 = grid(F)
    full = max(((score(np.ones(n, bool), depth(F, t2, t3)), t2, t3) for t2 in g2 for t3 in g3))
    pp = per_prompt(np.ones(n, bool), d_cv)
    print(f"{fam:<5} held-out {100 * np.mean([v[0] for v in pp.values()]):+.2f}%  (" +
          ", ".join(f"{p} {100 * v[0]:+.1f}" for p, v in pp.items()) +
          f")  fit on all: ({full[1]:.3f}, {full[2]:.3f}) -> {100 * full[0]:+.2f}%  fold picks " +
          " ".join(f"({x:.2f},{y:.2f})" for x, y in picks))
    if fam == "lin":   # deployable: keep d2 iff a . (H0, H1, NL0) <= t2, d3 iff also b . (H0, H1, H2, NL0, NL1) <= t3
        print("      INKLING_GATE_LIN=" + ",".join(f"{x:.4f}" for x in -w2) + f",{full[1]:.4f};"
              + ",".join(f"{x:.4f}" for x in -w3) + f",{full[2]:.4f}")
