#!/usr/bin/env python3
"""Offline study of Question G (better gate signal + depth 0 + prefix/history features)
on cap-depth3-big with E21's measured in-server cycle costs.
"""
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, "~/src/inkling-kernels/tools")
import gate_sim as G

# E21 in-server costs; for depth 0 (1 row): standalone 1-row is 9.10 ms vs 2-row 10.40 ms (-1.30 ms);
# in-server s1 (3->2 rows) is 1.05 ms vs standalone 1.30 ms (ratio ~0.81), so conservatively model s0 = 1.00 ms
# (and also check s0 = 0.80 ms and 1.20 ms).
COSTS = {
    "base": {"code": 11.92, "prose": 11.78, "explain": 11.79, "longctx": 12.85, "edit": 12.42},
    "d3": 0.105,
    "r4": {"code": 1.49, "prose": 1.49, "explain": 1.46, "longctx": 1.45, "edit": 1.49},
    "s1": {"code": 1.05, "prose": 1.04, "explain": 1.09, "longctx": 1.37, "edit": 1.05},
}

with contextlib.redirect_stdout(io.StringIO()):
    r, _, _ = G.prepare(G.load(["~/src/inkling-research/cap-depth3-big"]), 0.2)

g, prompt = r["_g"], r["_p"]
keep = np.isin(prompt, list(COSTS["base"]))
r = {k: v[keep] for k, v in r.items()}
g, prompt = g[keep], prompt[keep]
prompts = ["code", "prose", "explain", "longctx", "edit"]
n = len(g)

# Sort cycles within each request by timestamp t so past-cycle history is causal
order = np.lexsort((r["t"], g))
r = {k: v[order] for k, v in r.items()}
g, prompt = g[order], prompt[order]

# Block-verification expected tokens for depth j = 0, 1, 2, 3
P1 = r["a320"]
P2 = np.minimum(1.0, np.minimum(1.0, r["r0"]) * r["r1"])
P3 = np.minimum(1.0, P2 * r["r2"])
tok = np.stack([np.ones(n), 1.0 + P1, 1.0 + P1 + P2, 1.0 + P1 + P2 + P3], axis=1)  # (n, 4) for j=0,1,2,3

base = np.array([COSTS["base"][p] for p in prompt])
r4 = np.array([COSTS["r4"][p] for p in prompt])
s1 = np.array([COSTS["s1"][p] for p in prompt])

def make_ms(s0_val=1.00):
    # Gate decides after visit 2 (2/48 of block runs at 4 rows)
    # j=0 saves s1 + s0_val * (46/48) relative to j=2? Actually s1 already includes 46/48 effect in E21.
    return np.stack([
        base + COSTS["d3"] + (2 / 48) * r4 - s1 - s0_val,
        base + COSTS["d3"] + (2 / 48) * r4 - s1,
        base + COSTS["d3"] + (2 / 48) * r4,
        base + COSTS["d3"] + r4,
    ], axis=1)

ms_d = make_ms(1.00)

def eval_policy(d, label, ms_mat=ms_d):
    ratios = []
    parts = []
    for p in prompts:
        m = prompt == p
        t = tok[m, d[m]].sum()
        ms = ms_mat[m, d[m]].sum()
        t2 = tok[m, 2].sum()
        ms2 = base[m].sum()
        rt = (t / ms) / (t2 / ms2) - 1.0
        ratios.append(rt)
        parts.append(f"{p} {100*rt:+.2f}%")
    sh = " / ".join(f"{np.mean(d == k):.2f}" for k in range(4))
    print(f"{label:<36} mean {100*np.mean(ratios):+.2f}%  ({', '.join(parts)})  d0/1/2/3={sh}")

# 1. Live baseline (2.8, 1.7)
H = [np.maximum(r[f"qent{j}"], 0.0) for j in range(3)]
DH = [np.maximum(r[f"dent{j}"], 0.0) for j in range(3)]
QM = [np.clip(r[f"qmax{j}"], 0.0, 1.0) for j in range(3)]
DM = [np.clip(r[f"dmax{j}"], 0.0, 1.0) for j in range(3)]
PQ = [np.clip(r[f"pq{j}"], 1e-6, 1.0) for j in range(3)]
NQ = [np.maximum(r[f"nq{j}"], 1.0) for j in range(3)]

d_live = np.where(H[0] + H[1] > 2.8, 1, np.where(H[0] + H[1] + H[2] > 1.7, 2, 3))
eval_policy(d_live, "Live sum(2.8, 1.7) [d in 1..3]")

# 2. Oracle for d in {1,2,3} and d in {0,1,2,3}
for allowed, name in [([1, 2, 3], "Oracle d in {1,2,3}"), ([0, 1, 2, 3], "Oracle d in {0,1,2,3} (s0=1.0)")]:
    d_or = np.full(n, 2)
    for p in prompts:
        m = prompt == p
        lam = 0.17
        for _ in range(40):
            vals = tok[m][:, allowed] - lam * ms_d[m][:, allowed]
            pick = np.array(allowed)[np.argmax(vals, axis=1)]
            lam = tok[m, pick].sum() / ms_d[m, pick].sum()
        d_or[m] = pick
    eval_policy(d_or, name)

# Check prose distribution of P1, P2, P3 vs H0, H1, H2
print("\n=== Acceptance stats by prompt ===")
for p in prompts:
    m = prompt == p
    print(f"  {p:<8} E[P1]={P1[m].mean():.3f} E[P2]={P2[m].mean():.3f} E[P3]={P3[m].mean():.3f} "
          f"mean H0/1/2={H[0][m].mean():.2f}/{H[1][m].mean():.2f}/{H[2][m].mean():.2f} "
          f"P(P1<0.2)={(P1[m]<0.2).mean():.2f} P(H0>2.5)={(H[0][m]>2.5).mean():.2f}")

# Check prose: bin by H0 to see if depth 0 EVER wins!
print("\n=== Binned E[P1] by H0 (prose vs code) ===")
for p in ["prose", "explain", "code", "longctx"]:
    m = prompt == p
    bins = [(0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 9.0)]
    row_s = []
    for lo, hi in bins:
        mm = m & (H[0] >= lo) & (H[0] < hi)
        if mm.sum() > 20:
            row_s.append(f"[{lo:.1f},{hi:.1f}): n={mm.sum()} P1={P1[mm].mean():.2f}")
    print(f"  {p:<8} " + " | ".join(row_s))

# 3. Build rich LEGAL features for predicting E[P1], E[P2], E[P3]:
# Legal for j=1 (decide d1): q0 features + past cycles' EMA(m), EMA(H0)
# Legal for j=2 (decide d2): q0, q1, pq0 (drawn d0!) + past cycles' EMA
# Legal for j=3 (decide d3): q0, q1, q2, pq0, pq1 + past cycles' EMA
ema_m = np.zeros(n)
ema_h0 = np.zeros(n)
ema_r0 = np.zeros(n)
for gid in np.unique(g):
    idx = np.flatnonzero(g == gid)
    em, eh, er = 1.1, 1.2, 0.65
    for k, i in enumerate(idx):
        ema_m[i] = em
        ema_h0[i] = eh
        ema_r0[i] = er
        em = 0.85 * em + 0.15 * r["m"][i]
        eh = 0.85 * eh + 0.15 * H[0][i]
        er = 0.85 * er + 0.15 * min(1.0, r["r0"][i])

# 5-fold CV by request
fold = np.zeros(n, dtype=int)
for p in prompts:
    for i, gid in enumerate(np.unique(g[prompt == p])):
        fold[g == gid] = i % 5

def fit_linear_predict(X, y, folds):
    pred = np.zeros(len(y))
    for f in range(5):
        tr, te = folds != f, folds == f
        Xa = np.column_stack([np.ones(tr.sum()), X[tr]])
        # ridge
        w = np.linalg.solve(Xa.T @ Xa + 10.0 * np.eye(Xa.shape[1]), Xa.T @ y[tr])
        pred[te] = np.column_stack([np.ones(te.sum()), X[te]]) @ w
    return pred

# Feature sets:
# A: current live features only (H0, H1, H2)
X1_A = np.column_stack([H[0], H[0]**2])
X2_A = np.column_stack([H[0], H[1], H[0]+H[1], H[0]*H[1]])
X3_A = np.column_stack([H[0], H[1], H[2], H[0]+H[1]+H[2]])

# B: all legal single-cycle features from q0..q2 + pq0, pq1 + dent/dmax/nq
logpq0, logpq1 = -np.log(PQ[0]), -np.log(PQ[1])
lognq0, lognq1, lognq2 = np.log(NQ[0]), np.log(NQ[1]), np.log(NQ[2])
X1_B = np.column_stack([H[0], DH[0], QM[0], DM[0], lognq0, DH[0]-H[0]])
X2_B = np.column_stack([H[0], H[1], DH[0], DH[1], QM[0], QM[1], DM[0], DM[1], lognq0, lognq1, logpq0, PQ[0], QM[0]*QM[1], PQ[0]*QM[1]])
X3_B = np.column_stack([H[0], H[1], H[2], DH[0], DH[1], DH[2], QM[0], QM[1], QM[2], DM[0], DM[1], DM[2],
                        lognq0, lognq1, lognq2, logpq0, logpq1, PQ[0], PQ[1], PQ[0]*PQ[1]*QM[2]])

# C: B + past-cycle EMA (online request adaptation)
X1_C = np.column_stack([X1_B, ema_m, ema_h0, ema_r0])
X2_C = np.column_stack([X2_B, ema_m, ema_h0, ema_r0])
X3_C = np.column_stack([X3_B, ema_m, ema_h0, ema_r0])

# D: ONLY cheap features available from sparse q (no full-vocab dent/dmax/nq): H, QM, PQ, EMA
X1_D = np.column_stack([H[0], QM[0], ema_m, ema_h0, ema_r0])
X2_D = np.column_stack([H[0], H[1], QM[0], QM[1], logpq0, PQ[0], PQ[0]*QM[1], ema_m, ema_h0, ema_r0])
X3_D = np.column_stack([H[0], H[1], H[2], QM[0], QM[1], QM[2], logpq0, logpq1, PQ[0], PQ[1], PQ[0]*PQ[1]*QM[2], ema_m, ema_h0, ema_r0])

print("\n=== Cross-validated R^2 predicting P1, P2, P3 (all vs prose) ===")
for name, (X1, X2, X3) in [("A: H0..2 only", (X1_A, X2_A, X3_A)),
                           ("D: sparse q + pq + EMA", (X1_D, X2_D, X3_D)),
                           ("B: full q+d+pq", (X1_B, X2_B, X3_B)),
                           ("C: full q+d+pq + EMA", (X1_C, X2_C, X3_C))]:
    p1 = fit_linear_predict(X1, P1, fold)
    p2 = fit_linear_predict(X2, P2, fold)
    p3 = fit_linear_predict(X3, P3, fold)
    def r2(y, yh, m=slice(None)):
        return 1.0 - np.sum((y[m] - yh[m])**2) / np.sum((y[m] - y[m].mean())**2)
    mp = prompt == "prose"
    print(f"  {name:<24} ALL R2: P1={r2(P1,p1):.3f} P2={r2(P2,p2):.3f} P3={r2(P3,p3):.3f} | "
          f"PROSE R2: P1={r2(P1,p1,mp):.3f} P2={r2(P2,p2,mp):.3f} P3={r2(P3,p3,mp):.3f}")

    # Expected utility decision rule (CV-fitted global lambda!)
    for allow_d0 in (False, True):
        allowed = [0, 1, 2, 3] if allow_d0 else [1, 2, 3]
        ptok = np.stack([np.ones(n), 1.0 + p1, 1.0 + p1 + p2, 1.0 + p1 + p2 + p3], axis=1)
        # Fit scalar lambda on training folds
        d_cv = np.full(n, 2)
        for f in range(5):
            tr, te = fold != f, fold == f
            best_sc, best_lam = -1e9, 0.165
            for lam in np.linspace(0.12, 0.24, 61):
                # use prompt-agnostic nominal costs for decision! (base=12.0, s0=1.0, s1=1.08, r4=1.48)
                nom_ms = np.array([12.0 - 1.08 - 1.00, 12.0 - 1.08, 12.0, 12.0 + 1.48])[allowed]
                pick_tr = np.array(allowed)[np.argmax(ptok[tr][:, allowed] - lam * nom_ms[None, :], axis=1)]
                # objective = mean per-prompt ratio
                sc = np.mean([(tok[tr & (prompt==p), pick_tr[prompt[tr]==p]].sum() /
                               ms_d[tr & (prompt==p), pick_tr[prompt[tr]==p]].sum()) /
                              (tok[tr & (prompt==p), 2].sum() / base[tr & (prompt==p)].sum()) - 1
                              for p in prompts])
                if sc > best_sc:
                    best_sc, best_lam = sc, lam
            nom_ms = np.array([12.0 - 1.08 - 1.00, 12.0 - 1.08, 12.0, 12.0 + 1.48])[allowed]
            d_cv[te] = np.array(allowed)[np.argmax(ptok[te][:, allowed] - best_lam * nom_ms[None, :], axis=1)]
        tag = f"{name} [{'d0..3' if allow_d0 else 'd1..3'}]"
        eval_policy(d_cv, tag)

# Also check s0 sensitivity for D with d0..3
print("\n=== Depth-0 sensitivity to s0 (ms saved by 1 row vs 2 rows) ===")
p1 = fit_linear_predict(X1_D, P1, fold)
p2 = fit_linear_predict(X2_D, P2, fold)
p3 = fit_linear_predict(X3_D, P3, fold)
ptok = np.stack([np.ones(n), 1.0 + p1, 1.0 + p1 + p2, 1.0 + p1 + p2 + p3], axis=1)
for s0_val in (0.70, 1.00, 1.25):
    ms_s = make_ms(s0_val)
    d_cv = np.full(n, 2)
    allowed = [0, 1, 2, 3]
    for f in range(5):
        tr, te = fold != f, fold == f
        best_sc, best_lam = -1e9, 0.165
        nom_ms = np.array([12.0 - 1.08 - s0_val, 12.0 - 1.08, 12.0, 12.0 + 1.48])
        for lam in np.linspace(0.12, 0.24, 61):
            pick_tr = np.argmax(ptok[tr] - lam * nom_ms[None, :], axis=1)
            sc = np.mean([(tok[tr & (prompt==p), pick_tr[prompt[tr]==p]].sum() /
                           ms_s[tr & (prompt==p), pick_tr[prompt[tr]==p]].sum()) /
                          (tok[tr & (prompt==p), 2].sum() / base[tr & (prompt==p)].sum()) - 1
                          for p in prompts])
            if sc > best_sc:
                best_sc, best_lam = sc, lam
        d_cv[te] = np.argmax(ptok[te] - best_lam * nom_ms[None, :], axis=1)
    eval_policy(d_cv, f"D sparse+pq+EMA (s0={s0_val:.2f} ms)", ms_mat=ms_s)
