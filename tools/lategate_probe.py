"""How well can the verify's own rows, part way through the forward, predict that the 4th row pays?
(a second, later cut of row 3 in kept-3 cycles.)

usage: lategate_probe.py CAPDIR [--costs JSON] [--pca 256] [--folds 5]
CAPDIR: a depth-3 replay capture taken with INKLING_REPLAY_HID (tools/capture_depth3.sh HID=6,12,...).

Every cycle the live lpq gate (2.78, 2.23) keeps at depth 3 may drop row 3 after visit v when a
predicted value of the 4th row, E[P3 | what is known at v], falls under a threshold; the cycle then
costs (48 - v) / 48 * r4 less and yields depth 2's tokens. P3 = min(1, P2 * r2) is the block weight
of the third draft (as in tools/gate_fit.py). Predictors (ridge regressions of P3, fitted out of fold,
folds by request):
  drafter   the gate's legal inputs (H0-2, NL0-1, qmax0-2): what visit 2 already knows
  +lens     plus the logit lens at visit v: for d1 and d2 (rows 0, 1) the lens ratio and overlap,
            full and restricted to the draft's candidates; for row 2 only what does not read d3
            (overlap with q3, top-1, entropy)
  +probe    plus a linear probe on the three rows' hidden states at v (PCA to --pca dimensions,
            fitted without labels on all cycles)
  oracle    the final P2 times E[r2 | H2] (what a perfect predictor of d1 and d2's fate could do)
Reading p at row 2 evaluated at d3 would not be exact, so lr/cr of row 2 are never used.
"""

import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_sim as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cap")
ap.add_argument("--costs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                                               "gate-costs-e25.json"))
ap.add_argument("--pca", type=int, default=256)
ap.add_argument("--folds", type=int, default=5)
a = ap.parse_args()
cost = json.load(open(a.costs))
with contextlib.redirect_stdout(io.StringIO()):
    r, _, _ = G.prepare(G.load([a.cap]), 0.2)
prompt, g = r["_p"], r["_g"]
keep = np.isin(prompt, list(cost["base"]))
r = {k: v[keep] for k, v in r.items()}
prompt, g = prompt[keep], g[keep]
visits = sorted(int(k[1:]) for k in r if k.startswith("h") and k[1:].isdigit())
n = len(g)
prompts = [p for p in cost["base"] if (prompt == p).any()]

H = [np.maximum(r[f"qent{j}"], 0) for j in range(3)]
NL = [-np.log(np.clip(r[f"pq{j}"], 1e-6, 1)) for j in range(3)]
QM = [np.clip(r[f"qmax{j}"], 0, 1) for j in range(3)]
P2 = np.minimum(1, np.minimum(1, r["r0"]) * r["r1"])
P3 = np.minimum(1, P2 * r["r2"])
tok = np.stack([1 + r["a320"], 1 + r["a320"] + P2, 1 + r["a320"] + P2 + P3], 1)
base = np.array([cost["base"][p] for p in prompt])
r4 = np.array([cost["r4"][p] for p in prompt])
s1 = np.array([cost["s1"][p] for p in prompt])
ms = np.stack([base + cost["d3"] + 2 / 48 * r4 - s1, base + cost["d3"] + 2 / 48 * r4, base + cost["d3"] + r4], 1)
U0, U1 = 0.5 * (H[0] + NL[0]), 0.5 * (H[1] + NL[1])


def depth(h2, h3):
    v2 = U0 + H[1] <= h2
    return 1 + v2 + (v2 & (U0 + U1 + H[2] <= h3))


def thr(t, m):
    return np.mean([(t[prompt == p].sum() / m[prompt == p].sum()) /
                    (tok[prompt == p, 1].sum() / base[prompt == p].sum()) - 1 for p in prompts])


d_live = depth(2.78, 2.23)
idx = np.arange(n)
T0, M0 = tok[idx, d_live - 1], ms[idx, d_live - 1]
live = thr(T0, M0)

fold = np.zeros(n, dtype=int)
for p in prompts:
    for i, gid in enumerate(np.unique(g[prompt == p])):
        fold[g == gid] = i % a.folds


def oof(X, y, lam=1.0):
    """Out-of-fold ridge predictions (standardized features)."""
    X = np.asarray(X, dtype=np.float64)
    out = np.zeros(n)
    for f in range(a.folds):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X - mu) / sd
        A = np.hstack([Z[tr], np.ones((tr.sum(), 1))])
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
        out[te] = np.hstack([Z[te], np.ones((te.sum(), 1))]) @ w
    return out


def lg(x):
    return np.log(np.clip(x, 1e-4, 1e4))


def late(pred, v, d0=d_live):
    """Best gain over live from cutting row 3 after visit v where pred < t (threshold swept)."""
    k3 = d0 == 3
    Ta, Ma = tok[idx, d0 - 1], ms[idx, d0 - 1]
    best = (thr(Ta, Ma) - live, None, 0.0)
    for t in np.quantile(pred[k3], np.linspace(0, 0.8, 81)):
        drop = k3 & (pred < t)
        v_ = thr(np.where(drop, tok[:, 1], Ta), np.where(drop, Ma - (48 - v) / 48 * r4, Ma)) - live
        if v_ > best[0]:
            best = (v_, t, drop.sum() / max(k3.sum(), 1))
    return best


drafter = np.stack([H[0], H[1], H[2], NL[0], NL[1], QM[0], QM[1], QM[2]], 1)
bins = np.quantile(H[2], np.linspace(0, 1, 21))
hb = np.clip(np.digitize(H[2], bins) - 1, 0, 19)
er2 = np.array([np.minimum(1, r["r2"][hb == i]).mean() if (hb == i).any() else 0 for i in range(20)])[hb]
pred_d = oof(drafter, P3)

print(f"{n} cycles, {len(np.unique(g))} requests ({', '.join(f'{p} {int((prompt == p).sum())}' for p in prompts)}); "
      f"visits {visits}")
print(f"live lpq (2.78, 2.23): depth 1/2/3 {np.round([(d_live == j).mean() for j in (1, 2, 3)], 3).tolist()}, "
      f"{live:+.2%} over fixed depth 2; kept-3 mean P3 {P3[d_live == 3].mean():.3f}")
print("gain over live from a cut of row 3 after visit v (threshold swept on out-of-fold predictions; "
      "share of kept-3 cycles cut)")
print(f"{'visit':>5} {'drafter':>16} {'+lens':>16} {'+lens+probe':>16} {'oracle P2':>16}   corr(pred, P3) d / lens / probe")
rows = []
for v in visits:
    lens = []
    for j in (0, 1):
        lens += [lg(r[f"lr{v}_{j}"]), lg(r[f"cr{v}_{j}"]), r[f"la{v}_{j}"], r[f"ca{v}_{j}"],
                 r[f"lt{v}_{j}"], r[f"le{v}_{j}"]]
    lens += [r[f"la{v}_2"], r[f"ca{v}_2"], r[f"lt{v}_2"], r[f"le{v}_2"]]
    lens = np.stack(lens, 1)
    lens = np.nan_to_num(lens, nan=0.0, posinf=0.0, neginf=0.0)
    Xl = np.hstack([drafter, lens])
    pred_l = oof(Xl, P3)
    hv = r[f"h{v}"].astype(np.float32).reshape(n, -1)
    hv = hv - hv.mean(0)
    _, _, vt = np.linalg.svd(hv[np.random.default_rng(0).choice(n, min(n, 8000), replace=False)], full_matrices=False)
    hp = hv @ vt[:a.pca].T
    pred_p = oof(np.hstack([Xl, hp]), P3, lam=10.0)
    res = [late(pred_d, v), late(pred_l, v), late(pred_p, v), late(P2 * er2, v)]
    cc = [np.corrcoef(x, P3)[0, 1] for x in (pred_d, pred_l, pred_p)]
    print(f"{v:>5} " + " ".join(f"{x[0]:+7.2%} ({x[2]:4.0%}) " for x in res) + f"  {cc[0]:.2f} / {cc[1]:.2f} / {cc[2]:.2f}")
    rows.append((v, pred_l, pred_p))

print("joint: early h3 loosened so more cycles start at depth 3, the late cut on the +lens+probe predictor")
for v, pred_l, pred_p in rows:
    best = None
    for h3 in (2.23, 2.6, 3.0, 3.5, 4.0):
        d0 = depth(2.78, h3)
        x = late(pred_p, v, d0)
        if best is None or x[0] > best[0][0]:
            best = (x, h3, (d0 == 3).mean())
    print(f"  visit {v:2d}: {best[0][0]:+.2%} over live (h3 {best[1]}, kept-3 at visit 2 {best[2]:.0%}, "
          f"cut {best[0][2]:.0%} of them)")
