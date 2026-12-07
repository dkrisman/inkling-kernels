"""Upper bound of a late (mid-verify) cut of the 4th row: for cycles the live lpq rule keeps at
depth 3, drop row 3 for visits k..47 when an oracle score says it is unlikely to pay."""
import sys, io, contextlib, json, os
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import gate_sim as G
cost = json.load(open(os.path.join(os.path.dirname(_HERE), "data", "gate-costs-e25.json")))
with contextlib.redirect_stdout(io.StringIO()):
    r, _, _ = G.prepare(G.load(sys.argv[1:]), 0.2)
prompt = r["_p"]; keep = np.isin(prompt, list(cost["base"])); r = {k: v[keep] for k, v in r.items()}; prompt = prompt[keep]
H = [np.maximum(r[f"qent{j}"], 0) for j in range(3)]
NL = [-np.log(np.clip(r[f"pq{j}"], 1e-6, 1.0)) for j in range(3)]
P2 = np.minimum(1, np.minimum(1, r["r0"]) * r["r1"]); P3 = np.minimum(1, P2 * r["r2"])
tok = np.stack([1 + r["a320"], 1 + r["a320"] + P2, 1 + r["a320"] + P2 + P3], 1)
base = np.array([cost["base"][p] for p in prompt]); r4 = np.array([cost["r4"][p] for p in prompt])
s1 = np.array([cost["s1"][p] for p in prompt])
ms = np.stack([base + cost["d3"] + 2 / 48 * r4 - s1, base + cost["d3"] + 2 / 48 * r4, base + cost["d3"] + r4], 1)
U0, U1 = 0.5 * (H[0] + NL[0]), 0.5 * (H[1] + NL[1])
d = 1 + (U0 + H[1] <= 2.78) + ((U0 + H[1] <= 2.78) & (U0 + U1 + H[2] <= 2.23))
prompts = [p for p in cost["base"] if (prompt == p).any()]
def thr(t, m):
    return np.mean([(t[prompt == p].sum() / m[prompt == p].sum()) / (tok[prompt == p, 1].sum() / base[prompt == p].sum()) - 1 for p in prompts])
t0 = tok[np.arange(len(d)), d - 1]; m0 = ms[np.arange(len(d)), d - 1]
k3 = d == 3
print(f"{len(d)} cycles; live lpq depth shares {[round(float((d == j).mean()), 3) for j in (1, 2, 3)]}; throughput vs depth 2 {thr(t0, m0):+.2%}")
print(f"kept-3 cycles: mean P3 {P3[k3].mean():.3f}; P2 < 0.5 in {np.mean(P2[k3] < .5):.1%}; P2 < 0.2 in {np.mean(P2[k3] < .2):.1%}")
# r2 stand-in a late gate may use: E[min(1, r2)] as a function of H2 (fitted on all cycles, legal: H2 is the drafter's)
bins = np.quantile(H[2], np.linspace(0, 1, 21)); idx = np.clip(np.digitize(H[2], bins) - 1, 0, 19)
er2 = np.array([np.minimum(1, r["r2"][idx == i]).mean() for i in range(20)])[idx]
for name, sc in [("oracle P3 (illegal bound)", P3), ("final P2 x E[r2|H2] (legal if known)", P2 * er2), ("final P2 only", P2)]:
    for k in (8, 16, 24, 32):
        best = None
        for t in np.linspace(0, 0.8, 81):
            drop = k3 & (sc < t)
            t1 = np.where(drop, tok[:, 1], t0); m1 = np.where(drop, m0 - (48 - k) / 48 * r4, m0)
            v = thr(t1, m1)
            if best is None or v > best[0]:
                best = (v, t, drop.sum() / k3.sum())
        print(f"  {name:38s} cut after visit {k:2d}: {best[0] - thr(t0, m0):+.2%} (t {best[1]:.2f}, drops {best[2]:.0%} of kept-3)")
print("joint: early lpq thresholds refit with the late cut available (P2-oracle at visit k; in-sample)")
for k in (8, 16, 24):
    best = None
    for h2 in (2.5, 2.78, 3.1, 3.5):
        for h3 in (2.23, 2.6, 3.0, 3.5, 4.0, 5.0):
            dd = 1 + (U0 + H[1] <= h2) + ((U0 + H[1] <= h2) & (U0 + U1 + H[2] <= h3)); kk = dd == 3
            ta = tok[np.arange(len(dd)), dd - 1]; ma = ms[np.arange(len(dd)), dd - 1]
            for t in np.linspace(0, 0.6, 31):
                drop = kk & (P2 < t)
                v = thr(np.where(drop, tok[:, 1], ta), np.where(drop, ma - (48 - k) / 48 * r4, ma))
                if best is None or v > best[0]:
                    best = (v, h2, h3, t, kk.mean())
    print(f"  visit {k:2d}: {best[0] - thr(t0, m0):+.2%} over live (early {best[1]}, {best[2]}, late t {best[3]:.2f}, kept-3 at visit 2 {best[4]:.0%})")
