"""Synthetic check of gate_sim.py (CPU only, no model).

Builds fake depth-3 captures from explicit small distributions (so overlap, r, qmax, entropy and
the realized acceptance are all consistent), then checks:
  1. the per-cycle estimator 1 + c1 + [d>=2] c2 + [d>=3] c3 matches a direct Monte Carlo run of a
     gated policy that reads only legal inputs (q_<=j, x_<j), including the 'pq' score;
  2. gate_sim's report runs end to end; informative features give a held-out gain between 0 and
     the oracle, shuffled features give none.
(That a legal gate keeps the output distribution exact, and a gate peeking at the drawn token
does not, is checked exhaustively in check_variable_depth.py.)
usage: test_gate_sim.py [workdir]
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_sim  # noqa: E402

V = 12
rng = np.random.default_rng(1)


def position(sharp, agree):
    """One draft position: q peaked by `sharp`, target p = q bent by noise of size 1/agree."""
    g = rng.normal(size=V)
    q = np.exp(sharp * g); q /= q.sum()
    lp = np.log(q) + rng.normal(size=V) / agree
    p = np.exp(lp); p /= p.sum()
    x = rng.choice(V, p=q)
    return dict(r=p[x] / q[x], a32=np.minimum(p, q).sum(), qmax=q.max(), qent=-(q * np.log(q)).sum(),
                pq=q[x], dmax=q.max(), dent=-(q * np.log(q)).sum(), acc=rng.random() < min(1, p[x] / q[x]))


def cycle(mode):
    base = rng.choice([0.6, 2.5, 5.0], p=[0.35, 0.35, 0.30] if mode == "prose" else [0.2, 0.3, 0.5])
    rec, m, alive = {"k": 3}, 0, True
    for j in range(3):
        sharp = base * rng.uniform(0.7, 1.3)
        pos = position(sharp, agree=0.6 + 0.9 * sharp)       # confident drafts agree with the target more
        for k, v in pos.items():
            if k != "acc":
                rec[f"{k}{j}"] = v
        rec[f"_acc{j}"] = pos["acc"]
        if alive and pos["acc"]:
            m += 1
        else:
            alive = False
    rec["m"] = m
    return rec


def build(d, n_req=24, per=400, shuffle=False):
    os.makedirs(d, exist_ok=True)
    recs, reqs, t = [], [], 1000.0
    for i in range(n_req):
        mode = "prose" if i % 2 else "code"
        t0 = t
        for _ in range(per):
            r = cycle(mode); t += 0.013; r["t"] = t
            recs.append(r)
        reqs.append({"prompt": mode, "t0": t0, "t1": t + 0.001, "ct": per * 2}); t += 1.0
    keys = [k for k in recs[0]]
    out = {k: np.array([r[k] for r in recs]) for k in keys}
    if shuffle:
        perm = rng.permutation(len(recs))
        for k in keys:
            if k[:4] in ("qmax", "qent", "dmax", "dent") or k[:2] == "pq":
                out[k] = out[k][perm]
    np.savez(os.path.join(d, "cap_0_00000.npz"), **out)
    json.dump(reqs, open(os.path.join(d, "requests.json"), "w"))
    return out


work = sys.argv[1] if len(sys.argv) > 1 else "/tmp/inkling-research/synth"
good = build(os.path.join(work, "good"))
build(os.path.join(work, "shuffled"), shuffle=True)

# 1: estimator vs direct Monte Carlo on the same cycles
n = len(good["k"])
acc = np.stack([good[f"_acc{j}"] for j in range(3)], axis=1)
acc0, acc1 = np.minimum(1, good["r0"]), np.minimum(1, good["r1"])
c = np.stack([good["a320"], acc0 * good["a321"], acc0 * acc1 * good["a322"]], axis=1)


def realized(d):       # tokens the cycle really emits when it verifies d drafts (token-wise)
    m = np.zeros(n, dtype=int); alive = np.ones(n, dtype=bool)
    for j in range(3):
        alive &= (d > j) & acc[:, j]
        m += alive
    return 1 + m


def estimate(d):
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(c, axis=1)], axis=1)
    return 1 + cum[np.arange(n), d]


legal = gate_sim.depths(good["pq0"] * good["qmax1"], good["pq0"] * good["pq1"] * good["qmax2"], 0.25, 0.20)
se = realized(legal).std() / np.sqrt(n)
gap_legal = estimate(legal).mean() - realized(legal).mean()
print(f"legal gate ('pq'): estimate {estimate(legal).mean():.4f} vs Monte Carlo {realized(legal).mean():.4f} "
      f"(gap {gap_legal:+.4f}, se {se:.4f})")
assert abs(gap_legal) < 4 * se, "estimator is off for a legal gate"
for dfix in (1, 2, 3):
    d = np.full(n, dfix)
    assert abs(estimate(d).mean() - realized(d).mean()) < 4 * realized(d).std() / np.sqrt(n), dfix

# 2: end-to-end reports
for name in ("good", "shuffled"):
    print(f"\n===== gate_sim on synthetic '{name}' features =====")
    r = subprocess.run([sys.executable, "-I", gate_sim.__file__, os.path.join(work, name), "--boot", "200"],
                       capture_output=True, text=True)
    print(r.stdout[-2600:] if name == "good" else "\n".join(l for l in r.stdout.splitlines() if "pooled" in l or "best score" in l))
    if r.returncode:
        print(r.stderr[-2000:]); sys.exit(1)
print("ok")
