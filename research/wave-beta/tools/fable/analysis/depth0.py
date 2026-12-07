#!/usr/bin/env python3
"""Would a depth-0 option (verify no draft on the least confident cycles) pay? CPU only.
A gated cycle that keeps one draft costs c1 and emits 1 + a0 tokens; keeping none would cost
c1 - s0 and emit 1. Legal signal: functions of q_0 only (H0, top-1, full-vocabulary stats).
usage: depth0.py CAPDIR [s0_ms]"""
import contextlib, io, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/src/inkling-kernels/tools"))
import gate_sim as G
with contextlib.redirect_stdout(io.StringIO()):
    r, _, _ = G.prepare(G.load([sys.argv[1]]), 0.2)
s0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.25
prompt = r["_p"]; a0 = np.clip(r["a320"], 0, 1); H0 = np.maximum(r["qent0"], 0); qm = np.clip(r["qmax0"], 0, 1)
H1 = np.maximum(r["qent1"], 0)
c1 = {"code": 11.04, "prose": 10.91, "explain": 10.87, "longctx": 11.65, "edit": 11.04}
tpc = {"code": 2.43, "prose": 1.99, "explain": 1.96, "longctx": 1.98, "edit": 2.9}
ms = {"code": 12.36, "prose": 11.71, "explain": 11.72, "longctx": 12.69, "edit": 14.6}
print(f"depth-0 saving assumed {s0} ms; a cycle is worth dropping its only draft when E[a0 | q0] < lambda * s0")
print("quantile of H0 -> mean overlap a0 (all prompts):")
qs = np.quantile(H0, [0, .5, .7, .8, .9, .95, .98, 1.0])
for lo, hi in zip(qs[:-1], qs[1:]):
    m = (H0 >= lo) & (H0 <= hi)
    print(f"  H0 in [{lo:5.2f}, {hi:5.2f}]  n={m.sum():6d}  mean a0 {a0[m].mean():.3f}  top-1 q {qm[m].mean():.3f}")
for p in ("code", "prose", "explain", "longctx"):
    sel = prompt == p
    lam = tpc[p] / ms[p]
    best = (0.0, None, 0.0)
    for t in np.quantile(H0[sel], np.linspace(0.5, 0.999, 60)):
        m = sel & (H0 > t)                      # these cycles would keep one draft today (H0 + H1 > 2.8 mostly)
        gain_tok_equiv = (lam * s0 - a0[m]).sum()       # ms saved, valued in tokens, minus tokens lost
        rel = gain_tok_equiv / (tpc[p] * sel.sum())     # relative throughput change
        if rel > best[0]:
            best = (rel, t, m.sum() / sel.sum())
    print(f"{p:<8} lambda*s0 = {lam * s0:.3f}; best H0 threshold {best[1] if best[1] is None else round(float(best[1]), 2)} "
          f"-> {100 * best[0]:+.2f}% throughput, {100 * best[2]:.1f}% of cycles at depth 0")
