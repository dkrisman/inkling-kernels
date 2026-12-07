#!/usr/bin/env python3
"""Arm effects on ms per cycle, adjusted for what varies by run and is not the arm's doing.

usage: ab_adjust.py OUTDIR [BASE_ARM] [--drop-round N,M] [--prompts code,prose,...]

A request's ms per cycle depends on the mix of cycle shapes it happened to draw: kept-3 cycles are
1.45 ms longer than kept-2, kept-1 are 1.05 shorter, copy cycles verify up to 8 rows. Those shares
vary by run (text luck) and move ms per cycle by more than the effects under test. This fits, over
all requests of a tools/ab_host.sh-style folder,

    ms_cycle = prompt + b * (tokens per cycle - prompt mean) + c * (copy cycles per cycle) + arm

by least squares (tokens per cycle stands in for the kept-depth mix, which the per-request log
line does not carry) and prints each arm's effect against the base arm with its standard error,
next to the unadjusted difference. If the side logs carry per-request gate counts
("inkling-kernels gatemix" lines, logged by depthgate.py per request; "fable gatemix" from Fable's
wave-beta hook), the kept-1 / kept-3 shares are used instead. From research wave beta (Fable);
resolves an arm to about ±0.01-0.02 ms per cycle in 3-4 rounds, where ab_analyze.py's raw
difference of means is about ±0.04 ms.
"""
import collections, glob, os, re, sys
import numpy as np

args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = args[0]
BASE = args[1] if len(args) > 1 else "base"
drop = set()
if "--drop-round" in sys.argv:
    i = sys.argv.index("--drop-round")
    drop = {x for x in sys.argv[i + 1].split(",") if x.isdigit()}
recs = []
for res in sorted(glob.glob(os.path.join(out, "res-*.txt"))):
    label = os.path.basename(res)[4:-4]
    arm, rnd = label.rsplit("-r", 1)
    if rnd in drop:
        continue
    reqs = []
    for line in open(res):
        f = line.split()
        if len(f) >= 8 and f[0] == label:
            reqs.append({"prompt": f[1], "ct": int(f[4]), "tps": float(f[7])})
    mtp, mix = [], []
    for line in open(os.path.join(out, f"side-{label}.log"), errors="ignore"):
        m = re.search(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=([\d.]+)", line)
        if m and int(m.group(1)) >= 100:
            c = re.search(r"copy=(\d+)/(\d+) in (\d+)", line)
            mtp.append({"tokens": int(m.group(1)), "cycles": int(m.group(2)),
                        "copy_cycles": int(c.group(3)) if c else 0, "copy_drafted": int(c.group(2)) if c else 0})
        g = re.search(r"(?:fable|inkling-kernels) gatemix: kept (\d+)/(\d+)/(\d+) tokens=(\d+)", line)
        if g and int(g.group(4)) >= 100:
            mix.append([int(x) for x in g.groups()[:3]])
    for i, (rq, mt) in enumerate(zip(reqs, mtp)):
        if abs(rq["ct"] - mt["tokens"]) > 2:
            continue
        r = {**rq, **mt, "arm": arm, "round": rnd,
             "ms": 1000 * (rq["ct"] - 1) / rq["tps"] / mt["cycles"], "tpc": mt["tokens"] / mt["cycles"]}
        if len(mix) == len(mtp):
            k = mix[i]
            r["s1"], r["s3"] = k[0] / mt["cycles"], k[2] / mt["cycles"]
        recs.append(r)
arms = sorted({r["arm"] for r in recs}, key=lambda a: (a != BASE, a))
if "--prompts" in sys.argv:
    keepp = set(sys.argv[sys.argv.index("--prompts") + 1].split(","))
    recs = [r for r in recs if r["prompt"] in keepp]
prompts = sorted({r["prompt"] for r in recs})
n = len(recs)
have_mix = all("s1" in r for r in recs)
y = np.array([r["ms"] for r in recs])
cols, names = [], []
for p in prompts:
    cols.append(np.array([r["prompt"] == p for r in recs], float)); names.append(f"prompt:{p}")
if have_mix:
    for key in ("s1", "s3"):
        v = np.array([r[key] for r in recs])
        for p in prompts:                       # centered within prompt
            m = np.array([r["prompt"] == p for r in recs])
            v[m] -= v[m].mean()
        cols.append(v); names.append(key)
else:
    v = np.array([r["tpc"] for r in recs])
    for p in prompts:
        m = np.array([r["prompt"] == p for r in recs])
        v[m] -= v[m].mean()
    cols.append(v); names.append("tpc")
cols.append(np.array([r["copy_drafted"] / r["cycles"] for r in recs])); names.append("copy drafts/cycle")
cols.append(np.array([r["copy_cycles"] / r["cycles"] for r in recs])); names.append("copy cycles/cycle")
for a in arms[1:]:
    cols.append(np.array([r["arm"] == a for r in recs], float)); names.append(f"arm:{a}")
X = np.stack(cols, axis=1)
while np.linalg.matrix_rank(X) < X.shape[1]:   # every copy cycle has 7 drafts, or there are none
    j = max(i for i, nm in enumerate(names) if nm.startswith("copy"))
    X = np.delete(X, j, axis=1)
    del names[j]
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
resid = y - X @ beta
dof = n - X.shape[1]
s2 = resid @ resid / dof
cov = s2 * np.linalg.inv(X.T @ X)
se = np.sqrt(np.diag(cov))
mean_ms = y.mean()
print(f"{n} requests, {len(arms)} arms, residual sd {np.sqrt(s2):.3f} ms/cycle"
      + (" (kept-depth shares from the gate log)" if have_mix else " (tokens per cycle as the depth-mix proxy)"))
for nm, b, s in zip(names, beta, se):
    if not nm.startswith("prompt:") and not nm.startswith("arm:"):
        print(f"  covariate {nm:<18} {b:+.3f} ±{s:.3f} ms/cycle per unit")
print(f"arm effects on ms per cycle against {BASE} (adjusted | unadjusted mean of per-prompt differences):")
for a in arms[1:]:
    j = names.index(f"arm:{a}")
    raw = np.mean([np.mean([r["ms"] for r in recs if r["arm"] == a and r["prompt"] == p]) -
                   np.mean([r["ms"] for r in recs if r["arm"] == BASE and r["prompt"] == p]) for p in prompts])
    print(f"  {a:<10} {beta[j]:+.3f} ±{se[j]:.3f} ms  ({100 * beta[j] / mean_ms:+.2f}% ±{100 * se[j] / mean_ms:.2f})"
          f"   | unadjusted {raw:+.3f} ms")
