#!/usr/bin/env python3
"""Analyze a tools/ab_host.sh run: join chat_bench rows with the side servers' MTP log lines and
report, per arm and prompt, tok/s, tokens per cycle and wall ms per cycle, then each arm against
the base arm (mean of per-prompt ratios with a propagated standard error) and the depth gate's
last cumulative mix per arm.

usage: ab_analyze.py OUTDIR [BASE_ARM]     (BASE_ARM defaults to "base", else the first arm)

ms per cycle is the precise number (about ±0.3% over 4 rounds x 2 runs); tokens per cycle swings
about ±1%, so tok/s resolves about ±0.7%. From research wave alpha (Fable).
"""
import glob, os, re, sys, collections
import numpy as np
out = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else None
rows = collections.defaultdict(list)     # (arm, prompt) -> list of dict
for res in sorted(glob.glob(os.path.join(out, "res-*.txt"))):
    label = os.path.basename(res)[4:-4]
    arm = label.rsplit("-r", 1)[0]
    reqs = []
    for line in open(res):
        f = line.split()
        if len(f) >= 8 and f[0] == label:
            reqs.append({"prompt": f[1], "ct": int(f[4]), "tps": float(f[7])})
    mtp = []
    for line in open(os.path.join(out, f"side-{label}.log"), errors="ignore"):
        m = re.search(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) tok/cycle=([\d.]+).*?backbone=([\d.]+)ms", line)
        if m and int(m.group(1)) >= 100:
            c = re.search(r"copy=(\d+)/(\d+) in (\d+)", line)
            mtp.append({"tokens": int(m.group(1)), "cycles": int(m.group(2)), "backbone": float(m.group(4)),
                        "copy_cycles": int(c.group(3)) if c else 0})
    if len(mtp) != len(reqs):
        print(f"warning {label}: {len(reqs)} requests vs {len(mtp)} MTP lines; joined by order where token counts match")
    for rq, mt in zip(reqs, mtp):
        if abs(rq["ct"] - mt["tokens"]) > 2:
            continue
        rows[(arm, rq["prompt"])].append({**rq, **mt, "ms_cycle": 1000 * (rq["ct"] - 1) / rq["tps"] / mt["cycles"],
                                          "tpc": mt["tokens"] / mt["cycles"]})
if BASE is None:
    BASE = "base" if any(a == "base" for a, _ in rows) else sorted({a for a, _ in rows})[0]
arms = sorted({a for a, _ in rows}, key=lambda a: (a != BASE, a))
ORDER = ("code", "prose", "explain", "longctx", "edit")
prompts = [p for p in ORDER if any((a, p) in rows for a in arms)]
prompts += sorted({p for _, p in rows} - set(prompts))          # chat_bench --prompts codesuite: code_*
CODE = [p for p in prompts if p == "code" or p.startswith("code_")]
def stat(v):
    v = np.asarray(v, float); return v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
print(f"{'arm':<9} {'prompt':<13} {'n':>2} {'tok/s':>14} {'tok/cycle':>14} {'ms/cycle':>14} {'copy cyc':>8}")
summary = {}
for a in arms:
    for p in prompts:
        r = rows[(a, p)]
        t, c, m = stat([x["tps"] for x in r]), stat([x["tpc"] for x in r]), stat([x["ms_cycle"] for x in r])
        summary[(a, p)] = (t, c, m)
        print(f"{a:<9} {p:<13} {len(r):>2} {t[0]:7.1f} ±{t[1]:4.1f} {c[0]:8.3f} ±{c[1]:.3f} {m[0]:8.2f} ±{m[1]:.2f} {np.mean([x['copy_cycles'] for x in r]):8.1f}")
print(f"\nvs {BASE} (mean of per-prompt ratios; ± is the propagated standard error):")
def versus(a, prompts):
    parts = []
    for i, name in enumerate(("tok/s", "tok/cycle", "ms/cycle")):
        ratios, ses = [], []
        for p in prompts:
            x, b = summary[(a, p)][i], summary[(BASE, p)][i]
            ratios.append(x[0] / b[0] - 1)
            ses.append((x[0] / b[0]) * np.hypot(x[1] / x[0], b[1] / b[0]))
        parts.append(f"{name} {100 * np.mean(ratios):+.2f}% ±{100 * np.sqrt(np.sum(np.square(ses))) / len(ses):.2f}  (" +
                     ", ".join(f"{p} {100 * r:+.1f}" for p, r in zip(prompts, ratios)) + ")")
    return parts


for a in arms[1:]:
    print(f"  {a}: " + "\n            ".join(versus(a, prompts)))
    if len(CODE) > 1:   # the code-speed bar: the code prompts alone
        print(f"  {a}, code suite ({len(CODE)} prompts): " + versus(a, CODE)[0])

gate, per_req = {}, set()
for log in sorted(glob.glob(os.path.join(out, "side-*.log"))):
    arm = os.path.basename(log)[5:-4].rsplit("-r", 1)[0]
    reqs = []
    for line in open(log, errors="ignore"):
        g = re.search(r"(?:fable|inkling-kernels) gatemix: kept (\d+)/(\d+)/(\d+)", line)
        if g:
            reqs.append([int(x) for x in g.groups()])
            continue
        m = re.search(r"depth gate \(\w+\) kept 1/2/3 drafts in (\d+)/(\d+)/(\d+) of (\d+) cycles", line)
        if m and not reqs:
            gate.setdefault(arm, {})[log] = [int(x) for x in m.groups()]
    if reqs:   # per-request counts cover every gated cycle; the cumulative line covers whole 2,000s only
        t = np.sum(reqs, axis=0)
        gate.setdefault(arm, {})[log] = [*t, t.sum()]
        per_req.add(arm)
if gate:
    print("\ndepth gate, drafts kept 1 / 2 / 3 (share of gated cycles; per-request counts where logged,"
          " else each server's last 2,000-cycle line):")
    for arm in arms:
        if arm in gate:
            t = np.sum(list(gate[arm].values()), axis=0)
            print(f"  {arm}: {100 * t[0] / t[3]:.0f} / {100 * t[1] / t[3]:.0f} / {100 * t[2] / t[3]:.0f}%  ({t[3]} cycles)")
