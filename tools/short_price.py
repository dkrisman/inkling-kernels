#!/usr/bin/env python3
"""Acceptance cost of drafter shortlists, per prompt, from a capture taken with
INKLING_REPLAY_SHORTLIST=a.npy,b.npy,... and INKLING_REPLAY_SHORTLIST_CTX=1 (tools/capture_depth3.sh
SHORTLIST=... CTX=1).

usage: short_price.py CAPDIR [--names 16k,32k,48k]

Per position j the capture holds the expected acceptance (overlap sum_v min(p, q)) of production
q (a32j), of the draft restricted to shortlist i (asij) and to shortlist i united with the
request's history (ascij). Tokens per cycle at depth k are modeled as 1 + A0 + A0 A1 + ...
(chained acceptance at the mean), the same model for every variant, and reported as the change
against production q, at depth 2 and 3.
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("capdir")
ap.add_argument("--names", default="")
a = ap.parse_args()
recs = []
for f in sorted(glob.glob(os.path.join(a.capdir, "cap_*.npz"))):
    try:
        d = np.load(f)
        recs.append({k: d[k] for k in d.files})
    except Exception:  # noqa: BLE001 (truncated last chunk)
        pass
r = {k: np.concatenate([x[k] for x in recs]) for k in recs[0]}
reqs = json.load(open(os.path.join(a.capdir, "requests.json")))
t = r["t"]
prompt = np.array(["?"] * len(t), dtype=object)
for q in reqs:
    prompt[(t >= q["t0"] - 1) & (t <= q["t1"] + 1)] = q["prompt"]
n_short = sum(1 for k in r if k.startswith("as") and not k.startswith("asc") and k.endswith("0"))
names = a.names.split(",") if a.names else [str(i) for i in range(n_short)]
full = np.ones(len(t), bool)
for j in range(3):
    full &= np.isfinite(r[f"a32{j}"])
print(f"{len(t)} cycles ({full.sum()} with 3 drafts)")


def tok(key, m, depth):
    A = [r[f"{key}{j}"][m].mean() for j in range(depth)]
    out, c = 1.0, 1.0
    for x in A:
        c *= x
        out += c
    return out


prompts = [p for p in ("code", "prose", "explain", "longctx", "edit") if ((prompt == p) & full).any()]
for depth in (2, 3):
    print(f"\ntokens per cycle at depth {depth}, change against production q (static list / with history):")
    print("  " + f"{'':<9}" + "".join(f"{n:>18}" for n in names))
    means = np.zeros((len(names), 2))
    for p in prompts:
        m = (prompt == p) & full
        base = tok("a32", m, depth)
        cells = []
        for i in range(len(names)):
            s = tok(f"as{i}", m, depth) / base - 1
            c = tok(f"asc{i}", m, depth) / base - 1 if f"asc{i}0" in r else np.nan
            means[i] += (s, c)
            cells.append(f"{100 * s:+7.2f} / {100 * c:+6.2f}")
        print(f"  {p:<9}" + "".join(f"{x:>18}" for x in cells) + f"   (base {base:.3f}, {m.sum()} cycles)")
    means /= len(prompts)
    print(f"  {'mean':<9}" + "".join(f"{100 * s:+7.2f} / {100 * c:+6.2f}".rjust(18) for s, c in means))
print("\nper-position overlap with history, mean over prompts (production a32 -> shortlist):")
for i, n in enumerate(names):
    print(f"  {n}: " + "  ".join(
        f"pos{j} {np.mean([r[f'a32{j}'][(prompt == p) & full].mean() for p in prompts]):.4f}->"
        f"{np.mean([r[f'asc{i}{j}'][(prompt == p) & full].mean() for p in prompts]):.4f}" for j in range(3)))
