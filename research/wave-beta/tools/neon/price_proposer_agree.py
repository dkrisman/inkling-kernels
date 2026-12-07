#!/usr/bin/env python3
"""Offline CPU pricing of Fable 3 (Proposer Agreement: copy/suffix + DSpark as depth signal)
on cap-sfx (26k cycles across code, prose, explain, longctx, edit).
When a suffix match of length >= L exists AND its top continuation agrees with DSpark's top-1
(or top-k) draft candidate, how much higher is acceptance, and what is the modeled gain?
"""
import glob, json, os
from collections import defaultdict
import numpy as np

capdir = "~/src/inkling-research/cap-sfx"
recs = defaultdict(list)
for f in sorted(glob.glob(os.path.join(capdir, "cap_*.npz"))):
    try:
        d = np.load(f)
        n = len(d["req"])
    except Exception:
        continue
    pid = os.path.basename(f).split("_")[1]
    for i in range(n):
        if int(d["k"][i]) < 2 or int(d["hlen"][i]) < 2:
            continue
        recs[(pid, int(d["req"][i]))].append({
            k: d[k][i] for k in ("t", "hlen", "x0", "d0", "r0", "r1", "a320", "a321", "qent0", "qent1", "q1ids", "q1lq")
            if k in d.files
        })

hist = {}
for key in recs:
    path = os.path.join(capdir, f"hist_{key[0]}_{key[1]}.npy")
    if os.path.exists(path):
        hist[key] = np.load(path).astype(np.int64)
reqlog = json.load(open(os.path.join(capdir, "requests.json")))

def prompt_of(rs):
    t = float(rs[len(rs) // 2]["t"])
    for q in reqlog:
        if q["t0"] - 1 <= t <= q["t1"] + 1:
            return q["prompt"]
    return "?"

def suffix_top(ctx, lmax=16):
    n = len(ctx)
    cand = np.flatnonzero(ctx[:n - 1] == ctx[n - 1])
    best_l, best = 0, None
    l = 1
    while cand.size and l <= lmax:
        best_l, best = l, cand
        cand = cand[cand - l >= 0]
        cand = cand[ctx[cand - l] == ctx[n - 1 - l]] if cand.size else cand
        l += 1
    if best is None:
        return 0, -1, 0.0
    nxt, cnt = np.unique(ctx[best + 1], return_counts=True)
    j = int(np.argmax(cnt))
    return best_l, int(nxt[j]), float(cnt[j] / cnt.sum())

by_p = defaultdict(list)
for key, rs in recs.items():
    if key not in hist:
        continue
    h = hist[key]
    pr = prompt_of(rs)
    for r in rs:
        hl = int(r["hlen"])
        if hl > len(h) or int(h[hl - 1]) != int(r["x0"]):
            continue
        # Match before d0 (predicting d0) AND after d0 (predicting d1)
        L0, top0, pur0 = suffix_top(h[:hl])
        L1, top1, pur1 = suffix_top(np.concatenate([h[:hl], [int(r["d0"])]]))
        qi, ql = r["q1ids"], r["q1lq"]
        live = qi >= 0
        q1_top = int(qi[live][np.argmax(ql[live])]) if live.any() else -1
        agree0 = (L0 >= 3) and (top0 == int(r["d0"]))
        agree1 = (L1 >= 3) and (top1 == q1_top)
        H01 = float(r.get("qent0", 0) + r.get("qent1", 0))
        P2 = min(1.0, min(1.0, float(r["r0"])) * float(r["r1"]))
        by_p[pr].append((L0, L1, agree0, agree1, H01, float(r["a320"]), P2))

print("=== Proposer agreement (suffix match L>=3 agrees with DSpark) ===")
for pr in sorted(by_p):
    arr = by_p[pr]
    n = len(arr)
    a0 = [x for x in arr if x[2]]
    a1 = [x for x in arr if x[3]]
    hi_h = [x for x in arr if x[4] > 2.8]  # cycles currently NARROWED to depth 1 by live gate!
    hi_agree = [x for x in hi_h if x[3] or x[2]]
    print(f"  {pr:<8} n={n:5d} | agree0={len(a0)/n:5.1%} (E[P1]={np.mean([x[5] for x in a0]) if a0 else 0:.2f} vs {np.mean([x[5] for x in arr]):.2f}) | "
          f"agree1={len(a1)/n:5.1%} (E[P2]={np.mean([x[6] for x in a1]) if a1 else 0:.2f} vs {np.mean([x[6] for x in arr]):.2f}) | "
          f"narrowed(H>2.8)={len(hi_h)/n:4.1%}, of which agree={len(hi_agree)} ({len(hi_agree)/max(n,1):4.2%}, E[P2]={np.mean([x[6] for x in hi_agree]) if hi_agree else 0:.2f})")
