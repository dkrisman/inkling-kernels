#!/usr/bin/env python3
"""E110: the offline acceptance score, counted the way a live server counts it (per cycle, not per position).

eval_accept.py averages expected acceptance over anchors drawn evenly from a sequence's completion. A live request
does not visit positions evenly: a cycle that accepts k drafts moves the next anchor k + 1 tokens on, so stretches
where drafts are rejected hold several cycles per 4 tokens and easy stretches one. oMLX's finish line counts per
cycle, so live a1 is an average over cycle starts.

This scores every completion position of each held-out sequence as an anchor (same drafter path as eval_accept.py:
ProdDrafter.q, teacher-forced on the stored text), then walks each sequence in expectation: s[t] is the probability a
cycle starts at anchor t, s[first] = 1, and a cycle at t accepts exactly k of 3 drafts with probability
P_t(k) = a1..ak (1 - a_{k+1}), which adds s[t] P_t(k) to s[t + k + 1]. Reported per category:
  even    mean a1, a2, a3 and tokens per cycle over all anchors (eval_accept.py's measure, on every anchor)
  walk    a1, a2|1, a3|2 and tokens per cycle = 1 + a1 + a1 a2 + a1 a2 a3 from sums weighted by s (the live counts)

The per-anchor acceptances are cached under --cache (one .npz per checkpoint), so a second run needs no GPU.

--sens adds, per checkpoint, how many cycles a unit of acceptance saves by draft and by how hard the anchor is (the
weights a loss would need to count cycles; -dC/da from the walk's backward pass).

  python3 cyclesim.py DATADIR --cache DIR [--ckpt name=path ...] [--split heldout] [--max-prompt N] [--max-seqs N] [--sens]
"""
import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ORDER = ["chat", "explain", "prose", "code", "structured", "math", "longctx", "all", "short"]
K = 3


def dense(ckpt, files, chunk):
    """{file name: (category, acc [anchors, 3])} for every completion anchor of every file."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "research" / "distill"))
    import decode_bench as db
    import eval_accept as ea
    import gpuguard
    from train import SHORTLIST, load_seq, teacher

    target, _ = db.load()
    short = np.unique(np.load(SHORTLIST).astype(np.int64))
    drafter = ea.ProdDrafter(ckpt, target)
    out = {}
    for n_done, f in enumerate(files):
        seq = load_seq(f)
        n, T = seq["n"], seq["T"]
        cand = list(range(max(n, 1), T - K))
        if not cand:
            continue
        rows = []
        for c0 in range(0, len(cand), chunk):
            anchors = cand[c0:c0 + chunk]
            idx = np.array([[p + 1 + j - n for j in range(K)] for p in anchors])
            t_ids, t_p = seq["top_ids"][idx], teacher(seq["top_lp"][idx])          # [nA, K, 64]
            qs = drafter.q(seq, anchors, short)
            acc = np.zeros((len(anchors), K), dtype=np.float32)
            for j in range(K):
                q_ids, q_p = qs[j]                                                  # [nA, 32]
                hit = t_ids[:, j, :, None] == q_ids[:, None, :]                     # [nA, 64, 32]
                q_at_t = (hit * q_p[:, None, :]).sum(-1)
                acc[:, j] = np.minimum(t_p[:, j], q_at_t).sum(-1)
            rows.append(acc)
            del qs
            gpuguard.settle()                                                       # E31
        gpuguard.check(f)
        out[os.path.basename(f)] = (seq["meta"].get("category", "?"), np.concatenate(rows, 0))
        if n_done % 25 == 0:
            print(f"  {n_done + 1}/{len(files)} sequences", flush=True)
        del seq
    return out


def walk(acc):
    """Start probabilities s over the anchors of one sequence (anchor i + k + 1 follows a cycle at i with k accepts)."""
    n = len(acc)
    s = np.zeros(n + K + 1)
    s[0] = 1.0
    a1, a2, a3 = acc[:, 0].astype(np.float64), acc[:, 1].astype(np.float64), acc[:, 2].astype(np.float64)
    pk = np.stack([1 - a1, a1 * (1 - a2), a1 * a2 * (1 - a3), a1 * a2 * a3], 1)
    for i in range(n):
        if s[i]:
            s[i + 1:i + K + 2] += s[i] * pk[i]
    return s[:n]


def sensitivity(name, per):
    """Cycles saved per unit of acceptance, g_j[t] = -dC/da_j[t], from the walk and its backward pass (V[t] = expected
    cycles left from a start at t). These are the weights a per-anchor acceptance loss would need to count cycles."""
    G, A, cycles = [], [], 0.0
    for cat, acc in per.values():
        if cat == "longctx":
            continue
        a = acc.astype(np.float64)
        n, s, V = len(a), walk(a), np.zeros(len(a) + K + 2)
        a1, a2, a3 = a[:, 0], a[:, 1], a[:, 2]
        for t in range(n - 1, -1, -1):
            V[t] = (1 + (1 - a1[t]) * V[t + 1] + a1[t] * (1 - a2[t]) * V[t + 2] + a1[t] * a2[t] * (1 - a3[t]) * V[t + 3]
                    + a1[t] * a2[t] * a3[t] * V[t + 4])
        V1, V2, V3, V4 = V[1:n + 1], V[2:n + 2], V[3:n + 3], V[4:n + 4]
        G.append(np.stack([s * (V1 - (1 - a2) * V2 - a2 * (1 - a3) * V3 - a2 * a3 * V4),
                           s * a1 * (V2 - (1 - a3) * V3 - a3 * V4), s * a1 * a2 * (V3 - V4)], 1))
        A.append(a)
        cycles += V[0]
    G, A = np.concatenate(G), np.concatenate(A)
    print(f"== {name}: cycles saved per unit of acceptance (short categories, {len(A)} anchors, {cycles:.0f} cycles)")
    print(f"   by draft: share {' / '.join(f'{x:.3f}' for x in G.sum(0) / G.sum())}, "
          f"relative to draft 1: {' / '.join(f'{x:.2f}' for x in G.mean(0) / G.mean(0)[0])}")
    names = ["<0.1", "0.1-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", ">0.9"]
    print("   weight of an anchor against the mean for that draft, by the draft's own acceptance (share of anchors):")
    for j in range(K):
        b = np.digitize(A[:, j], [0.1, 0.3, 0.5, 0.7, 0.9])
        print(f"   draft {j + 1}: " + "  ".join(f"{nm} x{G[b == k, j].mean() / G[:, j].mean():.2f} ({100 * (b == k).mean():.0f}%)"
                                               for k, nm in enumerate(names)))


def report(name, per):
    cats = collections.defaultdict(list)
    for cat, acc in per.values():
        for c in (cat, "all") + (("short",) if cat != "longctx" else ()):
            cats[c].append(acc)
    print(f"== {name}: {len(per)} sequences, {sum(len(a) for _, a in per.values())} anchors")
    print(f"{'category':11s} {'seqs':>4s}  even: a1     a2     a3   tok/cyc   walk: a1   a2|1   a3|2  tok/cyc   walk/even  start share")
    res = {}
    for c in [c for c in ORDER if c in cats]:
        ev = np.concatenate(cats[c], 0).astype(np.float64)
        even = list(ev.mean(0)) + [float((1 + ev[:, 0] + ev[:, 0] * ev[:, 1] + ev[:, 0] * ev[:, 1] * ev[:, 2]).mean())]
        d = np.zeros(4)                                              # cycles, d1 accepted, d2 accepted, d3 accepted
        for acc in cats[c]:
            s = walk(acc)
            a = acc.astype(np.float64)
            d += [s.sum(), (s * a[:, 0]).sum(), (s * a[:, 0] * a[:, 1]).sum(), (s * a[:, 0] * a[:, 1] * a[:, 2]).sum()]
        w = [d[1] / d[0], d[2] / d[1], d[3] / d[2], 1 + (d[1] + d[2] + d[3]) / d[0]]
        res[c] = (even, w)
        print(f"{c:11s} {len(cats[c]):4d}  {even[0]:10.4f} {even[1]:6.4f} {even[2]:6.4f} {even[3]:7.4f}   "
              f"{w[0]:8.4f} {w[1]:6.4f} {w[2]:6.4f} {w[3]:7.4f}   {100 * (w[3] / even[3] - 1):+7.2f}%   {100 * d[0] / len(ev):8.1f}%")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", nargs="*", default=[], help="name=path; names already in the cache need no path")
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--max-prompt", type=int, default=0, help="only sequences with at most this many prompt tokens")
    ap.add_argument("--sens", action="store_true", help="also print where acceptance saves the most cycles")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    results = {}
    for spec in a.ckpt:
        name, _, path = spec.partition("=")
        cache = os.path.join(a.cache, f"dense-{name}.npz")
        if not os.path.exists(cache):
            files = sorted(glob.glob(os.path.join(a.data, "*.npz")))
            files = [f for f in files if json.loads(str(np.load(f)["meta"])).get("split", "train") == a.split]
            if a.max_prompt:
                files = [f for f in files if int(np.load(f)["n_prompt"]) <= a.max_prompt]
            if a.max_seqs:
                files = files[::max(1, len(files) // a.max_seqs)][:a.max_seqs]
            per = dense(os.path.expanduser(path), files, a.chunk)
            np.savez(cache, names=np.array(list(per)), cats=np.array([c for c, _ in per.values()]),
                     lens=np.array([len(v) for _, v in per.values()]), acc=np.concatenate([v for _, v in per.values()], 0))
        z = np.load(cache)
        offs = np.concatenate([[0], np.cumsum(z["lens"])])
        per = {str(nm): (str(c), z["acc"][offs[i]:offs[i + 1]]) for i, (nm, c) in enumerate(zip(z["names"], z["cats"]))}
        results[name] = report(name, per)
        if a.sens:
            sensitivity(name, per)
    names = list(results)
    for other in names[1:]:
        print(f"== {other} vs {names[0]}: tokens per cycle, even and walk")
        for c in results[names[0]]:
            e0, w0 = results[names[0]][c]
            e1, w1 = results[other][c]
            print(f"{c:11s}  even {100 * (e1[3] / e0[3] - 1):+6.2f}%   walk {100 * (w1[3] / w0[3] - 1):+6.2f}%   walk a1 {100 * (w1[0] - w0[0]):+6.2f} points")


if __name__ == "__main__":
    main()
