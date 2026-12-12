#!/usr/bin/env python3
"""E138: would a second guess in the same verify block pay for a single request?

Today a cycle verifies a chain of up to three drafts (rows: the current token, d1, d2, d3). A single request leaves
most of the GPU's width unused (E137), so the question is whether rows spent on a second candidate would buy more
tokens than they cost: x1, another candidate for the first draft's position, is tried when d1 is rejected (the row
for the current token already gives the target distribution there; x1's own row is what lets the cycle go on after
it), optionally with a draft after it (x1c), and y2, another candidate for the second position when d1 is accepted
and d2 rejected.

Scored like cyclesim.py (E110: ProdDrafter.q against the stored target top-64, teacher-forced, every completion
position of the held-out sequences as an anchor). Per anchor and draft position, beside a = sum min(p, q):
  b_s   acceptance of a second candidate given the first was rejected, recursive rejection sampling with the second
        drawn from q without the first: the first, rejected, is x with weight (q - p)+; the target left is
        p' = (p - q)+ / (1 - a); the second, y from q / (1 - q(x)), is accepted with min(1, p'(y) / q'(y))
  b_t   the same with the second candidate the likeliest remaining one (accepted with probability p'(y))
  b_ub  a ceiling for any rule that picks among two candidates drawn this way: (sum min(p, P(y is a candidate)) - a) / (1 - a)
Both rules keep the output distribution exact. A draft after x1 is given the anchor's a2 (the walk's own
approximation: acceptance at a position does not depend on which token was accepted before it).

Then each sequence is walked with a cost per cycle by rows (--cost rows:ms,...) and the time to emit it is minimised
by dynamic programming over a set of block shapes, choosing per anchor with its true acceptances (an oracle, the
ceiling of any gate): V[t] = min over shapes (ms(rows) + sum_k P(advance k) V[t + k]).

  python3 branchsim.py DATADIR --cache DIR --ckpt name=path [--cost 2:9.5,3:10.6,4:11.8,5:13,6:14.2 ...]
The per-anchor figures are cached (one .npz per checkpoint), so pricing runs need no GPU.
"""
import argparse
import collections
import glob
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ORDER = ["chat", "explain", "prose", "code", "structured", "math", "longctx", "all", "short"]
K = 3
NODES = ["d1", "d2", "d3", "x1", "x1c", "y2"]
PARENT = {"d2": "d1", "d3": "d2", "x1": "d1", "x1c": "x1", "y2": "d2"}


def second(p, q):
    """a, b_s, b_t, b_ub, qmax, entropy for p, q [n, 32] on the drafter's candidates (q sorted, largest first)."""
    p, q = p.astype(np.float64), q.astype(np.float64)
    a = np.minimum(p, q).sum(-1)
    left = np.maximum(1 - a, 1e-12)
    w = np.maximum(q - p, 0) / left[:, None]                    # which candidate was the rejected one
    r = np.maximum(p - q, 0) / left[:, None]                    # the target left after the rejection, on the candidates
    rest = np.maximum(1 - q, 1e-12)                             # [n, 32], by rejected x
    q2 = q[:, None, :] / rest[:, :, None]                       # [n, x, y]
    m = np.minimum(r[:, None, :], q2)
    idx = np.arange(q.shape[1])
    m[:, idx, idx] = 0
    ok = (1 - q) > 1e-9                                         # a lone candidate has no second
    b_s = (w * ok * m.sum(-1)).sum(-1)
    top = np.where(idx[None, :] == 0, r[:, 1:2], r[:, 0:1])     # the likeliest candidate other than x
    has = np.where(idx[None, :] == 0, q[:, 1:2], q[:, 0:1]) > 0
    b_t = (w * has * top).sum(-1)
    inc = q + q * ((q / rest).sum(-1, keepdims=True) - q / rest)   # P(y is one of the two candidates)
    b_ub = (np.minimum(p, np.minimum(inc, 1)).sum(-1) - a) / left
    ent = -(q * np.log(np.maximum(q, 1e-30))).sum(-1)
    dead = a > 1 - 1e-9
    for b in (b_s, b_t, b_ub):
        b[dead] = 0
    return np.stack([a, b_s, b_t, np.maximum(b_ub, 0), q[:, 0], ent], -1)


def dense(ckpt, files, chunk):
    """{file name: (category, st [anchors, 3, 6])} for every completion anchor of every file (cyclesim.dense's path)."""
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
            st = np.zeros((len(anchors), K, 6), dtype=np.float32)
            for j in range(K):
                q_ids, q_p = qs[j]                                                  # [nA, 32]
                hit = t_ids[:, j, :, None] == q_ids[:, None, :]                     # [nA, 64, 32]
                p_at_q = (hit * t_p[:, j, :, None]).sum(1)                          # the target's mass on each candidate
                st[:, j] = second(p_at_q, q_p)
            rows.append(st)
            del qs
            gpuguard.settle()                                                       # E31
        gpuguard.check(f)
        out[os.path.basename(f)] = (seq["meta"].get("category", "?"), np.concatenate(rows, 0))
        if n_done % 25 == 0:
            print(f"  {n_done + 1}/{len(files)} sequences", flush=True)
        del seq
    return out


def shapes(max_rows, sib=True):
    """Valid blocks: (name, rows, node set). d1 is always there (the live gate's rule)."""
    out = []
    for k in range(len(NODES)):
        for extra in itertools.combinations(NODES[1:], k):
            s = {"d1", *extra}
            if any(PARENT[x] not in s for x in extra) or 1 + len(s) > max_rows:
                continue
            if not sib and s & {"x1", "x1c", "y2"}:
                continue
            out.append(("+".join(x for x in NODES if x in s), 1 + len(s), s))
    return out


def advance(st, s, b):
    """P(advance = 1..4) [n, 4] for a block with node set s; b: column of the second candidate's acceptance."""
    a1, a2, a3 = st[:, 0, 0], st[:, 1, 0], st[:, 2, 0]
    b1, b2 = st[:, 0, b], st[:, 1, b]
    P = np.zeros((len(st), 4))
    # d1 rejected
    if "x1" in s:
        P[:, 0] += (1 - a1) * (1 - b1)
        if "x1c" in s:
            P[:, 1] += (1 - a1) * b1 * (1 - a2)
            P[:, 2] += (1 - a1) * b1 * a2
        else:
            P[:, 1] += (1 - a1) * b1
    else:
        P[:, 0] += 1 - a1
    # d1 accepted
    if "d2" in s:
        if "y2" in s:
            P[:, 1] += a1 * (1 - a2) * (1 - b2)
            P[:, 2] += a1 * (1 - a2) * b2
        else:
            P[:, 1] += a1 * (1 - a2)
        if "d3" in s:
            P[:, 2] += a1 * a2 * (1 - a3)
            P[:, 3] += a1 * a2 * a3
        else:
            P[:, 2] += a1 * a2
    else:
        P[:, 1] += a1
    return P


def plan(st, shp, cost, b):
    """Least expected time to emit the sequence choosing a shape per anchor; returns (ms, cycles, per-shape cycles)."""
    n = len(st)
    P = np.stack([advance(st, s, b) for _, _, s in shp], 1)        # [n, S, 4]
    c = np.array([cost[r] for _, r, _ in shp])
    V = np.zeros(n + 5)
    pick = np.zeros(n, dtype=np.int64)
    for t in range(n - 1, -1, -1):
        v = c + P[t] @ V[t + 1:t + 5]
        pick[t] = int(np.argmin(v))
        V[t] = v[pick[t]]
    s = np.zeros(n + 5)
    s[0] = 1.0
    use = np.zeros(len(shp))
    for t in range(n):
        if s[t]:
            s[t + 1:t + 5] += s[t] * P[t, pick[t]]
            use[pick[t]] += s[t]
    return V[0], s[:n].sum(), use


def parse_cost(spec):
    return {int(k): float(v) for k, v in (x.split(":") for x in spec.split(","))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ckpt", required=True, help="name=path; a name already in the cache needs no path")
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--cost", action="append", default=[], help="label=rows:ms,rows:ms,... (ms per cycle by rows of the block)")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    name, _, path = a.ckpt.partition("=")
    cache = os.path.join(a.cache, f"branch-{name}.npz")
    if not os.path.exists(cache):
        files = sorted(glob.glob(os.path.join(a.data, "*.npz")))
        files = [f for f in files if json.loads(str(np.load(f)["meta"])).get("split", "train") == a.split]
        if a.max_seqs:
            files = files[::max(1, len(files) // a.max_seqs)][:a.max_seqs]
        per = dense(os.path.expanduser(path), files, a.chunk)
        np.savez(cache, names=np.array(list(per)), cats=np.array([c for c, _ in per.values()]),
                 lens=np.array([len(v) for _, v in per.values()]), st=np.concatenate([v for _, v in per.values()], 0))
    z = np.load(cache)
    offs = np.concatenate([[0], np.cumsum(z["lens"])])
    per = [(str(c), z["st"][offs[i]:offs[i + 1]].astype(np.float64)) for i, c in enumerate(z["cats"])]
    st = z["st"].astype(np.float64)
    print(f"== {name}: {len(per)} sequences, {len(st)} anchors")

    # 1. the second candidate's acceptance, over all anchors and where it would be used
    a1 = st[:, 0, 0]
    print("second candidate at the first draft's position, by how likely the first is accepted (share of anchors; weight = share of rejections):")
    edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    for lo, hi in zip(edges, edges[1:]):
        k = (a1 >= lo) & (a1 < hi)
        wt = (1 - a1[k]).sum() / (1 - a1).sum()
        print(f"  a1 {lo:.1f}-{min(hi, 1):.1f}: {100 * k.mean():5.1f}% of anchors, {100 * wt:5.1f}% of rejections; second accepted "
              f"drawn {100 * np.average(st[k, 0, 1], weights=1 - a1[k]):5.1f}%, likeliest {100 * np.average(st[k, 0, 2], weights=1 - a1[k]):5.1f}%, "
              f"ceiling for a drawn second {100 * np.average(st[k, 0, 3], weights=1 - a1[k]):5.1f}%")
    for j in range(K):
        wj = 1 - st[:, j, 0]
        print(f"  position {j + 1}: a {100 * st[:, j, 0].mean():.1f}%; given a rejection, second accepted drawn "
              f"{100 * np.average(st[:, j, 1], weights=wj):.1f}%, likeliest {100 * np.average(st[:, j, 2], weights=wj):.1f}%, "
              f"ceiling for a drawn second {100 * np.average(st[:, j, 3], weights=wj):.1f}%")

    # 2. priced: time to emit the held-out text under each cost table and shape set
    for spec in a.cost:
        label, _, tab = spec.partition("=")
        cost = parse_cost(tab)
        print(f"\n== cost per cycle by rows ({label}): " + ", ".join(f"{r}: {v:.2f} ms" for r, v in sorted(cost.items())))
        sets = [("three drafts, always", [x for x in shapes(4, sib=False) if x[1] == 4]),
                ("chain, best depth per cycle", shapes(4, sib=False))]
        for mr in sorted(r for r in cost if r >= 4):
            sets.append((f"tree, up to {mr} rows", shapes(mr)))
        for bcol, bname in ((1, "second candidate drawn"), (2, "second candidate the likeliest"), (6, "the better of the two per anchor"), (3, "ceiling of any rule on a drawn second")):
            print(f"-- {bname}")
            tot = collections.defaultdict(lambda: np.zeros(3))
            uses = {}
            for si, (sname, shp) in enumerate(sets):
                if bcol != 1 and si < 2:
                    continue                                             # chains do not depend on the second candidate
                use_all = np.zeros(len(shp))
                for cat, s_ in per:
                    if bcol == 6:
                        s_ = np.concatenate([s_, np.maximum(s_[:, :, 1:2], s_[:, :, 2:3])], -1)
                    ms, cyc, use = plan(s_, shp, cost, bcol)
                    for cc in (cat, "all") + (("short",) if cat != "longctx" else ()):
                        tot[(sname, cc)] += [ms, cyc, len(s_)]
                    use_all += use
                uses[sname] = (shp, use_all)
            if bcol == 1:
                base = {k: v.copy() for k, v in tot.items()}
            for sname, shp in sets:
                if (sname, "all") not in tot:
                    continue
                line = f"  {sname:28s}"
                for cc in ("all", "short", "chat", "explain", "prose", "code", "longctx"):
                    ms, cyc, toks = tot[(sname, cc)]
                    b = base[("chain, best depth per cycle", cc)]
                    line += f"  {cc} {toks / cyc:.3f} tok/cyc {ms / cyc:.2f} ms {100 * (b[0] / ms - 1):+.2f}%"
                print(line)
                shp_, u = uses[sname]
                topu = sorted(zip(u / u.sum(), [x[0] for x in shp_]), reverse=True)[:6]
                print("      cycles by shape: " + ", ".join(f"{nm} {100 * v:.1f}%" for v, nm in topu))
    print("\n(% = throughput against the best chain depth per cycle, same cost table; both choose with the true acceptances)")


if __name__ == "__main__":
    main()
