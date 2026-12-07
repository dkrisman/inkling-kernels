"""Offline simulator for a per-cycle draft-depth gate, from a depth-3 replay capture.

usage: gate_sim.py capdir [capdir ...] [--block-ms 2:10.85,3:12.50,4:14.56] [--other-ms 0.7]
                   [--draft3-ms 0.10] [--edl-gamma 0.2] [--grid 41] [--boot 1000]

Needs captures taken with INKLING_REPLAY_KMAX=3 INKLING_REPLAY_DEPTH=3 (patched replaycap.py):
every ordinary DSpark cycle then has three drafted positions with, per position j,
  r_j     p(x_j) / q(x_j) of the drafted token,
  a32_j   sum_v min(p_j, q_j): the exact acceptance probability at j given the drafted prefix,
  qmax_j / qent_j / dmax_j / dent_j   confidence of the draft distribution at j (known before
          x_j is drawn), pq_j = q_j(x_j) (known once x_j is drawn, so legal for positions > j).

Model. A cycle that verifies d drafts costs other_ms + block_ms[d + 1] and emits, in expectation
under token-wise verification, 1 + c1 + ... + cd tokens with
  c1 = a32_0,   c2 = min(1, r0) * a32_1,   c3 = min(1, r0) * min(1, r1) * a32_2.
These are unbiased per cycle for any gate whose decision at position j reads only q_<=j and
x_<j, which is also the condition for the gate to keep the output distribution exact. (Block
verification adds ~0.6% to every policy alike and is not modelled.)

Policies (nested): always verify d1; verify d2 iff s2 >= t2; verify d3 iff d2 is verified and
s3 >= t3. Scores s2 / s3 are training-free products of per-position confidences:
  qmax   top-1 probability of the production (top-32) draft distribution
  ent    exp(-entropy) of the same
  edl    AdaEDL-style bound 1 - sqrt(gamma * entropy)
  pq     probability of the tokens already drawn, times qmax of the position being decided
  dmax   top-1 probability of the full-vocabulary draft distribution
Thresholds are fitted on one half of the requests to maximise tokens per ms and scored on the
other half (2 folds). `oracle` picks each cycle's depth from its true c2, c3: an upper bound.

Output: tokens/cycle, ms/cycle and throughput vs fixed depth 2 per prompt and pooled, the share
of cycles at each depth, a bootstrap interval for the best score, and a calibration table.
Go / stop (HANDOFF arithmetic): go at >= +2.5% on prose/explain and >= +4% on code for a real
score; stop if the oracle is under +2% or the best score under +1.5%.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

SCORES = ["qmax", "ent", "edl", "pq", "dmax"]


def load(dirs):
    recs, groups, prompts = [], [], []
    gid = 0
    for d in dirs:
        fs = sorted(glob.glob(os.path.join(d, "cap_*.npz")))
        if not fs:
            sys.exit(f"no cap_*.npz in {d}")
        z = [np.load(f) for f in fs]
        keys = set(z[0].files)
        for x in z[1:]:
            keys &= set(x.files)
        rec = {k: np.concatenate([x[k] for x in z]) for k in keys}
        n = len(rec["t"])
        g = np.full(n, -1)
        pr = np.array(["all"] * n, dtype=object)
        rj = os.path.join(d, "requests.json")
        if os.path.exists(rj):
            for q in json.load(open(rj)):
                sel = (rec["t"] >= q["t0"]) & (rec["t"] <= q["t1"])
                g[sel] = gid
                pr[sel] = q["prompt"]
                gid += 1
        else:  # no request log: blocks of 256 consecutive cycles stand in for requests
            order = np.argsort(rec["t"])
            g[order] = gid + np.arange(n) // 256
            gid = int(g.max()) + 1
        rec["_g"], rec["_p"] = g, pr
        recs.append(rec)
    keys = set(recs[0])
    for r in recs[1:]:
        keys &= set(r)
    return {k: np.concatenate([r[k] for r in recs]) for k in keys}


def prepare(rec, gamma):
    need = ["r0", "r1", "r2", "a320", "a321", "a322", "qmax0", "qmax1", "qmax2", "qent0", "qent1", "qent2"]
    missing = [k for k in need if k not in rec]
    if missing:
        sys.exit(f"capture lacks {missing}: retake it with the patched replaycap.py and INKLING_REPLAY_KMAX=3")
    ok = (rec["k"] == 3) & (rec["_g"] >= 0) & np.isfinite(rec["a322"]) & np.isfinite(rec["r2"])
    print(f"cycles: {len(ok)} captured, {int((rec['k'] == 3).sum())} with k=3, {int(ok.sum())} usable "
          f"(k histogram: {dict(zip(*np.unique(rec['k'], return_counts=True)))})")
    if ok.sum() < 500:
        sys.exit("too few depth-3 cycles: check that the side server logged 'replay capture forces draft depth 3'")
    r = {k: v[ok] for k, v in rec.items()}
    acc0, acc1 = np.minimum(1, r["r0"]), np.minimum(1, r["r1"])
    c = np.stack([r["a320"], acc0 * r["a321"], acc0 * acc1 * r["a322"]], axis=1)   # (n, 3)
    h = [np.maximum(r[f"qent{j}"], 0) for j in range(3)]
    qm = [np.clip(r[f"qmax{j}"], 0, 1) for j in range(3)]
    edl = [np.clip(1 - np.sqrt(gamma * x), 0, 1) for x in h]
    pq = [np.clip(r[f"pq{j}"], 0, 1) for j in range(2)]
    s = {"qmax": (qm[0] * qm[1], qm[0] * qm[1] * qm[2]),
         "ent": (np.exp(-(h[0] + h[1])), np.exp(-(h[0] + h[1] + h[2]))),
         "edl": (edl[0] * edl[1], edl[0] * edl[1] * edl[2]),
         "pq": (pq[0] * qm[1], pq[0] * pq[1] * qm[2])}
    if "dmax0" in r:
        dm = [np.clip(r[f"dmax{j}"], 0, 1) for j in range(3)]
        s["dmax"] = (dm[0] * dm[1], dm[0] * dm[1] * dm[2])
    m_real = r["m"].astype(float)
    print(f"sanity: realized accepted/cycle {m_real.mean():.3f} vs token-wise expectation {c.sum(1).mean():.3f} "
          f"(block verification in the server explains a few thousandths)")
    return r, c, s


class Cost:
    def __init__(self, a):
        self.block = {int(k): float(v) for k, v in (x.split(":") for x in a.block_ms.split(","))}
        for rows in (2, 3, 4):
            if rows not in self.block:
                sys.exit("--block-ms needs 2, 3 and 4 rows")
        self.other, self.draft3 = a.other_ms, a.draft3_ms

    def ms(self, depth, third_drafted):
        """Cycle ms for an array of depths (1..3); the third draft costs draft3 whenever it is drafted."""
        t = np.array([0.0, self.block[2], self.block[3], self.block[4]])[depth] + self.other
        return t + (self.draft3 if third_drafted else 0.0)


def depths(s2, s3, t2, t3):
    v2 = s2 >= t2
    return 1 + v2.astype(int) + (v2 & (s3 >= t3)).astype(int)


def totals(c, d, cost, third):
    cum = np.concatenate([np.zeros((len(c), 1)), np.cumsum(c, axis=1)], axis=1)
    tok = 1 + cum[np.arange(len(c)), d]
    return tok, cost.ms(d, third)


def fit(c, s2, s3, cost, grid):
    """Thresholds maximising tokens per ms. t3 = inf is the 'no third draft' family (no draft3 cost)."""
    qs = np.linspace(0, 1, grid)
    c2 = np.concatenate([[-np.inf], np.quantile(s2, qs), [np.inf]])
    c3 = np.concatenate([np.quantile(s3, qs), [np.inf]])
    best = (-1.0, np.inf, np.inf)
    for t2 in c2:
        for t3 in c3:
            d = depths(s2, s3, t2, t3)
            tok, ms = totals(c, d, cost, third=np.isfinite(t3))
            rate = tok.sum() / ms.sum()
            if rate > best[0]:
                best = (rate, t2, t3)
    return best[1], best[2]


def oracle(c, cost):
    """Per-cycle best depth knowing c2, c3 (an upper bound; it pays for the third draft on every
    cycle). lambda is the policy's own tokens per ms, found as a fixed point."""
    cum = np.cumsum(c, axis=1)
    block = np.array([cost.block[2], cost.block[3], cost.block[4]])
    lam, d = 0.15, None
    for _ in range(50):
        d = 1 + np.argmax(cum - lam * block[None, :], axis=1)
        tok, ms = totals(c, d, cost, third=True)
        new = tok.sum() / ms.sum()
        if abs(new - lam) < 1e-10:
            break
        lam = new
    return d


def summarize(tok, ms):
    return tok.sum() / ms.sum(), tok.mean(), ms.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--block-ms", default="2:10.85,3:12.50,4:14.56", help="verify block ms by row count")
    ap.add_argument("--other-ms", type=float, default=0.7, help="cycle ms outside the verify block at depth 2")
    ap.add_argument("--draft3-ms", type=float, default=0.10, help="drafter ms added when a third draft is produced")
    ap.add_argument("--edl-gamma", type=float, default=0.2)
    ap.add_argument("--grid", type=int, default=41)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    cost = Cost(a)
    r, c, s = prepare(load(a.dirs), a.edl_gamma)
    g, prompt = r["_g"], r["_p"]
    n = len(c)

    # folds: alternate requests within each prompt type
    fold = np.zeros(n, dtype=int)
    for p in np.unique(prompt):
        ids = np.unique(g[prompt == p])
        for i, gid in enumerate(ids):
            fold[g == gid] = i % 2

    # per-cycle (tokens, ms) on held-out data for every policy
    out = {}
    fixed = {f"fixed{d}": (np.full(n, d), d == 3) for d in (1, 2, 3)}
    for name, (d, third) in fixed.items():
        out[name] = totals(c, d, cost, third) + (d,)
    d_or = oracle(c, cost)
    out["oracle"] = totals(c, d_or, cost, True) + (d_or,)
    thresholds = {}
    for name, (s2, s3) in s.items():
        d = np.zeros(n, dtype=int)
        tok, ms = np.zeros(n), np.zeros(n)
        thresholds[name] = []
        for f in (0, 1):
            tr, te = fold != f, fold == f
            t2, t3 = fit(c[tr], s2[tr], s3[tr], cost, a.grid)
            thresholds[name].append((t2, t3))
            d[te] = depths(s2[te], s3[te], t2, t3)
            tk, m_ = totals(c[te], d[te], cost, third=np.isfinite(t3))
            tok[te], ms[te] = tk, m_
        out[name] = (tok, ms, d)

    base_tok, base_ms, _ = out["fixed2"]
    groups = [("pooled", np.ones(n, dtype=bool))] + [(p, prompt == p) for p in np.unique(prompt) if p != "all"]
    names = ["fixed1", "fixed2", "fixed3", *s.keys(), "oracle"]
    print(f"\ncost model: block ms {cost.block}, other {cost.other}, third draft +{cost.draft3} ms")
    print(f"{'policy':<8} {'group':<8} {'cycles':>6} {'tok/cyc':>7} {'ms/cyc':>7} {'tok/s':>7} {'vs fixed2':>9}   depth 1/2/3 share")
    gain = {}
    for name in names:
        tok, ms, d = out[name]
        for gname, sel in groups:
            rate, tc, mc = summarize(tok[sel], ms[sel])
            b = base_tok[sel].sum() / base_ms[sel].sum()
            gain[(name, gname)] = 100 * (rate / b - 1)
            sh = [np.mean(d[sel] == k) for k in (1, 2, 3)]
            print(f"{name:<8} {gname:<8} {int(sel.sum()):>6} {tc:7.3f} {mc:7.2f} {1000 * rate:7.1f} {gain[(name, gname)]:+8.2f}%   "
                  f"{sh[0]:.2f} / {sh[1]:.2f} / {sh[2]:.2f}")
    ptypes = [gname for gname, _ in groups[1:]]
    if ptypes:
        print("\nmean of per-prompt gains (how chat_bench averages):")
        for name in names:
            print(f"  {name:<8} {np.mean([gain[(name, p)] for p in ptypes]):+.2f}%")

    real = [k for k in s]
    best = max(real, key=lambda k: gain[(k, "pooled")])
    bfix = max(("fixed1", "fixed2", "fixed3"), key=lambda k: gain[(k, "pooled")])
    print(f"\nbest fixed depth: {bfix} ({gain[(bfix, 'pooled')]:+.2f}% vs fixed2). What the gate adds over the best "
          f"fixed depth: {(100 + gain[(best, 'pooled')]) / (100 + gain[(bfix, 'pooled')]) * 100 - 100:+.2f}% "
          f"(oracle {(100 + gain[('oracle', 'pooled')]) / (100 + gain[(bfix, 'pooled')]) * 100 - 100:+.2f}%)")
    tok, ms, d = out[best]
    rng = np.random.default_rng(0)
    gids = np.unique(g)
    idx = {gid: np.flatnonzero(g == gid) for gid in gids}
    bs = []
    for _ in range(a.boot):
        pick = np.concatenate([idx[x] for x in rng.choice(gids, len(gids))])
        bs.append(100 * ((tok[pick].sum() / ms[pick].sum()) / (base_tok[pick].sum() / base_ms[pick].sum()) - 1))
    print(f"\nbest score: {best}  pooled {gain[(best, 'pooled')]:+.2f}%  90% bootstrap over requests "
          f"[{np.percentile(bs, 5):+.2f}%, {np.percentile(bs, 95):+.2f}%]  thresholds per fold (t2, t3): "
          + ", ".join(f"({t2:.3g}, {t3:.3g})" for t2, t3 in thresholds[best]))

    # calibration: does the score sort cycles by what a row is worth?
    rate2 = base_tok.sum() / base_ms.sum()
    be2 = rate2 * (cost.block[3] - cost.block[2])
    be3 = rate2 * (cost.block[4] - cost.block[3])
    s2, s3 = s[best]
    print(f"\ncalibration of '{best}' (deciles; a row pays above the break-even):")
    print(f"  row 3 (verify d2), break-even c2 = {be2:.3f}        row 4 (verify d3), break-even c3 = {be3:.3f}")
    e2 = np.quantile(s2, np.linspace(0, 1, 11))
    e3 = np.quantile(s3, np.linspace(0, 1, 11))
    for i in range(10):
        m2 = (s2 >= e2[i]) & (s2 <= e2[i + 1])
        m3 = (s3 >= e3[i]) & (s3 <= e3[i + 1])
        print(f"  s2 {e2[i]:.3f}-{e2[i + 1]:.3f}  mean c2 {c[m2, 1].mean():.3f} {'pays' if c[m2, 1].mean() > be2 else '    '}"
              f"      s3 {e3[i]:.3f}-{e3[i + 1]:.3f}  mean c3 {c[m3, 2].mean():.3f} {'pays' if c[m3, 2].mean() > be3 else '    '}")

    # drafter shortlists (INKLING_REPLAY_SHORTLIST): tokens per cycle at depth 2 vs production q
    acc0 = np.minimum(1, r["r0"])
    def t2(key):
        A1, A2 = r[key + "0"], r[key + "1"]
        return 1 + A1.mean() + A1.mean() * np.mean(acc0 * A2) / np.mean(acc0)
    i = 0
    while f"as{i}0" in r:
        if i == 0:
            print("\ndrafter shortlists, tokens per cycle at depth 2 (static list only; context tokens would recover part):")
        print(f"  shortlist {i}: {t2(f'as{i}'):.3f} vs production {t2('a32'):.3f} ({100 * (t2(f'as{i}') / t2('a32') - 1):+.2f}%)")
        i += 1


if __name__ == "__main__":
    main()
