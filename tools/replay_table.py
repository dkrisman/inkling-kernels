"""Per-prompt replay table from replaycap.py captures.

usage: replay_table.py capdir [capdir ...]

Joins capture records (ordinary DSpark cycles, k=2) to requests by wall-clock time
(requests.json from the capture driver) and reports per prompt type, with 90% bootstrap
intervals over requests:

  T      expected tokens per cycle under the current verifier, 1 + E[a + a*b], a = min(1, r0),
         b = min(1, r1) (realized 1 + mean m alongside)
  blk    block verification gain (Sun et al.): E[min(1, a*r1) - a*b] tokens per cycle
  sib    oracle bound for one pre-verified sibling of draft 1: E[max_v (p1 - q1)+]
  <s>    a draft-sampler variant s: 1 + A1 + A1 * E[a*A2]/E[a] with A the overlap
         sum min(p, q_s), minus the same with production q (ax32 = exact top-32, a64, au =
         uncapped top-p, a16, at08 = temperature x0.8, ap09/ap08 = draft top-p 0.9/0.8)
  cov    share of emitted tokens that came from captured cycles (rest: copy cycles etc.)

Gains in % assume a fixed cycle time (dT / T).
"""

import glob
import json
import os
import sys

import numpy as np

VARIANTS = ["ax32", "a64", "au", "a16", "at08", "ap09", "ap08"]


def load(d):
    fs = sorted(glob.glob(os.path.join(d, "cap_*.npz")))
    z = [np.load(f) for f in fs]
    rec = {k: np.concatenate([x[k] for x in z]) for k in z[0].files}
    reqs = json.load(open(os.path.join(d, "requests.json")))
    return rec, reqs


def per_request(rec, reqs):
    rows = []
    for q in reqs:
        sel = (rec["t"] >= q["t0"]) & (rec["t"] <= q["t1"]) & (rec["k"] == 2)
        if sel.sum() < 20:
            continue
        r = {k: v[sel] for k, v in rec.items()}
        a = np.minimum(1, r["r0"])
        b = np.minimum(1, r["r1"])
        out = {"prompt": q["prompt"], "n": int(sel.sum()), "ct": q["ct"]}
        out["T"] = 1 + np.mean(a + a * b)
        out["Treal"] = 1 + np.mean(r["m"])
        out["blk"] = np.mean(np.minimum(1, a * r["r1"]) - a * b)
        out["sib"] = np.mean(r["sib0"])
        out["rej1"] = np.mean(1 - a)

        def tv(k):
            A1, A2 = r[k + "0"], r[k + "1"]
            return 1 + A1.mean() + A1.mean() * np.mean(a * A2) / np.mean(a)

        base = tv("a32")
        out["Tf"] = base
        for v in VARIANTS:
            out[v] = tv(v) - base
        out["nq32"] = np.mean(r["nq0"] <= 32)
        out["cov"] = float(np.sum(1 + r["m"]) / q["ct"]) if q["ct"] else np.nan
        rows.append(out)
    return rows


def boot(vals, reps=2000, rng=np.random.default_rng(0)):
    vals = np.asarray(vals, float)
    m = vals.mean()
    if len(vals) < 2:
        return m, m, m
    bs = rng.choice(vals, (reps, len(vals))).mean(axis=1)
    return m, np.percentile(bs, 5), np.percentile(bs, 95)


def main():
    rows = []
    for d in sys.argv[1:]:
        rec, reqs = load(d)
        rows += per_request(rec, reqs)
    prompts = list(dict.fromkeys(r["prompt"] for r in rows))
    cols = ["blk", "sib"] + VARIANTS
    print(f"{'prompt':<8} {'req':>3} {'cyc':>6} {'T':>6} {'Treal':>6} {'cov':>5} {'top-p<=32':>9}  "
          + " ".join(f"{c:>17}" for c in cols))
    for p in prompts:
        rs = [r for r in rows if r["prompt"] == p]
        T = np.mean([r["T"] for r in rs])
        line = (f"{p:<8} {len(rs):>3} {sum(r['n'] for r in rs):>6} {T:6.3f} "
                f"{np.mean([r['Treal'] for r in rs]):6.3f} {np.mean([r['cov'] for r in rs]):5.2f} "
                f"{np.mean([r['nq32'] for r in rs]):9.2f}  ")
        cells = []
        for c in cols:
            m, lo, hi = boot([r[c] for r in rs])
            cells.append(f"{m:+.3f} [{lo:+.3f},{hi:+.3f}]")
        print(line + " ".join(f"{x:>17}" for x in cells))
    print("\nas % of throughput (dT/T, fixed cycle time); sib is a bound, break-even ~0.31 tokens:")
    for p in prompts:
        rs = [r for r in rows if r["prompt"] == p]
        T = np.mean([r["T"] for r in rs])
        print(f"{p:<8} " + " ".join(f"{c}={100 * np.mean([r[c] for r in rs]) / T:+.2f}%" for c in cols))


if __name__ == "__main__":
    main()
