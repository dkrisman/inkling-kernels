"""Timing ceilings for second-draft expert selection over the captured candidate support."""
import argparse
import json
from pathlib import Path
import numpy as np

MS_PER_EXPERT = 0.126  # E18: one extra expert at each of 48 visits in a four-row block
MS = {"code": 12.36, "prose": 11.71, "explain": 11.72, "longctx": 12.69, "edit": 14.6}
CHAT = ("code", "prose", "explain", "longctx")


def best_cost(cost, caps, required):
    """Reserve required overlap on the cheapest eligible tokens; send other mass to the cheapest."""
    order = np.argsort(cost)
    remaining = required
    value = 0.
    for j in order:
        assigned = min(remaining, caps[j])
        value += cost[j] * assigned
        remaining -= assigned
    if remaining > 1e-10:
        return np.inf
    return value + (1.-required) * cost.min()


def score(row):
    u = np.array(row["extra"]) / 48
    q = np.array(row["q"])
    p = np.array(row["p"])
    known = np.array(row["p_known"])
    low = row["a"] * p
    high = low + row["a"] * np.where(known, 0., row["p64"])
    overlap_lo, overlap_hi = np.minimum(q, low).sum(), np.minimum(q, high).sum()
    uc = q @ u
    unconstrained = uc - u.min()
    # Relax the true overlap constraint for an upper bound. For a feasible lower bound, reverse
    # low/high or retain q. Both are exact when all supported tokens have known p.
    upper = uc - best_cost(u, high, overlap_lo)
    lower = max(0., uc - best_cost(u, low, overlap_hi))
    assert -1e-9 <= lower <= upper+1e-9 and upper <= unconstrained+1e-9
    band = 1.7 < row["h01"] <= 2.8
    return np.array([uc, unconstrained, lower, upper, band, band*unconstrained, band*lower, band*upper,
                     float(q.size==1), float(row["fresh_top_matches"]), float(np.all(known)), q.size])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path)
    parser.add_argument("--slope-us", type=float, default=MS_PER_EXPERT*1000,
                        help="block microseconds for one additional expert at each of the 48 visits")
    args = parser.parse_args()
    ms_per_expert = args.slope_us / 1000
    groups = {}
    sampled = branches = eligible = matched = 0
    for f in sorted(args.dir.glob("request-*.json")):
        data = json.loads(f.read_text())
        rows = np.stack([score(r) for r in data["rows"]])
        groups.setdefault(data["prompt"], []).append((data["population"], rows.mean(0)))
        eligible += data["population"]
        sampled += len(rows)
        branches += int(rows[:, -1].sum())
        matched += int(rows[:, 9].sum())
    print(f"{sum(map(len,groups.values()))} requests, {eligible} eligible cycles, {sampled} uniformly drawn within request, "
          f"{branches} positive-probability branches, {sampled} repeated controls, equal target top group on {matched}/{sampled}")
    print("U=number of new experts averaged over 48 visits; fractions are eligible-cycle weighted within prompt")
    rng = np.random.default_rng(2811)
    boot = {}
    summaries = {}
    for p in (*CHAT, "edit"):
        if p not in groups:
            continue
        pop, vals = zip(*groups[p])
        vals = np.stack(vals)
        pop = np.array(pop)
        avg = np.average(vals, weights=pop, axis=0)
        summaries[p] = avg
        selections = rng.integers(len(pop), size=(4000,len(pop)))
        bs = (vals[selections] * pop[selections,None]).sum(1) / pop[selections].sum(1)[:,None]
        boot[p] = bs
        print(f"{p:<8} n={len(pop)} baseline_U={avg[0]:.3f} onehot={avg[8]:.3f} "
              f"free_oracle_delta_U={avg[1]:.3f} no_loss_delta_U=[{avg[2]:.3f},{avg[3]:.3f}] "
              f"band_share={avg[4]:.3f} band_free_U_all={avg[5]:.3f} "
              f"band_no_loss_U_all=[{avg[6]:.3f},{avg[7]:.3f}] top64_all_q={avg[10]:.3f}")
    print(f"Estimated savings at {args.slope_us:.3f} us for one more expert at every visit. "
          "Fixed-depth denominator uses E21 j2; guaranteed two-draft band uses the live gated denominator.")
    fixed = dict(code=12.09, prose=11.95, explain=11.96, longctx=13.02)
    for key, col, costs in (("fixed, free",1,fixed), ("fixed, no loss lower",2,fixed),
                           ("fixed, no loss upper",3,fixed), ("gated band, free",5,MS),
                           ("gated band, no loss upper",7,MS)):
        def gain(x, p):
            delta = x * ms_per_expert
            return 100 * delta / (costs[p] - delta)
        us = np.mean([summaries[p][col] for p in CHAT]) * ms_per_expert * 1000
        pp = [gain(summaries[p][col], p) for p in CHAT]
        bb = np.mean([gain(boot[p][:,col],p) for p in CHAT],axis=0)
        interval = np.quantile(bb,[.025,.975])
        print(f"{key:<27} {us:5.1f} us/cycle   {np.mean(pp):.3f}% "
              f"95% request bootstrap [{interval[0]:.3f}, {interval[1]:.3f}]   "
              + " ".join(f"{p} {v:.3f}%" for p,v in zip(CHAT,pp)))


if __name__ == "__main__":
    main()
