#!/usr/bin/env python3
"""Summary of a pinned-seed shadow run (hook/fable_shadow.py).

usage: shadow_summary.py FOLDER [--show N]

FOLDER holds cycles*.jsonl (one record per shadowed live cycle) and the res-*.txt files of the
ab_fable.sh rounds that produced them. Per shadow head it prints, over all cycles and by prompt:

  outcome differs   cycles whose accepted count or emitted token differs from the live (exact)
                    head's with the same seed, with a 95% interval (exact Poisson)
  packet differs    cycles where any packet field differs (residual draws the cycle never uses too)
  nucleus changed   rows whose top-p kept set differs (oMLX's apply_top_p), and the mean mass of
                    the tokens whose membership changed, per row
  inexact kept      rows where a kept token carries a logit that is not the exact head's

A server's requests are matched to prompts by order: the warm-up request first, then the rows of
its res file (chat_bench runs each prompt's runs in turn).
"""
import collections
import glob
import json
import math
import os
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
folder = args[0]
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 6


def outcome(pkt):
    k = (len(pkt) - 3) // 2
    m = int(pkt[0])
    return m, int(pkt[1 + k + m] if m < k else pkt[1 + 2 * k])


def poisson_ci(n, total):
    """95% interval of a rate from n events in total trials (exact Poisson via chi-square quantiles)."""
    if total == 0:
        return 0.0, 0.0

    def chi2_q(p, df):                                   # Wilson-Hilferty
        z = {0.025: -1.959964, 0.975: 1.959964}[p]
        return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3

    lo = 0.0 if n == 0 else chi2_q(0.025, 2 * n) / 2
    hi = chi2_q(0.975, 2 * (n + 1)) / 2
    return lo / total, hi / total


recs = []
for path in sorted(glob.glob(os.path.join(folder, "cycles*.jsonl"))):
    recs += [json.loads(line) for line in open(path) if line.strip()]
# prompts by request order, per server (pid): servers appear in the order of the rounds' res files
res_files = sorted(glob.glob(os.path.join(folder, "res-*.txt")), key=os.path.getmtime)
prompts_by_round = [[line.split()[1] for line in open(r) if len(line.split()) >= 8] for r in res_files]
pids = list(dict.fromkeys(r["pid"] for r in recs))
prompt_of = {}
for i, pid in enumerate(pids):
    names = prompts_by_round[i] if i < len(prompts_by_round) else []
    for req in {r["req"] for r in recs if r["pid"] == pid}:
        prompt_of[(pid, req)] = "warm-up" if req == 0 else (names[req - 1] if req - 1 < len(names) else "?")
variants = list(recs[0]["sh"]) if recs else []
print(f"{len(recs)} shadowed cycles, {sum(r['rows'] for r in recs)} rows, {len(pids)} server runs, "
      f"{len(prompt_of)} requests; rows per cycle 2/3/4: "
      + "/".join(str(sum(r['rows'] == n for r in recs)) for n in (2, 3, 4)))
for v in variants:
    by = collections.defaultdict(collections.Counter)
    examples = []
    for r in recs:
        s = r["sh"][v]
        live, p = r["live"], s["pkt"]
        for key in ("all", prompt_of.get((r["pid"], r["req"]), "?"), f"{r['rows']} rows"):
            c = by[key]
            c["cycles"] += 1
            c["rows"] += r["rows"]
            c["changed_rows"] += sum(s["changed"])
            c["inexact_rows"] += sum(s["inexact"])
            c["moved"] += sum(s["moved"])
            if not (live[-1] and p[-1]):
                c["dense"] += 1
                continue
            c["compared"] += 1
            d_out = outcome(live) != outcome(p)
            c["outcome"] += d_out
            c["packet"] += live != p
            c["outcome_in_changed"] += d_out and any(s["changed"])
            c["cycles_changed"] += any(s["changed"])
        if live[-1] and p[-1] and outcome(live) != outcome(p):
            examples.append((prompt_of.get((r["pid"], r["req"]), "?"), r["rows"], live, p, s["changed"], s["moved"]))
    print(f"\n== shadow head: {'exact head again (control)' if v == 'exact' else 'two-stage, about ' + v + ' exact tokens per row'}")
    print(f"{'':<10} {'cycles':>7} {'outcome differs':>16} {'rate (95% interval)':>34} {'packet differs':>15} "
          f"{'rows':>7} {'nucleus changed':>16} {'moved mass/row':>15} {'inexact kept':>13} {'dense':>6}")
    keys = ["all"] + sorted(k for k in by if k not in ("all",) and not k.endswith("rows")) + sorted(k for k in by if k.endswith("rows"))
    for key in keys:
        c = by[key]
        n, tot = c["outcome"], c["compared"]
        lo, hi = poisson_ci(n, tot)
        rate = f"{n / tot:.2e} ({lo:.1e} to {hi:.1e})" if tot else "-"
        print(f"{key:<10} {tot:>7} {n:>16} {rate:>34} {c['packet']:>15} {c['rows']:>7} "
              f"{c['changed_rows']:>8} ({100 * c['changed_rows'] / max(c['rows'], 1):.2f}%) {c['moved'] / max(c['rows'], 1):>15.2e} "
              f"{c['inexact_rows']:>13} {c['dense']:>6}")
    a = by["all"]
    nd = [r["sh"][v].get("ndiff") for r in recs if r["sh"][v].get("ndiff") is not None]
    if nd:
        print(f"   sanity: logits that differ from the live head's, per row: {sum(nd) / max(a['rows'], 1):.0f} of the vocabulary")
    own = [r for r in recs if r["sh"][v].get("why") is not None]
    if own and v != "exact":
        bad = [r for r in own if any(r["sh"][v]["own"])]             # the shadow's top-p keeps a token off the exact logit
        flagged = [r for r in own if not r["sh"][v]["why"] & 2]
        missed = [r for r in bad if r["sh"][v]["why"] & 2]
        alarms = [r for r in flagged if not any(r["sh"][v]["own"])]
        used = [r for r in own if r["sh"][v]["why"] == 3]            # packets head2.py would use
        diff_used = sum(1 for r in used if r["live"][-1] and outcome(r["live"]) != outcome(r["sh"][v]["pkt"]))
        print(f"   certificate: {len(own)} cycles; a kept token off the exact logit in {len(bad)}; certificate failed in {len(flagged)} "
              f"({len(flagged) / len(own):.2e} per cycle), of them without such a token {len(alarms)}; "
              f"such a token with the certificate holding {len(missed)}; packets that would be used {len(used)}, "
              f"outcome differs in {diff_used}")
    if a["outcome"]:
        print(f"   of the {a['outcome']} differing cycles, {a['outcome_in_changed']} had a row whose nucleus changed; "
              f"{a['cycles_changed']} cycles had such a row in all")
    for prompt, rows, live, p, ch, mv in examples[:show]:
        print(f"   {prompt}, {rows} rows: live {live} -> outcome {outcome(live)}; shadow {p} -> {outcome(p)}; "
              f"nucleus changed {ch}, moved {['%.1e' % x for x in mv]}")
