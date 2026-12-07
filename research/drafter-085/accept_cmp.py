#!/usr/bin/env python3
"""E109: compare arms of tools/accept_bench.py (its --out JSON lines), prompt by prompt.

Per category and overall: each arm's a1, a2|1, a3|2 and the tokens per cycle they give with 3 drafts
(1 + a1 + a1 a2 + a1 a2 a3), then each arm against the base arm on the prompts both have: the difference in points
(tokens per cycle in %), with a jackknife standard error that leaves out one prompt from both arms at a time. Most of
the spread between requests is the prompt (language, topic), which the pairing removes; what is left is the two
arms' different sampled text.

  python3 accept_cmp.py accept.jsonl BASE_LABEL [LABEL ...]
"""
import collections
import json
import math
import sys

ORDER = ["chat", "explain", "prose", "code", "structured", "math", "longctx", "code_edit"]
KEYS = ("d1_acc", "d1_att", "d2_acc", "d2_att", "d3_acc", "d3_att")


def metrics(t):
    a = [t[f"d{i}_acc"] / max(1, t[f"d{i}_att"]) for i in (1, 2, 3)]
    return a + [1 + a[0] + a[0] * a[1] + a[0] * a[1] * a[2]]


def total(items):
    return {k: sum(x[k] for x in items) for k in KEYS}


def jack(prompts, f):
    """f(list of per-prompt items) -> list of numbers; returns (values, jackknife standard errors) over prompts."""
    full = f(prompts)
    n = len(prompts)
    if n < 3:
        return full, [float("nan")] * len(full)
    vals = [f(prompts[:i] + prompts[i + 1:]) for i in range(n)]
    se = []
    for j in range(len(full)):
        m = sum(v[j] for v in vals) / n
        se.append(math.sqrt((n - 1) / n * sum((v[j] - m) ** 2 for v in vals)))
    return full, se


def fast_jack(prompts, arms):
    """Jackknife for one arm's metrics (arms = 1) or the difference of two (arms = 2), from running totals."""
    n = len(prompts)
    tots = [total([p[a] for p in prompts]) for a in range(arms)]

    def val(ts):
        m = [metrics(t) for t in ts]
        if arms == 1:
            return m[0]
        return [100 * (m[1][j] - m[0][j]) for j in range(3)] + [100 * (m[1][3] / m[0][3] - 1)]

    full = val(tots)
    if n < 3:
        return full, [float("nan")] * 4
    vals = [val([{k: tots[a][k] - p[a][k] for k in KEYS} for a in range(arms)]) for p in prompts]
    se = []
    for j in range(4):
        m = sum(v[j] for v in vals) / n
        se.append(math.sqrt((n - 1) / n * sum((v[j] - m) ** 2 for v in vals)))
    return full, se


def main():
    path, labels = sys.argv[1], sys.argv[2:]
    # label -> category -> prompt id -> summed counts (repeats of a prompt are summed)
    data = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: dict.fromkeys(KEYS, 0))))
    lost = collections.Counter()
    for l in open(path):
        r = json.loads(l)
        if r.get("id") is None:
            lost[r["label"]] += 1
            continue
        groups = [r["category"], "all"] + (["short"] if r["category"] not in ("longctx", "code_edit") else [])
        for c in groups:
            t = data[r["label"]][c][r["id"]]
            for k in KEYS:
                t[k] += r.get(k, 0)
    labels = labels or sorted(data)
    cats = [c for c in ORDER if c in data[labels[0]]] + ["short", "all"]
    for lab in labels:
        print(f"== {lab}" + (f"   ({lost[lab]} finish lines without a sure prompt left out)" if lost[lab] else ""))
        print(f"{'category':11s} {'prompts':>7s} {'cycles':>7s}  {'a1 %':14s}{'a2|1 %':14s}{'a3|2 %':14s}tokens/cycle (3 drafts)")
        for c in cats:
            ps = [(t,) for t in data[lab][c].values()]
            v, se = fast_jack(ps, 1)
            cells = "".join(f"{100 * v[j]:6.2f} ±{100 * se[j]:4.2f}  " for j in range(3))
            print(f"{c:11s} {len(ps):7d} {sum(p[0]['d1_att'] for p in ps):7d}  {cells}{v[3]:6.3f} ±{se[3]:5.3f}")
    base = labels[0]
    for lab in labels[1:]:
        print(f"== {lab} vs {base}, same prompts (points; tokens per cycle in %; ± jackknife over prompts)")
        print(f"{'category':11s} {'prompts':>7s}  {'a1':14s}{'a2|1':14s}{'a3|2':14s}tokens/cycle")
        for c in cats:
            ids = sorted(set(data[lab][c]) & set(data[base][c]))
            ps = [(data[base][c][i], data[lab][c][i]) for i in ids]
            v, se = fast_jack(ps, 2)
            cells = "".join(f"{v[j]:+6.2f} ±{se[j]:4.2f}  " for j in range(3))
            print(f"{c:11s} {len(ps):7d}  {cells}{v[3]:+6.2f}% ±{se[3]:4.2f}")


if __name__ == "__main__":
    main()
