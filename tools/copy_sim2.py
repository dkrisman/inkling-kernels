#!/usr/bin/env python3
"""Copy-policy pricing on today's stack: longer copies and skipping the drafter on copy streaks.

Same matcher and acceptance estimate as tools/copy_sim.py (oMLX's rule: 3-gram index, 32 most recent
occurrences, matches up to 64 tokens; a copied token is accepted iff the sampled text has it), with:
  - verify-block costs measured on the stack of the time (VERIFY, decode_bench --rows N --text, synced);
  - DSpark cycles drawn from today's gated tokens per cycle and ms per cycle per prompt kind
    (1 + Binomial(3, (T - 1) / 3) tokens, C ms), not fixed depth 2;
  - the code suite's prompts (kind "suite"), the generation start found from the chat template;
  - drafter skipping: on a copy cycle the next cycle's drafter run is skipped (the host cannot know
    the copy's fate before it queues the drafter). If the next cycle copies, it saves SKIP_SAVE ms;
    if it is a DSpark cycle, the drafter runs after the sync and costs SKIP_MISS ms of exposed time.

  python -I tools/copy_sim2.py DUMP_DIR [--extra 0.5] [--save 0.3] [--miss 0.6]
"""

import argparse
import collections
import glob
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from copy_sim import MAX_MATCH, lead, matches  # noqa: E402

VERIFY = {}          # filled from the cost file or the defaults below
DEFAULT_VERIFY = {3: 11.70, 4: 13.20, 5: 18.2, 6: 19.7, 8: 22.6, 10: 27.4, 12: 31.3, 16: 39.0}
# today's DSpark cycles: tokens per cycle, ms per cycle (ab-e37-t4 t4 arm; edit's DSpark-only cycles
# are estimated from its gate mix, which keeps 3 drafts on ~55% of cycles)
DSPARK = {"code": (2.49, 12.02), "suite": (2.49, 12.02), "prose": (2.02, 11.24), "explain": (2.00, 11.28),
          "longctx": (1.99, 12.32), "edit": (2.62, 12.6)}
KEYWORDS = {"edit": "weather_app", "longctx": "infrastructure repo", "code": "ISO-8601", "prose": "lighthouse",
            "explain": "mixture-of-experts"}


def verify_ms(rows):
    if rows in VERIFY:
        return VERIFY[rows]
    ks = sorted(VERIFY)
    lo = max(k for k in ks if k < rows)
    hi = min(k for k in ks if k > rows)
    return VERIFY[lo] + (VERIFY[hi] - VERIFY[lo]) * (rows - lo) / (hi - lo)


def simulate(ids, start, m, kind, policy, extra, seed=0, skip=None):
    """-> tokens, ms, cycles, copy cycles, (skip hits, skip misses)."""
    rng = random.Random(seed)
    T, C = DSPARK[kind]
    pd = (T - 1) / 3
    t, ms, cycles, copy_cycles, wide_ok, misses, quiet = start, 0.0, 0, 0, False, 0, 0
    prev_copy, hits, miss = False, 0, 0
    while t < len(ids) - 16:
        cycles += 1
        L, end = m.get(t, (0, -1))
        k = 0
        if quiet:
            quiet -= 1
        elif L >= 3:
            k = policy(L, wide_ok)
        if k >= 2:
            a = lead(ids, end + 1, t, k)
            ms += verify_ms(k + 1) + extra
            if skip and prev_copy:
                ms -= skip[0]; hits += 1
            t += a + 1
            copy_cycles += 1
            wide_ok = a == k
            if a:
                misses = 0
            else:
                misses += 1
                if misses >= 4:
                    misses, quiet = 0, 8
            prev_copy = True
        else:
            ms += C
            if skip and prev_copy:
                ms += skip[1]; miss += 1
            t += 1 + sum(rng.random() < pd for _ in range(3))
            prev_copy = False
    return t - start, ms, cycles, copy_cycles, (hits, miss)


def omlx_policy(enter=12, narrow=7, wide=15):
    return lambda L, w: (wide if L == MAX_MATCH and w else (narrow if L >= enter else 0))


def tiered(tiers, wide=15):
    def f(L, w):
        if L == MAX_MATCH and w:
            return wide
        for lo, take in tiers:
            if L >= lo:
                return take
        return 0
    return f


def load(d):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots/*"))[0])
    mm = tok.convert_tokens_to_ids("<|message_model|>")
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.npy"))):
        s = np.load(f).tolist()
        if mm not in s or len(s) - s.index(mm) < 300:
            continue
        start = s.index(mm) + 1
        head = tok.decode(s[:min(start, 600)])
        kind = next((k for k, w in KEYWORDS.items() if w in head), "suite")
        out.append((kind, start, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--costs", help="verify-costs.txt from decode_bench ('rows N: ... synced X ms')")
    ap.add_argument("--extra", type=float, default=0.5, help="copy cycle ms beyond its verify block")
    ap.add_argument("--save", type=float, default=0.3, help="drafter skip: ms saved when the next cycle copies")
    ap.add_argument("--miss", type=float, default=0.6, help="drafter skip: exposed ms when it does not")
    a = ap.parse_args()
    VERIFY.update(DEFAULT_VERIFY)
    if a.costs:
        import re
        for line in open(a.costs):
            mr = re.match(r"rows (\d+):.*?([\d.]+) ms/block", line)
            if mr:
                VERIFY[int(mr.group(1))] = float(mr.group(2))
    print("verify ms by rows:", {k: VERIFY[k] for k in sorted(VERIFY)}, f"copy extra {a.extra} ms")
    data = load(a.dump)
    print(f"{len(data)} sequences:", dict(collections.Counter(k for k, _, _ in data)))
    mc = [matches(s, st) for _, st, s in data]
    policies = {
        "dspark only": lambda L, w: 0,
        "live (12:7, verbatim 15)": omlx_policy(12),
        "12:9": omlx_policy(12, 9),
        "12:11": omlx_policy(12, 11),
        "16:11 12:7": tiered([(16, 11), (12, 7)]),
        "24:11 12:7": tiered([(24, 11), (12, 7)]),
        "32:11 12:7": tiered([(32, 11), (12, 7)]),
        "32:15 12:7": tiered([(32, 15), (12, 7)]),
        "24:15 16:11 12:7": tiered([(24, 15), (16, 11), (12, 7)]),
        "12:5": omlx_policy(12, 5),
        "12:6": omlx_policy(12, 6),
        "12:4": omlx_policy(12, 4),
        "12:7, verbatim 11": omlx_policy(12, 7, 11),
        "12:7, verbatim 7": omlx_policy(12, 7, 7),
        "16:7 12:5": tiered([(16, 7), (12, 5)]),
        "enter 16 (16:7)": omlx_policy(16),
        "enter 24 (24:7)": omlx_policy(24),
    }
    kinds = sorted({k for k, _, _ in data})
    res = {}
    for name, pol in policies.items():
        per, share = collections.defaultdict(list), collections.defaultdict(list)
        for (kind, st, s), m in zip(data, mc):
            for seed in range(5):
                toks, ms, cyc, cc, _ = simulate(s, st, m, kind, pol, a.extra, seed)
                per[kind].append(1000 * toks / ms)
                share[kind].append(cc / cyc)
        res[name] = {k: np.mean(per[k]) for k in kinds}
        sh = {k: np.mean(share[k]) for k in kinds}
        base = res.get("live (12:7, verbatim 15)")
        rel = "" if base is None else "  vs live " + " ".join(f"{k} {100 * (res[name][k] / base[k] - 1):+.2f}%" for k in kinds)
        print(f"{name:28s} " + " ".join(f"{k} {res[name][k]:.1f} ({100 * sh[k]:.1f}% copy)" for k in kinds) + rel)
    print(f"\ndrafter skip on copy streaks (live policy; save {a.save} ms on a following copy cycle, "
          f"{a.miss} ms exposed on a following DSpark cycle):")
    for save, miss in ((a.save, a.miss), (0.7, 0.6), (0.3, 1.0)):
        line = []
        for kind in kinds:
            r0, r1, H, M = [], [], 0, 0
            for (k2, st, s), m in zip(data, mc):
                if k2 != kind:
                    continue
                for seed in range(5):
                    t0, ms0, _, _, _ = simulate(s, st, m, kind, policies["live (12:7, verbatim 15)"], a.extra, seed)
                    t1, ms1, _, _, (h, mi) = simulate(s, st, m, kind, policies["live (12:7, verbatim 15)"], a.extra,
                                                      seed, skip=(save, miss))
                    r0.append(t0 / ms0); r1.append(t1 / ms1); H += h; M += mi
            line.append(f"{kind} {100 * (np.mean(r1) / np.mean(r0) - 1):+.2f}% ({H} hits / {M} misses)")
        print(f"  save {save} miss {miss}: " + ", ".join(line))


if __name__ == "__main__":
    main()
