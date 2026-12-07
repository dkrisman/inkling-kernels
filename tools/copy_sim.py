#!/usr/bin/env python3
"""Offline pricing of context-copy policies on real token histories (``INKLING_COPY_DUMP`` dumps).

For every generated position, the longest earlier match of the tail is found with oMLX's rule
(3-gram index, the 32 most recent occurrences, matches up to 64 tokens), and the copied tokens are
compared with the tokens that were actually sampled. With a one-hot draft q the acceptance
probability of a copied token is p(token), which is also the probability that the sampled text
has it, so matching against the sampled text estimates acceptance without bias.

A decode is then simulated per policy: at each cycle the policy either verifies a copy of k
tokens (k + 1 rows; tokens = leading matches + 1) or runs a DSpark cycle (3 rows; 0/1/2 drafts
accepted with the prompt's measured p(d1), p(d2 | d1)). Time uses measured verify-block costs.

  python3 tools/copy_sim.py DUMP_DIR
"""

import collections
import glob
import os
import random
import sys

import numpy as np

MAX_MATCH, CANDIDATES = 64, 32
# verify block ms by rows (decode_bench --rows N --text, wide path + moe_dd); others interpolated
VERIFY = {3: 12.5, 4: 14.5, 5: 18.17, 6: 19.69, 8: 22.6, 10: 27.4, 12: 31.3, 16: 39.0}
DSPARK_MS = 13.2          # DSpark cycle (verify + drafter + acceptance)
COPY_EXTRA_MS = 1.0       # copy cycle beyond its verify block (drafter context extend, acceptance)
# prompt-level DSpark acceptance (side-server logs, Intuit drafter): p(d1), p(d2 | d1)
ACCEPT = {"edit": (0.767, 0.730), "code": (0.715, 0.664), "prose": (0.622, 0.548), "explain": (0.608, 0.545),
          "longctx": (0.612, 0.573)}
KNOWN_PROMPTS = {1699: "edit", 62: "code", 49: "prose", 54: "explain", 11027: "longctx"}
KEYWORDS = {"edit": "weather", "longctx": "infrastructure repo", "code": "ISO-8601", "prose": "lighthouse",
            "explain": "mixture-of-experts"}


def verify_ms(rows):
    if rows in VERIFY:
        return VERIFY[rows]
    ks = sorted(VERIFY)
    lo = max(k for k in ks if k < rows)
    hi = min(k for k in ks if k > rows)
    return VERIFY[lo] + (VERIFY[hi] - VERIFY[lo]) * (rows - lo) / (hi - lo)


def matches(ids, start):
    """Per position t >= start: (match length, source end) of the longest earlier match of ids[:t]."""
    index = collections.defaultdict(list)
    out = {}
    for t in range(3, len(ids)):
        # history is ids[:t]; its tail 3-gram ends at t - 1
        if t >= start:
            key = (ids[t - 3], ids[t - 2], ids[t - 1])
            best_end, best_len = -1, 0
            for end in reversed(index.get(key, [])[-CANDIDATES:]):
                length = 3
                cap = min(MAX_MATCH, end + 1)
                while length < cap and ids[end - length] == ids[t - 1 - length]:
                    length += 1
                if length > best_len:
                    best_end, best_len = end, length
                    if length == MAX_MATCH:
                        break
            out[t] = (best_len, best_end)
        index[(ids[t - 3], ids[t - 2], ids[t - 1])].append(t - 1)
    return out


def lead(ids, src, t, k):
    n = 0
    while n < k and t + n < len(ids) and src + n < t + n and ids[src + n] == ids[t + n]:
        n += 1
    return n


def simulate(ids, start, m, accept, policy, seed=0):
    rng = random.Random(seed)
    p1, p2 = accept
    t, ms, cycles, copy_cycles, wide_ok, misses, quiet = start, 0.0, 0, 0, False, 0, 0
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
            ms += verify_ms(k + 1) + COPY_EXTRA_MS
            t += a + 1
            copy_cycles += 1
            wide_ok = a == k
            if a:
                misses = 0
            else:
                misses += 1
                if misses >= 4:
                    misses, quiet = 0, 8
        else:
            ms += DSPARK_MS
            n = 1
            if rng.random() < p1:
                n += 1
                if rng.random() < p2:
                    n += 1
            t += n
    toks = t - start
    return toks, ms, cycles, copy_cycles


def omlx_policy(enter=12, narrow=7, wide=15):
    def f(L, wide_ok):
        if L < enter:
            return 0
        if L == MAX_MATCH and wide_ok:
            return wide
        return narrow
    return f


def tiered(tiers, wide=15):
    """tiers: [(min_match, take), ...] highest first."""
    def f(L, wide_ok):
        if L == MAX_MATCH and wide_ok:
            return wide
        for lo, take in tiers:
            if L >= lo:
                return take
        return 0
    return f


def load(d):
    """(kind, prompt length, ids) per dump; the kind from the decoded prompt, the prompt length from
    chat_bench's prompt_tokens for that kind."""
    import glob as _g
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_g.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots/*"))[0])
    plen = {v: k for k, v in KNOWN_PROMPTS.items()}
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.npy"))):
        s = np.load(f).tolist()
        head = tok.decode(s[:400])
        kind = next((k for k, w in KEYWORDS.items() if w in head), None)
        if kind:
            out.append((kind, plen[kind], s))
    return out


def main(d):
    data = load(d)
    print(f"{len(data)} sequences:", collections.Counter(k for k, _, _ in data))
    ms_cache = [matches(s, plen) for _, plen, s in data]
    # match-length buckets: acceptance of a 7-token copy and of its first token
    for kind in sorted({k for k, _, _ in data}):
        b = collections.defaultdict(lambda: [0, 0, 0])
        for (k, plen, s), m in zip(data, ms_cache):
            if k != kind:
                continue
            for t, (L, end) in m.items():
                if L < 3 or t + 8 > len(s):
                    continue
                key = min(L, 64) if L < 16 else (16 if L < 32 else (32 if L < 64 else 64))
                a = lead(s, end + 1, t, 7)
                b[key][0] += 1; b[key][1] += a; b[key][2] += a > 0
        pos = sum(len(m) for (k, _, _), m in zip(data, ms_cache) if k == kind)
        print(f"\n{kind}: {pos} positions; by match length: positions, accepted of 7, P(first)")
        print("  " + "  ".join(f"{L}:{v[0]}/{v[1] / v[0]:.2f}/{v[2] / v[0]:.2f}" for L, v in sorted(b.items()) if v[0]))
    policies = {
        "dspark only": lambda L, w: 0,
        "omlx 12 (live, K=7)": omlx_policy(12),
        "enter 10": omlx_policy(10),
        "enter 8": omlx_policy(8),
        "enter 6": omlx_policy(6),
        "enter 4": omlx_policy(4),
        "tier 12:7 8:4": tiered([(12, 7), (8, 4)]),
        "tier 12:7 8:4 6:3": tiered([(12, 7), (8, 4), (6, 3)]),
        "tier 12:7 6:3": tiered([(12, 7), (6, 3)]),
        "tier 12:7 8:3 5:2": tiered([(12, 7), (8, 3), (5, 2)]),
        "tier 16:7 10:4 6:3": tiered([(16, 7), (10, 4), (6, 3)]),
        "tier 24:7 12:5 8:3": tiered([(24, 7), (12, 5), (8, 3)]),
        "tier 32:11 12:7 6:3": tiered([(32, 11), (12, 7), (6, 3)]),
        "tier 32:15 12:7 6:3": tiered([(32, 15), (12, 7), (6, 3)]),
        "tier 16:11 12:7 6:3": tiered([(16, 11), (12, 7), (6, 3)]),
        "tier 64:15 32:11 16:9 12:7 6:3": tiered([(64, 15), (32, 11), (16, 9), (12, 7), (6, 3)]),
        "omlx 12, wide w/o gate": lambda L, w: 15 if L == MAX_MATCH else (7 if L >= 12 else 0),
    }
    print("\npolicy: tok/s by prompt kind (mean over sequences, 3 DSpark seeds); copy share of cycles")
    base = {}
    for name, pol in policies.items():
        per = collections.defaultdict(list)
        share = collections.defaultdict(list)
        for (kind, plen, s), m in zip(data, ms_cache):
            for seed in range(3):
                toks, ms, cyc, cc = simulate(s, plen, m, ACCEPT[kind], pol, seed)
                per[kind].append(1000 * toks / ms)
                share[kind].append(cc / cyc)
        row = {k: np.mean(v) for k, v in per.items()}
        if not base:
            base = row
        print(f"  {name:22s} " + "  ".join(f"{k} {row[k]:6.1f} ({100 * (row[k] / base[k] - 1):+.1f}%, copy {100 * np.mean(share[k]):.0f}%)"
                                           for k in sorted(row)))


if __name__ == "__main__":
    main(sys.argv[1])
