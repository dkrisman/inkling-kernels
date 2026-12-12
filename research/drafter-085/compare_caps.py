#!/usr/bin/env python3
"""E109: how far a re-capture's drafter inputs and teacher moved from the capture it replays (CPU only).

For each sequence of NEW (research/distill/recapture.py output; same tokens) against its source file: the relative
RMS difference of the taps per tapped layer (the drafter's context rows, bf16), over prompt and completion positions,
and for the teacher's top-64 next-token log-probabilities: top-1 agreement and the total variation between the two
distributions over the union of their top-64 sets (mass outside a set counted as missing).

  python compare_caps.py NEW_DIR [--max-seqs N] [--min-prompt N]
"""
import argparse
import collections
import glob
import json

import numpy as np


def bf16(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--min-prompt", type=int, default=0, help="only sequences whose prompt has at least this many tokens "
                    "(a packed KV cache: the sequences whose prompt is packed)")
    a = ap.parse_args()
    files = sorted(glob.glob(a.new + "/*.npz"))
    if a.max_seqs:
        files = files[:: max(1, len(files) // a.max_seqs)][: a.max_seqs]
    acc, used = collections.defaultdict(lambda: collections.defaultdict(list)), 0
    for f in files:
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            if int(z["n_prompt"]) < a.min_prompt:
                continue
            used += 1
            with np.load(meta["recaptured_from"]) as o:
                assert np.array_equal(z["tokens"], o["tokens"]), f
                n = int(z["n_prompt"])
                T = z["taps"].shape[0]
                idx = np.unique(np.linspace(0, T - 1, 512).astype(int))   # a sample of positions
                tn, to = bf16(z["taps"][idx]), bf16(o["taps"][idx])
                L = tn.shape[1] // 4
                d = {}
                for k, name in enumerate(("tap5", "tap23", "tap41", "tap48")):
                    x, y = tn[:, k * L:(k + 1) * L], to[:, k * L:(k + 1) * L]
                    rel = np.sqrt(((x - y) ** 2).sum(1) / np.maximum((y ** 2).sum(1), 1e-12))
                    d[name + " prompt"] = rel[idx < n].mean() if (idx < n).any() else np.nan
                    d[name + " compl"] = rel[idx >= n].mean() if (idx >= n).any() else np.nan
                ni, nl, oi, ol = z["top_ids"], z["top_lp"].astype(np.float32), o["top_ids"], o["top_lp"].astype(np.float32)
                m = min(len(ni), len(oi))
                top1 = np.mean(ni[np.arange(m), nl[:m].argmax(1)] == oi[np.arange(m), ol[:m].argmax(1)])
                tv = []
                for i in range(0, m, max(1, m // 128)):
                    p = dict(zip(ni[i].tolist(), np.exp(nl[i]).tolist())); q = dict(zip(oi[i].tolist(), np.exp(ol[i]).tolist()))
                    tv.append(0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q)))
                d["teacher top-1 agree"] = top1
                d["teacher TV"] = float(np.mean(tv))
        for cat in (meta.get("category", "?"), "all"):
            for k, v in d.items():
                acc[cat][k].append(v)
    keys = list(next(iter(acc.values())).keys())
    print(f"{a.new}: {used} sequences{f' with prompts of {a.min_prompt}+ tokens' if a.min_prompt else ''}; relative RMS tap difference (mean over positions, then sequences), teacher drift")
    print(f"{'category':11s} {'n':>4s} " + " ".join(f"{k.replace(' prompt', ' P').replace(' compl', ' C'):>9s}" for k in keys[:8]) + "   top-1 agree   teacher TV")
    for cat in sorted(acc, key=lambda c: (c == "all", c)):
        r = acc[cat]
        print(f"{cat:11s} {len(r[keys[0]]):4d} " + " ".join(f"{np.nanmean(r[k]):9.4f}" for k in keys[:8])
              + f"   {100 * np.mean(r['teacher top-1 agree']):9.2f}%   {np.mean(r['teacher TV']):9.4f}")


if __name__ == "__main__":
    main()
