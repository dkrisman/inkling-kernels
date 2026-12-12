#!/usr/bin/env python3
"""kvcore: one long prompt asked N times (the first cold, the rest restored), for a comparison of decode cycles that
does not hang on one sampled text (side server, :8011). A cycle's time depends on how many drafts the gate keeps, so
single requests at temperature 1.0 differ by several percent in ms per cycle; rep_long.sh reads every request's
finish line from the server's log and compares arms by ms per cycle next to tokens per cycle, and by ms per token.

  python3 research/kvcore/rep_long.py MODEL --sizes 120000,211000 [--n 8] [--max-tokens 300]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402  (asserts the side URL; reads the API key file, never printed)
import soak  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--sizes", default="120000,211000")
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=300)
a = ap.parse_args()
code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
soak.ask_now(lc, a.model, [{"role": "user", "content": "Say hello in five words."}], 16, 0.0)
for want in [int(x) for x in a.sizes.split(",") if x]:
    msgs = [{"role": "user", "content": code[:int(want * 2.71)] + "\n\nIn two sentences, what is the text above?"}]
    for i in range(a.n + 1):
        r = soak.ask_now(lc, a.model, msgs, a.max_tokens + want % 7, 1.0)       # the token limit marks the size in the log
        print(f"~{want} {'cold ' if i == 0 else 'again'}: {r['pt']} prompt tokens ({r['cached']} cached), {r['n']} new, {r['tps']} tok/s", flush=True)
