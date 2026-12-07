#!/usr/bin/env python3
"""Greedy-decode a real prompt with stock vs patched kernels and compare tokens.

  $OMLX_PY -I tools/check_greedy.py --kernels loopmix [--tokens 300]
Runs each variant in a fresh subprocess (kernels patch module globals).
"""

import argparse
import json
import os
import subprocess
import sys

PROMPTS = [
    "Explain, step by step, why the sum of the first n odd numbers is n squared.",
    "Write a Python function that merges overlapping intervals, with tests.",
    "Describe the water cycle to a ten-year-old in one paragraph.",
]


def child(kernels, n):
    sys.path[:0] = [(_root := os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), _root + "/experiments", _root + "/tools"]
    import mlx.core as mx
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache

    model, tok = db.load()
    db.install_kernels(model, kernels)
    out = []
    for p in PROMPTS:
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
        cache = make_prompt_cache(model)
        logits = model(mx.array([ids]), cache=cache)
        y = mx.argmax(logits[:, -1, :], axis=-1)
        toks = []
        for _ in range(n):
            toks.append(y.item())
            y = mx.argmax(model(y[:, None], cache=cache)[:, -1, :], axis=-1)
        out.append(toks)
    print("RESULT " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", default="")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    if a.child:
        return child(a.kernels, a.tokens)
    res = {}
    for k in ("", a.kernels):
        p = subprocess.run([sys.executable, "-I", __file__, "--child", "--kernels", k, "--tokens", str(a.tokens)],
                           capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            sys.exit(p.stderr[-2000:])
        res[k] = json.loads(line[0][7:])
    sys.path[:0] = [(_root := os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), _root + "/experiments", _root + "/tools"]
    for i, (a_, b_) in enumerate(zip(res[""], res[a.kernels])):
        same = next((j for j, (x, y) in enumerate(zip(a_, b_)) if x != y), len(a_))
        print(f"prompt {i}: identical for {same}/{len(a_)} greedy tokens")


if __name__ == "__main__":
    main()
