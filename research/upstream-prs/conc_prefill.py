#!/usr/bin/env python3
"""N uncached prompts started together on a side server (:8011): time to the first token of each.

For the pull request that prefills several requests in one forward. Every prompt is its own stretch of the code
corpus behind a line that names the round, so nothing is restored from the prompt cache. Per case N x TOKENS:
ROUNDS rounds after one warm-up prompt; reported: the mean and the slowest time to the first token (means over
the rounds) and the requests' decode speed. A case M+N x A+B mixes sizes (1+3 x 4000+500: one prompt of 4,000
tokens and three of 500).

  python3 research/upstream-prs/conc_prefill.py MODEL [--cases 4x500,8x500,4x4000,8x4000,1+3x4000+500] [--rounds 3]
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvcore"))
import long_ctx as lc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cases", default="4x500,8x500,4x4000,8x4000,1+3x4000+500")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    q = "\n\nIn two sentences, what is the text above?"
    lc.stream(a.model, "Say hello in five words.", 16)
    pos = 900000
    for case in a.cases.split(","):
        counts, sizes = case.split("x")
        sizes = [int(s) for c, s in zip(counts.split("+"), sizes.split("+")) for _ in range(int(c))]
        means, worst, tps, pts, bad = [], [], [], [], 0
        for r in range(a.rounds + 1):           # round 0 warms the shapes up and is not counted
            texts = []
            for i, s in enumerate(sizes):
                chars = int(s * 2.71)
                texts.append(f"Round {case} {r} {i} {time.time():.3f}.\n\n" + code[pos:pos + chars] + q)
                pos += chars
                assert pos <= len(code), "the corpus is too short for these cases"
            out = [None] * len(sizes)
            th = [threading.Thread(target=lambda i=i: out.__setitem__(i, lc.stream(a.model, texts[i], 64))) for i in range(len(sizes))]
            for t in th:
                t.start()
            for t in th:
                t.join()
            ok = [o for o in out if not isinstance(o, str)]
            bad += len(out) - len(ok)
            if r and ok:
                means.append(sum(o[2] for o in ok) / len(ok))
                worst.append(max(o[2] for o in ok))
                tps.append(sum(o[3] for o in ok) / len(ok))
                pts.append(sum(o[0] for o in ok) / len(ok))
            time.sleep(4)
        if means:
            n = len(means)
            print(f"{case}: {sum(pts) / n:.0f} prompt tokens each on average; first token mean {sum(means) / n:.2f} s "
                  f"({' '.join(f'{m:.2f}' for m in means)}), slowest {sum(worst) / n:.2f} s ({' '.join(f'{w:.2f}' for w in worst)}); "
                  f"decode {sum(tps) / n:.0f} tok/s per request; failed {bad}", flush=True)
        else:
            print(f"{case}: no round answered; failed {bad}", flush=True)


if __name__ == "__main__":
    main()
