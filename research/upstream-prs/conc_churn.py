#!/usr/bin/env python3
"""Long requests that join and leave a running batch on a side server (:8011): the server's memory meanwhile.

For the pull request that rebuilds a batch's cache one layer at a time when a row is replaced. W workers each
send R requests one after the other; every request has its own prompt of about TOKENS tokens (a line naming the
request first, so nothing comes from the prompt cache) and asks for NEW tokens, with the workers' reply lengths
staggered so rows finish and join at different times. Reported: the server process's footprint before, at the
peak (sampled once a second) and after, the wall time and the decode speed per request.

  python3 research/upstream-prs/conc_churn.py MODEL [--workers 4] [--requests 3] [--tokens 20000] [--new 400]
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
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--requests", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--new", type=int, default=400)
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read()
    chars = int(a.tokens * 2.71)
    assert 100000 + a.workers * a.requests * chars <= len(code), "the corpus is too short for this size"
    q = "\n\nDescribe at length, function by function, what the text above contains."
    lc.stream(a.model, "Say hello in five words.", 16)
    time.sleep(5)
    out = []

    def worker(w):
        for r in range(a.requests):
            k = w * a.requests + r
            text = f"Request {w}.{r} {time.time():.3f}.\n\n" + code[100000 + k * chars:100000 + (k + 1) * chars] + q
            out.append(lc.stream(a.model, text, a.new + 150 * w + 100 * r))

    before, t0 = lc.footprint(), time.time()
    with lc.Peak() as p:
        th = [threading.Thread(target=worker, args=(w,)) for w in range(a.workers)]
        for t in th:
            t.start()
        for t in th:
            t.join()
    wall = time.time() - t0
    time.sleep(5)
    ok = [o for o in out if not isinstance(o, str)]
    print(f"{a.workers} workers x {a.requests} requests of ~{a.tokens} tokens: {len(ok)} answered, {sum(o[0] for o in ok)} prompt tokens and "
          f"{sum(o[1] for o in ok)} new tokens in all, wall {wall:.1f} s; decode per request {min(o[3] for o in ok):.1f}-{max(o[3] for o in ok):.1f} tok/s; "
          f"footprint before {before:.2f}, peak {p.peak:.2f}, after {lc.footprint():.2f} GB; failed {len(out) - len(ok)}", flush=True)


if __name__ == "__main__":
    main()
