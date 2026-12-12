#!/usr/bin/env python3
"""N short requests at once with long replies on a side server (:8011): the server's memory while they run.

For the pull requests whose claim is memory during batched decoding rather than speed. Per level N: N different
short prompts started together, each asked for NEW tokens; reported: the server process's footprint before, at the
peak (sampled once a second) and after, and the aggregate decode speed.

  python3 research/upstream-prs/conc_mem.py MODEL [--levels 8,32] [--new 1500]
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvcore"))
import long_ctx as lc  # noqa: E402

TOPICS = ["tide tables", "bread ovens", "railway signals", "chess clocks", "glacier lakes", "typewriters", "salt roads", "canal locks",
          "bee keeping", "star charts", "paper mills", "lighthouses", "copper mines", "wool looms", "river ferries", "clock towers"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--levels", default="8,32")
    ap.add_argument("--new", type=int, default=1500)
    a = ap.parse_args()
    lc.stream(a.model, "Say hello in five words.", 16)
    for n in [int(x) for x in a.levels.split(",")]:
        texts = [f"Write a long, detailed history of {TOPICS[i % len(TOPICS)]}, part {i // len(TOPICS) + 1}, in at least 1,500 words." for i in range(n)]
        out = [None] * n
        time.sleep(5)
        before, t0 = lc.footprint(), time.time()
        with lc.Peak() as p:
            th = [threading.Thread(target=lambda i=i: out.__setitem__(i, lc.stream(a.model, texts[i], a.new))) for i in range(n)]
            for t in th:
                t.start()
            for t in th:
                t.join()
        wall = time.time() - t0
        time.sleep(5)
        ok = [o for o in out if not isinstance(o, str)]
        print(f"{n} at once, {a.new} new tokens each: {len(ok)} answered, {sum(o[1] for o in ok)} new tokens, wall {wall:.1f} s, aggregate {sum(o[1] for o in ok) / wall:.1f} tok/s; "
              f"footprint before {before:.2f}, peak {p.peak:.2f}, after {lc.footprint():.2f} GB; failed {len(out) - len(ok)}", flush=True)


if __name__ == "__main__":
    main()
