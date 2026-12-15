#!/usr/bin/env python3
"""Several new requests that arrive at the same moment while other requests are decoding, on a side server (:8011):
the time to each one's first token and to the end of the whole burst. `join_ttft.py` sends its probes one at a time;
a soak's "bursts of uncached prompts" are this case, with everything else of a soak around them.

Background: N requests that each write a long reply, started first. When all of them are decoding, BURSTS bursts
follow: SIZE requests started together, each with a prompt of its own of about TOKENS tokens that shares nothing with
any earlier one, each writing REPLY tokens. The next burst starts GAP seconds after the last reply of the one before.
For every burst: the first, the median and the last first token of its requests, and the time until its last reply
ended. With --background 0 the burst arrives at an idle server.

  python3 research/kvcore/burst_ttft.py MODEL [--background 0,2,4,8] [--size 5] [--bursts 10] [--tokens 450] [--reply 60]
                                        [--gap 2] [--out FILE]   (one JSON line per burst)
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import join_ttft as jt  # noqa: E402
import long_ctx as lc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--background", default="0,2,4,8", help="numbers of requests decoding when a burst arrives")
    ap.add_argument("--size", type=int, default=5, help="requests of one burst")
    ap.add_argument("--bursts", type=int, default=10)
    ap.add_argument("--tokens", type=int, default=450, help="about this many prompt tokens for each request of a burst")
    ap.add_argument("--reply", type=int, default=60)
    ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("--out", help="one JSON line per burst")
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    jt.ask(a.model, [{"role": "user", "content": jt.QUESTIONS[0]}], 16, 0.0)
    pos, serial = 600000, 0
    for n in [int(x) for x in a.background.split(",")]:
        stop, stamps, threads, errors = threading.Event(), [[] for _ in range(n)], [], []

        def background(i):
            while not stop.is_set():
                mine = []
                stamps[i].append(mine)
                try:
                    jt.ask(a.model, [{"role": "user", "content": f"Background {n}-{i}.\n\nWrite a long, detailed essay (at least 1,500 words) about the "
                                      f"history of bridge building, part {i + 1}."}], 4000, 1.0, mine, stop)
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])
                    time.sleep(2)

        for i in range(n):
            threads.append(threading.Thread(target=background, args=(i,), daemon=True))
            threads[-1].start()
        deadline = time.time() + 600
        while n and time.time() < deadline and not all(sum(len(r) for r in s) > 20 for s in stamps):
            time.sleep(0.5)
        time.sleep(2.0)
        rows = []
        for b in range(a.bursts):
            got = [None] * a.size

            def one(j, text):
                t0 = time.time()
                try:
                    ttft, pt, cached = jt.ask(a.model, [{"role": "user", "content": text}], a.reply, 0.0)
                    got[j] = (ttft, time.time() - t0, pt - cached)
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])

            ts = []
            for j in range(a.size):
                serial += 1
                chars = int(a.tokens * 3.1)
                text = f"Request {serial} of level {n}.\n" + code[pos:pos + chars] + "\n\nSay in two sentences what the text above does."
                pos += chars
                ts.append(threading.Thread(target=one, args=(j, text)))
            t0 = time.time()
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            ok = [g for g in got if g]
            if len(ok) == a.size:
                first = sorted(g[0] for g in ok)
                row = {"running": n, "size": a.size, "start": round(t0, 3), "first_s": round(first[0], 4), "median_s": round(jt.med(first), 4),
                       "last_s": round(first[-1], 4), "done_s": round(max(g[1] for g in ok), 4), "prefill_tokens": sum(g[2] for g in ok)}
                rows.append(row)
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
            time.sleep(a.gap)
        stop.set()
        rate = [len(r) / (r[-1] - r[0]) for s in stamps for r in s if len(r) > 20]
        print(f"{n} requests decoding" + (f" ({jt.med(rate):.0f} deltas/s each over the whole level)" if rate else "")
              + f": {len(rows)} bursts of {a.size}" + (f"; errors {len(errors)}: {errors[0]}" if errors else ""), flush=True)
        if rows:
            print(f"  first token of a burst's requests, medians over the bursts: first {jt.med([r['first_s'] for r in rows]):.2f} s, median "
                  f"{jt.med([r['median_s'] for r in rows]):.2f} s, last {jt.med([r['last_s'] for r in rows]):.2f} s (slowest {max(r['last_s'] for r in rows):.2f}); "
                  f"the whole burst done after {jt.med([r['done_s'] for r in rows]):.2f} s; {jt.med([r['prefill_tokens'] for r in rows]):.0f} tokens to prefill",
                  flush=True)
        for t in threads:
            t.join(timeout=30)
        time.sleep(3)


if __name__ == "__main__":
    main()
