#!/usr/bin/env python3
"""What a long prompt's prefill costs the requests around it, on a side server (:8011).

DECODERS requests write long replies. Then one conversation prefills CONTEXT tokens cold (first turn) and, when that
is answered, ADD more tokens on top (second turn: the cached first turn restored, the new part prefilled). While
each of the two prefills runs, a short request (cached system prompt, a new question) is sent every PROBE seconds.
Reported per prefill: how long it took, the pauses between two tokens of the running requests during it (median,
90th percentile, longest) against the same before it, their token rate during it, and the short requests' time to
the first token.

  python3 research/kvcore/stall_prefill.py MODEL [--decoders 4] [--context 100000] [--add 6000] [--probe 0.7]
"""
import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import join_ttft as jt  # noqa: E402
lc = jt.lc


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--decoders", type=int, default=4)
    ap.add_argument("--context", type=int, default=100000)
    ap.add_argument("--add", type=int, default=6000)
    ap.add_argument("--probe", type=float, default=0.7)
    ap.add_argument("--start", type=int, default=600000, help="where in the corpus the conversation's text starts")
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    jt.ask(a.model, [{"role": "system", "content": jt.SYSTEM}, {"role": "user", "content": jt.QUESTIONS[0]}], 16, 0.0)
    stop, stamps, errors = threading.Event(), [[] for _ in range(a.decoders)], []

    def decoder(i):
        while not stop.is_set():
            try:
                jt.ask(a.model, [{"role": "user", "content": f"Decoder {i} {time.time():.0f}. Write a long, detailed essay (at least 1,500 words) about "
                                  "the history of bridge building."}], 4000, 1.0, stamps[i], stop)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc)[:200])
                time.sleep(2)

    threads = [threading.Thread(target=decoder, args=(i,), daemon=True) for i in range(a.decoders)]
    for t in threads:
        t.start()
    deadline = time.time() + 300
    while a.decoders and time.time() < deadline and not all(len(s) > 40 for s in stamps):
        time.sleep(0.5)
    time.sleep(4.0)
    quiet = (time.time() - 4.0, time.time())
    first = code[a.start:a.start + int(a.context * 3.1)]
    second = code[a.start + len(first):a.start + len(first) + int(a.add * 3.1)]
    messages = [{"role": "user", "content": first + "\n\nPart 1 ends here. In two sentences, what does this part contain?"}]
    serial = [0]
    for label, extra in (("cold", None), ("on top", second)):
        if extra is not None:
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": extra + "\n\nPart 2 ends here. In two sentences, what does this part contain?"}]
        done, probes, out = threading.Event(), [], {}

        def prober():
            while not done.is_set():
                serial[0] += 1
                t0 = time.time()
                try:
                    ttft, pt, cached = jt.ask(a.model, [{"role": "system", "content": jt.SYSTEM}, {"role": "user", "content": f"({serial[0]}) " + jt.QUESTIONS[serial[0] % len(jt.QUESTIONS)]}], 24, 0.0)
                    if not done.is_set() or t0 < out.get("end", 1e18):
                        probes.append((t0, ttft))
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])
                done.wait(a.probe)

        def long_request():
            body_stamps = []
            t0 = time.time()
            try:
                ttft, pt, cached = jt.ask(a.model, messages, 120, 0.0, body_stamps)
                out.update(t0=t0, ttft=ttft, pt=pt, cached=cached, end=t0 + ttft)
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc)[:200])
                out.update(t0=t0, ttft=0.0, pt=0, cached=0, end=t0)

        lt, pt_ = threading.Thread(target=long_request), threading.Thread(target=prober, daemon=True)
        lt.start()
        time.sleep(0.3)
        pt_.start()
        lt.join()
        done.set()
        pt_.join(timeout=60)
        reply = "This part contains source code."        # the same next prompt whatever the model said
        w0, w1 = out["t0"], out["end"]
        during = [y - x for s in stamps for x, y in zip(s, s[1:]) if y > w0 and x < w1]
        before = [y - x for s in stamps for x, y in zip(s, s[1:]) if quiet[0] < y <= quiet[1]]
        tokens = sum(1 for s in stamps for x in s if w0 <= x <= w1)
        inside = [p for p in probes if p[0] < w1]
        new = out["pt"] - out["cached"]
        print(f"{label}: {out['pt']} prompt tokens, {new} to prefill, first token after {out['ttft']:.1f} s ({new / out['ttft'] if out['ttft'] else 0:.0f} tok/s)", flush=True)
        if during:
            print(f"  {a.decoders} running requests: pauses between tokens during the prefill median {1000 * pct(during, .5):.0f} ms, 90th percentile {1000 * pct(during, .9):.0f} ms, "
                  f"longest {1000 * max(during):.0f} ms (before it: median {1000 * pct(before, .5):.0f}, longest {1000 * max(before or [0]):.0f} ms); "
                  f"{tokens / max(w1 - w0, 1e-6) / max(a.decoders, 1):.1f} deltas/s each during it", flush=True)
        if inside:
            t = sorted(p[1] for p in inside)
            print(f"  short requests sent during it: {len(t)}; first token median {pct(t, .5):.2f} s, slowest {t[-1]:.2f} s", flush=True)
        time.sleep(5.0)
        quiet = (time.time() - 4.0, time.time())
    stop.set()
    if errors:
        print(f"errors {len(errors)}: {errors[0]}")
    for t in threads:
        t.join(timeout=30)


if __name__ == "__main__":
    main()
