#!/usr/bin/env python3
"""A short request that arrives while other requests are decoding, on a side server (:8011): time to its first token,
and what its arrival costs the requests that are already running.

Background: N requests that each write a long reply (optionally after CONTEXT tokens of text of their own), started
first; when all of them are decoding, PROBES short requests follow one at a time, GAP seconds apart:
  repeat   the same short prompt again (everything but the last token comes from the prompt cache)
  cached   a cached system prompt and a new short question (about 15 tokens to prefill)
  fresh    a new short prompt that shares nothing (about 40 tokens to prefill)
For every probe: the time to its first token, and the longest pause between two tokens of one background request
while the probe was being admitted (the same request's median pause is printed beside it). With --background 0 the
probes run on an idle server: the reference. A background request that ends on its own is started again; the time
between its last token and its successor's first is not a pause and is counted apart (until 14 Dec 2026 it was
taken as one: a 945 ms "pause" on production was such a restart).

  python3 research/kvcore/join_ttft.py MODEL [--background 0,2,4,8] [--context 0] [--probes 12] [--gap 1.5] [--kinds repeat,cached,fresh]
                                       [--out FILE]   (one JSON line per probe: level, kind, start, first token, whole time, pause, restart)
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402

SYSTEM = ("You are a careful assistant working through long documents with the user. The documents arrive in parts. "
          "Answer briefly unless asked for detail.")
QUESTIONS = ["Explain what a mutex is in three sentences.", "Give me a haiku about cold mornings.", "What is the difference between TCP and UDP?",
             "Summarize how a hash map works.", "Suggest five names for a small bakery.", "Explain recursion to a ten-year-old.",
             "What causes the seasons on Earth?", "Write a limerick about a debugger.", "List three uses of a binary heap.",
             "Name four sorting algorithms.", "What is a closure?", "Why is the sky blue?"]


def ask(model, messages, max_tokens, temperature, stamps=None, stop=None):
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}, "messages": messages}
    if temperature:
        body["top_p"] = 0.95
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    t0, first, usage = time.time(), None, {}
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            ch = d.get("choices") or []
            delta = ch[0].get("delta", {}) if ch else {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.time()
                first = first or now
                if stamps is not None:
                    stamps.append(now)
            if stop is not None and stop.is_set():
                break
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return (first or time.time()) - t0, usage.get("prompt_tokens") or 0, cached


def med(xs):
    return statistics.median(xs) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--background", default="0,2,4,8", help="numbers of requests decoding when the probes arrive")
    ap.add_argument("--context", type=int, default=0, help="tokens of text each background request reads before it writes")
    ap.add_argument("--probes", type=int, default=12, help="probes of each kind")
    ap.add_argument("--gap", type=float, default=1.5)
    ap.add_argument("--kinds", default="repeat,cached,fresh")
    ap.add_argument("--out", help="one JSON line per probe")
    ap.add_argument("--probe-temp", type=float, default=0.0, help="the probes' temperature (the background requests sample at 1.0; a probe at 0 makes the batch one of mixed samplers)")
    ap.add_argument("--probe-tokens", type=int, default=24, help="reply tokens of a probe")
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    ask(a.model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTIONS[0]}], 16, 0.0)        # the system prompt is cached from here
    repeat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTIONS[1]}]
    ask(a.model, repeat, 16, 0.0)
    pos, serial = 300000, 0
    for n in [int(x) for x in a.background.split(",")]:
        stop, stamps, threads, errors = threading.Event(), [[] for _ in range(n)], [], []

        def background(i, text):
            while not stop.is_set():
                mine = []                                           # one list per reply: a restart is not a pause
                stamps[i].append(mine)
                try:
                    ask(a.model, [{"role": "user", "content": text + "\n\nWrite a long, detailed essay (at least 1,500 words) about the history of "
                                   f"bridge building, part {i + 1}."}], 4000, 1.0, mine, stop)
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])
                    time.sleep(2)

        for i in range(n):
            chars = int(a.context * 3.1)
            text = f"Background {n}-{i}.\n" + code[pos:pos + chars]
            pos += chars
            threads.append(threading.Thread(target=background, args=(i, text), daemon=True))
            threads[-1].start()
        deadline = time.time() + 600
        while n and time.time() < deadline and not all(sum(len(r) for r in s) > 20 for s in stamps):
            time.sleep(0.5)
        time.sleep(2.0)
        rows = []
        for k in range(a.probes):
            for kind in a.kinds.split(","):
                serial += 1
                if kind == "repeat":
                    msgs = repeat
                elif kind == "cached":
                    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"({serial}) " + QUESTIONS[serial % len(QUESTIONS)]}]
                else:
                    msgs = [{"role": "user", "content": f"Probe {serial}: " + QUESTIONS[serial % len(QUESTIONS)] + " Then say which probe number this was."}]
                t0 = time.time()
                try:
                    ttft, pt, cached = ask(a.model, msgs, a.probe_tokens, a.probe_temp)
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])
                    continue
                whole = time.time() - t0
                t1 = t0 + ttft
                stall, restart = 0.0, 0.0
                for s in stamps:                                    # the longest pause of a background request around the admission
                    for r in list(s):
                        near = [y - x for x, y in zip(r, r[1:]) if y > t0 and x < t1 + 0.2]
                        stall = max([stall] + near)
                    for r, r2 in zip(list(s), list(s)[1:]):         # one reply ended and the next began meanwhile
                        if r and r2 and r2[0] > t0 and r[-1] < t1 + 0.2:
                            restart = max(restart, r2[0] - r[-1])
                rows.append((kind, ttft, pt - cached, stall, restart))
                if a.out:
                    with open(a.out, "a") as f:
                        f.write(json.dumps({"running": n, "kind": kind, "start": round(t0, 3), "first_token_s": round(ttft, 4), "whole_s": round(whole, 4),
                                            "prefill_tokens": pt - cached, "pause_ms": round(1000 * stall, 1), "restart_ms": round(1000 * restart, 1)}) + "\n")
                time.sleep(a.gap)
        stop.set()
        gaps = [y - x for s in stamps for r in s for x, y in zip(r, r[1:])]
        rate = [len(r) / (r[-1] - r[0]) for s in stamps for r in s if len(r) > 20]
        ended = sum(max(0, len([r for r in s if r]) - 1) for s in stamps)
        during = [r[4] for r in rows if r[4]]
        print(f"{n} requests decoding" + (f" after {a.context} tokens of context each" if a.context and n else "")
              + (f": each {med(rate):.0f} deltas/s, pause between deltas median {1000 * med(gaps):.0f} ms, p99 {1000 * sorted(gaps)[int(len(gaps) * 0.99)]:.0f} ms" if gaps else "")
              + (f"; background replies that ended and were started again: {ended}" if ended else "")
              + (f" ({len(during)} of them while a probe was admitted: last token to the successor's first {1000 * min(during):.0f}-{1000 * max(during):.0f} ms, not counted as a pause)"
                 if during else "")
              + (f"; errors {len(errors)}: {errors[0]}" if errors else ""), flush=True)
        for kind in a.kinds.split(","):
            x = [r for r in rows if r[0] == kind]
            if x:
                t = sorted(r[1] for r in x)
                print(f"  {kind:6s} ({med([r[2] for r in x]):.0f} tokens to prefill): first token median {med(t):.2f} s, fastest {t[0]:.2f}, slowest {t[-1]:.2f}"
                      + (f"; longest pause of a running request meanwhile: median {1000 * med([r[3] for r in x]):.0f} ms, most {1000 * max(r[3] for r in x):.0f} ms" if n else ""),
                      flush=True)
        for t in threads:
            t.join(timeout=30)
        time.sleep(3)


if __name__ == "__main__":
    main()
