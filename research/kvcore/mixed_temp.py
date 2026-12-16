#!/usr/bin/env python3
"""kvcore: requests at temperature 0 and sampled requests decoding together, on a side server (:8011).

oMLX's batched step has one branch for a block of greedy requests and one for a block of sampled ones; a block of
both runs row by row (NOTES E163). This measures what that costs: for each mix, the requests start together, each
writes a reply of --tokens tokens, and the rate is taken over the stretch in which all of them decode (from the
last first token to the first reply that ends).

  python3 research/kvcore/mixed_temp.py MODEL [--mix s9,s8g1,g9,g8s1] [--tokens 400] [--rounds 2] [--out FILE]

A mix is letters with counts: s = sampled (temperature 1.0, top_p 0.95), g = temperature 0. Reported per mix and
round: deltas per second of each kind per request and tokens per second of all requests together over the common
stretch (tokens counted by the usage record, spread evenly over a request's deltas).
"""
import argparse
import json
import os
import re
import statistics
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402  (asserts the side URL; reads the API key file, never printed)

TOPICS = ["bridge building", "lighthouses", "the printing press", "canal locks", "clockmaking", "cartography", "glassblowing",
          "the telegraph", "windmills", "paper making", "shipbuilding", "aqueducts", "the bicycle", "weaving looms",
          "the steam engine", "typewriters"]


def ask(model, text, max_tokens, temperature, stamps):
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": text}]}
    if temperature:
        body["top_p"] = 0.95
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    usage = {}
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
                stamps.append(time.time())
    return usage.get("completion_tokens") or 0


def parse(mix):
    kinds = []
    for letter, count in re.findall(r"([sg])(\d+)", mix):
        kinds += [letter] * int(count)
    if not kinds or "".join(f"{k}{n}" for k, n in re.findall(r"([sg])(\d+)", mix)) != mix:
        raise SystemExit(f"mix {mix!r}: letters s and g with counts, e.g. s8g1")
    return kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--mix", default="s9,s8g1,g9,g8s1")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    serial = 0
    for rnd in range(a.rounds):
        for mix in a.mix.split(","):
            kinds = parse(mix)
            stamps, tokens, errors, threads = [[] for _ in kinds], [0] * len(kinds), [], []

            def run(i, kind, text):
                try:
                    tokens[i] = ask(a.model, text, a.tokens, 0.0 if kind == "g" else 1.0, stamps[i])
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])

            for i, kind in enumerate(kinds):
                serial += 1
                text = (f"Request {serial}. Write a long, detailed essay (at least 1,500 words) about the history of "
                        f"{TOPICS[i % len(TOPICS)]}, part {rnd + 1}.")
                threads.append(threading.Thread(target=run, args=(i, kind, text)))
            t0 = time.time()
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            wall = time.time() - t0
            if errors or not all(len(s) > 4 for s in stamps):
                print(f"  {mix} round {rnd}: errors {errors[:2]} or a reply without deltas", flush=True)
                continue
            lo, hi = max(s[0] for s in stamps), min(s[-1] for s in stamps)       # all of them decoding
            span = hi - lo
            rates = {"s": [], "g": []}
            total = 0.0
            for kind, s, n in zip(kinds, stamps, tokens):
                inside = sum(1 for x in s if lo < x <= hi)
                rates[kind].append(inside / span)
                total += inside * (n / len(s)) if n else inside
            rec = {"mix": mix, "round": rnd, "requests": len(kinds), "span_s": round(span, 2), "wall_s": round(wall, 2),
                   "tok_s": round(total / span, 1),
                   "s_deltas_s": round(statistics.median(rates["s"]), 2) if rates["s"] else None,
                   "g_deltas_s": round(statistics.median(rates["g"]), 2) if rates["g"] else None,
                   "tokens": sum(tokens), "t": round(time.time(), 2)}
            print(f"  {mix} round {rnd}: {len(kinds)} requests, all decoding for {span:.1f} s: {rec['tok_s']} tok/s together; "
                  f"deltas/s per request: sampled {rec['s_deltas_s']}, temperature 0 {rec['g_deltas_s']}; whole run {wall:.1f} s",
                  flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
