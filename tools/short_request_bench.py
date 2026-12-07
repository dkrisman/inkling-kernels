#!/usr/bin/env python3
"""A short request issued during long ones (wave gamma, question A; FABLE).

LONG long chat requests (1,024 new tokens, chat_bench prompts) start together; DELAY seconds later a
short request (a LibreChat-style title, max 24 tokens) starts. Reports the short request's time to
finish, and the long requests' finish times and aggregate tok/s, per round.

  python3 fable_short.py LABEL [--long 2] [--delay 1.0] [--rounds 3] [--url http://127.0.0.1:8011]
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"
TITLE = ("Write a title of at most five words for a conversation that starts with this message. "
         "Reply with the title only.\n\nHow do I rotate a matrix in place in Python?")


def one(url, prompt, max_tokens, res, i, extra=None):
    body = {"model": MODEL, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
            "messages": [{"role": "user", "content": prompt}]}
    body.update(extra or {})
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    u = d.get("usage", {})
    msg = d["choices"][0]["message"]
    res[i] = {"s": time.time() - t0, "tokens": u.get("completion_tokens", 0),
              "tps": u.get("generation_tokens_per_second"),
              "text": ((msg.get("reasoning_content") or "") + (msg.get("content") or ""))[:80]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--long", type=int, default=2)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    a = ap.parse_args()
    assert ":8000" not in a.url, "production is never driven by research tools"
    names = ["code", "prose", "explain"]
    one(a.url, cb.PROMPTS["code"], 64, {}, 0)   # warm-up
    alone = {}
    one(a.url, TITLE, 24, alone, 0)
    print(f"{a.label} short request alone: {alone[0]['s']:.2f} s ({alone[0]['tokens']} tokens)", flush=True)
    for rnd in range(a.rounds):
        res = {}
        th = [threading.Thread(target=one, args=(a.url, cb.PROMPTS[names[(i + rnd) % 3]], 1024, res, i))
              for i in range(a.long)]
        t0 = time.time()
        for t in th:
            t.start()
        time.sleep(a.delay)
        short = threading.Thread(target=one, args=(a.url, TITLE, 24, res, "short"))
        short.start()
        for t in th + [short]:
            t.join()
        wall = time.time() - t0
        longs = [res[i] for i in range(a.long)]
        print(f"{a.label} long={a.long} round {rnd}: short request done in {res['short']['s']:.2f} s "
              f"({res['short']['tokens']} tokens); long requests done at "
              f"{', '.join(f'{r['s']:.1f}' for r in longs)} s, {sum(r['tokens'] for r in longs) / wall:.0f} tok/s "
              f"aggregate, per stream {sum(r['tps'] or 0 for r in longs) / a.long:.0f}", flush=True)


if __name__ == "__main__":
    main()
