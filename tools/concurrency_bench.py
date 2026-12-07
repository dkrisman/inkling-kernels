#!/usr/bin/env python3
"""Concurrent chat requests against a side server: aggregate and per-stream decode speed.

N requests start together (threads), each a chat_bench prompt (code, prose, explain, cycled) with
1,024 new tokens at temperature 1.0 / top-p 0.95. Reports per level: wall time, aggregate generated
tokens per second over the wall time, mean per-request decode tok/s (oMLX's usage line), and a
garbage check (concurrent requests once decoded nonsense): the share of distinct 4-grams in
each output, which is ~0.9+ for real text and collapses for loops.

  python3 tools/concurrency_bench.py LABEL [--levels 1,2,4] [--rounds 2] [--url http://127.0.0.1:8011]
Appends one JSON line per request to research/results/concurrency-e39.jsonl.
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
MODEL_ID = [MODEL]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "results", "concurrency-e39.jsonl")


def one(url, prompt, res, i):
    body = json.dumps({"model": MODEL_ID[0], "max_tokens": 1024, "temperature": 1.0, "top_p": 0.95,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    w = text.split()
    grams = [tuple(w[j:j + 4]) for j in range(max(0, len(w) - 3))]
    u = d.get("usage", {})
    res[i] = {"tokens": u.get("completion_tokens", 0), "decode_tps": u.get("generation_tokens_per_second"),
              "ttft": u.get("time_to_first_token"), "s": time.time() - t0,
              "distinct4": len(set(grams)) / max(1, len(grams))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--levels", default="1,2,4")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--model", default=MODEL, help="model id on the server (mlx-community--Inkling-2-Small-oQ4e)")
    ap.add_argument("--out", default=OUT, help="JSON lines file to append to")
    ap.add_argument("--url", default="http://127.0.0.1:8011", help="comma list: requests go round-robin (load balancing)")
    ap.add_argument("--prompts", default="code,prose,explain", help="chat_bench prompt names, cycled over the requests (longctx)")
    a = ap.parse_args()
    assert ":8000" not in a.url, "production is never driven by research tools"
    urls = a.url.split(",")
    MODEL_ID[0] = a.model
    names = a.prompts.split(",")
    prompts = dict(cb.PROMPTS)
    if "longctx" in names:
        prompts["longctx"] = cb.long_context_prompt()
    for u in urls:
        one(u, cb.PROMPTS["code"], {}, 0)   # warm-up
    with open(a.out, "a") as fh:
        for rnd in range(a.rounds):
            for n in (int(x) for x in a.levels.split(",")):
                res = [None] * n
                th = [threading.Thread(target=one, args=(urls[i % len(urls)], prompts[names[(i + rnd) % len(names)]], res, i)) for i in range(n)]
                t0 = time.time()
                for t in th:
                    t.start()
                for t in th:
                    t.join()
                wall = time.time() - t0
                toks = sum(r["tokens"] for r in res)
                print(f"{a.label} n={n} round {rnd}: wall {wall:.1f} s, aggregate {toks / wall:.1f} tok/s, per stream "
                      f"{sum(r['decode_tps'] or 0 for r in res) / n:.1f} tok/s, distinct-4 min "
                      f"{min(r['distinct4'] for r in res):.2f}", flush=True)
                for i, r in enumerate(res):
                    fh.write(json.dumps({"label": a.label, "n": n, "round": rnd, "i": i, "wall": wall, **r}) + "\n")


if __name__ == "__main__":
    main()
