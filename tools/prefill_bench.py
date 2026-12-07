#!/usr/bin/env python3
"""Uncached prefill speed: the long-context prompt with a fresh first line per request (the prefix
cache always misses), 8 new tokens; reports time to first token and prompt tok/s per request.

  python3 tools/prefill_bench.py LABEL [--n 3] [--url http://127.0.0.1:8011]
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    a = ap.parse_args()
    assert ":8000" not in a.url, "production is never driven by research tools"
    longp = cb.long_context_prompt()
    for i in range(a.n):
        prompt = f"Reference {time.time_ns()}: answer for a technical reader.\n\n" + longp
        body = json.dumps({"model": MODEL, "max_tokens": 8, "temperature": 1.0, "top_p": 0.95,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(a.url + "/v1/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        u = d.get("usage", {})
        ttft = u.get("time_to_first_token") or (time.time() - t0)
        pt = u.get("prompt_tokens", 0)
        print(f"{a.label} prefill {i}: {pt} prompt tokens, TTFT {ttft:.2f} s, {pt / ttft:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
