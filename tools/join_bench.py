#!/usr/bin/env python3
"""A request joins one that is already decoding at long context (INKLING_CONC=slice check).

Request A (the 11k-token long-context prompt, 1,024 new tokens, streamed) starts; JOIN seconds later
request B starts. Scenarios: B short (a chat prompt), B long (the long-context prompt with a different
first line, so the prefix cache misses), and B edit (1,699-token prompt, 1,024 tokens).
Reports per round: A's decode rate before the join, during the overlap and after B ends, A's longest
gap between streamed chunks after the join (the stall a join costs the running request), B's time to
first token and decode rate, and both requests' distinct-4-gram share (garbage check).

  python3 join_bench.py LABEL [--rounds 2] [--join 3.0] [--url http://127.0.0.1:8011]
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


def stream(url, prompt, max_tokens, out):
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
                       "stream": True, "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    out["t0"] = time.time()
    times, text = [], []
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                out["usage"] = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    times.append(time.time())
                    text.append(piece)
    out["times"], out["text"] = times, "".join(text)


def distinct4(text):
    w = text.split()
    g = [tuple(w[i:i + 4]) for i in range(max(0, len(w) - 3))]
    return len(set(g)) / max(1, len(g))


def rate(times, lo, hi):
    n = sum(1 for t in times if lo <= t < hi)
    return n / (hi - lo) if hi > lo and n > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--join", type=float, default=3.0)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--only", default="", help="comma list of scenarios")
    a = ap.parse_args()
    assert ":8000" not in a.url, "production is never driven by research tools"
    longp = cb.long_context_prompt()
    scen = {"short": (cb.PROMPTS["code"], 1024),
            "long": (None, 1024),   # a fresh first line every round: the prefix cache always misses
            "edit": (cb.edit_prompt(), 1024)}
    stream(a.url, longp, 16, {})   # warm-up: A's prompt in the prefix cache, as in a running conversation
    for rnd in range(a.rounds):
        for name, (bprompt, btok) in scen.items():
            if a.only and name not in a.only.split(","):
                continue
            if bprompt is None:
                bprompt = f"Answer for a technical reader (ref {time.time_ns()}).\n\n" + longp
            A, B = {}, {}
            ta = threading.Thread(target=stream, args=(a.url, longp, 1024, A))
            ta.start()
            time.sleep(a.join)
            tj = time.time()
            tb = threading.Thread(target=stream, args=(a.url, bprompt, btok, B))
            tb.start()
            tb.join()
            ta.join()
            at, bt = A["times"], B["times"]
            b_end = bt[-1] if bt else tj
            after_join = [t for t in at if t >= tj]
            gaps = [y - x for x, y in zip([tj] + after_join, after_join)]
            print(f"{a.label} {name} round {rnd}: A chunks/s before {rate(at, at[0] if at else tj, tj):.0f}, "
                  f"overlap {rate(at, tj, min(b_end, at[-1])):.0f}, after {rate(at, b_end, at[-1] + 1e-9):.0f}; "
                  f"A max gap after join {max(gaps) if gaps else float('nan'):.2f} s; "
                  f"B TTFT {bt[0] - B['t0'] if bt else float('nan'):.2f} s, B chunks/s {rate(bt, bt[0], bt[-1]) if len(bt) > 1 else float('nan'):.0f}; "
                  f"A done {at[-1] - A['t0']:.1f} s, B done {b_end - B['t0']:.1f} s; "
                  f"distinct-4 A {distinct4(A['text']):.2f} B {distinct4(B['text']):.2f}", flush=True)


if __name__ == "__main__":
    main()
