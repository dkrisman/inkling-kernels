#!/usr/bin/env python3
"""Does a concurrent request change another request's output? (wave gamma, question A; FABLE)

Temperature 0, so each request's output is a function of its forwards alone: prompts A and B each
alone (twice: the repeat shows what "the same" means on this stack), then A and B together. Reports
whether each output equals its alone output, and where the first difference is.

  python3 fable_greedy.py LABEL [--tokens 400] [--url http://127.0.0.1:8011]
"""
import argparse
import json
import os
import sys
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"


def one(url, prompt, n, res, i):
    body = {"model": MODEL, "max_tokens": n, "temperature": 0.0,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    res[i] = (msg.get("reasoning_content") or "") + "\n#\n" + (msg.get("content") or "")


def diff(a, b):
    if a == b:
        return "identical"
    k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return f"DIFFERS from character {k} of {len(a)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--stagger", type=float, default=0.0,
                    help="seconds between request starts (0: together, so prompts may be prefilled as a batch)")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--alone-runs", type=int, default=2, help="solo runs per prompt (run 1 prefills, later runs hit the prompt cache)")
    a = ap.parse_args()
    assert ":8000" not in a.url
    import time
    names = ["code", "prose", "explain"]
    alone, again = {}, {}
    for i, nm in enumerate(names):
        one(a.url, cb.PROMPTS[nm], a.tokens, alone, i)
        one(a.url, cb.PROMPTS[nm], a.tokens, again, i)
        print(f"{a.label} {nm}: alone twice: {diff(alone[i], again[i])}", flush=True)
        if a.alone_runs > 2:
            for k in range(a.alone_runs - 2):
                more = {}
                one(a.url, cb.PROMPTS[nm], a.tokens, more, i)
                print(f"{a.label} {nm}: alone run {k + 3} vs run 2: {diff(again[i], more[i])}", flush=True)
    same = total = 0
    for trial in range(a.trials):
        for group in ((0, 1), (0, 1, 2)):
            res = {}
            th = [threading.Thread(target=one, args=(a.url, cb.PROMPTS[names[i]], a.tokens, res, i)) for i in group]
            for t in th:
                t.start()
                if a.stagger:
                    time.sleep(a.stagger)
            for t in th:
                t.join()
            for i in group:
                d = diff(alone[i], res[i])
                d2 = diff(again[i], res[i])
                same += d == "identical" or d2 == "identical"
                total += 1
                print(f"{a.label} {names[i]}: with {len(group) - 1} other request(s)"
                      f"{f', starts {a.stagger} s apart' if a.stagger else ''}: vs first alone run {d}; "
                      f"vs second (cached) {d2}", flush=True)
    print(f"{a.label}: {same} of {total} concurrent outputs identical to one of the request's solo runs "
          f"(temperature 0, {a.tokens} tokens, stagger {a.stagger} s)", flush=True)

if __name__ == "__main__":
    main()
