#!/usr/bin/env python3
"""Temperature-0 outputs of N simultaneous requests (oMLX's batched MTP from INKLING_CONC_BATCH requests), saved
for comparison across server arms (batched predraft must not change a greedy output).

  python3 tools/batched_greedy_check.py OUT.json [--n 16] [--tokens 400] [--url http://127.0.0.1:8011]
  python3 tools/batched_greedy_check.py --compare A.json B.json      (per request: equal, or first differing word)
"""
import argparse
import json
import os
import sys
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"


def one(key, url, prompt, n, res, i):
    body = {"model": MODEL, "max_tokens": n, "temperature": 0.0, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    res[i] = (msg.get("reasoning_content") or "") + (msg.get("content") or "")


def compare(a, b):
    A, B = json.load(open(a)), json.load(open(b))
    same = 0
    for i, (x, y) in enumerate(zip(A, B)):
        if x == y:
            same += 1
            continue
        wx, wy = x.split(), y.split()
        j = next((j for j in range(min(len(wx), len(wy))) if wx[j] != wy[j]), min(len(wx), len(wy)))
        print(f"request {i}: differs at word {j} of {len(wx)} / {len(wy)}")
    print(f"{same} of {len(A)} outputs identical")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    assert ":8000" not in a.url, "production is never driven by research tools"
    from _bench import bench_dir
    sys.path.insert(0, bench_dir())
    import chat_bench as cb  # reads the API key file; never printed
    names = ["code", "prose", "explain"]
    prompts = [f"{cb.PROMPTS[names[i % 3]]}\n\n(Variant {i // 3 + 1}.)" for i in range(a.n)]
    one(cb.KEY, a.url, prompts[0], 16, [None], 0)        # warm-up
    res = [None] * a.n
    th = [threading.Thread(target=one, args=(cb.KEY, a.url, prompts[i], a.tokens, res, i)) for i in range(a.n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    json.dump(res, open(a.out, "w"))
    print(f"{a.n} outputs, {sum(len(r.split()) for r in res)} words -> {a.out}")


if __name__ == "__main__":
    main()
