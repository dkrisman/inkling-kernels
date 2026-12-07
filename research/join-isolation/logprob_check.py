#!/usr/bin/env python3
"""Join isolation at the token level (temperature 0): where two runs of one prompt part, and how close
the decision was there.

For each prompt: solo runs (run 1 prefills, later runs reuse the prompt cache), then the prompts
together with staggered starts. Each concurrent or later solo run is compared with solo run 1 and
solo run 2: the first differing token, both runs' top-3 there (logprob), the top-2 margin, and the
largest |logprob difference| of the chosen token over the shared prefix (the numerical drift before
the split). A split at a near-tie after small drift is arithmetic; a split at a wide margin, or
large drift, would be a real fault (state from another request, a corrupted cache).

  python3 logprob_check.py LABEL [--tokens 400] [--solo 3] [--stagger 0.7] [--url http://127.0.0.1:8011]
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"


def one(url, prompt, n, res, key):
    body = {"model": MODEL, "max_tokens": n, "temperature": 0.0, "logprobs": True, "top_logprobs": 3,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    lp = (d["choices"][0].get("logprobs") or {}).get("content") or []
    res[key] = [(t["token"], t["logprob"], [(c["token"], c["logprob"]) for c in t.get("top_logprobs", [])])
                for t in lp]


def compare(a, b):
    if not a or not b:
        return "no logprobs returned"
    n = min(len(a), len(b))
    k = next((i for i in range(n) if a[i][0] != b[i][0]), None)
    drift = max((abs(a[i][1] - b[i][1]) for i in range(k if k is not None else n)), default=0.0)
    if k is None:
        return f"identical tokens ({n}); max chosen-logprob drift {drift:.2e}"

    def top(x):
        return " ".join(f"{t!r}:{lp:.3f}" for t, lp in x[2][:3])

    ma = a[k][2][0][1] - a[k][2][1][1] if len(a[k][2]) > 1 else float("nan")
    mb = b[k][2][0][1] - b[k][2][1][1] if len(b[k][2]) > 1 else float("nan")
    return (f"split at token {k}; drift before {drift:.2e}; margin {ma:.3f} / {mb:.3f}\n"
            f"      ref  {top(a[k])}\n      this {top(b[k])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--solo", type=int, default=3)
    ap.add_argument("--stagger", type=float, default=0.7)
    ap.add_argument("--prompts", default="code,prose,explain")
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    a = ap.parse_args()
    assert ":8000" not in a.url
    names = a.prompts.split(",")
    res = {}
    for nm in names:
        for r in range(1, a.solo + 1):
            one(a.url, cb.PROMPTS[nm], a.tokens, res, (nm, f"solo{r}"))
        for r in range(2, a.solo + 1):
            print(f"{a.label} {nm} solo{r} vs solo1: {compare(res[(nm, 'solo1')], res[(nm, f'solo{r}')])}", flush=True)
    for group in (names[:2], names):
        tag = f"with{len(group) - 1}"
        th = [threading.Thread(target=one, args=(a.url, cb.PROMPTS[nm], a.tokens, res, (nm, tag))) for nm in group]
        for t in th:
            t.start()
            time.sleep(a.stagger)
        for t in th:
            t.join()
        for pos, nm in enumerate(group):
            for ref in ("solo1", "solo2"):
                print(f"{a.label} {nm} (arrival {pos + 1} of {len(group)}) vs {ref}: "
                      f"{compare(res[(nm, ref)], res[(nm, tag)])}", flush=True)


if __name__ == "__main__":
    main()
