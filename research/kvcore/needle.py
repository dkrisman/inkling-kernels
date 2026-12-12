#!/usr/bin/env python3
"""E112: recall from a long context on a side server (:8011): facts planted in a long text, asked back.

Each of ROUNDS prompts is ~TOKENS tokens of an English novel (oMLX's bench corpus, a different part per round) with
8 sentences planted at even depths ("The access code for the <colour> door is <5 digits>."), followed by a request
to list every colour with its code. Temperature 0, reasoning effort low. Score: codes recalled exactly, of 8 per
prompt. Used to compare a KV cache setting against the default on the same prompts.
Above 300k tokens the text is the novel followed by the corpus's Python and mixed code (1.3M tokens in all).

  python3 needle.py MODEL [--tokens 100000[,400000,...]] [--rounds 3[,2,...]] [--max-tokens 600] [--first-round 0]
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

URL = os.environ.get("SIDE_URL", "http://127.0.0.1:8011")
assert ":8000" not in URL, "research tools never drive production"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

COLOURS = ["red", "blue", "green", "yellow", "purple", "orange", "white", "black"]
NOVEL = os.path.expanduser("~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/admin/bench_corpora/novel_en.txt")

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--tokens", default="100000", help="comma list of prompt sizes")
ap.add_argument("--rounds", default="3", help="rounds per size (one number, or a comma list)")
ap.add_argument("--max-tokens", type=int, default=600)
ap.add_argument("--first-round", type=int, default=0, help="number of the first round (a round's number picks its text "
                "and codes, so 6 continues a run of rounds 0-5 with new prompts)")
ap.add_argument("--busy", type=int, default=0, help="this many short requests with long replies are decoding while each "
                "round's prompt is prefilled and answered (the request then decodes in a batch)")
a = ap.parse_args()


def background(n):
    """Start n short requests that keep decoding (temperature 1.0, up to 6,000 new tokens); returns when each has
    produced its first token, with the threads."""
    import threading
    ready, threads = threading.Semaphore(0), []

    def one(j):
        body = json.dumps({"model": a.model, "max_tokens": 6000, "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "none", "stream": True,
                           "messages": [{"role": "user", "content": f"Write a very long, detailed story in many chapters about expedition number {j}."}]}).encode()
        req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
        first = True
        try:
            with urllib.request.urlopen(req, timeout=14400) as resp:
                for raw in resp:
                    if first and raw.startswith(b"data:") and b'"delta"' in raw:
                        first = False
                        ready.release()
        finally:
            if first:
                ready.release()

    for j in range(n):
        t = threading.Thread(target=one, args=(j,), daemon=True)
        t.start()
        threads.append(t)
    for _ in range(n):
        ready.acquire()
    return threads
text = open(NOVEL, errors="ignore").read()
LONG = [(text, 3.59)] + [(open(os.path.join(os.path.dirname(NOVEL), f), errors="ignore").read(), cpt)
                         for f, cpt in (("code_python.txt", 3.44), ("code_mixed.txt", 2.88))]   # measured chars per token


def long_text(start_tok, n_tok):
    out = []
    for t, cpt in LONG:
        have = len(t) / cpt
        if start_tok >= have:
            start_tok -= have
            continue
        take = min(n_tok, have - start_tok)
        out.append(t[int(start_tok * cpt):int((start_tok + take) * cpt)])
        start_tok, n_tok = 0, n_tok - take
        if n_tok <= 0:
            break
    return "\n".join(out)


sizes = [int(x) for x in a.tokens.split(",")]
rounds = [int(x) for x in a.rounds.split(",")]
rounds = rounds * len(sizes) if len(rounds) == 1 else rounds
grand = 0
for tokens, n_rounds in zip(sizes, rounds):
  total = 0
  for r in range(a.first_round, a.first_round + n_rounds):
    rng = random.Random(1000 + r)
    if tokens <= 300000:
        chars = int(tokens * 3.67)
        start = (r * 250000) % max(1, len(text) - chars)
        body_text = text[start:start + chars]
    else:
        all_tok = sum(len(t) / c for t, c in LONG)
        body_text = long_text((r * 110000) % max(1, int(all_tok - tokens)), tokens)
    paras = body_text.split("\n")
    codes = {c: f"{rng.randrange(10000, 99999)}" for c in COLOURS}
    order = COLOURS[:]
    rng.shuffle(order)
    for k, c in enumerate(order):                      # even depths, 6% to 94%
        at = int(len(paras) * (0.06 + 0.88 * k / (len(order) - 1)))
        paras.insert(at + k, f"The access code for the {c} door is {codes[c]}.")
    prompt = "\n".join(paras) + ("\n\nThe text above mentions access codes for doors of several colours. List every colour with its "
                                 "access code, one per line, as `colour: code`.")
    body = json.dumps({"model": a.model, "max_tokens": a.max_tokens, "temperature": 0.0, "reasoning_effort": "low",
                       "stream": True, "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    busy = background(a.busy) if a.busy else []
    t0, ans, usage = time.time(), "", {}
    try:                                               # streamed: a 900k-token prefill takes over ten minutes
        with urllib.request.urlopen(req, timeout=14400) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                usage = d.get("usage") or usage
                ch = d.get("choices") or []
                ans += (ch[0].get("delta", {}).get("content") or "") if ch else ""
    except urllib.error.HTTPError as e:
        print(f"round {r}: HTTP {e.code}: {e.read()[:200].decode('utf-8', 'ignore')}", flush=True)
        continue
    ans = ans.lower()
    got = {c: bool(re.search(rf"{c}\W{{0,12}}{codes[c]}", ans)) for c in COLOURS}
    n = sum(got.values())
    total += n
    wrong = [c for c in COLOURS if not got[c]]
    still = sum(t.is_alive() for t in busy)
    print(f"round {r}: {usage.get('prompt_tokens')} prompt tokens, {n}/8 codes recalled in {time.time() - t0:.0f} s"
          + (f" ({still} of {a.busy} other requests still decoding when it finished)" if a.busy else "")
          + (f"; missed {wrong}; answer: {' '.join(ans.split())[:200]}" if wrong else ""), flush=True)
    for t in busy:
        t.join()
  print(f"recall at {tokens}: {total}/{8 * n_rounds}", flush=True)
  grand += total
print(f"recall {grand}/{8 * sum(rounds)}")
