#!/usr/bin/env python3
"""Do requests that join each other write what they write alone? On a side server (:8011), at temperature 0.

Half of the requests count ("the integers from A to A + 59", a start of its own each): the reply is forced, so a
cache that lost or mixed a row shows as a wrong count (the reply is everything the model wrote, reasoning included). The other half answer a short question freely, where two
forwards that differ in the last bits can part ways at a near tie. First every request runs alone: the reference.
Then the same requests run in groups of G, each one sent once the one before it is decoding, so every request but
the first joins running ones and the last ones decode while the first ones finish. For each group size: how many
counts are exact, and how many replies equal the reply the request gave alone (the character of the first
difference otherwise).

  python3 research/kvcore/join_same.py MODEL [--groups 2,3,4] [--rounds 6] [--context 0] [--out FILE] [--ref FILE]
--context N: every request reads N tokens of text of its own first (a join of rows with long caches).
--out writes every reply; --ref compares the grouped replies with another run's (the same prompts), reply by reply.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402


def ask(model, prompt, max_tokens, started=None):
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "none", "stream": True,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    out, n = [], 0
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ch = json.loads(line[5:]).get("choices") or []
            delta = ch[0].get("delta", {}) if ch else {}
            text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")     # everything the model wrote
            if text:
                out.append(text)
                n += 1
                if started is not None and n == 8:
                    started.set()
    if started is not None:
        started.set()
    return "".join(out)


QUESTIONS = ["Explain what a mutex is in five sentences.", "Describe how a hash map resolves collisions.", "What is the difference between TCP and UDP?",
             "Explain recursion to a ten-year-old.", "What causes the seasons on Earth?", "Describe three uses of a binary heap.",
             "How does a bloom filter work?", "Why is the sky blue?", "What is a closure in programming?", "How do vaccines train the immune system?"]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--groups", default="2,3,4")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--context", type=int, default=0, help="tokens of text of its own that each request reads before its task")
    ap.add_argument("--out")
    ap.add_argument("--ref")
    a = ap.parse_args()
    groups = [int(x) for x in a.groups.split(",")]
    prompts, expected = [], []
    text = open(os.path.join(lc.CORPORA, "novel_en.txt"), errors="ignore").read() if a.context else ""
    chars = int(a.context * 3.1)
    for i in range(sum(groups) * a.rounds):
        if i % 2 == 0:
            start = 1000 + 137 * i
            prompts.append(f"Request {i + 1}. Write the integers from {start} to {start + 59} in order, separated by single spaces, and nothing else.")
            expected.append(" ".join(str(x) for x in range(start, start + 60)))
        else:
            prompts.append(f"Request {i + 1}. " + QUESTIONS[(i // 2) % len(QUESTIONS)])
            expected.append(None)
        if a.context:       # the text first, the task after it: the reply still has to come from the task
            prompts[-1] = (f"Document {i + 1} (ignore it unless asked about it):\n" + text[50000 + i * chars:50000 + (i + 1) * chars]
                           + "\n\nThe document ends here.\n\n" + prompts[-1])
    counts = [i for i, e in enumerate(expected) if e is not None]
    alone = [ask(a.model, p, 900) for p in prompts]
    print(f"alone: {sum(expected[i] in alone[i] for i in counts)} of {len(counts)} counts are exact; "
          f"replies {min(map(len, alone))}-{max(map(len, alone))} characters", flush=True)
    joined, k, errors = [None] * len(prompts), 0, []
    for g in groups:
        idx = []
        for _ in range(a.rounds):
            members, threads = list(range(k, k + g)), []
            k += g
            idx += members

            def run(i, started):
                try:
                    joined[i] = ask(a.model, prompts[i], 900, started)
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])
                    joined[i] = ""
                    started.set()

            for i in members:
                started = threading.Event()
                threads.append(threading.Thread(target=run, args=(i, started), daemon=True))
                threads[-1].start()
                started.wait(timeout=120)          # the next request arrives while this one decodes
            for t in threads:
                t.join(timeout=300)
            time.sleep(0.5)
        mine = [i for i in idx if expected[i] is not None]
        exact = sum(expected[i] in joined[i] for i in mine)
        same = [i for i in idx if joined[i] == alone[i]]
        diffs = sorted(first_diff(joined[i], alone[i]) for i in idx if joined[i] != alone[i])
        print(f"groups of {g}: {exact} of {len(mine)} counts are exact; {len(same)} of {len(idx)} replies equal the reply alone"
              + (f" (first difference at character {', '.join(map(str, diffs[:8]))})" if diffs else "")
              + (f"; errors {len(errors)}: {errors[0]}" if errors else ""), flush=True)
    if a.ref:
        ref = json.load(open(a.ref))
        if ref["prompts"] != prompts:
            print("--ref: the prompts differ")
        else:
            diffs = sorted(first_diff(x, y) for x, y in zip(joined, ref["joined"]) if x != y)
            print(f"against {a.ref}: {len(prompts) - len(diffs)} of {len(prompts)} grouped replies equal"
                  + (f" (first difference at character {', '.join(map(str, diffs[:8]))})" if diffs else ""), flush=True)
    if a.out:
        json.dump({"prompts": prompts, "expected": expected, "alone": alone, "joined": joined}, open(a.out, "w"))


if __name__ == "__main__":
    main()
