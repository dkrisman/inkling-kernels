#!/usr/bin/env python3
"""kvcore: short requests while a long request is decoding, on a side server (:8011).

Production batches short requests (oMLX's batched MTP from INKLING_CONC_BATCH requests). A packed request in the
batch keeps the batch off that path (kvpack), so this measures what the others pay: L long requests of about
TOKENS tokens are started and asked for a long reply; when each has produced its first token, M short requests
start together. Reported: the short requests' aggregate and per-stream tok/s, and the long requests' tok/s while
the short ones ran. Compare with the same M short requests alone (--long 0) and between arms.

  python3 research/kvcore/mixed_long.py MODEL [--long 1] [--tokens 60000] [--short 16] [--new-short 600] [--new-long 4000]
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402  (asserts the side URL; reads the API key file, never printed)


def stream(model, text, max_tokens, on_first=None, marks=None):
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "none",
                       "stream": True, "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    t0, times, usage = time.time(), [], {}
    try:
        with urllib.request.urlopen(req, timeout=14400) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                usage = d.get("usage") or usage
                ch = d.get("choices") or []
                delta = ch[0].get("delta", {}) if ch else {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    times.append((time.time(), len(piece)))
                    if len(times) == 1 and on_first:
                        on_first()
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:160]}
    return {"prompt_tokens": usage.get("prompt_tokens"), "tokens": usage.get("completion_tokens") or 0, "t0": t0,
            "first": times[0][0] if times else None, "last": times[-1][0] if times else None, "times": times}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--long", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=60000)
    ap.add_argument("--short", type=int, default=16)
    ap.add_argument("--new-short", type=int, default=600)
    ap.add_argument("--new-long", type=int, default=4000)
    a = ap.parse_args()
    novel = open(os.path.join(lc.CORPORA, "novel_en.txt"), errors="ignore").read()
    stream(a.model, "Say hello in five words.", 16)
    ready = threading.Semaphore(0)
    longs, shorts = [None] * a.long, [None] * a.short
    lt = []
    for i in range(a.long):
        text = novel[200000 * (i + 1):200000 * (i + 1) + int(a.tokens * 3.57)] + "\n\nRetell the text above in full detail, chapter by chapter, at great length."
        t = threading.Thread(target=lambda i=i, text=text: longs.__setitem__(i, stream(a.model, text, a.new_long, on_first=ready.release)))
        t.start()
        lt.append(t)
    for _ in range(a.long):
        ready.acquire()
    prompts = list(lc.cb.PROMPTS.values())
    start = time.time()
    st = [threading.Thread(target=lambda j=j: shorts.__setitem__(j, stream(a.model, prompts[j % len(prompts)], a.new_short))) for j in range(a.short)]
    for t in st:
        t.start()
    for t in st:
        t.join()
    end = time.time()
    for t in lt:
        t.join()
    ok = [s for s in shorts if s and "error" not in s and s["tokens"]]
    errs = [s["error"] for s in shorts + longs if s and "error" in s]
    tok = sum(s["tokens"] for s in ok)
    per = [(s["tokens"] - 1) / (s["last"] - s["first"]) for s in ok if s["last"] and s["last"] > s["first"]]
    print(f"{a.short} short requests" + (f" while {a.long} request(s) of ~{a.tokens} tokens decode" if a.long else " alone") + f": {len(ok)} answered, "
          f"aggregate {tok / (end - start):.1f} tok/s, per stream {sum(per) / max(len(per), 1):.1f} tok/s, wall {end - start:.1f} s; errors {errs[:2]}", flush=True)
    for i, s in enumerate(longs):
        if not s or "error" in s:
            print(f"  long request {i}: {s}", flush=True)
            continue
        # streamed pieces differ in size (a cycle emits 1-4 tokens), so a window's share of the reply is taken by
        # characters, not by pieces (the first version counted pieces and overstated the rate while batched)
        chars = max(sum(n for _, n in s["times"]), 1)
        inside = sum(n for t, n in s["times"] if start <= t <= end)
        alone = sum(n for t, n in s["times"] if t > end)
        rate_in = inside / chars * s["tokens"] / (end - start) if inside and end > start else 0.0
        rate_after = alone / chars * s["tokens"] / (s["last"] - end) if alone and s["last"] > end else 0.0
        # The whole-reply figure is exact. The split is approximate: with many streams open the client reads a
        # request's pieces late, and it once put twice the real share into the batched phase (NOTES E119).
        whole = (s["tokens"] - 1) / (s["last"] - s["first"]) if s["last"] > s["first"] else 0.0
        print(f"  long request {i}: {s['prompt_tokens']} prompt tokens, first token after {s['first'] - s['t0']:.1f} s, {s['tokens']} new tokens "
              f"in {s['last'] - s['first']:.1f} s ({whole:.1f} tok/s); roughly {rate_in:.1f} tok/s while the short ones ran"
              + (f", {rate_after:.1f} after them" if rate_after else ""), flush=True)


if __name__ == "__main__":
    main()
