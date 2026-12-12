#!/usr/bin/env python3
"""kvcore M4: where a long request's memory and decode time go on a side server (:8011).

One prompt per size (code corpus, as long_ctx.py's second size), asked cold and then again (restored from the prompt
cache), streamed. The server's footprint is sampled twice a second and reported per phase: prefill (to the first
token), decode (first to last token) and after the reply (until it has settled: the prompt-cache store). Decode speed
is reported per stretch of the reply, because a cost paid once shows as a slow first stretch.

  [TRACE_IDLE=40] python3 research/kvcore/trace_long.py MODEL --sizes 211000,850000 [--max-tokens 400]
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


class Trace:
    def __init__(self):
        self.samples, self.stop = [], False
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def loop(self):
        while not self.stop:
            self.samples.append((time.time(), lc.footprint()))
            time.sleep(0.5)

    def peak(self, a, b):
        return max([g for t, g in self.samples if a <= t <= b] or [0.0])

    def settle(self, start, limit=180.0):
        """Wait until the footprint has stayed within 0.3 GB for 6 s (or the limit); seconds waited."""
        while time.time() - start < limit:
            time.sleep(1.0)
            last = [g for t, g in self.samples if t >= time.time() - 6.0]
            if time.time() - start >= 6.0 and last and max(last) - min(last) < 0.3:
                break
        return time.time() - start


def stream(model, text, max_tokens):
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "none",
                       "stream": True, "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    times, usage = [], {}
    with urllib.request.urlopen(req, timeout=14400) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            ch = d.get("choices") or []
            delta = ch[0].get("delta", {}) if ch else {}
            if delta.get("content") or delta.get("reasoning_content"):
                times.append(time.time())
    return times, usage, time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sizes", default="211000")
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    q = "\n\nIn two sentences, what is the text above?"
    stream(a.model, "Say hello in five words.", 16)
    for want in [int(x) for x in a.sizes.split(",") if x]:
        text = code[:int(want * 2.71)] + q
        for label in ("cold ", "again"):
            tr, t0 = Trace(), time.time()
            before = lc.footprint()
            times, usage, end = stream(a.model, text, a.max_tokens)
            waited = tr.settle(end)
            tr.stop = True
            tr.t.join()
            idle = float(os.environ.get("TRACE_IDLE", "0") or 0)       # is memory still held with no next request?
            settled = lc.footprint()
            if idle:
                time.sleep(idle)
            n, pt = usage.get("completion_tokens") or 0, usage.get("prompt_tokens")
            if len(times) < 8 or not n:
                print(f"{label} ~{want}: no reply ({usage})", flush=True)
                continue
            first, last = times[0], times[-1]
            per = n / len(times)                    # tokens per streamed piece
            cuts = [0, len(times) // 8, len(times) // 4, len(times) // 2, len(times) - 1]
            rates = " ".join(f"{(cuts[i + 1] - cuts[i]) * per / max(times[cuts[i + 1]] - times[cuts[i]], 1e-6):.1f}" for i in range(4))
            print(f"{label} ~{want}: {pt} prompt tokens; first token after {first - t0:.1f} s; decode {(n - 1) / (last - first):.1f} tok/s ({n} new); "
                  f"by stretch (first eighth, second eighth, second quarter, second half) {rates} tok/s", flush=True)
            print(f"      footprint GB: before {before:.1f}; peak in prefill {tr.peak(t0, first):.1f}, in decode {tr.peak(first, last):.1f}, "
                  f"after the reply {tr.peak(last, end + waited):.1f} (settled after {waited:.0f} s at {settled:.1f}"
                  + (f"; {idle:.0f} s later {lc.footprint():.1f}" if idle else "") + ")", flush=True)


if __name__ == "__main__":
    main()
