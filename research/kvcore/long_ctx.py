#!/usr/bin/env python3
"""E112: what very long contexts cost on a side server (:8011): memory, prefill time, decode speed, cache restore.

Single requests of about 250k, 500k and 950k prompt tokens (fresh text each, streamed, 200 new tokens): the server
process's footprint before, at the peak and after; time to the first token (prefill); decode tok/s after it; then
the same prompt again (the prompt cache restores it) for the restore time. Then N requests at once, each with its
own ~60k-token prompt. Text: oMLX's bench corpora (an English novel, then code), a different start for every prompt.

  python3 long_ctx.py MODEL [--sizes 250000,500000,950000] [--conc 16] [--conc-tokens 60000]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

URL = os.environ.get("SIDE_URL", "http://127.0.0.1:8011")
assert ":8000" not in URL, "research tools never drive production"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

PID = subprocess.run(["lsof", "-t", f"-iTCP:{URL.rsplit(':', 1)[1]}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()[0]
CORPORA = os.path.expanduser("~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/admin/bench_corpora")


def footprint(peak=False):
    """The server's footprint in GB; with peak, the highest the kernel has recorded for the process since it started."""
    out = subprocess.run(["footprint", "-f", "bytes", "-p", PID], capture_output=True, text=True).stdout
    m = re.search(r"phys_footprint_peak:\s*(\d+) B" if peak else r"phys_footprint:\s*(\d+) B", out)
    return int(m.group(1)) / 2**30 if m else 0.0


class Peak:
    def __enter__(self):
        self.peak, self.stop = footprint(), False
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()
        return self

    def loop(self):
        while not self.stop:
            self.peak = max(self.peak, footprint())
            time.sleep(1.0)

    def __exit__(self, *exc):
        self.stop = True
        self.t.join()


def stream(model, text, max_tokens=200):
    """(prompt tokens, new tokens, seconds to first token, decode tok/s) or an error string."""
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "none",
                       "stream": True, "stream_options": {"include_usage": True},
                       "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    t0, first, last, usage = time.time(), None, None, {}
    try:
        with urllib.request.urlopen(req, timeout=14400) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                ch = d.get("choices") or []
                delta = ch[0].get("delta", {}) if ch else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    last = time.time()
                    first = first or last
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}: {e.read()[:200].decode('utf-8', 'ignore')}"
    n = usage.get("completion_tokens") or 0
    tps = (n - 1) / (last - first) if first and last and last > first and n > 1 else 0.0
    return usage.get("prompt_tokens"), n, (first or time.time()) - t0, tps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--sizes", default="250000,500000,950000")
    ap.add_argument("--conc", type=int, default=16)
    ap.add_argument("--conc-tokens", type=int, default=60000)
    ap.add_argument("--recheck", action="store_true", help="after the sizes, ask each prompt once more, first to last "
                    "(does the prompt cache still serve them after requests of other lengths?)")
    a = ap.parse_args()
    novel = open(os.path.join(CORPORA, "novel_en.txt"), errors="ignore").read()
    code = open(os.path.join(CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(CORPORA, "code_python.txt"), errors="ignore").read()
    q = "\n\nIn two sentences, what is the text above?"
    print(f"server pid {PID}; idle footprint {footprint():.1f} GB; novel {len(novel)} chars, code {len(code)} chars", flush=True)
    r = stream(a.model, "Say hello in five words.", 16)
    ratio = {"novel": 3.5, "code": 2.71}   # chars per token, corrected from the first answers

    def run(label, text):
        before = footprint()
        with Peak() as p:
            res = stream(a.model, text + q)
        time.sleep(3)
        after = footprint()
        if isinstance(res, str):
            print(f"{label}: {res}", flush=True)
            return None
        pt, n, ttft, tps = res
        print(f"{label}: {pt} prompt tokens; first token after {ttft:.1f} s ({pt / ttft:.0f} tok/s); decode {tps:.1f} tok/s "
              f"({n} new); footprint before {before:.1f}, peak {p.peak:.1f}, after {after:.1f} GB", flush=True)
        return pt, before, p.peak, after

    sizes = [int(x) for x in a.sizes.split(",") if x]
    pts, kept = [], []
    for k, want in enumerate(sizes):
        if k == 0:      # novel only
            text = novel[:int(want * ratio["novel"])]
        elif k == 1:    # code only
            text = code[:int(want * ratio["code"])]
        else:           # the novel from another start, then code from another start
            head = novel[150000:]
            need = max(0, want - len(head) / ratio["novel"])
            text = head + code[200000:200000 + int(need * ratio["code"])]
        res = run(f"cold  ~{want}", text)
        if res is None:
            continue
        kept.append((want, text))
        if k == 0:
            ratio["novel"] = len(text) / res[0]
        elif k == 1:
            ratio["code"] = len(text) / res[0]
        pts.append(res)
        run(f"again ~{want}", text)       # the prompt cache restores the prefix
    if len(pts) >= 2:
        (t0, _, p0, a0), (t1, _, p1, a1) = pts[0], pts[-1]
        print(f"per prompt token, {t0} -> {t1}: peak +{(p1 - p0) * 1048576 / (t1 - t0):.1f} KB, held after +{(a1 - a0) * 1048576 / (t1 - t0):.1f} KB "
              f"(chars per token: novel {ratio['novel']:.2f}, code {ratio['code']:.2f})", flush=True)
    if a.recheck:
        for want, text in kept:
            run(f"later ~{want}", text)
    if a.conc:
        chars = int(a.conc_tokens * ratio["code"])
        texts = [code[400000 + i * chars:400000 + (i + 1) * chars] for i in range(a.conc)]
        texts = [t if len(t) == chars else novel[i * 50000:i * 50000 + int(a.conc_tokens * ratio["novel"])] for i, t in enumerate(texts)]
        out = [None] * a.conc
        before, t0 = footprint(), time.time()
        with Peak() as p:
            th = [threading.Thread(target=lambda i=i: out.__setitem__(i, stream(a.model, texts[i] + q))) for i in range(a.conc)]
            for t in th:
                t.start()
            for t in th:
                t.join()
        wall = time.time() - t0
        time.sleep(3)
        ok = [o for o in out if not isinstance(o, str)]
        print(f"{a.conc} at once, ~{a.conc_tokens} tokens each: {len(ok)} answered, {sum(o[0] for o in ok)} prompt tokens in all, wall {wall:.0f} s; "
              f"first tokens after {min(o[2] for o in ok):.0f}-{max(o[2] for o in ok):.0f} s; decode per request {min(o[3] for o in ok):.1f}-{max(o[3] for o in ok):.1f} tok/s; "
              f"footprint before {before:.1f}, peak {p.peak:.1f}, after {footprint():.1f} GB; errors {[o[:80] for o in out if isinstance(o, str)][:2]}", flush=True)


if __name__ == "__main__":
    main()
