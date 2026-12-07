#!/usr/bin/env python3
"""End-to-end chat benchmark against an OpenAI-compatible server (oMLX).

Streams /v1/chat/completions for a few realistic prompts and reports TTFT,
decode tok/s (completion tokens incl. reasoning / time after first token) and
prompt tokens, plus peak GPU memory during each request (IOAccelerator
"In use system memory"). Appends JSON lines to bench/results/chat-<model>.jsonl.

Usage: chat_bench.py MODEL LABEL [--settings JSON] [--global-settings JSON] [--max-tokens 1024] [--runs 2]
                     [--temperature 1.0] [--top-p 0.95] [--prompts code,prose,explain,longctx[,edit][,codesuite]]
"""

import argparse
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = os.environ.get("OMLX_URL", "http://127.0.0.1:8000")
def _key():
    """The server's API key: $OMLX_API_KEY, else the file $OMLX_API_KEY_FILE (default
    ~/.config/omlx/api-key), else none (a server without authentication). Never printed."""
    if os.environ.get("OMLX_API_KEY"):
        return os.environ["OMLX_API_KEY"]
    f = Path(os.environ.get("OMLX_API_KEY_FILE", Path.home() / ".config/omlx/api-key"))
    return f.read_text().strip() if f.is_file() else ""


KEY = _key()
RESULTS = Path(__file__).resolve().parent / "results"
REPO = Path(__file__).resolve().parent.parent

PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 duration string "
    "(like P3DT4H12M30S) into a datetime.timedelta, with type hints, a docstring "
    "and pytest tests covering edge cases.",
    "prose": "Write a short, vivid story (about 400 words) about a lighthouse "
    "keeper who discovers the light has been signalling to something out at sea.",
    "explain": "Explain how a mixture-of-experts transformer routes tokens to "
    "experts, why only a fraction of parameters is active per token, and what "
    "that means for memory bandwidth on unified-memory hardware.",
}

# --prompts codesuite: "code" plus these seven (languages and task kinds a code-speed bar should
# cover; written for the benchmark, none of them in the drafter's distillation prompts).
CODE_SUITE = {
    "code_ts": "Write a strongly typed event emitter class in TypeScript whose event names map to payload "
    "types through a generic parameter (on, off, once, emit), and vitest tests for it.",
    "code_rust": "Write a Rust module that parses INI files (sections, key = value pairs, comments, quoted "
    "values) into a HashMap of sections, with a proper error type that reports line numbers and unit tests.",
    "code_sql": "Design a PostgreSQL schema for a multi-level parking garage (levels, spots, vehicles, "
    "sessions, payments) and write queries using window functions for: occupancy per level per hour, the "
    "90th percentile stay per weekday, and vehicles whose last three visits were all longer than 4 hours.",
    "code_sh": "Write a bash script that finds duplicate files under a directory by size and then SHA-256, "
    "prints groups of duplicates, and with --link replaces duplicates by hard links. Use set -euo pipefail, "
    "getopts, a --dry-run mode and handle file names with spaces and newlines.",
    "code_go": "Write a Go program that checks a list of URLs concurrently with a bounded worker pool, "
    "per-request context timeouts and retries with backoff, prints a summary table, and table-driven tests "
    "using httptest.",
    "code_fix": "This Python function is supposed to return the mean and median of the numbers in a "
    "list, ignoring None values, but it has several bugs. Find every bug, explain each in one line, and "
    "give the corrected function.\n\n```python\ndef stats(values):\n    clean = [v for v in values if v]\n"
    "    clean.sort\n    n = len(clean)\n    mean = sum(clean) / len(values)\n    if n % 2 == 1:\n"
    "        median = clean[n / 2]\n    else:\n        median = clean[n // 2] + clean[n // 2 + 1] / 2\n"
    "    return mean, median\n```",
    "code_refactor": "Refactor this Node.js code from callbacks to async/await with proper error handling "
    "and no behaviour change, then explain the changes briefly.\n\n```js\nconst fs = require('fs');\n"
    "function loadConfig(path, cb) {\n  fs.readFile(path, 'utf8', (err, text) => {\n    if (err) return cb(err);\n"
    "    let cfg;\n    try { cfg = JSON.parse(text); } catch (e) { return cb(e); }\n"
    "    fs.stat(cfg.dataDir, (err2, st) => {\n      if (err2) return cb(err2);\n"
    "      if (!st.isDirectory()) return cb(new Error('dataDir is not a directory'));\n"
    "      fs.readdir(cfg.dataDir, (err3, files) => {\n        if (err3) return cb(err3);\n"
    "        cb(null, { ...cfg, files: files.filter(f => f.endsWith('.json')) });\n      });\n    });\n  });\n}\n```",
}


def long_context_prompt():
    # ~8-11k tokens of real text followed by a question.
    # (The author's runs used a private infrastructure repo here; this public copy uses the start of
    # this repo's NOTES.md, so its long-context figures are close to, not equal to, the published ones.)
    text = (REPO / "NOTES.md").read_text()
    text = (text * 4)[:30000]
    return f"Here are a project's research notes:\n\n{text}\n\nSummarize what this project changed and list three concrete next steps."


def edit_prompt():
    # An agent-style edit: an existing file in context, the whole updated file back (much of the
    # output repeats the context, which oMLX's context-copy proposals can draft).
    src = (Path(__file__).resolve().parent / "fixtures" / "weather_app.py").read_text()
    return ("Here is weather_app.py:\n\n```python\n" + src + "```\n\n"
            "Add a --units option (metric or imperial; imperial shows Fahrenheit, mph and inches) and cache "
            "API responses on disk for 10 minutes under ~/.cache/weather_app. Reply with the complete updated "
            "file in one code block, nothing else.")


def gpu_memory():
    """Unified memory the GPU driver has in use / allocated, in bytes (IOAccelerator stats)."""
    out = subprocess.run(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w0"],
                         capture_output=True, text=True).stdout
    used = re.search(r'"In use system memory"=(\d+)', out)
    alloc = re.search(r'"Alloc system memory"=(\d+)', out)
    return int(used.group(1)) if used else 0, int(alloc.group(1)) if alloc else 0


class VramSampler:
    """Samples GPU memory every 0.5 s in the background; .peak() returns GB values."""

    def __init__(self):
        self.used = self.alloc = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            u, a = gpu_memory()
            self.used, self.alloc = max(self.used, u), max(self.alloc, a)
            self._stop.wait(0.5)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def peak(self):
        return {"vram_used_gb": round(self.used / 1e9, 1), "vram_alloc_gb": round(self.alloc / 1e9, 1)}


def post(path, payload, method="POST"):
    req = urllib.request.Request(
        BASE + path, method=method, data=json.dumps(payload).encode(),
        headers={**({"Authorization": f"Bearer {KEY}"} if KEY else {}), "Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=60).read()


SAMPLING = {"temperature": 1.0, "top_p": 0.95}


def run(model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **SAMPLING,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={**({"Authorization": f"Bearer {KEY}"} if KEY else {}), "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    usage = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                delta = c.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    chunks += 1
                    if first is None:
                        first = time.perf_counter()
    t1 = time.perf_counter()
    ct = (usage or {}).get("completion_tokens", chunks)
    pt = (usage or {}).get("prompt_tokens")
    ttft = (first or t1) - t0
    decode = (ct - 1) / max(t1 - (first or t1), 1e-9)
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(ttft, 3),
            "decode_tps": round(decode, 1), "prefill_tps": round(pt / ttft, 1) if pt else None,
            "total_s": round(t1 - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("label")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--settings", default="{}", help="per-model settings JSON to PUT first")
    ap.add_argument("--global-settings", default="{}",
                    help="server settings JSON to POST to /admin/api/global-settings first (e.g. burst_decode_mode)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--prompts", default="code,prose,explain,longctx",
                    help="comma list; also: edit, codesuite (code + CODE_SUITE), or any CODE_SUITE name")
    a = ap.parse_args()
    SAMPLING.update(temperature=a.temperature, top_p=a.top_p)
    settings = json.loads(a.settings)
    global_settings = json.loads(a.global_settings)
    if settings:
        post(f"/admin/api/models/{a.model}/settings", settings, method="PUT")
    if global_settings:
        post("/admin/api/global-settings", global_settings)
    # Warm-up: (re)load the model outside the measurements. A settings change
    # queues an unload until in-flight work drains; the server answers 409 meanwhile.
    for _ in range(60):
        try:
            run(a.model, "Say hi.", 16)
            break
        except urllib.error.HTTPError as e:
            if e.code not in (409, 503):
                raise
            time.sleep(2)
    else:
        raise SystemExit("model never became available after the settings change")
    every = dict(PROMPTS, **CODE_SUITE, longctx=long_context_prompt(), edit=edit_prompt())
    names = []
    for n in a.prompts.split(","):
        names += ["code", *CODE_SUITE] if n == "codesuite" else [n]
    prompts = {n: every[n] for n in names}
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"chat-{a.model.replace('/', '--')}.jsonl"
    print(f"{'label':<22} {'prompt':<8} {'run':>3} {'p_tok':>6} {'c_tok':>6} {'TTFT s':>7} {'PP t/s':>8} "
          f"{'TG t/s':>7} {'VRAM GB':>8}")
    for name, prompt in prompts.items():
        for i in range(a.runs):
            with VramSampler() as vram:
                r = run(a.model, prompt, a.max_tokens)
            r.update(vram.peak())
            row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "label": a.label,
                   "settings": settings, "global_settings": global_settings, "prompt": name, "run": i,
                   **({} if SAMPLING == {"temperature": 1.0, "top_p": 0.95} else {"sampling": dict(SAMPLING)}), **r}
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{a.label:<22} {name:<8} {i:>3} {str(r['prompt_tokens']):>6} {r['completion_tokens']:>6} "
                  f"{r['ttft_s']:>7} {str(r['prefill_tps']):>8} {r['decode_tps']:>7} {r['vram_used_gb']:>8}")


if __name__ == "__main__":
    main()
