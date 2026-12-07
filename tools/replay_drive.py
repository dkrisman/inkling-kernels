#!/usr/bin/env python3
"""Drive a replay capture on the SIDE server and log request times for replay_table.py / gate_sim.py.

usage: OMLX_URL=http://127.0.0.1:8011 replay_drive.py CAPDIR [--runs 6] [--edit-runs 2]
                                      [--prompts code,prose,explain,longctx|codesuite] [--max-tokens 1024]
                                      [--prompt-file tools/vocab_prompts.json]

Uses bench/chat_bench.py's prompts, sampling (temperature 1.0, top-p 0.95) and request
code, but never its settings calls or results file. Refuses any URL that is not port 8011, so it
cannot reach production. Writes CAPDIR/requests.json: [{prompt, t0, t1, ct}, ...].
"""
import argparse
import json
import os
import sys
import time

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"

ap = argparse.ArgumentParser()
ap.add_argument("capdir")
ap.add_argument("--runs", type=int, default=6)
ap.add_argument("--edit-runs", type=int, default=2)
ap.add_argument("--prompts", default="code,prose,explain,longctx")
ap.add_argument("--max-tokens", type=int, default=1024)
ap.add_argument("--prompt-file", default="", help="JSON list of prompts, each sent once as 'train' (replaces the plan)")
a = ap.parse_args()

url = os.environ.get("OMLX_URL", "")
if not url.rstrip("/").endswith(":8011"):
    sys.exit("set OMLX_URL=http://127.0.0.1:8011 (side server only; production is never driven)")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench  # noqa: E402  (reads BASE from OMLX_URL at import)

assert chat_bench.BASE.rstrip("/").endswith(":8011"), chat_bench.BASE
os.makedirs(a.capdir, exist_ok=True)
every = dict(chat_bench.PROMPTS, **chat_bench.CODE_SUITE, longctx=chat_bench.long_context_prompt(),
             edit=chat_bench.edit_prompt())
names = []
for p in a.prompts.split(","):
    names += ["code", *chat_bench.CODE_SUITE] if p == "codesuite" else [p] if p else []
plan = [(p, a.max_tokens) for p in names] * a.runs
plan += [("edit", 4096)] * a.edit_runs
if a.prompt_file:
    extra = json.load(open(a.prompt_file))
    every.update({f"train{i}": t for i, t in enumerate(extra)})
    plan = [(f"train{i}", a.max_tokens) for i in range(len(extra))]
chat_bench.run(MODEL, every["code"], 64)   # warm-up, not logged
reqs = []
for i, (name, max_tokens) in enumerate(plan):
    t0 = time.time()
    r = chat_bench.run(MODEL, every[name], max_tokens)
    t1 = time.time()
    # code-suite requests are recorded as "code" (gate_fit/gate_sim cost them per prompt type), name kept
    reqs.append({"prompt": "code" if name.startswith("code_") else name, "name": name, "t0": t0, "t1": t1, "ct": r["completion_tokens"]})
    tmp = os.path.join(a.capdir, "requests.json.tmp")
    json.dump(reqs, open(tmp, "w"))
    os.replace(tmp, os.path.join(a.capdir, "requests.json"))
    print(f"{i + 1}/{len(plan)} {name} {r['completion_tokens']} tokens in {t1 - t0:.1f}s", flush=True)
