#!/usr/bin/env python3
"""Live draft acceptance on a broad prompt set, against a side server.

The measure a drafter is trained for is accepted drafts per cycle, live: sampled text of the server's own
making, the real verify, production's quantization. tok/s cannot resolve it (+-0.7% after 12 runs per
prompt). oMLX logs each request's draft attempts and accepts per position when it finishes:

  MTP[uid] finish=length tokens=1024 cycles=531 ... depth[d1=319/531,d2=172/318,d3=0/1] ...

This sends the held-out distillation prompts (research/distill: 385 in 7 categories, 90 code edits; each with
its stored reasoning effort, 1,024 new tokens, temperature 1.0, top-p 0.95), one category at a time, in waves
of N requests that start together, and sums those lines per category from the part of the server's log the
category wrote. The server decides what the counts mean:

  INKLING_GATE_FORCE=3 with INKLING_CONC_BATCH above N (every request on the single-request path): 3 drafts every
      cycle, so d1 = a1, d2 = a2|1 and d3 = a3|2 are of every cycle. The measure to use.
  batched (N >= INKLING_CONC_BATCH): fixed 2 drafts per step while 5+ requests of a wave remain, the depth gate
      below that; set INKLING_GATE_FORCE=2 with it.

Without a force the gate picks which cycles try a second and third draft (the confident ones), so d2 and d3
depend on the drafter's confidence as well as its accuracy. d1 is attempted on every cycle in every mode.

  python3 tools/accept_bench.py LABEL --log SERVER_LOG [--pool 16] [--limit N] [--min-req N] [--cats a,b] [--out file.jsonl]
Prints a table (per category: requests, tokens, cycles, a1, a2|1, a3|2 with request-clustered standard
errors, tokens per cycle) and appends one JSON line per request to --out, each with its prompt's id, so two
drafters can be compared prompt by prompt (research/drafter-085/accept_cmp.py): most of the spread between
requests is the prompt, not the drafter.
"""
import argparse
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _bench import bench_dir  # noqa: E402
sys.path.insert(0, bench_dir())
import chat_bench as cb  # noqa: E402  (reads the API key file; never printed)

MODEL = "mlx-community--Inkling-2-Mini-oQ4e-mtp"
DATA = os.path.expanduser("~/src/inkling-research/distill")
FIN = re.compile(r"MTP\[(\d+)\] finish=(\w+) tokens=(\d+) cycles=(\d+) .*?depth\[([^\]]*)\]")
ORDER = ["chat", "explain", "prose", "code", "structured", "math", "longctx", "code_edit"]


def load_prompts(files, split, cats, limit, min_req=0):
    out = {}
    for f in files:
        for p in json.load(open(f)):
            if p.get("split", "train") != split or (cats and p["category"] not in cats):
                continue
            text = p["prompt"]
            if p.get("context_file"):   # as gen_capture.py builds long-context prompts
                text = open(p["context_file"]).read()[p["context_start"]:p["context_end"]] + "\n\n" + text
            out.setdefault(p["category"], []).append({"id": p["id"], "text": text, "effort": p.get("effort", 0.9)})
    out = {c: (v[:limit] if limit else v) for c, v in out.items()}
    # a thin category (prose: 10 held-out prompts) repeats its prompts; the sampled continuations differ
    return {c: ([p | {"rep": k} for k in range(-(-min_req // len(v))) for p in v] if len(v) < min_req else v)
            for c, v in out.items()}


def one(url, p, max_tokens):
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
                       "reasoning_effort": p["effort"],
                       "messages": [{"role": "user", "content": p["text"]}]}).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {cb.KEY}"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    u = d.get("usage", {})
    return {"id": p["id"], "rep": p.get("rep", 0), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "finish": d["choices"][0].get("finish_reason"),
            "max_tokens": max_tokens}


UID = re.compile(r"request uid=(\d+) prompt_len=(\d+)")


def _by_tokens(a, b):
    """Pair finish lines with client results that ended the same way, by token count (a line's count runs a few
    tokens under the client's). Returns the number of lines left without a sure partner."""
    unsure = 0
    for reason in {r["finish"] for r in a} | {d["finish"] for d in b}:
        x = sorted((r for r in a if r["finish"] == reason), key=lambda r: r["tokens"])
        y = sorted((d for d in b if d["finish"] == reason), key=lambda d: d["completion_tokens"] or 0)
        if len(x) != len(y):
            unsure += len(x)
            continue
        for k, (r, d) in enumerate(zip(x, y)):
            near = [abs(r["tokens"] - (v["completion_tokens"] or 0)) for v in y]
            if near[k] > 8 or any(v <= near[k] + 8 for n, v in enumerate(near) if n != k):
                unsure += 1
                continue
            r.update(id=d["id"], rep=d["rep"])
    return unsure


def match(rows, done, plen):
    """Give each finish line of a wave its prompt. With INKLING_LOG_UIDS=1 the server logs each request's uid and
    prompt length (plen: uid -> length): lines and client results are grouped by prompt length (the two counts
    differ by a constant) and, within a length, told apart by how they ended and their token counts (each request
    of a wave has its own token cap, STEP apart). Returns the number of lines left without a sure prompt."""
    if not rows or not all(r["uid"] in plen for r in rows):
        return _by_tokens(rows, done)
    off = next((o for o in (1, 0, 2, -1) if sorted(plen[r["uid"]] + o for r in rows)
                == sorted(d["prompt_tokens"] for d in done)), None)
    if off is None:
        return _by_tokens(rows, done)
    unsure = 0
    for n in {d["prompt_tokens"] for d in done}:
        a = [r for r in rows if plen[r["uid"]] + off == n]
        b = [d for d in done if d["prompt_tokens"] == n]
        if len(a) == 1:
            a[0].update(id=b[0]["id"], rep=b[0]["rep"])
        else:
            unsure += _by_tokens(a, b)
    return unsure


STEP = 20   # token-cap spacing within a wave (a finish line's count runs up to ~8 tokens under the client's)


def run_category(url, prompts, pool, max_tokens, log):
    """Waves of `pool` requests that start together; the next wave starts when the last request of this one is done.
    (A pool that refills as requests finish loses counts: oMLX rebuilds a request's state when another joins its
    batch, and the finish line then covers only the cycles since the last join. The first runs counted 25% of the tokens.)
    Request k of a wave gets max_tokens - k * STEP new tokens, so the wave's finish lines can be told apart."""
    done, errs, rows, unsure = [], [], [], 0

    def work(p, cap, out):
        try:
            out.append(one(url, p, cap))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{p['id']}: {type(e).__name__}")

    order = sorted(prompts, key=lambda p: len(p["text"]))   # prompts of similar length go to different waves
    nw = -(-len(order) // pool)
    for i in range(nw):
        pos = os.path.getsize(log)
        wave = []
        th = [threading.Thread(target=work, args=(p, max_tokens - k * STEP, wave)) for k, p in enumerate(order[i::nw])]
        [t.start() for t in th]
        [t.join() for t in th]
        time.sleep(1.0)   # the server logs a request's line as it finishes
        with open(log, "rb") as f:
            f.seek(pos)
            chunk = f.read().decode("utf-8", "replace")
        got = parse(chunk)
        unsure += match(got, wave, {int(u): int(n) for u, n in UID.findall(chunk)})
        rows += got
        done += wave
    return done, errs, rows, unsure


def parse(chunk):
    rows = []
    for m in FIN.finditer(chunk):
        d = {k: tuple(int(x) for x in v.split("/")) for k, v in (kv.split("=") for kv in m.group(5).split(","))}
        rows.append({"id": None, "rep": 0, "uid": int(m.group(1)), "finish": m.group(2), "tokens": int(m.group(3)), "cycles": int(m.group(4)),
                     **{f"{k}_acc": v[0] for k, v in d.items()}, **{f"{k}_att": v[1] for k, v in d.items()}})
    return rows


def ratio(rows, k):
    """Sum of accepts over sum of attempts, with the standard error clustered by request."""
    att = sum(r.get(f"{k}_att", 0) for r in rows)
    if not att:
        return None, None
    a = sum(r.get(f"{k}_acc", 0) for r in rows) / att
    n = len(rows)
    var = sum((r.get(f"{k}_acc", 0) - a * r.get(f"{k}_att", 0)) ** 2 for r in rows) * n / max(1, n - 1)
    return a, math.sqrt(var) / att


def line(name, rows):
    cells = []
    for k in ("d1", "d2", "d3"):
        a, se = ratio(rows, k)
        cells.append("       -       " if a is None else f"{100 * a:6.2f} ±{100 * se:4.2f}  ")
    tok, cyc = sum(r["tokens"] for r in rows), sum(r["cycles"] for r in rows)
    d3 = sum(r.get("d3_att", 0) for r in rows)
    return (f"{name:11s} {len(rows):4d} {tok:8d} {cyc:8d}  {cells[0]}{cells[1]}{cells[2]}"
            f"{tok / max(1, cyc):6.3f}   {100 * d3 / max(1, cyc):5.1f}%")


def main():
    global MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--log", required=True, help="the side server's log file (its MTP finish lines are read)")
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--pool", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="at most this many prompts per category")
    ap.add_argument("--cats", default="", help="comma list of categories (default all)")
    ap.add_argument("--min-req", type=int, default=0, help="repeat a category's prompts up to at least this many requests")
    ap.add_argument("--split", default="heldout")
    ap.add_argument("--prompts", default=f"{DATA}/prompts-final.json,{DATA}/prompts-code.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--model", default=MODEL, help="model id on the side server (another Inkling 2 Mini build)")
    a = ap.parse_args()
    assert ":8000" not in a.url, "production is never driven by research tools"
    MODEL = a.model
    cats = load_prompts(a.prompts.split(","), a.split, set(a.cats.split(",")) - {""}, a.limit, a.min_req)
    names = [c for c in ORDER if c in cats] + sorted(set(cats) - set(ORDER))
    allrows, t00 = [], time.time()
    print(f"# {a.label}: pool {a.pool}, {a.max_tokens} new tokens, {sum(len(v) for v in cats.values())} prompts; "
          f"a = accepted / attempted drafts at that position (± clustered by request)")
    print(f"{'category':11s} {'req':>4s} {'tokens':>8s} {'cycles':>8s}  {'a1 %':15s}{'a2|1 %':15s}{'a3|2 %':15s}"
          f"{'tok/cyc':7s}  d3 tried")
    for c in names:
        t0 = time.time()
        done, errs, rows, unsure = run_category(a.url, cats[c], a.pool, a.max_tokens, a.log)
        for r in rows:
            r.update(label=a.label, category=c)
        allrows += rows
        got = sum(d["completion_tokens"] or 0 for d in done)
        note = f"   {100 * sum(r['tokens'] for r in rows) / max(1, got):3.0f}% of tokens counted"
        if len(rows) != len(cats[c]):
            note += f"   ({len(cats[c])} sent, {len(rows)} finish lines)"
        if unsure:
            note += f"   {unsure} lines without a sure prompt"
        if errs:
            note += f"   errors: {len(errs)} ({errs[0]})"
        print(line(c, rows) + f"   {time.time() - t0:5.0f} s{note}", flush=True)
        if a.out:
            with open(a.out, "a") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            with open(a.out + ".req", "a") as f:
                for d in done:
                    f.write(json.dumps(d | {"label": a.label, "category": c}) + "\n")
    print(line("all", allrows) + f"   {time.time() - t00:5.0f} s")
    short = [r for r in allrows if r["category"] not in ("longctx", "code_edit")]
    if short and len(short) != len(allrows):
        print(line("short", short))


if __name__ == "__main__":
    main()
