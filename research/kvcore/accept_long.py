#!/usr/bin/env python3
"""kvcore M6: draft acceptance on long contexts, live, against a side server (:8011). Gate 5 of the spec.

tools/accept_bench.py's held-out prompts are at most ~9k tokens, under kvpack's PACK_MIN. This sends C contexts
of about TOKENS tokens (oMLX's bench corpora, novel and code alternating, a different start each) with Q questions
each, one request at a time (the single-request path), temperature 1.0, top-p 0.95, NEW new tokens, and reads
oMLX's finish line of each request from the server's log:

  MTP[uid] finish=length tokens=1024 cycles=531 ... depth[d1=319/531,d2=172/318,d3=0/1] ...

Run the server with INKLING_CONC_BATCH=99 INKLING_GATE_FORCE=3 (3 drafts every cycle, E109): then a1 = d1,
a2|1 = d2, a3|2 = d3 are of every cycle and tokens per cycle = 1 + a1 + a1 a2 + a1 a2 a3. The first question of
a context prefills it; the others restore it from the prompt cache (the question comes last), so both a live
cache and a restored one are covered. Prints the sums with a jackknife over requests and appends one JSON line
per request to --out, keyed by context and question, so two arms compare request by request.

  python3 research/kvcore/accept_long.py LABEL --log SIDE_LOG [--contexts 8] [--questions 8] [--tokens 50000] [--new 1024] [--out f.jsonl]
"""
import argparse
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402  (asserts the side URL; reads the API key file, never printed)

FIN = re.compile(r"MTP\[(\d+)\] finish=(\w+) tokens=(\d+) cycles=(\d+) .*?depth\[([^\]]*)\]")
QUESTIONS = [
    "Summarize the text above in detail, section by section.",
    "Continue the text above in the same style for several paragraphs.",
    "List the ten most important names or identifiers in the text above and say what each one is.",
    "Write a critical review of the text above: what is done well, what is weak, and why.",
    "Explain the last part of the text above to a newcomer, step by step.",
    "Rewrite the final passage of the text above more concisely, keeping every fact.",
    "What questions does the text above leave open? Discuss each at some length.",
    "Translate the last two paragraphs or functions of the text above into plain, simple English prose.",
]


def finish_lines(path, offset):
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read().decode("utf-8", "ignore")
    return [m for m in FIN.finditer(data)]


def rates(rows):
    s = {k: sum(r[k] for r in rows) for k in ("a1", "n1", "a2", "n2", "a3", "n3", "tokens", "cycles")}
    a1, a2, a3 = (s["a1"] / max(s["n1"], 1), s["a2"] / max(s["n2"], 1), s["a3"] / max(s["n3"], 1))
    return a1, a2, a3, 1 + a1 + a1 * a2 + a1 * a2 * a3, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--log", required=True)
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--questions", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=50000)
    ap.add_argument("--new", type=int, default=1024)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    novel = open(os.path.join(lc.CORPORA, "novel_en.txt"), errors="ignore").read()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    lc.stream(MODEL, "Say hello in five words.", 16)
    rows = []
    for c in range(a.contexts):
        src, ratio = (novel, 3.57) if c % 2 == 0 else (code, 3.0)
        n = int(a.tokens * ratio)
        start = (c // 2) * max(1, (len(src) - n) // max(1, (a.contexts + 1) // 2))
        ctx = src[start:start + n]
        for q in range(a.questions):
            off = os.path.getsize(a.log)
            t0 = time.time()
            res = lc.stream(MODEL, ctx + "\n\n" + QUESTIONS[q % len(QUESTIONS)], a.new)
            if isinstance(res, str):
                print(f"context {c} question {q}: {res}", flush=True)
                continue
            m = None
            for _ in range(40):                       # the finish line is written when the request is cleaned up
                found = [x for x in finish_lines(a.log, off) if int(x.group(3)) > 32]
                if found:
                    m = found[-1]
                    break
                time.sleep(0.25)
            if m is None:
                print(f"context {c} question {q}: no finish line", flush=True)
                continue
            d = dict(re.findall(r"(d\d)=(\d+/\d+)", m.group(5)))
            r = {"label": a.label, "context": c, "question": q, "kind": "novel" if c % 2 == 0 else "code", "restored": q > 0,
                 "prompt_tokens": res[0], "tokens": int(m.group(3)), "cycles": int(m.group(4)), "ttft": round(res[2], 2), "tps": round(res[3], 1)}
            for i in (1, 2, 3):
                acc, att = (int(x) for x in d.get(f"d{i}", "0/0").split("/"))
                r[f"a{i}"], r[f"n{i}"] = acc, att
            rows.append(r)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
            print(f"context {c} ({r['kind']}) question {q}: {r['prompt_tokens']} prompt tokens, first token {r['ttft']} s, {r['tokens']} tokens in {r['cycles']} cycles, "
                  f"d1 {r['a1']}/{r['n1']} d2 {r['a2']}/{r['n2']} d3 {r['a3']}/{r['n3']}; {time.time() - t0:.0f} s", flush=True)

    def line(name, sel):
        if not sel:
            return
        a1, a2, a3, tpc, s = rates(sel)
        jk = [rates(sel[:i] + sel[i + 1:])[3] for i in range(len(sel))] if len(sel) > 1 else [tpc]
        se = math.sqrt((len(jk) - 1) / len(jk) * sum((x - sum(jk) / len(jk)) ** 2 for x in jk))
        print(f"{a.label} {name}: {len(sel)} requests, {s['tokens']} tokens, {s['cycles']} cycles; a1 {a1:.4f} a2|1 {a2:.4f} a3|2 {a3:.4f}; "
              f"tokens per cycle (3 drafts) {tpc:.4f} +- {se:.4f}; observed {s['tokens'] / max(s['cycles'], 1):.4f}", flush=True)

    line("all", rows)
    line("novel", [r for r in rows if r["kind"] == "novel"])
    line("code", [r for r in rows if r["kind"] == "code"])
    line("first question (prefilled)", [r for r in rows if not r["restored"]])
    line("later questions (restored)", [r for r in rows if r["restored"]])


MODEL = os.environ.get("SIDE_MODEL", "mlx-community--Inkling-2-Mini-oQ4e-mtp")   # SIDE_MODEL: the model the side server runs
if __name__ == "__main__":
    main()
