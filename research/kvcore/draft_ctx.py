#!/usr/bin/env python3
"""kvcore: what does the drafter lose when a conversation's next turn comes after a restart? (side server, :8011)

oMLX keeps the block drafter's context (the newest window - 1 = 1,023 positions' projected hidden rows) of the last
32 finished requests in memory only (speculative/dflash/drafter.py: _KEPT_REQUESTS, prepare_request). A prompt-cache
hit skips prefill, so the drafter gets those rows from the kept request; after a restart, or once 32 other requests
have finished, it starts with only the rows of the tokens this request prefilled itself.

Two-turn conversations: turn 1 is a document and a question (reply cut at N tokens); turn 2 has that reply as the
assistant's message and asks for 300 tokens at temperature 0. Steps (draft_ctx.sh runs them on three servers):

  pair    conversation by conversation: turn 1, turn 2, turn 2 again (saves turn 1's replies for the other arms)
  turn1   ask every turn 1 (stores the prompt; turn 2 then uses the saved reply, so it is the same prompt in every arm)
  turn2   ask every turn 2
  flush   34 other short requests, so the kept contexts of the requests before are pushed out

Asking all 24 turn 1s and then all 24 turn 2s on one server already overflows the 32 kept requests (a hit moves its
entry to the newest end, so from the tenth conversation on the oldest entry is one not used yet): the first run of
this test showed that, hence "pair".

Each request's cycle count is read from the server log (the MTP[n] finish line).

  python3 research/kvcore/draft_ctx.py MODEL STEP LABEL OUT.jsonl R1.json SERVER.log
  python3 research/kvcore/draft_ctx.py --report OUT.jsonl
"""
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SYSTEM = "You are a careful assistant working through documents with the user."
# (corpus, offset in characters, characters per token, first question, second task)
DOCS = [
    ("code_python.txt", 40000, 3.3, "Describe in detail what this code does, function by function.",
     "Now rewrite the first function of the document with type hints and a docstring. Reply with the code only."),
    ("code_python.txt", 400000, 3.3, "Describe in detail what this code does, function by function.",
     "Now write pytest unit tests for one of the functions in the document. Reply with the code only."),
    ("code_mixed.txt", 150000, 3.1, "Describe in detail what this code does, part by part.",
     "Now copy the last 25 lines of the document exactly, then explain them in two sentences."),
    ("code_mixed.txt", 700000, 3.1, "Describe in detail what this code does, part by part.",
     "Now list every identifier defined in the document with a five-word description each."),
    ("novel_en.txt", 30000, 4.2, "Summarize this passage in detail, in order.",
     "Now continue the story from where the passage ends, in the same style."),
    ("novel_en.txt", 300000, 4.2, "Summarize this passage in detail, in order.",
     "Now list the people in the passage and say what each of them does in it."),
]
DOC_TOKENS = 3000
R1_TOKENS = [8, 64, 250, 700]       # turn 1's reply length: with turn 2's message, what a restarted server prefills
LINE = re.compile(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+) .*?accept=(\d+)/(\d+)")


def convs(lc):
    for d, (corpus, off, ratio, q1, q2) in enumerate(DOCS):
        text = open(os.path.join(lc.CORPORA, corpus), errors="ignore").read()
        for n in R1_TOKENS:
            # a different document for every conversation, so no two share a cached prefix
            start = off + R1_TOKENS.index(n) * int(DOC_TOKENS * ratio * 1.5)
            doc = text[start:start + int(DOC_TOKENS * ratio)]
            yield f"{d}-{n}", n, f"Document:\n\n{doc}\n\n{q1}", q2


def cycles(log, size, want):
    """The newest MTP finish line after byte ``size`` with ``want`` tokens."""
    for _ in range(40):
        with open(log, errors="ignore") as f:
            f.seek(size)
            hits = [m for m in LINE.finditer(f.read()) if int(m.group(1)) == want]
        if hits:
            m = hits[-1]
            return int(m.group(2)), int(m.group(3)), int(m.group(4))
        time.sleep(0.25)
    return None, None, None


def ask(lc, soak, model, msgs, max_tokens, log, temperature=0.0):
    size = os.path.getsize(log)
    r = soak.ask_now(lc, model, msgs, max_tokens, temperature)
    r["cycles"], r["acc"], r["drafted"] = cycles(log, size, r["n"])
    return r


def report(path):
    rows = [json.loads(x) for x in open(path)]
    labels = []
    for r in rows:
        if r["step"] == "turn2" and r["label"] not in labels:
            labels.append(r["label"])
    by = {(r["label"], r["conv"]): r for r in rows if r["step"] == "turn2"}
    names = sorted({r["conv"] for r in rows if r["step"] == "turn2"}, key=lambda c: (int(c.split("-")[1]), c))
    labels.sort(key=lambda x: x != "nothing cached")
    ref = labels[0]
    print(f"turn 2 (300 tokens, temperature 0): cycles per arm; reference arm: {ref}")
    print("  conv   " + "  ".join(f"{x:>24}" for x in labels))
    for c in names:
        cells = []
        for x in labels:
            r = by.get((x, c))
            if not r:
                cells.append(f"{'-':>24}")
                continue
            same = "=" if r["text"] == by[(ref, c)]["text"] else "~"
            cells.append(f"{str(r['cycles']):>4} {same} new {r['pt'] - r['cached']:>4} {r['tps']:>6.1f}t/s")
        print(f"  {c:<6} " + "  ".join(cells))
    print("  (= same reply text as the reference arm, ~ another text; new = prompt tokens not from the cache)")
    for n in sorted({int(c.split("-")[1]) for c in names}):
        line = []
        for x in labels:
            got = [by[(x, c)] for c in names if int(c.split("-")[1]) == n and (x, c) in by and by[(x, c)]["cycles"]]
            base = [by[(ref, c)] for c in names if int(c.split("-")[1]) == n and (x, c) in by and by[(x, c)]["cycles"]]
            if not got:
                continue
            a, b = sum(r["cycles"] for r in got), sum(r["cycles"] for r in base)
            acc = 100.0 * sum(r["acc"] for r in got) / max(1, sum(r["drafted"] for r in got))
            new = sorted(r["pt"] - r["cached"] for r in got)[len(got) // 2]
            line.append(f"{x}: {a} cycles ({100.0 * (a - b) / b:+.1f}%), accepted {acc:.1f}%, new {new}")
        print(f"  turn-1 reply {n:>4} tokens: " + "; ".join(line))
    for x in labels:
        got = [by[(x, c)] for c in names if (x, c) in by and by[(x, c)]["cycles"]]
        base = [by[(ref, c)] for c in names if (x, c) in by and by[(x, c)]["cycles"]]
        a, b = sum(r["cycles"] for r in got), sum(r["cycles"] for r in base)
        secs, bsecs = sum(r["secs"] for r in got), sum(r["secs"] for r in base)
        print(f"  all {len(got)}: {x}: {a} cycles ({100.0 * (a - b) / b:+.1f}%), decode time {secs:.1f} s ({100.0 * (secs - bsecs) / bsecs:+.1f}%)")


def main():
    if sys.argv[1] == "--report":
        return report(sys.argv[2])
    import long_ctx as lc  # asserts the side URL; reads the API key file, never printed
    import soak
    model, step, label, out, r1_path, log = sys.argv[1:7]
    r1 = json.load(open(r1_path)) if os.path.exists(r1_path) else {}
    if step == "flush":
        for i in range(34):
            ask(lc, soak, model, [{"role": "user", "content": f"({i}) {soak.SHORTS[i % 12]}"}], 24, log)
        print(f"{label}: 34 other requests done", flush=True)
        return
    with open(out, "a") as f:
        def one(kind, name, n, u1, u2, tag):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u1}]
            if kind == "turn1":
                r = ask(lc, soak, model, msgs, n, log)
                # cut at n tokens the model is often still in its reasoning: that text then stands in for the reply
                r1.setdefault(name, r["text"] or r["think"])
            else:
                msgs += [{"role": "assistant", "content": r1[name]}, {"role": "user", "content": u2}]
                r = ask(lc, soak, model, msgs, 300, log)
            row = {"step": kind, "label": tag, "conv": name, "pt": r["pt"], "cached": r["cached"], "n": r["n"], "tps": r["tps"],
                   "secs": r["secs"], "ttft": r["ttft"], "cycles": r["cycles"], "acc": r["acc"], "drafted": r["drafted"],
                   "text": hashlib.sha1((r["think"] + "|" + r["text"]).encode()).hexdigest()[:8]}
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{tag} {kind} {name}: cached {r['cached']}/{r['pt']}, {r['n']} tokens, {r['cycles']} cycles, {r['tps']} tok/s, "
                  f"text {row['text']}", flush=True)
            time.sleep(1)

        for name, n, u1, u2 in convs(lc):
            if step == "pair":
                one("turn1", name, n, u1, u2, "stay")
                one("turn2", name, n, u1, u2, "same server")
                one("turn2", name, n, u1, u2, "same server, again")
            else:
                one(step, name, n, u1, u2, label)
    if step in ("turn1", "pair"):
        json.dump(r1, open(r1_path, "w"))


if __name__ == "__main__":
    main()
