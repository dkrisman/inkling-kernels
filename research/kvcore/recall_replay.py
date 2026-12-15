#!/usr/bin/env python3
"""kvcore: the recall turns of saved soak conversations asked again on a side server (:8011), alone or while short
requests keep arriving.

A soak (soak.py) saves its conversations at the end (state.json: every message, the model's replies among them). A
recall turn asks for the vault code of one part "with the code only"; the model often lists the parts first, and a
reply that lists them until the reply limit (700 tokens) names the code only by luck. This tool sends every recall
turn of the saved conversations again, exactly as it was sent (temperature 0, the same messages up to that turn),
and records the reply's length, whether it ran into the limit and whether it named the code. With --load N, N
threads of short requests (temperature 1.0) arrive the whole time, so requests join while the turn decodes. Run on
two servers that differ in one switch, the same prompts give a comparison prompt by prompt.

Turns are taken conversation by conversation and in order, so each one prefills only what the previous one did not.

  python3 research/kvcore/recall_replay.py MODEL --states DIR/state.json [DIR2/state.json ...] --out FILE.jsonl [--lo 30000] [--hi 150000] [--load 3]
  python3 research/kvcore/recall_replay.py --report A.jsonl B.jsonl [C.jsonl]     (the same prompts in every file, compared)
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import threading
import time

LIMIT = 700


def turns(path, lo, hi):
    """(conversation, index of the user message, messages up to it, expected code, the reply the soak got, tokens estimated)"""
    st = json.load(open(path))
    for name, s in sorted(st.items()):
        msgs, ratio, chars = s.get("messages") or [], s.get("ratio") or 3.5, 0
        for i, m in enumerate(msgs):
            chars += len(m["content"])
            if m["role"] != "user":
                continue
            q = re.search(r"What is the vault code for part (\d+)\? Reply with the code only\.$", m["content"])
            if not q or not lo <= chars / ratio <= hi:
                continue
            want = int(q.group(1))
            if want > len(s["codes"]):
                continue
            was = msgs[i + 1]["content"] if i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant" else None
            yield name, i, msgs[:i + 1], s["codes"][want - 1], was, int(chars / ratio)


def med(xs):
    return statistics.median(xs) if xs else 0.0


def report(paths):
    runs = [{(r["state"], r["conv"], r["index"]): r for r in map(json.loads, open(p)) if r.get("kind") == "turn" and "n" in r} for p in paths]
    common = sorted(set.intersection(*(set(r) for r in runs)))
    print(f"recall turns asked in every run: {len(common)}")
    for p, run in zip(paths, runs):
        x = [run[k] for k in common]
        n = [r["n"] for r in x]
        shorts = [json.loads(l) for l in open(p) if '"kind": "end"' in l]
        print(f"  {os.path.basename(p)}: reply tokens median {med(n):.0f}; over 300: {sum(1 for v in n if v > 300)}; at the limit of {LIMIT}: {sum(1 for v in n if v >= LIMIT)}; "
              f"code not named: {sum(1 for r in x if not r['named'])}; the reply the soak got, word for word: {sum(1 for r in x if r['same'])}"
              + (f"; short requests alongside {shorts[-1]['shorts']}, errors {shorts[-1]['errors']}" if shorts else ""))
    for a in range(len(runs)):
        for b in range(a + 1, len(runs)):
            la = {k for k in common if runs[a][k]["n"] >= LIMIT}
            lb = {k for k in common if runs[b][k]["n"] >= LIMIT}
            eq = sum(1 for k in common if runs[a][k]["reply"] == runs[b][k]["reply"])
            print(f"  {os.path.basename(paths[a])} against {os.path.basename(paths[b])}: at the limit in both {len(la & lb)}, only in the first {len(la - lb)}, "
                  f"only in the second {len(lb - la)}; replies equal {eq} of {len(common)}")
    for lo, hi in ((0, 30000), (30000, 80000), (80000, 150000), (150000, 10 ** 9)):
        ks = [k for k in common if lo <= runs[0][k]["pt"] < hi]
        if ks:
            print(f"  prompts of {lo // 1000}-{'%dk' % (hi // 1000) if hi < 10 ** 9 else 'up'} tokens ({len(ks)}): at the limit "
                  + " / ".join(str(sum(1 for k in ks if run[k]["n"] >= LIMIT)) for run in runs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--states", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--lo", type=int, default=30000, help="prompt tokens (estimated from the saved conversation) from")
    ap.add_argument("--hi", type=int, default=150000, help="... to")
    ap.add_argument("--load", type=int, default=0, help="threads of short requests arriving meanwhile")
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import long_ctx as lc  # noqa: E402  (the side server; refuses production's port)
    import soak  # noqa: E402

    stop, count = threading.Event(), {"shorts": 0, "errors": 0}

    def shorts(seed):
        rng = random.Random(seed)
        while not stop.is_set():
            try:
                soak.ask_now(lc, a.model, [{"role": "system", "content": soak.SYSTEM}, {"role": "user", "content": rng.choice(soak.SHORTS)}],
                             rng.choice((60, 120, 200)), 1.0)
                count["shorts"] += 1
            except Exception:  # noqa: BLE001
                count["errors"] += 1
                time.sleep(2)
            time.sleep(rng.uniform(0.2, 1.0))

    threads = [threading.Thread(target=shorts, args=(f"replay-{i}",), daemon=True) for i in range(a.load)]
    for t in threads:
        t.start()
    asked = 0
    for path in a.states:
        for name, i, msgs, expect, was, est in turns(path, a.lo, a.hi):
            base = {"kind": "turn", "state": os.path.basename(os.path.dirname(os.path.abspath(path))), "conv": name, "index": i, "estimated": est}
            try:
                r = soak.ask_now(lc, a.model, msgs, LIMIT, 0.0)
            except Exception as exc:  # noqa: BLE001
                rec = dict(base, error=repr(exc)[:300])
            else:
                text, think = r.pop("text"), r.pop("think")
                reply = text or think
                rec = dict(base, named=expect in (text + think), same=was is not None and reply == was, was_tokens_about=None if was is None else len(was) // 4,
                           reply=reply, **r)
                asked += 1
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    stop.set()
    with open(a.out, "a") as f:
        f.write(json.dumps({"kind": "end", "asked": asked, "load": a.load, **count}) + "\n")
    rows = [json.loads(l) for l in open(a.out)]
    x = [r for r in rows if r.get("kind") == "turn" and "n" in r]
    print(f"recall turns asked again: {len(x)} ({sum(1 for r in rows if r.get('error'))} errors)" + (f", {a.load} threads of short requests alongside ({count['shorts']} requests, {count['errors']} errors)" if a.load else ", alone")
          + f": reply tokens median {med([r['n'] for r in x]):.0f}; at the limit of {LIMIT}: {sum(1 for r in x if r['n'] >= LIMIT)}; code not named: {sum(1 for r in x if not r['named'])}; "
          f"the reply the soak got, word for word: {sum(1 for r in x if r['same'])}")


if __name__ == "__main__":
    main()
