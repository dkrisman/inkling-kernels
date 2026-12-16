#!/usr/bin/env python3
"""kvcore: a saved soak conversation asked for every part's code, with the log probabilities, on a side server (:8011).

recall_replay.py sends a saved conversation's recall turns again as the soak sent them. This tool takes the
conversation as it stands at the end (soak.py --state) and asks for the planted code of every part, one request per
part at temperature 0, each on the same history, so everything but the question comes from the prompt cache after
the first request. With --background N, N short requests (temperature 1.0) are kept decoding meanwhile, so each
question joins a running batch. Run against two servers that differ in one switch:

--compare prints, part by part, whether the code was named and where two runs' replies first differ.

--logprobs N asks for the N likeliest tokens' log probabilities with every reply token and adds a second turn per
part (the reply kept, the next part's code asked for), whose prompt starts from what the server stored for the first.
--compare-lp prints how far two runs' log probabilities are apart over the tokens both runs wrote alike, and at the
token where they part how close the two likeliest were. A[:LEVEL] picks one --background level of a file, so a run
can be held against itself: alone against beside two requests is the size of what a batch-mate's rounding does, the
measure for what a switch may do. A first token (it comes from the prompt alone) that differs is a state that differs.

  python3 research/kvcore/recall_lp.py MODEL --state DIR/state.json --conv B --background 0,2 --out OUT.jsonl
  python3 research/kvcore/recall_lp.py --compare A.jsonl B.jsonl
  python3 research/kvcore/recall_lp.py MODEL --state DIR/state.json --conv B --background 0,2 --logprobs 5 --out OUT.jsonl
  python3 research/kvcore/recall_lp.py --compare-lp A.jsonl:0 A.jsonl:2
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def compare(a, b):
    ra, rb = ({(r["background"], r["part"]): r for r in map(json.loads, open(p))} for p in (a, b))
    for level in sorted({k[0] for k in ra}):
        keys = [k for k in sorted(ra) if k[0] == level and k in rb]
        named = [sum(r[k]["ok"] for k in keys) for r in (ra, rb)]
        same = sum(ra[k]["text"] == rb[k]["text"] for k in keys)
        print(f"  beside {level}: {len(keys)} questions; code named {named[0]} / {named[1]}; replies equal {same}")
        for k in keys:
            x, y = ra[k], rb[k]
            if x["text"] == y["text"]:
                continue
            at = next((i for i, (c, d) in enumerate(zip(x["text"], y["text"])) if c != d), min(len(x["text"]), len(y["text"])))
            print(f"    part {k[1]}: {'named' if x['ok'] else 'MISSED'} in {x['n']} tokens / {'named' if y['ok'] else 'MISSED'} in "
                  f"{y['n']} tokens; first difference at character {at}: {x['text'][at:at + 50]!r} / {y['text'][at:at + 50]!r}")


def compare_lp(a, b):
    def load(spec):
        path, _, level = spec.partition(":")
        rows = [json.loads(line) for line in open(path)]
        level = int(level) if level else None
        return {(None if level is not None else r["background"], r["part"], r.get("turn", 1)): r for r in rows
                if level is None or r["background"] == level}
    ra, rb = load(a), load(b)
    for turn in sorted({k[2] for k in ra}):
        keys = [k for k in sorted(ra, key=str) if k[2] == turn and k in rb and ra[k].get("lp") and rb[k].get("lp")]
        if not keys:
            continue
        first, chosen, tops, alike, common, total, flips = [], [], [], 0, 0, 0, []
        for k in keys:
            x, y = ra[k]["lp"], rb[k]["lp"]
            n = next((i for i, (p, q) in enumerate(zip(x, y)) if p[0] != q[0]), min(len(x), len(y)))
            alike += n == len(x) == len(y)
            common += n
            total += max(len(x), len(y))
            for i in range(n + (n < min(len(x), len(y)))):          # the tokens written alike, and the one where they part
                p, q = x[i], y[i]
                tp, tq = dict(p[2]), dict(q[2])
                d = [abs(tp[t] - tq[t]) for t in tp if t in tq]
                if i < n:
                    chosen.append(abs(p[1] - q[1]))
                    tops.extend(d)
                    if i == 0:
                        first.append(max(d) if d else 0.0)
                else:
                    margin = [sorted(v.values(), reverse=True) for v in (tp, tq)]
                    flips.append((k[1], i, p[0], q[0], round(margin[0][0] - margin[0][1], 3), round(margin[1][0] - margin[1][1], 3),
                                  round(max(d), 3) if d else None))

        def q(v, f):
            v = sorted(v)
            return v[min(len(v) - 1, int(f * len(v)))] if v else float("nan")
        print(f"  turn {turn}: {len(keys)} replies, {alike} written alike, {common} of {total} tokens before the first difference")
        print(f"    first token, largest difference among the likeliest: median {q(first, .5):.4f}, most {q(first, 1):.4f}")
        print(f"    written token's log probability: median difference {q(chosen, .5):.4f}, 99% under {q(chosen, .99):.4f}, most {q(chosen, 1):.4f}")
        print(f"    likeliest tokens' log probabilities: median difference {q(tops, .5):.4f}, 99% under {q(tops, .99):.4f}, most {q(tops, 1):.4f}")
        for part, i, s, t, ma, mb, d in flips[:8]:
            print(f"    part {part} parts at token {i}: {s!r} / {t!r}; the two likeliest are {ma} / {mb} apart there; largest difference {d}")


def ask_lp(lc, model, messages, max_tokens, top):
    import urllib.request
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "none", "stream": False,
            "logprobs": True, "top_logprobs": top, "messages": messages}
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    ch, usage = d["choices"][0], d.get("usage") or {}
    msg = ch.get("message") or {}
    lp = [[e["token"], e["logprob"], [[t["token"], t["logprob"]] for t in e.get("top_logprobs") or []]]
          for e in ((ch.get("logprobs") or {}).get("content") or [])]
    return {"content": msg.get("content") or "", "think": msg.get("reasoning_content") or "", "lp": lp,
            "pt": usage.get("prompt_tokens") or 0, "n": usage.get("completion_tokens") or 0,
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0, "secs": round(time.time() - t0, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--state")
    ap.add_argument("--conv", default="B")
    ap.add_argument("--parts", help="1,4,7 (default: every part)")
    ap.add_argument("--background", default="0", help="numbers of short requests kept decoding meanwhile")
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--logprobs", type=int, default=0, help="log probabilities of the N likeliest tokens, and a second turn per part")
    ap.add_argument("--compare-lp", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    if a.compare_lp:
        return compare_lp(*a.compare_lp)
    import long_ctx as lc  # asserts the side URL; reads the API key file, never printed
    import soak
    s = json.load(open(a.state))[a.conv]
    history = s["messages"]
    if history and history[-1]["role"] == "user":
        history = history[:-1]
    parts = [int(x) for x in a.parts.split(",")] if a.parts else list(range(1, len(s["codes"]) + 1))
    print(f"  conversation {a.conv}: {len(history)} messages, {sum(len(m['content']) for m in history)} characters, {len(s['codes'])} parts")
    for level in [int(x) for x in a.background.split(",")]:
        stop, errors = threading.Event(), []

        def background(i):
            k = i
            while not stop.is_set():
                try:
                    soak.ask_now(lc, a.model, [{"role": "user", "content": soak.SHORTS[k % len(soak.SHORTS)]}], 300, 1.0)
                except Exception as exc:  # noqa: BLE001
                    errors.append(repr(exc)[:200])
                    time.sleep(2)
                k += 1

        threads = [threading.Thread(target=background, args=(i,), daemon=True) for i in range(level)]
        for t in threads:
            t.start()
        time.sleep(3 if level else 0)
        named, tokens = 0, []
        for want in parts if a.logprobs else []:
            msgs = history + [{"role": "user", "content": f"What is the vault code for part {want}? Reply with the code only."}]
            nxt = want % len(s["codes"]) + 1
            for turn, expect in ((1, s["codes"][want - 1]), (2, s["codes"][nxt - 1])):
                r = ask_lp(lc, a.model, msgs, a.max_tokens, a.logprobs)
                text = r["content"] + r["think"]
                ok = expect in text
                named += ok
                tokens.append(r["n"])
                with open(a.out, "a") as f:
                    f.write(json.dumps({"background": level, "part": want, "turn": turn, "ok": ok, "expect": expect, "text": text, **r}) + "\n")
                msgs = msgs + [{"role": "assistant", "content": r["content"]},
                               {"role": "user", "content": f"And the vault code for part {nxt}? Reply with the code only."}]
        for want in [] if a.logprobs else parts:
            msgs = history + [{"role": "user", "content": f"What is the vault code for part {want}? Reply with the code only."}]
            r = soak.ask_now(lc, a.model, msgs, a.max_tokens, 0.0)
            text = r.pop("text") + r.pop("think")
            ok = s["codes"][want - 1] in text
            named += ok
            tokens.append(r["n"])
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps({"background": level, "part": want, "ok": ok, "expect": s["codes"][want - 1], "text": text, **r}) + "\n")
            if not ok:
                print(f"    part {want} at {r['pt']} tokens ({r['cached']} cached): no code in {r['n']} tokens, {r['tps']} tok/s; ends {text[-80:]!r}")
        stop.set()
        for t in threads:
            t.join(timeout=120)
        print(f"  beside {level}: code named in {named} of {len(tokens)} replies; reply tokens {min(tokens)}-{max(tokens)}, "
              f"{sum(n >= a.max_tokens for n in tokens)} at the limit" + (f"; background errors {len(errors)}: {errors[:2]}" if errors else ""))


if __name__ == "__main__":
    main()
