#!/usr/bin/env python3
"""kvcore M5: a conversation that grows turn by turn on a side server (:8011), the case the prompt cache is for.

Each turn sends the whole conversation so far plus a new user message that carries a chunk of text (code corpus)
and a question; the reply (temperature 0) joins the conversation. Every turn after the first restores the previous
turn's prompt from the prompt cache and prefills only what is new. With --turns 20000,30000,60000 the first turn
is under kvpack's PACK_MIN (exact blocks on disk), the second crosses it, the third restores a mix of exact and
packed blocks. Last, the final turn is asked again: a restore at the end of a stored prompt; its reply (reasoning and
content) is compared with the first one's.

  python3 research/kvcore/turns.py MODEL --turns 20000,30000,60000 [--max-tokens 200]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trace_long as tl  # noqa: E402
lc = tl.lc


def ask(model, messages, max_tokens):
    body = json.dumps({"model": model, "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "none",
                       "stream": True, "stream_options": {"include_usage": True}, "messages": messages}).encode()
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    t0, times, text, think, usage = time.time(), [], [], [], {}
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
                text.append(delta.get("content") or "")
                think.append(delta.get("reasoning_content") or "")
    return "".join(text), "".join(think), usage, (times[0] - t0 if times else 0.0), times, time.time()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--turns", default="20000,30000,60000", help="tokens of text each user message adds")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--reply", default="short", help="short: two sentences; long: several hundred words (replies that run past a "
                    "prompt-cache block boundary, with --max-tokens 1500 or more)")
    ap.add_argument("--scripted", type=int, default=0, help="the assistant turns sent back are this many tokens of fixed text, not "
                    "the model's replies: every arm then sends the same prompts (the model still generates its reply)")
    ap.add_argument("--branches", action="store_true", help="after the conversation, three prompts that leave it at an older point: "
                    "the last user message edited, a new message after the middle turn, the first message cut at 60%%")
    ap.add_argument("--cut", type=float, default=0.6, help="where --branches cuts the first message (a fraction of it)")
    ap.add_argument("--recut", action="store_true", help="with --branches: after the cut, the same cut with another question and "
                    "the first message cut three quarters as far (does a second request under the same old point restore?), then the "
                    "conversation's last turn once more (its first blocks may have been rewritten by the cuts)")
    ap.add_argument("--start", type=int, default=1500000, help="where in the corpus the conversation's text starts (another start: "
                    "another conversation, nothing shared with an earlier run on the same server)")
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    ask(a.model, [{"role": "user", "content": "Say hello in five words."}], 16)
    messages, pos, last = [], a.start, None            # default: a part of the corpus the other steps do not start with
    turns = [int(x) for x in a.turns.split(",") if x]
    for i, want in enumerate(turns + [0]):
        again = i == len(turns)
        if not again:
            chunk = code[pos:pos + int(want * 3.1)]
            assert len(chunk) == int(want * 3.1), "the corpus is too short for this start and these turns"
            pos += len(chunk)
            ask_for = ("In two sentences, what does this part contain?" if a.reply == "short" else
                       "Describe in detail, function by function and at length (at least 800 words), what this part contains.")
            messages.append({"role": "user", "content": chunk + f"\n\nPart {i + 1} ends here. {ask_for}"})
        tr, t0 = tl.Trace(), time.time()
        try:
            text, think, usage, ttft, times, end = ask(a.model, messages[:-1] if again else messages, a.max_tokens)
            whole = think + "|" + text
        except Exception as exc:  # noqa: BLE001
            print(f"turn {i + 1}: {exc!r}", flush=True)
            break
        waited = tr.settle(end)
        tr.stop = True
        tr.t.join()
        n, pt = usage.get("completion_tokens") or 0, usage.get("prompt_tokens") or 0
        if not n:
            print(f"turn {i + 1}: no reply ({usage})", flush=True)
            break
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        digest = hashlib.sha1(whole.encode()).hexdigest()[:10]
        label = "again " if again else f"turn {i + 1}"
        note = ""
        if again:
            first = next((j for j, (x, y) in enumerate(zip(whole, last)) if x != y), min(len(whole), len(last)))
            note = f"; reply {'identical to' if whole == last else f'differs from (first at character {first} of {len(last)})'} the turn's own"
        print(f"{label}: {pt} prompt tokens" + (f" ({cached} from the cache)" if cached is not None else "") + f"; first token after {ttft:.1f} s; "
              f"{n} new tokens in {end - t0 - ttft:.1f} s; footprint peak {tr.peak(t0, end):.1f}, after the reply {tr.peak(end, end + waited):.1f}, "
              f"settled {lc.footprint():.1f} GB; reply {digest}{note}", flush=True)
        if not again:
            fixed = code[2000000 + i * 20000:2000000 + i * 20000 + int(a.scripted * 3.1)] if a.scripted else None
            messages.append({"role": "assistant", "content": fixed or text or think})
            last = whole
    if a.branches and len(messages) >= 4:
        new = {"role": "user", "content": "Leave that. In one sentence: which part so far had the most code?"}
        mid = max(2, (len(messages) // 4) * 2)
        first = messages[0]["content"]
        probes = [("the last message edited", messages[:-2] + [new]), (f"a new message after turn {mid // 2}", messages[:mid] + [new]),
                  (f"the first message cut at {a.cut:.0%}", [{"role": "user", "content": first[:int(len(first) * a.cut)] + "\n\nStop here. In one sentence: "
                                                     "what was the last function above?"}])]
        if a.recut:
            n = int(len(first) * a.cut)
            probes += [("the same cut, another question", [{"role": "user", "content": first[:n] + "\n\nStop here. In one sentence: "
                                                            "which language is the code above?"}]),
                       (f"the first message cut at {a.cut * 0.75:.0%}", [{"role": "user", "content": first[:int(n * 0.75)] + "\n\nStop here. "
                                                                          "In one sentence: what was the last function above?"}]),
                       ("the last turn once more, after the cuts", messages[:-1])]
        for name, msgs in probes:
            try:
                t0 = time.time()
                text, think, usage, ttft, times, end = ask(a.model, msgs, 32)
            except Exception as exc:  # noqa: BLE001
                print(f"branch ({name}): {exc!r}", flush=True)
                continue
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            pt = usage.get("prompt_tokens") or 0
            print(f"branch ({name}): {pt} prompt tokens ({cached} from the cache, {pt - (cached or 0)} prefilled); first token after {ttft:.1f} s",
                  flush=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
