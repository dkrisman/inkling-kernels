#!/usr/bin/env python3
"""kvcore: soak test on a side server (:8011) with production's switches: long conversations that grow turn by turn
while short requests arrive, across server restarts and with a full prompt cache (soak.sh runs the phases).

Conversations (one thread each): a user message adds a chunk of corpus text with a planted line ("the vault code for
part N is WORD-1234") and asks either for the code of a part so far (temperature 0, checked against what was planted)
or for a long description (a reply that can run past a prompt-cache block boundary). Every fourth turn a probe that is
not kept: the prompt just answered sent again, or the last user message replaced by a question about an earlier part.
A conversation that reaches its cap starts over with new text. For every turn the tokens the server took from its
cache are compared with the previous turn's prompt (with INKLING_STORE_TAIL the whole previous prompt is reused).

Short stream: threads of short chat requests (temperature 1.0); every twelfth starts like conversation A's first
message (a short request on a prefix that a long request stored: INKLING_KV_SHORT).

Bursts (--bursts SECONDS, default off): every SECONDS, two to six requests started together, each with its own
150 to 700 tokens of text that nothing has seen (every other burst behind the system prompt, which is cached) and a
planted code to name: uncached prompts that wait together, the case packed prefill (packfill.py) is for.

A monitor samples the server's footprint (and the process's own peak, which the kernel keeps) and the cache folder
every 30 s. The conversations are saved to --state at the end of a phase, so the next phase (the server restarted in
between) carries on with them.

  python3 research/kvcore/soak.py MODEL --out DIR/soak.jsonl --state DIR/state.json --cache DIR/base/cache --phase 1 --minutes 20
  python3 research/kvcore/soak.py --report DIR/soak.jsonl
"""
import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

SYSTEM = ("You are a careful assistant working through long documents with the user. The documents arrive in parts. Some parts "
          "contain a vault note with a code; remember every code exactly. Answer briefly unless asked for detail.")
WORDS = "amber basalt cedar delta ember fjord garnet harbor indigo juniper kestrel lumen meadow nectar onyx prairie quartz raven".split()
SHORTS = ["Write a Python function that merges two sorted lists.", "Explain what a mutex is in three sentences.",
          "Give me a haiku about cold mornings.", "What is the difference between TCP and UDP?",
          "Write a SQL query that finds duplicate email addresses in a users table.", "Summarize how a hash map works.",
          "Suggest five names for a small bakery.", "Explain recursion to a ten-year-old.",
          "Write a shell one-liner that counts lines in all .py files below the current folder.",
          "What causes the seasons on Earth?", "Write a limerick about a debugger.", "List three uses of a binary heap."]
#        name, corpus, offset, start tokens, added per turn, cap, chars per token (first guess), pause between turns
CONVS = [("A", "code_mixed.txt", 0, 60000, (2000, 5000), 200000, 3.1, (1.0, 4.0)),
         ("B", "novel_en.txt", 0, 110000, (3000, 8000), 260000, 4.2, (1.0, 4.0)),
         ("C", "code_python.txt", 0, 12000, (2000, 4000), 80000, 3.1, (1.0, 4.0)),
         ("D", "code_python.txt", 900000, 800, (300, 1500), 30000, 3.1, (0.5, 2.0))]
SOLO = "Write a Python class implementing an LRU cache with get and put methods, with comments."
LOCK = threading.Lock()
RECORDS = []
GATE = threading.Event()        # cleared while a checkpoint measures the server alone
GATE.set()
INFLIGHT = [0]
RECALL_MAX = 700        # the model reasons in its reply (it lists the parts) before it names the code; 200 cut some replies off


def host():
    return {"load": round(os.getloadavg()[0], 1), "ffmpeg": subprocess.run(["pgrep", "-x", "ffmpeg"], capture_output=True).returncode == 0}


def record(out, **kw):
    kw["t"] = round(time.time(), 2)
    with LOCK:
        RECORDS.append(kw)
        with open(out, "a") as f:
            f.write(json.dumps(kw) + "\n")


def ask(lc, model, messages, max_tokens, temperature):
    GATE.wait()
    with LOCK:
        INFLIGHT[0] += 1
    try:
        return ask_now(lc, model, messages, max_tokens, temperature)
    finally:
        with LOCK:
            INFLIGHT[0] -= 1


def ask_now(lc, model, messages, max_tokens, temperature):
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": "none", "stream": True,
            "stream_options": {"include_usage": True}, "messages": messages}
    if temperature:
        body["top_p"] = 0.95
    req = urllib.request.Request(lc.URL + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {lc.cb.KEY}"})
    t0, first, text, think, usage = time.time(), None, [], [], {}
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                if d.get("error"):
                    raise RuntimeError(f"stream error: {str(d['error'])[:200]}")
                usage = d.get("usage") or usage
                ch = d.get("choices") or []
                delta = ch[0].get("delta", {}) if ch else {}
                if delta.get("content") or delta.get("reasoning_content"):
                    first = first or time.time()
                    text.append(delta.get("content") or "")
                    think.append(delta.get("reasoning_content") or "")
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:200].decode('utf-8', 'ignore')}") from None
    end = time.time()
    pt, n = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    if not n or first is None:
        raise RuntimeError(f"no reply (usage {usage})")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {"text": "".join(text), "think": "".join(think), "pt": pt, "cached": cached, "n": n, "ttft": round(first - t0, 3),
            "secs": round(end - first, 3), "tps": round((n - 1) / (end - first), 1) if end > first and n > 1 else 0.0}


class Conv:
    def __init__(self, cfg, scale, lc, state=None):
        self.name, corpus, self.base, start, self.add, cap, ratio, self.pause = cfg
        self.start, self.cap = int(start * scale), int(cap * scale)
        self.text = open(os.path.join(lc.CORPORA, corpus), errors="ignore").read()
        self.s = state or {"gen": 1, "messages": [], "codes": [], "prev_pt": None, "pos": self.base, "ratio": ratio, "turn": 0,
                           "chars": 0}
        self.rng = random.Random(f"{self.name}-{self.s['gen']}-{self.s['turn']}-{time.time()}")
        self.restarted = bool(state and state["messages"])     # the first turn of this phase restores from the SSD cache
        self.after_probe = False

    def take(self, tokens):
        n = max(200, int(tokens * self.s["ratio"]))
        if self.s["pos"] + n > len(self.text):
            self.s["pos"] = self.base
        chunk = self.text[self.s["pos"]:self.s["pos"] + n]
        self.s["pos"] += n
        return chunk

    def new_message(self):
        s = self.s
        first = not s["messages"]
        k = len(s["codes"]) + 1
        chunk = self.take(self.start if first else self.rng.randint(*self.add))
        code = f"{self.rng.choice(WORDS).upper()}-{self.rng.randint(1000, 9999)}"
        cut = chunk.find("\n", len(chunk) // 2)
        cut = cut if cut > 0 else len(chunk) // 2
        chunk = chunk[:cut] + f"\n[Vault note: the vault code for part {k} is {code}.]\n" + chunk[cut:]
        s["codes"].append(code)
        if first or self.rng.random() < 0.55:
            want = self.rng.randint(1, k)
            q, expect, mt, kind = f"What is the vault code for part {want}? Reply with the code only.", s["codes"][want - 1], RECALL_MAX, "recall"
        else:
            q, expect, mt, kind = f"Describe in detail and at length (at least 500 words) what part {k} contains.", None, 900, "long"
        head = f"Conversation {self.name}-{s['gen']}.\n\n" if first else ""
        if first:
            s["messages"].append({"role": "system", "content": SYSTEM})
        s["messages"].append({"role": "user", "content": f"{head}{chunk}\n\nPart {k} ends here. {q}"})
        s["chars"] += len(chunk)
        return kind, expect, mt

    def run(self, lc, model, out, phase, deadline):
        s, errors = self.s, 0
        while time.time() < deadline and errors < 5:
            kind, expect, mt = self.new_message()
            base = {"phase": phase, "conv": self.name, "gen": s["gen"], "turn": s["turn"] + 1, "prev_pt": s["prev_pt"],
                    "restarted": self.restarted, "after_probe": self.after_probe}
            try:
                r = ask(lc, model, s["messages"], mt, 0.0)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                s["messages"].pop()
                s["codes"].pop()
                if len(s["messages"]) == 1:
                    s["messages"].pop()
                record(out, kind="turn", ask=kind, error=repr(exc)[:300], **base)
                time.sleep(5)
                continue
            errors, self.restarted, self.after_probe = 0, False, False
            reply = r.pop("text"), r.pop("think")
            ok = None if expect is None else expect in (reply[0] + reply[1])
            record(out, kind="turn", ask=kind, recall=ok, said=None if ok is not False else (reply[0] or reply[1])[-200:], expect=expect, **base, **r)
            s["messages"].append({"role": "assistant", "content": reply[0] or reply[1]})
            s["turn"] += 1
            s["prev_pt"] = r["pt"]
            s["ratio"] = max(2.0, min(6.0, s["chars"] / max(1, r["pt"] - 150)))
            if s["turn"] % 4 == 0 and len(s["codes"]) >= 2 and time.time() < deadline:
                self.probe(lc, model, out, phase, (s["turn"] // 4) % 2)
            if r["pt"] + self.add[1] + 1200 > self.cap:
                s.update(gen=s["gen"] + 1, messages=[], codes=[], prev_pt=None, chars=0)
            time.sleep(self.rng.uniform(*self.pause))

    def probe(self, lc, model, out, phase, which):
        s = self.s
        base = {"phase": phase, "conv": self.name, "gen": s["gen"], "turn": s["turn"], "prev_pt": s["prev_pt"]}
        if which:
            kind, msgs, expect = "probe-repeat", s["messages"][:-1], None
        else:
            want = self.rng.randint(1, len(s["codes"]) - 1)
            kind, expect = "probe-edit", s["codes"][want - 1]
            msgs = s["messages"][:-2] + [{"role": "user", "content": f"Leave the last part aside. What is the vault code for part {want}? "
                                          "Reply with the code only."}]
        try:
            r = ask(lc, model, msgs, RECALL_MAX, 0.0)
        except Exception as exc:  # noqa: BLE001
            record(out, kind=kind, error=repr(exc)[:300], **base)
            return
        reply = r.pop("text") + r.pop("think")
        ok = None if expect is None else expect in reply
        record(out, kind=kind, recall=ok, said=None if ok is not False else reply[-200:], expect=expect, **base, **r)
        self.after_probe = True


def shorts(lc, model, out, phase, deadline, convs, seed):
    rng, i, errors = random.Random(seed), 0, 0
    while time.time() < deadline and errors < 8:
        i += 1
        a = convs[0].s["messages"]
        if i % 12 == 0 and len(a) >= 2:
            first = a[1]["content"]
            kind, temp, mt = "short-prefix", 0.0, 32
            msgs = [a[0], {"role": "user", "content": first[:min(int(6000 * 3.1), len(first) // 2)] + "\n\nStop here. In one sentence: "
                           "what was the last thing above about?"}]
        else:
            kind, temp, mt = "short", 1.0, 200
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": rng.choice(SHORTS)}]
        try:
            r = ask(lc, model, msgs, mt, temp)
            errors = 0
            r.pop("text"), r.pop("think")
            record(out, kind=kind, phase=phase, **r)
        except Exception as exc:  # noqa: BLE001
            errors += 1
            record(out, kind=kind, phase=phase, error=repr(exc)[:300])
            time.sleep(5)
        time.sleep(rng.uniform(1.0, 3.0))


def bursts(lc, model, out, phase, deadline, every, seed):
    rng, n = random.Random(seed), 0
    text = "".join(open(os.path.join(lc.CORPORA, f), errors="ignore").read() for f in ("code_mixed.txt", "code_python.txt"))
    pos = phase * 700000 % (len(text) - 4000)                       # a phase starts at its own place; every note's first line is its own
    while time.time() + every < deadline:
        time.sleep(every)
        n += 1
        size, done = rng.randint(2, 6), []

        def one(i, msgs, code):
            try:
                r = ask(lc, model, msgs, 200, 0.0)                  # the model quotes the note before it names the code
                said = r.pop("text") + r.pop("think")
                record(out, kind="burst", phase=phase, burst=n, size=size, recall=code in said, said=said[-80:], **r)
            except Exception as exc:  # noqa: BLE001
                record(out, kind="burst", phase=phase, burst=n, size=size, error=repr(exc)[:300])

        for i in range(size):
            chars = int(rng.randint(150, 700) * 3.1)
            body, code = text[pos:pos + chars], f"{rng.choice(WORDS).upper()}-{rng.randint(1000, 9999)}"
            pos = (pos + chars) % (len(text) - 4000)
            cut = body.rfind("\n", 0, len(body) // 2) + 1
            body = f"Note {seed}-{n}-{i}.\n" + body[:cut] + f"# the vault code for this note is {code}\n" + body[cut:]
            msgs = [{"role": "user", "content": body + "\n\nWhat is the vault code in the note above? Answer with the code only."}]
            if n % 2 == 0:
                msgs.insert(0, {"role": "system", "content": SYSTEM})
            done.append(threading.Thread(target=one, args=(i, msgs, code)))
        for t in done:
            t.start()
        for t in done:
            t.join()


def folder(cache):
    total = side = files = 0
    for root, _dirs, names in os.walk(cache):
        for nm in names:
            try:
                size = os.path.getsize(os.path.join(root, nm))
            except OSError:
                continue
            total += size
            if "_gdn_sidecars" in root and nm.endswith(".safetensors"):
                side, files = side + size, files + 1
    return round(total / 2**30, 2), round(side / 2**30, 2), files


def monitor(lc, out, phase, cache, stop):
    while True:
        total, side, files = folder(cache) if cache else (0, 0, 0)
        record(out, kind="sample", phase=phase, footprint=round(lc.footprint(), 2), peak=round(lc.footprint(peak=True), 2), folder_gb=total, snap_gb=side, snaps=files, **host())
        if stop.wait(30):
            break


def checkpoint(lc, model, out, phase):
    """The server alone: every thread waits, the footprint settles, one fixed request (temperature 0) is timed."""
    GATE.clear()
    try:
        quiet, t0 = 0, time.time()
        while quiet < 3 and time.time() - t0 < 900:
            time.sleep(1.0)
            quiet = quiet + 1 if INFLIGHT[0] == 0 else 0
        time.sleep(10)                                # stores after the last reply
        fp = round(lc.footprint(), 2)
        try:
            r = ask_now(lc, model, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": SOLO}], 300, 0.0)
            r.pop("text"), r.pop("think")
            record(out, kind="checkpoint", phase=phase, footprint=fp, **host(), **r)
        except Exception as exc:  # noqa: BLE001
            record(out, kind="checkpoint", phase=phase, footprint=fp, error=repr(exc)[:300])
    finally:
        GATE.set()


def checkpoints(lc, model, out, phase, deadline, stop, every=300.0):
    while not stop.wait(every):
        if time.time() < deadline - 45:
            checkpoint(lc, model, out, phase)


def med(xs):
    return statistics.median(xs) if xs else 0.0


def report(rows, phases=None):
    for ph in phases or sorted({r["phase"] for r in rows}):
        rs = [r for r in rows if r["phase"] == ph]
        if not rs:
            continue
        span = (max(r["t"] for r in rs) - min(r["t"] for r in rs)) / 60
        errs = [r for r in rs if r.get("error")]
        print(f"phase {ph}: {span:.1f} min, {len([r for r in rs if r['kind'] != 'sample'])} requests, {len(errs)} failed")
        for r in errs[:5]:
            print(f"    failed {r['kind']} {r.get('conv', '')}: {r['error'][:200]}")
        good = [r for r in rs if not r.get("error")]
        turns = [r for r in good if r["kind"] == "turn"]
        for name in sorted({r["conv"] for r in turns}):
            c = [r for r in turns if r["conv"] == name]
            gens = sorted({r["gen"] for r in c})
            print(f"  conversation {name}: {len(c)} turns, {min(r['pt'] for r in c)} to {max(r['pt'] for r in c)} prompt tokens"
                  + (f", {len(gens)} conversations (started over {len(gens) - 1} times)" if len(gens) > 1 else ""))
        asked = [r for r in good if r.get("recall") is not None]
        miss = [r for r in asked if not r["recall"]]
        cut = [r for r in miss if r["n"] >= (700 if r.get("expect") else 200)]
        print(f"  planted codes recalled: {len(asked) - len(miss)} of {len(asked)}" + (f" ({len(cut)} of the {len(miss)} others ran into the reply limit before naming a code)" if miss else ""))
        for r in miss[:8]:
            where = f"{r['conv']}-{r['gen']} turn {r['turn']}" if "conv" in r else f"burst {r.get('burst')} of {r.get('size')}"
            print(f"    wrong: {r['kind']} {where} at {r['pt']} tokens ({r['cached']} cached): said {r['said'][-80:]!r}")
        for label, sel in (("turns", lambda r: not r["restarted"] and not r["after_probe"]), ("turns after a probe", lambda r: r["after_probe"] and not r["restarted"]),
                           ("first turns after the restart", lambda r: r["restarted"])):
            m = [(r["prev_pt"] - r["cached"], r) for r in turns if r["prev_pt"] and sel(r)]
            if m:
                big = [x for x in m if x[0] > 64]
                print(f"  {label}: {len(m)}; previous prompt not taken from the cache: median {med([x[0] for x in m]):.0f} tokens, most {max(x[0] for x in m)}; "
                      f"more than 64 tokens short {len(big)} times" + ("".join(f"\n    short by {x[0]}: {x[1]['conv']}-{x[1]['gen']} turn {x[1]['turn']}, {x[1]['pt']} prompt tokens, {x[1]['cached']} cached"
                                                                               for x in sorted(big, key=lambda x: -x[0])[:6])))
        for kind, label in (("probe-repeat", "the same prompt again"), ("probe-edit", "last message replaced"), ("short-prefix", "short request on a long one's prefix")):
            p = [r for r in good if r["kind"] == kind]
            if p:
                pre = [r["pt"] - r["cached"] for r in p]
                print(f"  {label}: {len(p)}; prefilled median {med(pre):.0f}, most {max(pre)} tokens; first token median {med([r['ttft'] for r in p]):.2f} s, "
                      f"slowest {max(r['ttft'] for r in p):.2f} s")
        for lo, hi in ((0, 32768), (32768, 100000), (100000, 200000), (200000, 10**9)):
            b = [r for r in turns if lo <= r["pt"] < hi and r["prev_pt"]]
            if b:
                rate = [(r["pt"] - r["cached"]) / r["ttft"] for r in b if r["ttft"] > 0]
                lg = [r["tps"] for r in b if r["ask"] == "long" and r["n"] > 100]
                print(f"  turns at {lo // 1000}-{'%dk' % (hi // 1000) if hi < 10**9 else 'up'} tokens: {len(b)}; first token median {med([r['ttft'] for r in b]):.2f} s, "
                      f"slowest {max(r['ttft'] for r in b):.2f} s ({med(rate):.0f} new tokens per s to the first token)"
                      + (f"; long replies {med(lg):.0f} tok/s median ({len(lg)})" if lg else ""))
        bu = [r for r in good if r["kind"] == "burst"]
        if bu:
            pre = [r["pt"] - r["cached"] for r in bu]
            last = {}
            for r in bu:
                last[r["burst"]] = max(last.get(r["burst"], 0.0), r["ttft"])
            print(f"  bursts of uncached prompts: {len(last)} bursts, {len(bu)} requests; codes named {sum(1 for r in bu if r['recall'])} of {len(bu)}; "
                  f"prefilled median {med(pre):.0f}, most {max(pre)} tokens; first token median {med([r['ttft'] for r in bu]):.2f} s, "
                  f"slowest of a burst median {med(list(last.values())):.2f} s, slowest {max(r['ttft'] for r in bu):.2f} s")
            for r in [r for r in bu if not r["recall"]][:6]:
                print(f"    not named: burst {r['burst']} of {r['size']} at {r['pt']} tokens ({r['cached']} cached): said {r['said']!r}")
        sh = [r for r in good if r["kind"] == "short"]
        if sh:
            tps = sorted(r["tps"] for r in sh)
            print(f"  short requests: {len(sh)}; {med(tps):.0f} tok/s median, slowest tenth under {tps[len(tps) // 10]:.0f}; first token median "
                  f"{med([r['ttft'] for r in sh]):.2f} s, slowest {max(r['ttft'] for r in sh):.2f} s")
        cp = [r for r in good if r["kind"] == "checkpoint"]
        if cp:
            print("  the server alone (start, every 5 min, end): footprint GB " + " ".join(str(r["footprint"]) for r in cp) + "; fixed request tok/s "
                  + " ".join(f"{r['tps']:.0f}" + ("*" if r["ffmpeg"] or r["load"] > 6 else "") for r in cp) + "; its first token s "
                  + " ".join(f"{r['ttft']:.2f}" for r in cp) + ("  (* another job was running)" if any(r["ffmpeg"] or r["load"] > 6 for r in cp) else ""))
        sm = [r for r in rs if r["kind"] == "sample"]
        if sm:
            busy = [r for r in sm if r.get("ffmpeg") or r.get("load", 0) > 6]
            if busy:
                print(f"  another job ran on the machine during {len(busy)} of {len(sm)} samples (load up to {max(r.get('load', 0) for r in sm)}): speeds here do not count")
            every = sm[::max(1, len(sm) // 6)]
            print(f"  footprint GB: start {sm[0]['footprint']}, most {max(r['footprint'] for r in sm)}, end {sm[-1]['footprint']}; over time "
                  + " ".join(str(r["footprint"]) for r in every)
                  + (f"; the process's own peak {max(r.get('peak', 0) for r in sm)} (the samples are 30 s apart and miss a peak of a few seconds, E155)"
                     if any(r.get("peak") for r in sm) else ""))
            print(f"  cache folder GB: start {sm[0]['folder_gb']}, most {max(r['folder_gb'] for r in sm)}, end {sm[-1]['folder_gb']}; snapshots "
                  f"{sm[0]['snaps']} -> {sm[-1]['snaps']} files ({sm[0]['snap_gb']} -> {sm[-1]['snap_gb']} GB, most {max(r['snap_gb'] for r in sm)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--state")
    ap.add_argument("--cache", help="the side server's prompt-cache folder (sampled for its size)")
    ap.add_argument("--phase", type=int, default=1)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--scale", type=float, default=1.0, help="conversation sizes times this (a smoke run: 0.2)")
    ap.add_argument("--shorts", type=int, default=3, help="threads of short requests")
    ap.add_argument("--bursts", type=float, default=0, help="every this many seconds a burst of 2-6 uncached prompts of 150-700 tokens (0: none)")
    ap.add_argument("--report", help="print the summary of a finished run's soak.jsonl")
    a = ap.parse_args()
    if a.report:
        report([json.loads(x) for x in open(a.report)])
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import long_ctx as lc  # asserts the side URL; reads the API key file, never printed
    saved = json.load(open(a.state)) if a.state and os.path.exists(a.state) else {}
    convs = [Conv(cfg, a.scale, lc, saved.get(cfg[0])) for cfg in CONVS]
    ask(lc, a.model, [{"role": "user", "content": "Say hello in five words."}], 16, 0.0)
    checkpoint(lc, a.model, a.out, a.phase)
    checkpoint(lc, a.model, a.out, a.phase)             # the second one is the reference: the first compiles kernels
    deadline, stop = time.time() + a.minutes * 60, threading.Event()
    mon = threading.Thread(target=monitor, args=(lc, a.out, a.phase, a.cache, stop))
    mon.start()
    cps = threading.Thread(target=checkpoints, args=(lc, a.model, a.out, a.phase, deadline, stop))
    cps.start()
    threads = [threading.Thread(target=c.run, args=(lc, a.model, a.out, a.phase, deadline)) for c in convs]
    threads += [threading.Thread(target=shorts, args=(lc, a.model, a.out, a.phase, deadline, convs, f"s{a.phase}-{i}")) for i in range(a.shorts)]
    if a.bursts > 0:
        threads.append(threading.Thread(target=bursts, args=(lc, a.model, a.out, a.phase, deadline, a.bursts, f"b{a.phase}")))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop.set()
    cps.join()
    mon.join()
    checkpoint(lc, a.model, a.out, a.phase)             # waits for the last stores
    total, side, files = folder(a.cache) if a.cache else (0, 0, 0)
    record(a.out, kind="sample", phase=a.phase, footprint=round(lc.footprint(), 2), peak=round(lc.footprint(peak=True), 2), folder_gb=total, snap_gb=side, snaps=files, **host())
    if a.state:
        json.dump({c.name: c.s for c in convs}, open(a.state, "w"))
    report(RECORDS, [a.phase])


if __name__ == "__main__":
    main()
