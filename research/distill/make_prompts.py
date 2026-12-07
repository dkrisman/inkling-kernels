#!/usr/bin/env python3
"""Build the distillation prompt set: the target itself writes realistic user requests for a grid of
seeds (category x topic x language), on the SIDE server (port 8011 only; production is never driven).

usage: OMLX_URL=http://127.0.0.1:8011 make_prompts.py OUT.json [--per-seed 10] [--limit N]

Writes [{"id", "seed", "category", "language", "split", "prompt"}, ...]. Whole seeds are held out
(split "heldout", ~15%, chosen by a hash of the seed), so evaluation measures transfer to unseen
topics, not memorized prompts. The chat benchmark's own prompts are never used.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.request

LANGS = ["English"] * 6 + ["Spanish", "French", "German", "Portuguese", "Italian", "Russian", "Chinese",
                           "Japanese", "Korean", "Hindi", "Arabic", "Turkish", "Vietnamese", "Indonesian", "Polish", "Dutch"]
CODE_LANGS = ["Python", "JavaScript", "TypeScript", "Rust", "Go", "C", "C++", "Java", "Kotlin", "Swift", "C#",
              "SQL", "Bash", "Haskell", "Ruby", "PHP", "Lua", "Zig", "R", "Julia"]
CATEGORIES = {
    "code": ["writing a function or class", "fixing a bug in a snippet they paste", "explaining what some code does",
             "refactoring code for clarity", "writing unit tests", "designing a small program or CLI tool",
             "a data-processing script", "an algorithm or data-structure question", "a concurrency or performance problem",
             "a web backend or API endpoint", "a frontend component", "shell automation", "a database query or schema"],
    "prose": ["a short story", "a poem", "a persuasive essay", "a product description", "a cover letter",
              "a speech or toast", "a blog post", "a dialogue scene", "rewriting a paragraph in another tone",
              "a formal email", "song lyrics in a given style", "a children's story"],
    "explain": ["a physics or chemistry concept", "a biology or medicine topic", "a historical event", "an economics idea",
                "a math concept with an example", "how some technology works", "a philosophy question",
                "a legal or civic concept in plain words", "a geography or climate topic", "a psychology finding",
                "comparing two approaches or tools", "step-by-step how-to instructions"],
    "structured": ["output as JSON with a given schema", "a markdown table comparing options", "a YAML or TOML config",
                   "a bulleted plan or checklist", "extracting fields from a text they paste", "a CSV of generated data",
                   "a regular expression with explanation", "a mermaid or ASCII diagram"],
    "chat": ["everyday advice", "planning a trip", "cooking and recipes", "fitness and health habits", "career advice",
             "learning a language", "personal finance basics", "a casual opinion question", "brainstorming names or ideas",
             "a riddle or puzzle", "role-play as a character", "summarizing an argument they describe"],
    "math": ["a word problem to solve step by step", "a proof sketch", "a statistics question", "a probability puzzle",
             "algebra or calculus homework help", "estimating a quantity (Fermi problem)"],
}
WEIGHTS = {"code": 0.30, "prose": 0.15, "explain": 0.20, "structured": 0.10, "chat": 0.15, "math": 0.10}


def seeds(n, rng):
    out = []
    cats = list(WEIGHTS)
    for i in range(n):
        cat = rng.choices(cats, [WEIGHTS[c] for c in cats])[0]
        topic = rng.choice(CATEGORIES[cat])
        lang = rng.choice(LANGS)
        extra = f" in {rng.choice(CODE_LANGS)}" if cat == "code" else ""
        out.append({"category": cat, "language": lang, "seed": f"{cat}: {topic}{extra} (written in {lang})"})
    return out


def ask(base, key, text, max_tokens=3000):
    body = {"model": "mlx-community--Inkling-2-Mini-oQ4e-mtp", "messages": [{"role": "user", "content": text}],
            "temperature": 1.0, "top_p": 0.95, "max_tokens": max_tokens, "stream": False,
            "reasoning_effort": "none"}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        msg = json.load(r)["choices"][0]["message"]
    return msg.get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=220)
    ap.add_argument("--per-seed", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    base = os.environ.get("OMLX_URL", "")
    if not base.rstrip("/").endswith(":8011"):
        sys.exit("set OMLX_URL=http://127.0.0.1:8011 (side server only)")
    key = open(os.path.expanduser("~/.config/omlx/api-key")).readline().strip()   # never printed
    rng = random.Random(20261129)
    plan = seeds(a.seeds, rng)
    if a.limit:
        plan = plan[:a.limit]
    out, done = [], set()
    if os.path.exists(a.out):
        out = json.load(open(a.out))
        done = {p["seed"] for p in out}
    import concurrent.futures as cf
    import threading
    lock = threading.Lock()

    def one(i, s):
        instr = (f"Write {a.per_seed} different, realistic requests that a user might type to an AI assistant about "
                 f"{s['seed']}. Vary length, detail and phrasing; some short, some with pasted context or constraints. "
                 f"Each request must be self-contained and written entirely in {s['language']}. "
                 f"Output a JSON array of {a.per_seed} strings and nothing else.")
        try:
            text = ask(base, key, instr)
        except Exception as exc:  # noqa: BLE001
            print(f"{i}: request failed: {exc!r}", flush=True)
            return
        parts = []
        try:
            body = text[text.index("["):text.rindex("]") + 1]
            try:
                arr = json.loads(body, strict=False)          # tolerates raw newlines inside strings
            except Exception:  # noqa: BLE001
                arr = [json.loads('"' + m + '"', strict=False)   # string literals one by one
                       for m in re.findall(r'"((?:[^"\\]|\\.)*)"', body)]
            parts = [p.strip() for p in arr if isinstance(p, str)]
        except Exception:  # noqa: BLE001 (no usable array: log the raw reply, skip the seed)
            with open(a.out + ".failed.txt", "a") as fh:
                fh.write(f"=== {s['seed']}\n{text[:2000]}\n")
        parts = [p for p in parts if 15 <= len(p) <= 4000]
        split = "heldout" if int(hashlib.sha1(s["seed"].encode()).hexdigest(), 16) % 100 < 15 else "train"
        with lock:
            for j, p in enumerate(parts[:a.per_seed]):
                out.append({"id": f"s{i:03d}p{j}", "seed": s["seed"], "category": s["category"],
                            "language": s["language"], "split": split, "prompt": p})
            tmp = a.out + ".tmp"
            json.dump(out, open(tmp, "w"), ensure_ascii=False, indent=0)
            os.replace(tmp, a.out)
            print(f"{i + 1}/{len(plan)} {s['seed'][:70]}: {len(parts)} prompts (total {len(out)})", flush=True)

    todo = [(i, s) for i, s in enumerate(plan) if s["seed"] not in done]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        list(ex.map(lambda t: one(*t), todo))


if __name__ == "__main__":
    main()
