#!/usr/bin/env python3
"""Finalize the distillation prompt set: thinking effort per prompt and long-context prompts.

usage: finalize_prompts.py prompts.json prompts-final.json [--long-frac 0.08]

- effort: 60% the template default (0.9), 20% "low", 20% "none", by a hash of the prompt id (production
  requests mostly think; some do not).
- long context: excerpts (6-30k characters, ~2-9k tokens) of oMLX's bundled bench corpora (English,
  Japanese and Korean novels, Python and mixed code) with a question or instruction about them, in
  several languages; 15% of them held out. The prompt carries the file and offsets, gen_capture.py
  splices the text in.
"""
import argparse
import hashlib
import json
import os
import random

CORPORA = os.path.expanduser("~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/admin/bench_corpora")
ASKS = {
    "novel": ["Summarize the passage above in a few paragraphs.", "Who are the main characters above and what do they want?",
              "Continue the story above for a few paragraphs in the same style.", "What is the mood of the passage above? Quote two lines that show it.",
              "Résume le passage ci-dessus en français.", "Resume el pasaje anterior en español en cinco frases.",
              "上の文章を日本語で要約してください。", "위 글의 줄거리를 한국어로 요약해 주세요.", "用中文概括上面这段文字的主要情节。",
              "List the events above in order as a numbered timeline."],
    "code": ["Explain what the code above does, function by function.", "Find bugs or risky spots in the code above and suggest fixes.",
             "Write unit tests for the most important function above.", "Refactor the code above for readability and explain the changes.",
             "Summarize the module above as documentation for a new contributor.", "Erkläre den obigen Code auf Deutsch.",
             "上面的代码有哪些可以改进的地方？", "Add type hints and docstrings to the code above and show the result."],
}


def h(s, mod):
    return int(hashlib.sha1(s.encode()).hexdigest(), 16) % mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--long-frac", type=float, default=0.08)
    a = ap.parse_args()
    prompts = json.load(open(a.src))
    for p in prompts:
        r = h("effort:" + p["id"], 10)
        p["effort"] = 0.9 if r < 6 else ("low" if r < 8 else "none")
    rng = random.Random(1129)
    files = {"novel": ["novel_en.txt", "novel_ja.txt", "novel_ko.txt"], "code": ["code_python.txt", "code_mixed.txt"]}
    n_long = int(len(prompts) * a.long_frac)
    for i in range(n_long):
        kind = "code" if i % 2 else "novel"
        f = os.path.join(CORPORA, rng.choice(files[kind]))
        size = os.path.getsize(f)
        text_len = len(open(f, encoding="utf-8").read())
        L = rng.randint(6000, 30000)
        start = rng.randint(0, max(0, text_len - L))
        pid = f"long{i:03d}"
        prompts.append({"id": pid, "seed": f"long: {kind} {os.path.basename(f)}", "category": "longctx",
                        "language": "mixed", "split": "heldout" if h(pid, 100) < 15 else "train",
                        "prompt": rng.choice(ASKS[kind]), "context_file": f, "context_start": start,
                        "context_end": start + L, "effort": 0.9 if h("effort:" + pid, 10) < 6 else "low"})
    json.dump(prompts, open(a.dst, "w"), ensure_ascii=False, indent=0)
    import collections
    print(len(prompts), "prompts;", dict(collections.Counter(p["split"] for p in prompts)),
          dict(collections.Counter(p["category"] for p in prompts)), dict(collections.Counter(str(p["effort"]) for p in prompts)))


if __name__ == "__main__":
    main()
