#!/usr/bin/env python3
"""Prompt-cache cases the open oMLX pull requests on shared tails are about, on a side server (:8011).

Part 1 (--doc N): one document of about N tokens (code corpus, ends at a paragraph break) and three different
questions about it, one after the other, each a new conversation. The first is cold; the second and third share
the document with a stored prompt and differ only in the question. Reported per request: prompt tokens, tokens
from the cache, tokens prefilled, time to the first token, and a digest of the reply (temperature 0), so arms can
be compared on what the later questions cost and on whether the cold reply is the same text.

Part 2 (--repeat K): one prompt whose end sits --past tokens after a prompt-cache block boundary (2,048-token
blocks; the length is fitted with one throw-away prompt of other text), asked K times with a reply long enough
to cross the next boundary. Reported per request as above: what a repeat of the same prompt restores.

  python3 research/upstream-prs/doc_questions.py MODEL [--doc 60000] [--repeat 4] [--rep-blocks 8] [--past 1400]
"""
import argparse
import hashlib
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kvcore"))
import turns  # noqa: E402
lc = turns.lc

QUESTIONS = ["In two sentences: what is the first function in the text above for?",
             "In two sentences: which programming languages appear in the text above?",
             "In two sentences: what does the last function in the text above do?"]


def run(model, label, content, max_tokens):
    t0 = time.time()
    try:
        text, think, usage, ttft, times, end = turns.ask(model, [{"role": "user", "content": content}], max_tokens)
    except Exception as exc:  # noqa: BLE001
        print(f"{label}: {exc!r}", flush=True)
        return 0
    pt, n = usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    digest = hashlib.sha1((think + "|" + text).encode()).hexdigest()[:10]
    print(f"{label}: {pt} prompt tokens, {cached} from the cache, {pt - cached} prefilled; first token after {ttft:.2f} s; "
          f"{n} new tokens in {end - t0 - ttft:.1f} s; reply {digest}", flush=True)
    time.sleep(6)       # the store after a reply
    return pt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--doc", type=int, default=60000)
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--rep-blocks", type=int, default=8)
    ap.add_argument("--past", type=int, default=1400)
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    turns.ask(a.model, [{"role": "user", "content": "Say hello in five words."}], 16)
    if a.doc:
        doc = code[2600000:2600000 + int(a.doc * 3.1)]
        doc = doc[:doc.rfind("\n\n")]
        for i, q in enumerate(QUESTIONS):
            run(a.model, f"document, question {i + 1}" + (" (cold)" if i == 0 else ""), doc + "\n\n" + q, 120)
    if a.repeat:
        want = a.rep_blocks * 2048 + a.past
        ask_for = "\n\nDescribe in detail, function by function and at length (at least 800 words), what the text above contains."
        probe = code[2200000:2200000 + int(want * 3.1)]
        pt = run(a.model, "fit (other text, not counted)", probe + ask_for, 8)
        if not pt:
            return
        # The length is fitted on the other text's characters per token: asking a prefix of the text itself would store it.
        text = code[2850000:2850000 + int((want - 40) * len(probe) / (pt - 40))]
        assert len(probe) == int(want * 3.1) and len(text) > want, "the corpus is too short for this size"
        for i in range(a.repeat):
            pt = run(a.model, f"repeat {i + 1}" + (" (cold)" if i == 0 else ""), text + ask_for, 900)
        print(f"repeat: the prompt ends {pt % 2048} tokens after a block boundary (wanted {a.past})", flush=True)


if __name__ == "__main__":
    main()
