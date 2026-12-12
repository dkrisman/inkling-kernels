#!/usr/bin/env python3
"""kvcore: does a short request read quantized rows that a long request stored? Side server (:8011).

Blocks first stored by a request of PACK_MIN tokens or more hold records. A later short request that shares their
prefix would restore those rows decoded, i.e. quantized, although a short request is otherwise exact. This sends,
at temperature 0 and in this order (text: oMLX's code corpus; every prompt is a prefix of the text plus a question):

  long    45k tokens                     cold: writes packed blocks
  short   12k tokens, a prefix of it     with INKLING_KV_SHORT=exact: stops at the first packed block, prefills the
                                         rest itself and replaces those blocks with exact ones
  short   again                          restores what the first one stored
  mid     20k tokens, a prefix of long   restores the exact blocks, prefills the rest, replaces more
  long    again                          restores exact and packed blocks together
  short   once more                      still exact

and prints, per request, prompt tokens, tokens from the cache, time to the first token and a digest of the reply.
Compare the digests with the same run on a server without kvpack: the short and mid replies must be the same.

  python3 research/kvcore/short_after_long.py MODEL [--long 45000] [--short 12000] [--mid 20000]
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import turns  # noqa: E402
lc = turns.lc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--long", type=int, default=45000)
    ap.add_argument("--short", type=int, default=12000)
    ap.add_argument("--mid", type=int, default=20000)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()
    code = open(os.path.join(lc.CORPORA, "code_mixed.txt"), errors="ignore").read() + open(os.path.join(lc.CORPORA, "code_python.txt"), errors="ignore").read()
    code = code[700000:]                                 # a part of the corpus the other steps do not start with
    turns.ask(a.model, [{"role": "user", "content": "Say hello in five words."}], 16)
    sizes = {"long": a.long, "short": a.short, "mid": a.mid}
    seen = {}
    for name in ("long", "short", "short", "mid", "long", "short"):
        text = code[:int(sizes[name] * 3.1)] + f"\n\nThe text ends here. In two sentences, what is the last function or section of this {name} text about?"
        reply, think, usage, ttft, times, end = turns.ask(a.model, [{"role": "user", "content": text}], a.max_tokens)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        digest = hashlib.sha1((think + "|" + reply).encode()).hexdigest()[:10]
        note = "" if name not in seen else (" (same reply as its first run)" if seen[name] == digest else " (reply differs from its first run)")
        seen.setdefault(name, digest)
        print(f"{name:5s}: {usage.get('prompt_tokens')} prompt tokens, {cached} from the cache; first token after {ttft:.1f} s; "
              f"{usage.get('completion_tokens')} new; reply {digest}{note}", flush=True)


if __name__ == "__main__":
    main()
