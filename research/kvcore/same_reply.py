#!/usr/bin/env python3
"""kvcore: does the same short prompt get the same reply at temperature 0? (side server, :8011)

soak.py's fixed request, asked three times alone; without NOBURST then again after three other short requests one
at a time and after four at once. Prints tokens from the cache, tok/s and a digest of the reply. same_reply.sh runs
it on three servers in a row on one prompt cache. Found with it (E123): this repo's kernels give one reply on the
server that first prefilled the prompt and another after a restart (each with its own steady speed); stock oMLX
gives the same reply on all three.

  python3 research/kvcore/same_reply.py MODEL LABEL
"""
import hashlib
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_ctx as lc  # noqa: E402  (asserts the side URL; reads the API key file, never printed)
import soak  # noqa: E402

M, TAG = sys.argv[1], sys.argv[2]
MSGS = [{"role": "system", "content": soak.SYSTEM}, {"role": "user", "content": soak.SOLO}]


def solo(label):
    r = soak.ask_now(lc, M, MSGS, 300, 0.0)
    digest = hashlib.sha1((r["think"] + "|" + r["text"]).encode()).hexdigest()[:8]
    print(f"{TAG} {label}: cached {r['cached']}/{r['pt']}, {r['tps']} tok/s, text {digest}", flush=True)
    time.sleep(2)


def burst(n, rounds):
    def one(i):
        for j in range(rounds):
            soak.ask_now(lc, M, [{"role": "system", "content": soak.SYSTEM}, {"role": "user", "content": soak.SHORTS[(i + j) % 12]}], 200, 1.0)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    time.sleep(8)


soak.ask_now(lc, M, [{"role": "user", "content": "Say hello in five words."}], 16, 0.0)
for i in range(3):
    solo(f"alone {i + 1}")
if not os.environ.get("NOBURST"):
    burst(1, 3)
    for i in range(2):
        solo(f"after 3 other short requests, one at a time, {i + 1}")
    burst(4, 2)
    for i in range(3):
        solo(f"after 4 requests at once {i + 1}")
