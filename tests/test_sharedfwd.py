#!/usr/bin/env python3
"""Shared verify forward (sharedfwd.py) against each request's own verify, bit for bit.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_sharedfwd.py [B] [W | r] [rounds]   (defaults 4 requests, 3 rows, 12 rounds; r: ragged widths)

B requests, each prefilled with its own text at a different context length, in two copies of their caches.
Every round, each request has a W-row block of real text:
  reference  one _call_backbone_captured per request on its own cache (what INKLING_CONC=cycles runs)
  shared     sharedfwd.verify on all B blocks at once
Compared bit for bit: logits, final hidden rows and the drafter taps of every block row. Then each request
accepts a scripted, request-dependent number of drafts (so the caches cut at different rows) through
model.mtp_partial_rollback in both copies; after the rounds, 4 single-row decode steps per request read every
visit's keys, windows and conv states in both copies.
"""
import os
import sys
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import sharedfwd  # noqa: E402

B = int(sys.argv[1]) if len(sys.argv) > 1 else 4
W_ARG = sys.argv[2] if len(sys.argv) > 2 else "3"
RAGGED = W_ARG == "r" or bool(os.environ.get("TEST_WS"))         # "r": every round each request gets its own width (2-4 rows: the depth gate's range)
W = 8 if RAGGED else int(W_ARG)
ROUNDS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
CTX = int(os.environ.get("TEST_CTX", "1024"))
TAPS = list(range(49)) if os.environ.get("TEST_TAPS") == "all" else [5, 23, 41, 48]
KERNELS = os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
TEXTS = ["NOTES.md", "moe.py", "postmix.py", "preproj.py", "attnfuse.py", "head2.py", "fullproj.py", "loopmix.py"]

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, KERNELS)
ids = []
for b in range(B):                       # past 8 requests the texts repeat at other offsets
    t = tok.encode((HERE / TEXTS[b % len(TEXTS)]).read_text())
    off = (b // len(TEXTS)) * 997
    while len(t) < CTX + 64 * B + W * ROUNDS + 16 + off:
        t = t + t
    ids.append(t[off:])
ctx = [CTX + 37 * b for b in range(B)]


def fresh(b):
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids[b][:ctx[b]]]), cache=cache))
    return cache


ref = [fresh(b) for b in range(B)]
sh = [fresh(b) for b in range(B)]
pos = list(ctx)
bad = total = 0
first_bad = None
for rnd in range(ROUNDS):
    if os.environ.get("TEST_WS"):
        ws = [int(x) for x in os.environ["TEST_WS"].split(",")][:B]
    elif RAGGED:
        ws = [2 + (rnd * 2 + b + rnd // 3) % 3 for b in range(B)]
    else:
        ws = [W] * B
    blks = [ids[b][pos[b]:pos[b] + ws[b]] for b in range(B)]
    want = []
    for b in range(B):
        lg, hd, _, caps = bg._call_backbone_captured(model, mx.array([blks[b]]), ref[b], n_confirmed=1,
                                                     capture_layer_ids=TAPS)
        mx.eval(lg, hd, *caps)
        want.append([lg, hd, *caps])
    got = sharedfwd.verify(model, [mx.array(x) for x in blks], sh, TAPS)
    for b in range(B):
        lg, hd, _, caps = got[b]
        arrs = [lg, hd, *caps]
        mx.eval(*arrs)
        diffs = []
        for name, x, y in zip(["logits", "hidden"] + [f"tap{t}" for t in TAPS], want[b], arrs):
            total += 1
            if not bool(mx.array_equal(x, y).item()):
                bad += 1
                diffs.append(name)
                if first_bad is None:
                    xf, yf = x.astype(mx.float32), y.astype(mx.float32)     # screened logits are -inf on both sides
                    first_bad = (rnd, b, name, float(mx.where(mx.isfinite(xf) & mx.isfinite(yf), mx.abs(xf - yf), 0.0).max().item()))
        if diffs and os.environ.get("TEST_TAPS") == "all" and first_bad and first_bad[0] == rnd:
            print(f"round {rnd} request {b}: differing {diffs[:6]}")
    for b in range(B):
        wb = ws[b]
        acc = (rnd * 3 + b * 5 + rnd // 2) % wb          # 0 .. w-1 drafts accepted, different per request
        for c in (ref[b], sh[b]):
            if acc < wb - 1:
                assert model.mtp_partial_rollback(c, acc, wb - 1)
            else:
                bg._clear_rollback(c)
        pos[b] += acc + 1
dec_bad = dec_total = 0
for b in range(B):
    for s in range(4):
        x = model(mx.array([[ids[b][pos[b] + s]]]), cache=ref[b])
        y = model(mx.array([[ids[b][pos[b] + s]]]), cache=sh[b])
        mx.eval(x, y)
        dec_total += 1
        dec_bad += int(not bool(mx.array_equal(x, y).item()))
print(f"{B} requests x {'ragged' if RAGGED else W} rows, {ROUNDS} rounds at {ctx[0]}-{ctx[-1]} context: {total - bad} of {total} arrays "
      f"bit-identical to each request's own verify; decode steps after: {dec_total - dec_bad} of {dec_total}")
print(f"shared forward visits: {sharedfwd.STATS}")
if first_bad:
    print(f"first difference: round {first_bad[0]}, request {first_bad[1]}, {first_bad[2]}, max |diff| {first_bad[3]:.3g}")
ok = bad == 0 and dec_bad == 0
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
