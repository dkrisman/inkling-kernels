#!/usr/bin/env python3
"""loopmsg.py: batched loop messages bit-identical to the per-layer path, and verify-block timing.

  $OMLX_PY -I tests/test_loopmsg.py [--kernels LIST] [--blocks 200] [--rounds 4]

1. Kernel: for random banks (2-4 blocks, 1-16 rows) every group's messages equal oMLX's
   attn_res_mix with that group's 4 queries, bit for bit.
2. In the model (live kernels + loopmsg): verify-block logits on real text with loopmsg on and
   off, bit-identical, and the batched path used twice per block.
3. Pipelined ms per 3-row verify block, on/off interleaved over rounds.
"""
import argparse
import os
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import loopmsg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--kernels", default="loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
ap.add_argument("--blocks", type=int, default=200)
ap.add_argument("--rounds", type=int, default=4)
ap.add_argument("--check-only", action="store_true")
a = ap.parse_args()
from omlx.patches.inkling2 import kernels as KN  # noqa: E402

KN._ATTN_RES_TG = 768   # as postmix sets it in the live stack

fails = 0
rng = np.random.default_rng(0)
H, G, Q = 2304, 12, 4
for nb in (1, 2, 3, 4):
    for rows in (1, 3, 8, 16):
        blocks = [mx.array(rng.standard_normal((1, rows, H)).astype(np.float32)) for _ in range(nb)]
        part = mx.array(rng.standard_normal((1, rows, H)).astype(np.float32))
        q = mx.array(rng.standard_normal((G * Q, H)).astype(np.float32) * 0.05)
        out = loopmsg.batched_messages(blocks, part, q, Q, H ** -0.5)
        ref = [KN.attn_res_mix(blocks, part, q[g * Q:(g + 1) * Q], H ** -0.5) for g in range(G)]
        mx.eval(out, ref)
        same = all(np.array_equal(np.array(out[g]), np.array(ref[g])) for g in range(G))
        fails += not same
        if not same:
            print(f"  kernel mismatch: {nb} blocks, {rows} rows")
print(f"1. batched kernel bit-identical to attn_res_mix on 16 cases: {fails == 0}")

model, tok = db.load()
db.install_kernels(model, a.kernels)
print("loopmsg groups:", loopmsg.install(model))
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

toks = tok.encode(open(Path(__file__).resolve().parents[1] / "NOTES.md").read()) * 4
cache = make_prompt_cache(model)
mx.eval(model(mx.array([toks[:1024]]), cache=cache))
pos = [1024]


cache2 = make_prompt_cache(model)          # a twin cache, advanced in lockstep with loopmsg off
loopmsg._S["on"] = False
mx.eval(model(mx.array([toks[:1024]]), cache=cache2))
loopmsg._S["on"] = True


def block(c, p):
    out = bg._call_backbone_captured(model, mx.array([toks[p:p + 3]]), c, n_confirmed=1, capture_layer_ids=None)[0]
    mx.eval(out)
    model.mtp_partial_rollback(c, 0, 2)
    return out


diff = 0
for i in range(20):
    p = pos[0]
    loopmsg._S["on"] = False
    off = block(cache2, p)
    loopmsg._S["on"] = True
    b0 = loopmsg._S["batched"]
    on = block(cache, p)
    pos[0] = p + 1
    used = loopmsg._S["batched"] - b0
    same = np.array_equal(np.array(off.astype(mx.float32)), np.array(on.astype(mx.float32)))
    if i < 3 or not same or used != 2:
        print(f"   block {i}: identical {same}, batched calls {used}, AttnResQuery calls so far {loopmsg._S['calls']}")
    diff += (not same) + (used != 2)
print(f"2. verify blocks bit-identical with loopmsg on/off on 20 blocks, 2 batched calls each: {diff == 0}")
fails += diff


if a.check_only:
    sys.exit(1 if fails else 0)


def pipe(n):
    outs = []
    t0 = time.perf_counter()
    for _ in range(n):
        p = pos[0]
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + 3]]), cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.async_eval(out)
        model.mtp_partial_rollback(cache, 0, 2)
        pos[0] = p + 1
        outs.append(out)
        if len(outs) > 2:
            mx.eval(outs.pop(0))
    mx.eval(outs)
    return 1000 * (time.perf_counter() - t0) / n


res = {False: [], True: []}
for r in range(a.rounds):
    for on in (False, True):
        loopmsg._S["on"] = on
        pipe(20)
        res[on].append(pipe(a.blocks))
for on in (False, True):
    print(f"3. loopmsg {'on ' if on else 'off'}: {st.median(res[on]):.3f} ms/block  {['%.3f' % x for x in res[on]]}")
print(f"   delta {st.median(res[True]) - st.median(res[False]):+.3f} ms")
print("PASS" if fails == 0 else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
