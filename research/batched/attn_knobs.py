#!/usr/bin/env python3
"""Batched verify attention knobs (E82): key chunk and staging simdgroups, per call group.

  source tools/live_env.sh
  $OMLX_PY -I research/batched/attn_knobs.py [B ...]        (default 8 16 32; CTX=1024)

Records every `kernels.gqa_flash_decode_attention` call of one [B, 3] verify forward on a merged cache (production's
batch pieces installed, compile off), as attn_bw.py (E80) does, then replays each group (sliding / full) cold in a
dependent chain while sweeping: the key chunk (sliding: oMLX's _DECODE_SLIDING_CHUNK, 128; full:
batchattn.FULL_CHUNK, E81's 256 when INKLING_BATCH_ATTN_FULL_CHUNK is set) and _DECODE_STAGERS (oMLX 2: a
threadgroup has max(rows, stagers) simdgroups; the ones past the rows only stage K/V tiles, so stagers never change
the numbers). Prints us per call and the output's agreement with the current setting.
"""
import collections
import itertools
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402

BS = [int(b) for b in sys.argv[1:]] or [8, 16, 32]
CTX, R = int(os.environ.get("CTX", "1024")), 3
CHUNKS = {"sliding": [int(c) for c in os.environ.get("SLIDE_CHUNKS", "64,128,256,512").split(",")],
          "full": [int(c) for c in os.environ.get("FULL_CHUNKS", "128,256,512").split(",")]}
STAGERS = [int(c) for c in os.environ.get("STAGERS", "2,4,6,8").split(",")]

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
for env, mod in (("INKLING_EXPERT_PAD", "exppad"), ("INKLING_BATCH_KERNELS", "batchkern"),
                 ("INKLING_EXPERT_SPLITK", "expsplit"), ("INKLING_ROWMM_SPLITK", "rowsplit"),
                 ("INKLING_PROJ_FUSE", "projfuse")):
    if os.environ.get(env):
        __import__(mod).install()
import batchattn  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import kernels as KN  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

REC = {"on": False, "calls": []}
live = KN.gqa_flash_decode_attention


def rec(q, k, v, rel, sink, *, scale, window, left_padding=None):
    if REC["on"]:
        REC["calls"].append((q, k, v, rel, sink, scale, window, left_padding))
    return live(q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding)


KN.gqa_flash_decode_attention = rec
toks = tok.encode(open(HERE / "NOTES.md").read())
while len(toks) < CTX + 64 + 997 * max(BS):
    toks = toks * 2


def merged(B):
    rows = []
    for b in range(B):
        c = make_prompt_cache(model)
        for i in range(0, CTX, 4096):
            mx.eval(model(mx.array([toks[997 * b + i:997 * b + min(CTX, i + 4096)]]), cache=c))
        rows.append(c)
    m = [type(rows[0][j]).merge([rc[j] for rc in rows]) for j in range(len(rows[0]))]
    return model.restore_cache(m) if hasattr(model, "restore_cache") else m


def timed(fn, reps=9):
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(4))
        out.append((time.perf_counter() - t0) / 4)
    return sorted(out)[reps // 2]


def chain(calls, f, dep_only=False):
    def run(passes):
        prev = None
        for _ in range(passes):
            for c in calls:
                q = c[0] if prev is None else c[0] + (0 * prev.reshape(-1)[:1]).astype(c[0].dtype)
                prev = q if dep_only else f(q, *c[1:5], scale=c[5], window=c[6], left_padding=c[7])
        return prev
    return run


def setting(kind, chunk, stagers):
    if kind == "sliding":
        KN._DECODE_SLIDING_CHUNK = chunk
    else:
        batchattn.FULL_CHUNK = chunk
    KN._DECODE_STAGERS = stagers


DEF = {"sliding": KN._DECODE_SLIDING_CHUNK, "full": batchattn.FULL_CHUNK or KN._DECODE_CHUNK}
DEF_ST = KN._DECODE_STAGERS
mx.disable_compile()
for B in BS:
    cache = merged(B)
    pos = [CTX]

    def fwd():
        blk = mx.array([toks[997 * b + pos[0]:997 * b + pos[0] + R] for b in range(B)])
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        model.mtp_partial_rollback(cache, [0] * B, R - 1)
        pos[0] += 1

    fwd()
    REC["calls"].clear(); REC["on"] = True
    fwd()
    REC["on"] = False
    groups = collections.OrderedDict()
    for c in REC["calls"]:
        groups.setdefault("sliding" if c[6] else "full", []).append(c)
    print(f"\n===== {B} requests ([{B}, {R}] rows, ctx {CTX})", flush=True)
    for kind, cs in groups.items():
        dep = timed(chain(cs, None, True))
        setting(kind, DEF[kind], DEF_ST)
        ref = [live(*c[:5], scale=c[5], window=c[6], left_padding=c[7]) for c in cs[:4]]
        t0 = (timed(chain(cs, live)) - dep) / len(cs)
        line = [f"{kind} x{len(cs)} (now chunk {DEF[kind]}, stagers {DEF_ST}: {1e6 * t0:.1f} us)"]
        for ch, st in itertools.product(CHUNKS[kind], STAGERS):
            if (ch, st) == (DEF[kind], DEF_ST):
                continue
            setting(kind, ch, st)
            t = (timed(chain(cs, live)) - dep) / len(cs)
            ys = [live(*c[:5], scale=c[5], window=c[6], left_padding=c[7]) for c in cs[:4]]
            eq = sum(float(mx.mean(y == r).item()) for y, r in zip(ys, ref)) / len(ys)
            line.append(f"  chunk {ch:4d} stagers {st}: {1e6 * t:6.1f} us ({(t - t0) / t0:+.0%}), {eq:.2%} equal to now, "
                        f"{1e3 * (t - t0) * len(cs):+.2f} ms/forward")
        setting(kind, DEF[kind], DEF_ST)
        print("\n".join(line), flush=True)
    del cache
    mx.clear_cache()
