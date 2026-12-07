#!/usr/bin/env python3
"""Bandwidth of batched verify attention (E69's shared-tile kernel, batchattn.py) in oMLX's batched forward (E80).

  source tools/live_env.sh
  $OMLX_PY -I research/batched/attn_bw.py [B ...]          (default 8 16 32; CTX=1024)

One [B, 3] verify forward on a merged cache (B texts at different offsets, production's batch pieces installed) runs
with compile off while every `kernels.gqa_flash_decode_attention` call is recorded. Calls are grouped (sliding /
full, shapes) and replayed in forward order as a dependent chain, each on its own layer's cache (cold). Reported per
group: calls per forward, us per call for the whole call and for the partial kernel alone (the fold is the rest),
the unique K/V bytes a call must read (per sequence min(keys, window) + 2 keys, K and V, all KV heads) and the rate.
The reference rate is 900 GB/s (a dense NVFP4 qmm's read rate, E70). Full-attention calls are also timed with
smaller key chunks than oMLX's 1,024 (output change shown).
"""
import collections
import os
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402

BS = [int(b) for b in sys.argv[1:]] or [8, 16, 32]
CTX, R = int(os.environ.get("CTX", "1024")), 3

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


def timed(fn, reps=7):
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(4))
        out.append((time.perf_counter() - t0) / 4)
    return sorted(out)[reps // 2]


def part_only(q, k, v, rel, sink, *, scale, window, left_padding=None):
    """batchattn.attention up to the partial kernel's output (no fold)."""
    part, _ = batchattn._kernels()
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    reach = min(s, window) if window else s
    chunk = KN._DECODE_SLIDING_CHUNK if window else KN._DECODE_CHUNK
    ns = max(1, -(-reach // chunk))
    nsg = max(length, KN._DECODE_STAGERS)
    dims = mx.array([length, s, ns] + [0] * b, dtype=mx.int32)
    if left_padding is not None:
        dims = mx.concatenate([dims[:3], left_padding.astype(mx.int32)])
    return part(inputs=[q, k, v, mx.contiguous(rel), dims, mx.array([scale], dtype=mx.float32)],
                template=[("T", q.dtype), ("IS_BF16", q.dtype == mx.bfloat16), ("D", d), ("HQ", hq), ("G", hq // hkv),
                          ("R", rel.shape[-1]), ("WINDOW", int(window)), ("CHUNK", chunk), ("NSG", nsg)],
                grid=(ns * nsg * 32, hkv, b), threadgroup=(nsg * 32, 1, 1),
                output_shapes=[(b, hq, length, ns, d), (b, hq, length, ns), (b, hq, length, ns)],
                output_dtypes=[mx.float32, mx.float32, mx.float32])[0]


def chain(calls, f, dep_only=False):
    def run(passes):
        prev = None
        for _ in range(passes):
            for c in calls:
                q = c[0] if prev is None else c[0] + (0 * prev.reshape(-1)[:1]).astype(c[0].dtype)
                prev = q if dep_only else f(q, *c[1:5], scale=c[5], window=c[6], left_padding=c[7])
        return prev
    return run


def kv_bytes(c):
    q, k, v, window, lp = c[0], c[1], c[2], c[6], c[7]
    b, hkv, s, d = k.shape
    lps = [0] * b if lp is None else [int(x) for x in lp.tolist()]
    keys = sum(min(s - p, window) if window else s - p for p in lps) + b * (q.shape[2] - 1)
    return keys * hkv * d * (k.dtype.size + v.dtype.size)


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
    calls = REC["calls"][:]
    groups = collections.OrderedDict()
    for c in calls:
        groups.setdefault(("sliding" if c[6] else "full", tuple(c[0].shape), tuple(c[1].shape), c[6]), []).append(c)
    print(f"\n===== {B} requests ([{B}, {R}] rows, ctx {CTX}, {len(calls)} attention calls)", flush=True)
    tot = [0.0, 0.0]
    for key, cs in groups.items():
        kind, qs, ks, win = key
        dep = timed(chain(cs, None, True))
        t = (timed(chain(cs, live)) - dep) / len(cs)
        tp = (timed(chain(cs, part_only)) - dep) / len(cs)
        nb = st.mean(kv_bytes(c) for c in cs)
        tot[0] += t * len(cs)
        tot[1] += nb / 900e9 * len(cs)
        if not win:   # full layers: oMLX's 1,024-key chunk leaves 2 chunks per (sequence, KV head) at ctx 1k; smaller chunks
            ref = live(*cs[0][:5], scale=cs[0][5], window=0, left_padding=cs[0][7]).astype(mx.float32)
            alt = ""
            for ch in (128, 256, 512):
                KN._DECODE_CHUNK = ch
                tc = (timed(chain(cs, live)) - dep) / len(cs)
                y = live(*cs[0][:5], scale=cs[0][5], window=0, left_padding=cs[0][7]).astype(mx.float32)
                d = float(mx.max(mx.abs(y - ref)).item())
                eq = float(mx.mean(y == ref).item())
                alt += f"; chunk {ch}: {1e6 * tc:.1f} us ({eq:.1%} equal, max |diff| {d:.1e})"
                KN._DECODE_CHUNK = 1024
            print(f"  full-attention chunk (oMLX 1024: {1e6 * t:.1f} us){alt}", flush=True)
        print(f"{kind:7s} q{list(qs)} k{list(ks)} window {win} {cs[0][1].dtype}: {len(cs):3d} calls, {1e6 * t:6.1f} us/call "
              f"(partial kernel {1e6 * tp:6.1f}, fold {1e6 * (t - tp):5.1f}), K/V {nb / 1e6:5.2f} MB, {nb / t / 1e9:4.0f} GB/s "
              f"({nb / tp / 1e9:4.0f} for the partial kernel), {1e3 * t * len(cs):5.2f} ms/forward", flush=True)
    print(f"total {1e3 * tot[0]:.2f} ms/forward; at 900 GB/s of unique K/V {1e3 * tot[1]:.2f}", flush=True)
    del cache
    mx.clear_cache()
