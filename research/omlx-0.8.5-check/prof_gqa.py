#!/usr/bin/env python3
"""E93b: where oMLX's batched verify forward spends its time, per function, stock oMLX (any version).

  MLX_DISABLE_COMPILE=1 <omlx python> -I prof_fwd.py [B ...]      (default 16 32; CTX=1024, R=3 rows per request)

Wraps the main Inkling 2 functions with synced timers (mx.synchronize before; eval of the output after), runs
warm [B, R] verify forwards on a merged cache as research/batched/fwd_host.py does, and prints ms per forward and
calls per forward for each wrapped function. Nested functions are counted inside their callers too (inclusive).
"""
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx

K = Path.home() / "src/inkling-kernels"
sys.path[:0] = [str(K), str(K / "tools")]
import decode_bench as db  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import kernels as KN  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

BS = [int(b) for b in sys.argv[1:]] or [16, 32]
CTX, R, N = int(os.environ.get("CTX", "1024")), 3, 6
T = defaultdict(float)
C = defaultdict(int)
DEPTH = [0]


def _arrays(x, out):
    if isinstance(x, mx.array):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _arrays(y, out)
    elif isinstance(x, dict):
        for y in x.values():
            _arrays(y, out)
    return out


def wrap(owner, name, label):
    f = getattr(owner, name, None)
    if f is None:
        return
    raw = owner.__dict__.get(name, f)
    if isinstance(raw, staticmethod):
        f = raw.__func__

    def w(*a, **k):
        mx.synchronize()
        t0 = time.perf_counter()
        r = f(*a, **k)
        mx.eval(*_arrays(r, []))
        mx.synchronize()
        T[label] += time.perf_counter() - t0
        C[label] += 1
        return r

    setattr(owner, name, staticmethod(w) if isinstance(raw, staticmethod) else w)


SH = defaultdict(lambda: [0, 0.0])
CAP = {}
VAR = defaultdict(float)
_orig_gqa = KN.gqa_flash_decode_attention


def gqa_logged(q, k, v, rel, sink, **kw):
    mx.synchronize()
    t0 = time.perf_counter()
    r = _orig_gqa(q, k, v, rel, sink, **kw)
    mx.eval(r)
    mx.synchronize()
    tails = kw.get("tails")
    key = (tuple(q.shape), tuple(k.shape), kw.get("window"), kw.get("left_padding") is not None,
           None if tails is None else (len(tails), max(tails)), k.dtype)
    if os.environ.get("CAPTURE") and kw.get("window") and q.shape[0] in (16, 32) and not CAP.get(q.shape[0]):
        CAP[q.shape[0]] = 1
        d = {"q": q, "k": k, "v": v, "rel": rel, "sink": sink}
        if kw.get("left_padding") is not None:
            d["left_padding"] = kw["left_padding"]
        if tails is not None:
            d["tails"] = mx.array(tails, dtype=mx.int32)
        d["window"] = mx.array(kw["window"]); d["scale"] = mx.array(kw["scale"])
        mx.savez(os.environ["CAPTURE"] + f"-B{q.shape[0]}.npz", **d)
    if os.environ.get("VARIANTS") and kw.get("window") and q.shape[0] == 32:
        def t1(*a, **k2):
            mx.synchronize(); t = time.perf_counter(); mx.eval(_orig_gqa(*a, **k2)); mx.synchronize()
            return time.perf_counter() - t
        kc, vc = mx.contiguous(k), mx.contiguous(v)
        mx.eval(kc, vc)
        VAR["as is"] += t1(q, k, v, rel, sink, **kw)
        VAR["contiguous k/v"] += t1(q, kc, vc, rel, sink, **kw)
        if tails is not None:
            k3 = dict(kw); k3["tails"] = None
            VAR["tails=None"] += t1(q, k, v, rel, sink, **k3)
            VAR["contiguous, tails=None"] += t1(q, kc, vc, rel, sink, **k3)
        VAR["n"] += 1
    SH[key][0] += 1
    SH[key][1] += time.perf_counter() - t0
    return r


KN.gqa_flash_decode_attention = gqa_logged
TARGETS = [
    (M.Inkling2Layer, "__call__"), (M.Inkling2Layer, "_pre"), (M.Inkling2Layer, "_post"),
    (M.Inkling2Layer, "_post_attn"), (M.Inkling2Layer, "_post_mlp"),
    (M.Inkling2Attention, "project"), (M.Inkling2Attention, "attend"), (M.Inkling2Attention, "_long_attention"),
    (M.Inkling2MoE, "unreduced"), (M.Inkling2MoE, "__call__"), (M.Inkling2Experts, "routes"),
    (KN, "banded_sink_attention"),
    (M.Model, "logits_from_hidden"),
]
for owner, name in TARGETS:
    wrap(owner, name, f"{getattr(owner, '__name__', 'kernels')}.{name}")
# module-level helpers the layer calls by global name: patch the module global
for name in ("_linear", "_project_slice", "_mix_messages", "_mix_messages_normed", "_row_matmul"):
    if hasattr(M, name):
        wrap(M, name, f"model.{name}")

model, tok = db.load()
toks = tok.encode(open(K / "NOTES.md").read())
while len(toks) < CTX + 400 + 997 * max(BS):
    toks = toks * 2


def merged(B):
    rows = []
    for b in range(B):
        c = make_prompt_cache(model)
        mx.eval(model(mx.array([toks[997 * b:997 * b + CTX]]), cache=c))
        rows.append(c)
    m = [type(rows[0][j]).merge([rc[j] for rc in rows]) for j in range(len(rows[0]))]
    return model.restore_cache(m) if hasattr(model, "restore_cache") else m


for B in BS:
    cache = merged(B)
    pos = [CTX]
    acc = [(b % 3) for b in range(B)]

    def forward():
        blk = mx.array([toks[997 * b + pos[0]:997 * b + pos[0] + R] for b in range(B)])
        out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        model.rollback_speculative_cache(cache, None, acc, R)
        pos[0] += 1

    for _ in range(3):
        forward()
    T.clear()
    C.clear()
    SH.clear()
    VAR.clear()
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(N):
        forward()
    mx.synchronize()
    tot = (time.perf_counter() - t0) / N
    print(f"### B={B}: {1e3 * tot:.1f} ms per forward (synced timers on)")
    for k in sorted(T, key=lambda k: -T[k]):
        print(f"  {k:40s} {1e3 * T[k] / N:8.2f} ms  {C[k] / N:6.1f} calls")
    for key, (n, t) in sorted(SH.items(), key=lambda kv: -kv[1][1]):
        print(f"  gqa q{key[0]} k{key[1]} window {key[2]} lp {key[3]} tails {key[4]} {key[5]}: {n / N:.0f} calls, "
              f"{1e3 * t / N:.2f} ms, {1e3 * t / n:.3f} ms/call")
    if VAR["n"]:
        print("  in-loop sliding calls, ms/call: " + ", ".join(f"{k} {1e3 * v / VAR['n']:.3f}" for k, v in VAR.items() if k != "n"))
    del cache
    mx.clear_cache()
