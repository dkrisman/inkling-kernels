#!/usr/bin/env python3
"""Bandwidth of the projections and loop-controller matmuls in oMLX's batched verify forward (E77).

  source tools/live_env.sh
  $OMLX_PY -I research/batched/proj_bw.py [B ...]          (default 8 16 32)

One [B, 3] verify forward on a merged cache (ctx 1,024, production's batch pieces installed) runs with compile off
while oMLX's `_linear` (q/k/v, in_proj, o_proj, LM head: the projections), other QuantizedLinear calls, and `_row_matmul` (router logits, loop
controller messages: FP32 matmuls above 16 rows) record every call. Calls are grouped by role and shape, then each
group is replayed in forward order as a dependent chain, every call on its own layer's weights (cold, as in the
forward). Reported per group: calls per forward, us per call (the dependency op's own cost subtracted), weight bytes
per call, GB/s, and the time the group would take at the reference rate. References: the same weights at 1 row
(QuantizedLinear: the matrix-vector kernel, a pure weight read), and a cast to BF16 for FP32 weights (halves the
bytes; not the same arithmetic).
"""
import collections
import os
import re
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402

BS = [int(b) for b in sys.argv[1:]] or [8, 16, 32]
CTX, R = 1024, 3

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
for env, mod in (("INKLING_EXPERT_PAD", "exppad"), ("INKLING_BATCH_KERNELS", "batchkern"),
                 ("INKLING_EXPERT_SPLITK", "expsplit"), ("INKLING_ROWMM_SPLITK", "rowsplit"),
                     ("INKLING_PROJ_FUSE", "projfuse")):
    if os.environ.get(env):
        __import__(mod).install()
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

NAMES = {id(m): re.sub(r"layers\.\d+\.", "", n) for n, m in model.named_modules()}
LAYER = {id(m): int(re.search(r"layers\.(\d+)\.", n).group(1)) if re.search(r"layers\.(\d+)\.", n) else -1
         for n, m in model.named_modules()}
REC = {"on": False, "calls": []}
orig_linear, orig_rowmm = M._linear, M._row_matmul


def nbytes_proj(p):
    return sum(p[k].nbytes for k in ("weight", "scales", "biases") if p.get(k) is not None)


orig_qcall = nn.QuantizedLinear.__call__


def qcall(self, x):
    """QuantizedLinear calls that do not come through oMLX's _linear (E77: 80 of 173 per forward)."""
    if REC["on"] and not REC.get("inlin"):
        REC["calls"].append(("qlin", NAMES.get(id(self), "?"), f"QuantizedLinear {self.bits}b g{self.group_size} {self.mode}",
                             tuple(self.weight.shape), tuple(x.shape), self, x, nbytes_proj(self), LAYER.get(id(self), -1)))
    return orig_qcall(self, x)


nn.QuantizedLinear.__call__ = qcall


def linear(proj, x):
    REC["inlin"] = True
    try:
        return _linear_rec(proj, x)
    finally:
        REC["inlin"] = False


def _linear_rec(proj, x):
    if REC["on"]:
        q = type(proj) is nn.QuantizedLinear
        desc = f"{type(proj).__name__}" + (f" {proj.bits}b g{proj.group_size} {proj.mode}" if q else
                                           f" {proj.weight.dtype}")
        REC["calls"].append(("linear", NAMES.get(id(proj), "?"), desc, tuple(proj.weight.shape), tuple(x.shape),
                             proj, x, nbytes_proj(proj), LAYER.get(id(proj), -1)))
    return orig_linear(proj, x)


def rowmm(x, w):
    if REC["on"]:
        REC["calls"].append(("rowmm", "row_matmul", f"{x.dtype} x {w.dtype}", tuple(w.shape), tuple(x.shape),
                             w, x, w.nbytes, -1))
    return orig_rowmm(x, w)


M._linear, M._row_matmul = linear, rowmm

text = open(HERE / "NOTES.md").read()
toks = tok.encode(text)
while len(toks) < CTX + 64 + 997 * max(BS):
    toks = toks * 2


def merged(B):
    rows = []
    for b in range(B):
        c = make_prompt_cache(model)
        mx.eval(model(mx.array([toks[997 * b:997 * b + CTX]]), cache=c))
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


def chain(calls, f, dep_only=False):
    """All calls of a group in order, each input made dependent on the previous output (one tiny op)."""
    def run(passes):
        prev = None
        for _ in range(passes):
            for c in calls:
                x = c[6]
                if prev is not None:
                    x = x + (0 * prev.reshape(-1)[:1]).astype(x.dtype)
                prev = x if dep_only else f(c, x)
        return prev
    return run


def peak_refs():
    """Rates a plain weight read reaches: a large 4-bit affine QuantizedLinear and a BF16 matrix at 1 and 48 rows."""
    out = {}
    q = nn.QuantizedLinear(8192, 16384, bias=False, group_size=64, bits=4)
    w = (0.02 * mx.random.normal((16384, 8192))).astype(mx.bfloat16)
    mx.eval(q.parameters(), w)
    for rows in (1, 48):
        x = mx.random.normal((rows, 8192)).astype(mx.bfloat16)
        mx.eval(x)
        for name, f, nb in (("q4 affine", lambda z: q(z), nbytes_proj(q)), ("bf16", lambda z: z @ w.T, w.nbytes)):
            def run(n, f=f, x=x):
                z = x
                for _ in range(n * 8):
                    z = x + (0 * f(z)[..., :1]).astype(x.dtype)
                return z
            t = timed(run) / 8
            out[f"{name} {rows} rows"] = nb / t / 1e9
    return out


print("reference read rates (GB/s, includes one tiny dependency op per call):",
      {k: round(v) for k, v in peak_refs().items()}, flush=True)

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
    mx.eval([c[6] for c in calls])
    groups = collections.OrderedDict()
    for c in calls:
        groups.setdefault((c[0], c[1], c[2], c[3], c[4]), []).append(c)
    print(f"\n===== {B} requests ([{B}, {R}] rows, {len(calls)} recorded calls)", flush=True)
    tot = {"t": 0.0, "ref": 0.0}
    for key, cs in groups.items():
        kind, name, desc, wshape, xshape = key
        if kind == "linear":
            f = lambda c, x: orig_linear(c[5], x)
        elif kind == "qlin":
            f = lambda c, x: orig_qcall(c[5], x)
        else:
            f = lambda c, x: orig_rowmm(x, c[5])
        t_dep = timed(chain(cs, f, dep_only=True))
        t = (timed(chain(cs, f)) - t_dep) / len(cs)
        nb = cs[0][7]
        line = (f"{name:28s} {desc:26s} w{list(wshape)} x{list(xshape)}: {len(cs):3d} calls, {1e6 * t:7.1f} us/call, "
                f"{nb / 1e6:6.2f} MB, {nb / t / 1e9:5.0f} GB/s, {1e3 * t * len(cs):5.2f} ms/forward")
        ref_t = t
        if kind in ("linear", "qlin") and type(cs[0][5]) is nn.QuantizedLinear and xshape[-2] * (xshape[0] if len(xshape) == 3 else 1) > 1:
            one = [c[:6] + (c[6].reshape(-1, c[6].shape[-1])[:1].reshape(1, 1, -1),) + c[7:] for c in cs]
            mx.eval([c[6] for c in one])
            t1 = (timed(chain(one, f)) - timed(chain(one, f, dep_only=True))) / len(cs)
            ref_t = min(t, t1)
            line += f"; 1 row {1e6 * t1:.1f} us ({nb / t1 / 1e9:.0f} GB/s)"
        if kind == "rowmm" and cs[0][5].dtype == mx.float32:
            bf = [c[:5] + (c[5].astype(mx.bfloat16),) + (c[6].astype(mx.bfloat16),) + c[7:] for c in cs]
            mx.eval([(c[5], c[6]) for c in bf])
            tb = (timed(chain(bf, f)) - timed(chain(bf, f, dep_only=True))) / len(cs)
            line += f"; as BF16 {1e6 * tb:.1f} us"
        tot["t"] += t * len(cs)
        tot["ref"] += ref_t * len(cs)
        print(line, flush=True)
    print(f"total {1e3 * tot['t']:.2f} ms/forward; at the 1-row rate where measured {1e3 * tot['ref']:.2f}", flush=True)
    del cache
    mx.clear_cache()
