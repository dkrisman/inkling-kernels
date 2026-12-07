#!/usr/bin/env python3
"""Candidate replacements for the projections and loop-controller matmuls of E77's batched forward, priced on the
same recorded calls as proj_bw.py (cold weights, dependent chain, dependency op subtracted).

  source tools/live_env.sh
  $OMLX_PY -I research/batched/proj_alt.py [B ...]          (default 8 16 32)

- QuantizedLinear (8-bit affine g64): oMLX's NAX skinny qmm (custom_kernels/nax_skinny_qmm.py, 9..48 rows, N % 32 == 0;
  oMLX runs it only for armed Qwen verify calls). Above 48 rows in chunks of <= 48 rows (weights read once per chunk).
  For N % 32 != 0 (in_proj 8600, q_proj 6552) the kernel runs on the first N // 32 * 32 columns and stock on the rest.
  Closeness against stock: share of equal outputs, largest difference relative to the row's largest output.
- row_matmul (FP32): x @ contiguous(w); (w^T @ x^T)^T with w^T contiguous; x and w cast to BF16 (not the same numbers);
  K split 8 / 16 / 32 ways in plain MLX ops (a batched matmul and a sum; FP32, another summation order).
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


def linear(proj, x):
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

from omlx.custom_kernels import nax_skinny_qmm as SK  # noqa: E402


def skinny(p, x):
    K = x.shape[-1]
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    N = p.scales.shape[0]
    n32 = N // 32 * 32
    ys = []
    for r0 in range(0, M, 48):
        xc = x2[r0:r0 + 48]
        if xc.shape[0] < SK.MIN_ROWS:
            ys.append(orig_linear(p, xc)); continue
        y = SK.skinny_qmm(xc, p.weight[:n32], p.scales[:n32], p.biases[:n32], K, n32, bits=p.bits)
        if n32 < N:
            y = mx.concatenate([y, mx.quantized_matmul(xc, p.weight[n32:], p.scales[n32:], p.biases[n32:],
                                                       transpose=True, group_size=p.group_size, bits=p.bits)], axis=-1)
        ys.append(y)
    y = ys[0] if len(ys) == 1 else mx.concatenate(ys, axis=0)
    return y.reshape(*x.shape[:-1], N)


def close(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    eq = float(mx.mean(a == b).item())
    a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
    rel = float(mx.max(mx.abs(a32 - b32) / mx.maximum(mx.max(mx.abs(a32), axis=-1, keepdims=True), 1e-30)).item())
    return f"{eq:.1%} equal, max {rel:.1e}"


def price(cs, f):
    return (timed(chain(cs, f)) - timed(chain(cs, f, dep_only=True))) / len(cs)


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
    print(f"\n===== {B} requests ([{B}, {R}] rows)", flush=True)
    tot = {"stock": 0.0, "best": 0.0}
    for key, cs in groups.items():
        kind, name, desc, wshape, xshape = key
        c0 = cs[0]
        if kind == "linear":
            stock = lambda c, x: orig_linear(c[5], x)
            t0 = price(cs, stock)
            line = f"{name:24s} w{list(wshape)} x{list(xshape)} x{len(cs)}: stock {1e6 * t0:6.1f} us"
            best = t0
            p = c0[5]
            if (type(p) is nn.QuantizedLinear and p.mode == "affine" and p.group_size == 64 and p.bits in SK.BITS
                    and p.scales.dtype == c0[6].dtype and c0[6].shape[-1] % 64 == 0):
                alt = lambda c, x: skinny(c[5], x)
                t1 = price(cs, alt)
                cmp = close(stock(c0, c0[6]), alt(c0, c0[6]))
                line += f"; skinny {1e6 * t1:6.1f} us ({c0[7] / t1 / 1e9:.0f} GB/s; {cmp})"
                best = min(best, t1)
            elif type(p) is nn.QuantizedLinear:
                line += f"; skinny n/a (scales {p.scales.dtype}, mode {p.mode})"
        else:
            stock = lambda c, x: orig_rowmm(x, c[5])
            t0 = price(cs, stock)
            line = f"{name:24s} w{list(wshape)} x{list(xshape)} x{len(cs)}: stock {1e6 * t0:6.1f} us"
            ref = stock(c0, c0[6])
            alts = {}
            wc = [c[:5] + (mx.contiguous(c[5]),) + c[6:] for c in cs]
            wt = [c[:5] + (mx.contiguous(mx.swapaxes(c[5], -1, -2)),) + c[6:] for c in cs]
            wb = [c[:5] + (c[5].astype(mx.bfloat16),) + (c[6].astype(mx.bfloat16),) + c[7:] for c in cs]
            mx.eval([c[5] for c in wc + wt + wb], [c[6] for c in wb])
            alts["contig"] = (wc, lambda c, x: x @ c[5])
            alts["wT@xT"] = (wt, lambda c, x: mx.swapaxes(c[5] @ mx.swapaxes(x, -1, -2), -1, -2))
            alts["bf16"] = (wb, lambda c, x: x @ c[5])
            # split K in plain MLX ops: [.., S, M, K/S] @ [.., S, K/S, N], summed over S (FP32; another summation order)
            for S in (8, 16, 32):
                ws = [c[:5] + (mx.contiguous(c[5]).reshape(*c[5].shape[:-2], S, c[5].shape[-2] // S, c[5].shape[-1]),)
                      + c[6:] for c in cs]
                mx.eval([c[5] for c in ws])

                def sk(c, x, S=S):
                    xs = x.reshape(*x.shape[:-1], S, x.shape[-1] // S)
                    xs = mx.swapaxes(xs, -2, -3)                        # [.., S, M, K/S]
                    return (xs @ c[5]).sum(axis=-3)
                alts[f"splitK{S}"] = (ws, sk)
            best = t0
            for an, (acs, af) in alts.items():
                t1 = price(acs, af)
                y = af(acs[0], acs[0][6]).astype(mx.float32)
                line += f"; {an} {1e6 * t1:6.1f} us ({close(ref, y)})"
                if an != "bf16":
                    best = min(best, t1)
        tot["stock"] += t0 * len(cs)
        tot["best"] += best * len(cs)
        print(line, flush=True)
    print(f"total {1e3 * tot['stock']:.2f} ms/forward stock, {1e3 * tot['best']:.2f} with the best same-numbers "
          f"candidate per group (skinny / contig / wT@xT / splitK)", flush=True)
    del cache
    mx.clear_cache()
