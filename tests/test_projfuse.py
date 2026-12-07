#!/usr/bin/env python3
"""projfuse.qmm against oMLX's stock projections on Inkling 2 Mini's real 8-bit attention weights.

  $OMLX_PY -I tests/test_projfuse.py [variants]

Closeness: a sliding layer's loop-mixed in_proj (four row slices, three inputs), a full layer's q/k/v (three inputs),
and single-input calls (the unmixed in_proj, o_proj), at 24 / 48 / 96 rows: share of outputs equal to stock and the
largest difference relative to the row's largest output (one BF16 rounding step there is 3.9e-3). Then us per visit
in a dependent chain over the layers' own weights (cold): stock (oMLX's calls) against the fused kernel for a few
shapes (S simdgroups splitting K, RF 16-row fragments per weight pass, PF prefetch, CF 32-column halves per tile).
Variants as S:RF:PF:CF.
"""
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import projfuse as PF  # noqa: E402

model, tok = db.load()
attns = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Attention"]
slid = [a for a in attns if a.sliding]
full = [a for a in attns if not a.sliding]
a0 = slid[0]
H = int(a0.in_proj.weight.shape[1]) * 4
print(f"{len(slid)} sliding in_proj {type(a0.in_proj).__name__} {a0.in_proj.bits}b g{a0.in_proj.group_size} "
      f"N {a0.in_proj.scales.shape[0]} cuts {a0._cuts}; {len(full)} full layers")
mx.random.seed(3)


def mixed_segments(a):
    n = int(a.in_proj.scales.shape[0])
    c0, c1, c2 = a._cuts[:3]
    return [(0, c0, 0), (c0, c1, 1), (c1, c2, 2), (c2, n, 0)]


def qkv_cat(a, cf=1):
    c = a.__dict__.get(f"_t_cat{cf}")
    if c is None:
        ps = (a.q_proj, a.k_proj, a.v_proj)
        w, s, b = (mx.concatenate([p[k] for p in ps], axis=0) for k in ("weight", "scales", "biases"))
        n = [int(p.scales.shape[0]) for p in ps]
        segs = [(0, n[0], 0), (n[0], n[0] + n[1], 1), (n[0] + n[1], sum(n), 2)]
        mx.eval(w, s, b)
        c = (w, s, b, PF.tiles(segs, cf), sum(n))
        object.__setattr__(a, f"_t_cat{cf}", c)
    return c


def slide_tab(a, cf=1):
    t = a.__dict__.get(f"_t_tab{cf}")
    if t is None:
        t = PF.tiles(mixed_segments(a), cf)
        object.__setattr__(a, f"_t_tab{cf}", t)
    return t


def single_tab(p, cf=1):
    t = p.__dict__.get(f"_t_tab{cf}")
    if t is None:
        t = PF.tiles([(0, int(p.scales.shape[0]), 0)], cf)
        object.__setattr__(p, f"_t_tab{cf}", t)
    return t


def stock_mixed(a, xq, xk, xv):
    from omlx.patches.inkling2 import model as M
    c0, c1, c2 = a._cuts[:3]
    return mx.concatenate([M._project_slice(a.in_proj, xq, 0, c0), M._project_slice(a.in_proj, xk, c0, c1),
                           M._project_slice(a.in_proj, xv, c1, c2), M._project_slice(a.in_proj, xq, c2, None)], -1)


def fused_mixed(a, xq, xk, xv, **kw):
    p = a.in_proj
    return PF.qmm([xq, xk, xv], p.weight, p.scales, p.biases, slide_tab(a, kw.get("cf", 1)), int(p.scales.shape[0]), **kw)


def stock_qkv(a, xq, xk, xv):
    return mx.concatenate([a.q_proj(xq), a.k_proj(xk), a.v_proj(xv)], -1)


def fused_qkv(a, xq, xk, xv, **kw):
    w, s, b, t, n = qkv_cat(a, kw.get("cf", 1))
    return PF.qmm([xq, xk, xv], w, s, b, t, n, **kw)


def fused_single(p, x, **kw):
    return PF.qmm([x], p.weight, p.scales, p.biases, single_tab(p, kw.get("cf", 1)), int(p.scales.shape[0]), **kw)


def close(y0, y1):
    eq = float(mx.mean(y0 == y1).item())
    a, b = y0.astype(mx.float32), y1.astype(mx.float32)
    rel = float(mx.max(mx.abs(a - b) / mx.max(mx.abs(a), axis=-1, keepdims=True)).item())
    return eq, rel


bad = 0
for m in (24, 48, 96):
    xs = [(0.5 * mx.random.normal((m, H))).astype(mx.bfloat16) for _ in range(3)]
    xo = (0.5 * mx.random.normal((m, int(a0.o_proj.weight.shape[1]) * 4))).astype(mx.bfloat16)
    for name, y0, y1 in (("sliding mixed in_proj", stock_mixed(a0, *xs), fused_mixed(a0, *xs)),
                         ("sliding mixed in_proj CF2", stock_mixed(a0, *xs), fused_mixed(a0, *xs, cf=2)),
                         ("full q/k/v CF2", stock_qkv(full[0], *xs), fused_qkv(full[0], *xs, cf=2)),
                         ("full q/k/v", stock_qkv(full[0], *xs), fused_qkv(full[0], *xs)),
                         ("unmixed in_proj", a0.in_proj(xs[0]), fused_single(a0.in_proj, xs[0])),
                         ("o_proj", a0.o_proj(xo), fused_single(a0.o_proj, xo))):
        eq, rel = close(y0, y1)
        ok = rel < 1e-2 and y0.shape == y1.shape
        bad += not ok
        print(f"{m} rows {name} {list(y1.shape)}: {eq:.2%} equal, max diff {rel:.1e}{'' if ok else '  <-- FAIL'}",
              flush=True)


def timed(fn, reps=7):
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(4))
        out.append((time.perf_counter() - t0) / 4)
    return sorted(out)[reps // 2]


def chain(mods, xs, f, dep_only=False):
    def run(n):
        prev = None
        for _ in range(n):
            for a in mods:
                ins = [x if prev is None else x + (0 * prev.reshape(-1)[:1]).astype(x.dtype) for x in xs]
                prev = ins[0] if dep_only else f(a, *ins)
        return prev
    return run


def per_visit(mods, xs, f):
    return 1e6 * (timed(chain(mods, xs, f)) - timed(chain(mods, xs, None, True))) / len(mods)


VARIANTS = [tuple(int(v) for v in s.split(":")) for s in (sys.argv[1:] or ["4:2:1:1", "4:2:1:2", "4:1:1:2", "4:3:1:2", "8:2:1:2"])]
for m in (24, 48, 96):
    xs = [(0.5 * mx.random.normal((m, H))).astype(mx.bfloat16) for _ in range(3)]
    xo = (0.5 * mx.random.normal((m, int(a0.o_proj.weight.shape[1]) * 4))).astype(mx.bfloat16)
    mx.eval(xs, xo)
    for name, mods, ins, f0, f1 in (
            ("sliding mixed in_proj", slid, xs, stock_mixed, fused_mixed),
            ("full q/k/v", full, xs, stock_qkv, fused_qkv),
            ("unmixed in_proj", [a.in_proj for a in slid], xs[:1], lambda p, x: p(x), fused_single),
            ("o_proj", [a.o_proj for a in attns], [xo], lambda p, x: p(x), fused_single)):
        t0 = per_visit(mods, ins, f0)
        line = f"{m} rows {name}: stock {t0:.1f} us"
        for s, rf, pf, cf in VARIANTS:
            t1 = per_visit(mods, ins, lambda a, *x, s=s, rf=rf, pf=pf, cf=cf: f1(a, *x, s=s, rf=rf, pf=pf, cf=cf))
            line += f"; S{s} RF{rf} PF{pf} CF{cf} {t1:.1f}"
        print(line, flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
