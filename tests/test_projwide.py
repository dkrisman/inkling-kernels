#!/usr/bin/env python3
"""projwide.qmm (prototype) against oMLX's stock projections and projfuse.qmm on Inkling 2 Mini's real
8-bit weights: closeness, then us per visit (dependent chain over the layers' own weights, cold).

  $OMLX_PY -I tests/test_projwide.py [rows ...]      (default 48 64 96 128; variants VARIANTS="1:1,2:1,1:2" as SK:CF)
"""
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import projfuse as PF  # noqa: E402
import projwide as PW  # noqa: E402

ROWS = [int(r) for r in sys.argv[1:]] or [48, 64, 96, 128]
VARIANTS = [tuple(int(v) for v in s.split(":")) for s in os.environ.get("VARIANTS", "1:1,2:1,1:2").split(",")]
model, tok = db.load()
attns = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Attention"]
slid = [a for a in attns if a.sliding]
full = [a for a in attns if not a.sliding]
head = model.lm_head if hasattr(model, "lm_head") else model.language_model.lm_head
a0 = slid[0]
H = int(a0.in_proj.weight.shape[1]) * 4
HO = int(a0.o_proj.weight.shape[1]) * 4
print(f"lm_head {type(head).__name__} {getattr(head, 'bits', None)}b N {head.scales.shape[0]}; o_proj K {HO}")
mx.random.seed(5)
_TABS = {}


def tab(key, segs, cf):
    t = _TABS.get((key, cf))
    if t is None:
        t = _TABS[(key, cf)] = PF.tiles(segs, cf)
    return t


def mixed_segs(a):
    n = int(a.in_proj.scales.shape[0])
    c0, c1, c2 = a._cuts[:3]
    return [(0, c0, 0), (c0, c1, 1), (c1, c2, 2), (c2, n, 0)]


_CAT = {}


def qkv_cat(a):
    c = _CAT.get(id(a))
    if c is None:
        ps = (a.q_proj, a.k_proj, a.v_proj)
        w, s, b = (mx.concatenate([p[k] for p in ps], axis=0) for k in ("weight", "scales", "biases"))
        n = [int(p.scales.shape[0]) for p in ps]
        mx.eval(w, s, b)
        c = _CAT[id(a)] = (w, s, b, [(0, n[0], 0), (n[0], n[0] + n[1], 1), (n[0] + n[1], sum(n), 2)], sum(n))
    return c


def stock_mixed(a, xq, xk, xv):
    from omlx.patches.inkling2 import model as M
    c0, c1, c2 = a._cuts[:3]
    return mx.concatenate([M._project_slice(a.in_proj, xq, 0, c0), M._project_slice(a.in_proj, xk, c0, c1),
                           M._project_slice(a.in_proj, xv, c1, c2), M._project_slice(a.in_proj, xq, c2, None)], -1)


def k_mixed(fn, cf):
    def run(a, xq, xk, xv):
        p = a.in_proj
        return fn([xq, xk, xv], p.weight, p.scales, p.biases, tab(id(a), mixed_segs(a), cf), int(p.scales.shape[0]))
    return run


def k_qkv(fn, cf):
    def run(a, xq, xk, xv):
        w, s, b, segs, n = qkv_cat(a)
        return fn([xq, xk, xv], w, s, b, tab(("qkv", id(a)), segs, cf), n)
    return run


def k_single(fn, cf):
    def run(p, x):
        n = int(p.scales.shape[0])
        return fn([x], p.weight, p.scales, p.biases, tab(("one", id(p)), [(0, n, 0)], cf), n)
    return run


def stock_qkv(a, xq, xk, xv):
    return mx.concatenate([a.q_proj(xq), a.k_proj(xk), a.v_proj(xv)], -1)


def tg_bytes(m, sk, cf):
    ms = -(-m // 16)
    return 2 * sk * 32 * cf * 72 * 2 + (max(sk - 1, 0) * ms or 1) * 2 * cf * 8 * 32 * 4


def wide(sk, cf):
    return lambda xs, w, s, b, t, n: PW.qmm(xs, w, s, b, t, n, sk=sk, cf=cf)


def fused(xs, w, s, b, t, n):
    return PF.qmm(xs, w, s, b, t, n)


def close(y0, y1):
    eq = float(mx.mean(y0 == y1).item())
    a, b = y0.astype(mx.float32), y1.astype(mx.float32)
    return eq, float(mx.max(mx.abs(a - b) / mx.max(mx.abs(a), axis=-1, keepdims=True)).item())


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


bad = 0
for m in ROWS:
    xs = [(0.5 * mx.random.normal((m, H))).astype(mx.bfloat16) for _ in range(3)]
    xo = (0.5 * mx.random.normal((m, HO))).astype(mx.bfloat16)
    mx.eval(xs, xo)
    cases = [("sliding mixed in_proj", slid, xs, stock_mixed, k_mixed),
             ("full q/k/v", full, xs, stock_qkv, k_qkv),
             ("unmixed in_proj", [a.in_proj for a in slid], xs[:1], lambda p, x: p(x), k_single),
             ("o_proj", [a.o_proj for a in attns], [xo], lambda p, x: p(x), k_single),
             ("lm_head", [head] * 3, xs[:1], lambda p, x: p(x), k_single)]
    for name, mods, ins, f0, mk in cases:
        y0 = f0(mods[0], *ins)
        line = f"{m} rows {name}: stock {per_visit(mods, ins, f0):.1f} us; projfuse {per_visit(mods, ins, mk(fused, 1)):.1f}"
        for sk, cf in VARIANTS:
            if tg_bytes(m, sk, cf) > 32768 or -(-m // 16) * sk > 32:
                continue
            f1 = mk(wide(sk, cf), cf)
            eq, rel = close(y0, f1(mods[0], *ins))
            ok = rel < 1e-2
            bad += not ok
            line += f"; SK{sk} CF{cf} {per_visit(mods, ins, f1):.1f} ({eq:.2%} eq{'' if ok else ' FAIL ' + f'{rel:.1e}'})"
        print(line, flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
