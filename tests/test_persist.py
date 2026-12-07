#!/usr/bin/env python3
"""One sliding visit through fastpath.run_sliding (6-10 kernels) and persist.run_visit (one
persistent kernel) on identical inputs: outputs, conv states and K/V writes must match.

  $OMLX_PY -I tests/test_persist.py
"""
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import fastpath as F  # noqa: E402
import persist as PS  # noqa: E402


class FakeState(dict):
    pass


def main():
    model, _ = db.load()
    db.install_kernels(model, "loopmix,moe,preproj")
    tm = model.model
    PS.install_text_model(tm)
    unit = lambda x: mx.fast.rms_norm(x, None, 1e-6)
    H = 2304
    worst = 0.0
    for visit in (1, 4, 6, 9, 12, 18, 27, 31, 42, 45):
        P = tm._fp_plans.get(visit)
        if P is None:
            continue
        looped = tm._schedule[visit][1] > 0
        for L in tuple(int(x) for x in __import__("os").environ.get("TL", "1,3").split(",")):
            mx.random.seed(visit * 10 + L)
            nb = P.idx // 6 + (0 if P.boundary else 1)
            h = (mx.random.normal((1, L, H)) * 3).astype(mx.bfloat16)
            blocks = [unit(mx.random.normal((1, L, H))) for _ in range(nb)]
            states = [mx.random.normal((1, 3, c)) for c in (P.dkv, P.dkv, H, H)]
            cap, n = 1536, 700
            kb = (mx.random.normal((1, 8, cap, 128)) * 0.1).astype(mx.bfloat16)
            vb = (mx.random.normal((1, 8, cap, 128)) * 0.1).astype(mx.bfloat16)
            params = mx.array([n, cap], dtype=mx.int32)
            msgs = None
            if looped:
                arr = unit(mx.random.normal((L, 48, H)))
                msgs = (arr, 48, 4 * tm._fp_core_pos[P.idx])
            mx.eval(h, blocks, states, kb, vb, params)
            # reference: fastpath kernels
            kb1, vb1 = mx.array(kb), mx.array(vb)
            kb1, vb1 = kb1 + 0, vb1 + 0
            mx.eval(kb1, vb1)
            b1 = list(blocks)
            ref_h, ref_st, ref_xp = F.run_sliding(P, tm._fp_scratch[visit], h, b1, tuple(states), kb1, vb1,
                                                 params, msgs, L)
            mx.eval(ref_h, ref_st, kb1, vb1, b1)
            # persistent
            kb2, vb2 = kb + 0, vb + 0
            mx.eval(kb2, vb2)
            st = FakeState()
            for s in range(4):
                st[2 + s] = states[s]
            b2 = list(blocks)
            got_h = PS.run_visit(P, tm._ps_states[visit], h, b2, st, 2, kb2, vb2, params, msgs, L)
            mx.eval(got_h, [st[2 + s] for s in range(4)], kb2, vb2, b2)
            d = lambda a, b: mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()
            errs = {"h": d(ref_h, got_h)}
            for s in range(4):
                errs[f"st{s}"] = d(ref_st[s], st[2 + s])
            errs["k"] = d(kb1[:, :, n:n + L], kb2[:, :, n:n + L])
            errs["v"] = d(vb1[:, :, n:n + L], vb2[:, :, n:n + L])
            if P.boundary:
                errs["hn"] = d(b1[-1], b2[-1])
            worst = max(worst, errs["h"])
            print(f"visit {visit:>2} layer {P.idx:>2} {'loop' if looped else 'plain'} L={L}: "
                  + " ".join(f"{k} {v:.1e}" for k, v in errs.items()))
    print("flags:", PS.error_flags(tm), "worst h err", worst)
    # chained timing: 40 visits of one plain (visit 1) or looped (visit 31) sliding visit, one row
    import os
    tv = int(os.environ.get("TV", "1"))
    P = tm._fp_plans[tv]
    tmsgs = None
    if tm._schedule[tv][1] > 0:
        tmsgs = (unit(mx.random.normal((1, 48, H))), 48, 4 * tm._fp_core_pos[P.idx])
        mx.eval(tmsgs[0])
    h = mx.random.normal((1, 1, H)).astype(mx.bfloat16)
    blocks = [unit(mx.random.normal((1, 1, H)))]
    kb = mx.zeros((1, 8, 2048, 128), dtype=mx.bfloat16)
    vb = mx.zeros((1, 8, 2048, 128), dtype=mx.bfloat16)
    params = mx.array([1000, 2048], dtype=mx.int32)
    st = FakeState()
    for s, c in enumerate((P.dkv, P.dkv, H, H)):
        st[2 + s] = mx.zeros((1, 3, c))
    states = tuple(st[2 + s] for s in range(4))
    mx.eval(h, blocks, kb, vb, states)

    def chain(fn, n=40):
        x = h
        for _ in range(n):
            x = fn(x)
        return x
    nbk = P.idx // 6 + (0 if P.boundary else 1)
    blocks = [unit(mx.random.normal((1, 1, H))) for _ in range(nbk)]
    mx.eval(blocks)
    f_fast = lambda x: F.run_sliding(P, tm._fp_scratch[tv], x, list(blocks), states, kb, vb, params, tmsgs, 1)[0]
    f_ps = lambda x: PS.run_visit(P, tm._ps_states[tv], x, list(blocks), st, 2, kb, vb, params, tmsgs, 1)
    for name, fn in (("fastpath", f_fast), ("persist", f_ps)):
        for _ in range(3):
            mx.eval(chain(fn))
        t = time.perf_counter()
        for _ in range(10):
            mx.eval(chain(fn))
        print(f"{name}: {1e6 * (time.perf_counter() - t) / 400:.1f} us per visit {tv} (chained)")


if __name__ == "__main__":
    main()
