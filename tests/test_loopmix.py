#!/usr/bin/env python3
"""Correctness + microbenchmark of loopmix against the stock _mix_messages, on real weights.

  $OMLX_PY -I tests/test_loopmix.py
"""

import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import loopmix  # noqa: E402


def bench(fn, *args, iters=200):
    for _ in range(10):
        mx.eval(fn(*args))
    t = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn(*args))
    return 1e6 * (time.perf_counter() - t) / iters


def main():
    from omlx.patches.inkling2 import model as M

    ref = M._mix_messages
    model, _ = db.load()
    layer = next(l for l in model.model.layers if "loop_down" in l)
    down, gf = layer.loop_down, layer.loop_gain_forget
    assert loopmix.convert_layer(layer), "controller weights are not exactly bf16"
    dt, g16 = layer.__dict__["_ik_loop"]    # the kernel layouts live beside oMLX's weights (convert_layer)
    mx.random.seed(0)
    worst = 0.0
    for n, sl in ((3, slice(0, 3)), (1, slice(3, 4))):
        for rows in (1, 5, 16):
            # activations with realistic spread (unit-RMS-ish sources with outliers)
            x = mx.random.normal((n, 1, rows, 2304)) * mx.random.uniform(0.5, 3.0, (n, 1, rows, 1))
            m = mx.random.normal((n, 1, rows, 2304)) * 2.0
            want = ref(x, m, down[sl], gf[sl])
            got = loopmix.mix_messages(x, m, dt[sl], g16[sl])
            err = mx.max(mx.abs(want - got)).item()
            scale = mx.max(mx.abs(want)).item()
            rel = err / scale
            worst = max(worst, rel)
            # row independence: row 0 of a multi-row call == a 1-row call
            one = loopmix.mix_messages(x[:, :, :1], m[:, :, :1], dt[sl], g16[sl])
            same = mx.array_equal(one, got[:, :, :1]).item()
            print(f"N={n} rows={rows:>2}: max abs err {err:.2e} (rel {rel:.2e}), row-exact={same}")
    for n, sl in ((3, slice(0, 3)), (1, slice(3, 4))):
        x = mx.random.normal((n, 1, 1, 2304))
        m = mx.random.normal((n, 1, 1, 2304))
        cref = mx.compile(ref)
        t_ref = bench(cref, x, m, down[sl], gf[sl])
        t_new = bench(loopmix.mix_messages, x, m, dt[sl], g16[sl])
        print(f"decode N={n}: stock {t_ref:.1f} us/call (compiled), fused {t_new:.1f} us/call")
    print("PASS" if worst < 2e-3 else "FAIL", f"worst rel err {worst:.2e}")


if __name__ == "__main__":
    main()
