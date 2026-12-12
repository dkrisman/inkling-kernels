#!/usr/bin/env python3
"""batchattn.attention against oMLX's kernels.gqa_flash_decode_attention, bit for bit, and their speed.

  $OMLX_PY -I tests/test_batchattn.py          (random BF16 inputs at Inkling 2 Mini's shapes: 24 query heads, 8 KV heads)
  TEST_HQ=48 $OMLX_PY -I tests/test_batchattn.py    (Inkling 2 Small: 48 query heads)

Batches of 1 (left-padded) to 32 sequences, 2-4 query rows, cache lengths from below one tile to past the
1024-key window, ragged left padding, sliding (window 1024) and full attention. Then the time per call at
the batched verify forward's shape (3 rows, ~1-2k context) for 8 / 16 / 24 / 32 sequences.
"""
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import batchattn  # noqa: E402
from omlx.patches.inkling2 import kernels as KN  # noqa: E402

try:                    # the kernel is oMLX 0.8.4's decode kernel with substitutions, each asserted to match
    batchattn._source(KN._DECODE_PART_SOURCE)
except AssertionError:
    print("SKIP: this oMLX's decode kernel is not 0.8.4's; batchkern leaves batchattn off here (oMLX 0.8.5 on has its "
          "own shared-tile verify kernel)")
    sys.exit(0)
HQ, HKV, D = int(os.environ.get("TEST_HQ", "24")), 8, 128
mx.random.seed(7)


def inputs(b, length, s, window, pad):
    q = mx.random.normal((b, HQ, length, D)).astype(mx.bfloat16)
    k = mx.random.normal((b, HKV, s, D)).astype(mx.bfloat16)
    v = mx.random.normal((b, HKV, s, D)).astype(mx.bfloat16)
    r = window if window else 1024
    rel = (0.1 * mx.random.normal((b, length, HQ, r))).astype(mx.bfloat16)
    sink = mx.random.normal((b, length, HQ)).astype(mx.bfloat16)
    lp = None
    if pad:
        lp = mx.array([(i * 37) % max(1, s - length) for i in range(b)], dtype=mx.int32)
    return q, k, v, rel, sink, lp


bad = total = 0
for b in (1, 4, 16, 32):
    for length in (2, 3, 4):
        for s in (9, 300, 1030, 2100):
            for window in (1024, 0):
                for pad in (False, True):
                    if b == 1 and not pad:
                        continue
                    q, k, v, rel, sink, lp = inputs(b, length, s, window, pad)
                    x = KN.gqa_flash_decode_attention(q, k, v, rel, sink, scale=D ** -0.5, window=window,
                                                      left_padding=lp)
                    y = batchattn.attention(q, k, v, rel, sink, scale=D ** -0.5, window=window, left_padding=lp)
                    mx.eval(x, y)
                    total += 1
                    if not bool(mx.array_equal(x, y).item()):
                        bad += 1
                        diff = float(mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item())
                        print(f"differs: b {b} rows {length} keys {s} window {window} pad {pad}: max |diff| {diff:.3g}")
print(f"{total - bad} of {total} cases bit-identical")


def timed(fn, args, n=48, reps=7):
    out = []
    for _ in range(reps):
        mx.eval(fn(*args))
        t0 = time.perf_counter()
        ys = [fn(*args) for _ in range(n)]
        mx.eval(ys)
        out.append((time.perf_counter() - t0) / n * 1e6)
    return sorted(out)[reps // 2]


for b in (8, 16, 24, 32):
    q, k, v, rel, sink, lp = inputs(b, 3, 1600, 1024, True)
    f0 = lambda *a: KN.gqa_flash_decode_attention(*a[:5], scale=D ** -0.5, window=1024, left_padding=a[5])  # noqa: E731
    f1 = lambda *a: batchattn.attention(*a[:5], scale=D ** -0.5, window=1024, left_padding=a[5])  # noqa: E731
    t0, t1 = timed(f0, (q, k, v, rel, sink, lp)), timed(f1, (q, k, v, rel, sink, lp))
    print(f"{b} sequences x 3 rows, 1600 keys, sliding: oMLX {t0:.1f} us, shared tile {t1:.1f} us per call")
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
