#!/usr/bin/env python3
"""MLX alone: what a filter of a batch's window states costs with and without buffers of the new size in MLX's pool
(NOTES E162). 80 arrays [13, 8, 572, 128] bf16; needs about 5 GB.

  $OMLX_PY -I research/kvcore/alloc_timing.py
"""
import time
import mlx.core as mx
B, H, T, D, N = 13, 8, 572, 128, 80
arrs = [mx.random.normal((B, H, T, D)).astype(mx.bfloat16) for _ in range(N)]
mx.eval(arrs)
print("mlx", mx.__version__, "arrays MB", sum(a.nbytes for a in arrs) / 2**20)
idx = mx.array([0, 1, 2, 12, 4, 5, 6, 7, 8, 9, 10, 11])
def run(label, fn, clear):
    ts = []
    for _ in range(5):
        if clear:
            mx.synchronize(); mx.clear_cache()
        t0 = time.perf_counter(); out = fn(); mx.eval(out); mx.synchronize(); ts.append(1000 * (time.perf_counter() - t0)); del out
    print(f"{label:74s} {min(ts):7.1f} ms (median {sorted(ts)[2]:.1f}); pool {mx.get_cache_memory() / 2**20:.0f} MB")
run("gather to 12 rows, one evaluation, pool emptied first", lambda: [a[idx] for a in arrs], True)
run("gather to 12 rows, one evaluation, pool holds buffers of that size", lambda: [a[idx] for a in arrs], False)
def per_layer():
    out = []
    for a in arrs:
        b = a[idx]; mx.eval(b); out.append(b)
    return out
run("gather to 12 rows, evaluated array by array, pool emptied first", per_layer, True)
run("gather to 12 rows, evaluated array by array, pool holds the size", per_layer, False)
W = 1024
def roomy():
    out = []
    for a in arrs:
        z = mx.zeros((12, H, T + W, D), dtype=mx.bfloat16)
        z[:, :, :T] = a[:12]
        z[3, :, :T] = a[12]
        out.append(z)
    return out
run("12 rows written into a buffer with room for 1,024 more keys, pool emptied", roomy, True)
run("the same, pool holds the size", roomy, False)
def recut():
    out = []
    for a in arrs:
        z = mx.zeros((13, H, T + W, D), dtype=mx.bfloat16)
        z[:, :, :T] = a
        out.append(z)
    return out
run("re-cut of 13 rows into a buffer with room (the next append), pool emptied", recut, True)
