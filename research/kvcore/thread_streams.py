#!/usr/bin/env python3
"""What an MLX array and a compiled function keep of the thread that made them. No model; a second or two.

  $OMLX_PY -I research/kvcore/thread_streams.py

MLX gives each thread its own GPU stream, and an operation runs on the stream of the thread that built it. This
script shows the four facts the lanes (INKLING_CONC=cycles, worker threads beside oMLX's engine thread) depend on,
on the MLX the interpreter has (NOTES E160):
  1. a compiled function is traced per thread: one thread's trace does not run on another's stream;
  2. a lazy array made on one thread cannot be evaluated on another; once evaluated, any thread can use it;
  3. a compiled function traced while it reads such a lazy array keeps the lazy node: on that thread, for that
     input shape, it fails for good, also after the array itself has been evaluated;
  4. so a cache filled on first use has to evaluate what it keeps where it builds it, also inside a trace
     (mx.eval of an array that does not depend on the trace's inputs is allowed there).
Each line says what is expected; the script exits 1 when the installed MLX behaves otherwise.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import mlx.core as mx

A = ThreadPoolExecutor(1, thread_name_prefix="engine")
B = ThreadPoolExecutor(1, thread_name_prefix="lane")
C = ThreadPoolExecutor(1, thread_name_prefix="lane2")
on = lambda pool, fn, *a: pool.submit(fn, *a).result()
stream = lambda: str(mx.default_stream(mx.default_device()))
odd = []


def attempt(label, fn, want=True):
    try:
        mx.eval(fn())
        ok, why = True, ""
    except Exception as e:                                           # noqa: BLE001
        ok, why = False, ": " + str(e)[:60]
    mark = "as expected" if ok == want else "NOT EXPECTED"
    if ok != want:
        odd.append(label)
    print(f"  {'ok  ' if ok else 'fail'}  {label} ({mark}){why}")


print(f"mlx {mx.__version__}; engine {on(A, stream)}; lane {on(B, stream)}; second lane {on(C, stream)}")
w = mx.random.normal((4, 8))
mx.eval(w)
x = lambda *shape: mx.ones(shape)

print("1. a compiled function traced on one thread, called on another")
f = mx.compile(lambda v: v * 2 + 1)
on(A, attempt, "engine traces and runs", lambda: f(x(2, 8)))
on(B, attempt, "lane, the same shape", lambda: f(x(2, 8)))
on(B, attempt, "lane, a new shape", lambda: f(x(3, 8)))
on(A, attempt, "engine, the lane's shape", lambda: f(x(3, 8)))

print("2. a lazy slice made on the engine thread")
box = {}
on(A, lambda: box.__setitem__("c", w[:3]))
on(B, attempt, "lane uses it", lambda: x(3, 8) + box["c"], False)
on(A, lambda: mx.eval(box["c"]))
on(B, attempt, "lane uses it after the engine thread evaluated it", lambda: x(3, 8) + box["c"])

print("3. the lazy slice read by a compiled function that a lane traces")
on(A, lambda: box.__setitem__("c", w[:3]))
g = mx.compile(lambda v: v + box["c"])
on(B, attempt, "lane traces while the slice is lazy", lambda: g(x(3, 8)), False)
on(A, lambda: mx.eval(box["c"]))
on(B, attempt, "lane, the slice itself, now evaluated", lambda: x(3, 8) + box["c"])
on(B, attempt, "lane, the compiled function, same shape", lambda: g(x(3, 8)), False)
on(B, attempt, "lane, the compiled function, a new shape", lambda: g(x(1, 3, 8)))
on(C, attempt, "second lane, the first shape", lambda: g(x(3, 8)))
on(A, attempt, "engine, the first shape", lambda: g(x(3, 8)))

for evaluated in (False, True):
    print(f"4. a cache filled inside a trace on the engine thread, {'evaluated where it is built' if evaluated else 'left lazy'}")
    keep = {}

    def h(v, use, evaluated=evaluated, keep=keep):
        c = keep.get("c")
        if c is None:
            c = w[:3]
            if evaluated:
                mx.eval(c)
            keep["c"] = c
        return v + c if use else v * 1.0

    h_no, h_yes = mx.compile(lambda v: h(v, False)), mx.compile(lambda v: h(v, True))
    on(A, attempt, "engine traces a call that fills the cache and does not use it", lambda: h_no(x(3, 8)))
    on(B, attempt, "lane traces a call that uses it", lambda: h_yes(x(3, 8)), evaluated)
    on(A, attempt, "engine traces a call that uses it", lambda: h_yes(x(3, 8)))
    on(B, attempt, "lane, the same call again", lambda: h_yes(x(3, 8)), evaluated)

print("as expected throughout" if not odd else f"NOT AS EXPECTED: {len(odd)} lines")
sys.exit(1 if odd else 0)
