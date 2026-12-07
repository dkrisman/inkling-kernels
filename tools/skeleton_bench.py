#!/usr/bin/env python3
"""What would a decode step of K big kernels per layer visit cost? (no model involved)

Each layer visit is a chain of K custom kernels that stream the visit's real byte
budget (projections, experts, attention window, controllers) with realistic
threadgroup counts; every kernel reads the previous kernel's output, so the chain
is serial like the model's. 48 visits + an LM-head-sized read, run through the
same async pipeline as decode_bench.py.

  $OMLX_PY -I tools/skeleton_bench.py
"""
import argparse
import time

import mlx.core as mx

SRC = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    float seed = prev[tg % NPREV];
    const device uint4* w4 = (const device uint4*)w + (size_t)tg * CHUNK;
    // dequant-like ALU per 16-byte load (8-bit codes x activation), so DVFS sees a qmv,
    // not a pure copy (a pure stream gets clocked down to ~500 MHz and ~340 GB/s)
    float acc = 0.0f;
    for (uint i = tid; i < CHUNK; i += 256) {
        uint4 v = w4[i];
        uint q[4] = {v.x, v.y, v.z, v.w};
        for (int u = 0; u < 4; ++u)
            acc += seed * float(q[u] & 0xff) + seed * float((q[u] >> 8) & 0xff)
                 + seed * float((q[u] >> 16) & 0xff) + seed * float(q[u] >> 24);
    }
    acc = simd_sum(acc);
    threadgroup float red[8];
    if (thread_index_in_simdgroup == 0) red[simdgroup_index_in_threadgroup] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0;
        for (int j = 0; j < 8; ++j) t += red[j];
        out[tg] = seed * 0.5f + t * 1e-30f;
    }
"""
_k = mx.fast.metal_kernel(name="skel_stream", input_names=["prev", "w"], output_names=["out"], source=SRC)

MB = 1 << 20
# (bytes, threadgroups) per stage. Base visit ~= 70 MB like the real model.
PLANS = {
    # ~today's chain length: many small dependent kernels around the big ones
    "k30": [(0.05 * MB, 1)] * 6 + [(20 * MB, 640)] + [(0.05 * MB, 88)] * 4 + [(4 * MB, 96)]
    + [(0.05 * MB, 8)] * 4 + [(7 * MB, 288)] + [(0.05 * MB, 8)] * 5 + [(1.2 * MB, 16)]
    + [(0.05 * MB, 8)] * 2 + [(24 * MB, 1152)] + [(12 * MB, 576)] + [(0.05 * MB, 8)] * 4,
    "k11": [(1.8 * MB, 24), (1.8 * MB, 108), (20 * MB, 640), (0.1 * MB, 88), (4 * MB, 96),
            (7 * MB, 288), (0.6 * MB, 8), (0.6 * MB, 36), (1.2 * MB, 16), (24 * MB, 1152),
            (12 * MB, 576)],
    "k7": [(20 * MB, 640), (0.1 * MB, 88), (4 * MB, 96), (7 * MB, 288), (1.2 * MB, 16),
           (24 * MB, 1152), (12 * MB, 576)],
    "k5": [(20 * MB, 640), (4 * MB, 96), (8.2 * MB, 288), (24 * MB, 1152), (12 * MB, 576)],
    "k3": [(24 * MB, 640), (8.2 * MB, 288), (36 * MB, 1152)],
}


def build(plan, visits):
    stages = []
    for v in range(visits):
        for nbytes, ntg in plan:
            chunk = max(1, int(nbytes) // 16 // ntg)
            stages.append((mx.zeros((ntg * chunk * 4,), dtype=mx.uint32), ntg, chunk))
    lm = mx.zeros((490 * MB // 4,), dtype=mx.uint32)
    mx.eval([s[0] for s in stages], lm)
    return stages, lm


def step(stages, lm, x):
    for w, ntg, chunk in stages:
        x = _k(inputs=[x, w], template=[("CHUNK", chunk), ("NPREV", x.size)],
               grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
               output_shapes=[(ntg,)], output_dtypes=[mx.float32])[0]
    chunk = lm.size // 4 // 4096
    x = _k(inputs=[x, lm], template=[("CHUNK", chunk), ("NPREV", x.size)],
           grid=(4096 * 256, 1, 1), threadgroup=(256, 1, 1),
           output_shapes=[(4096,)], output_dtypes=[mx.float32])[0]
    return mx.sum(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="k30,k11,k7,k5,k3")
    ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()
    for name in a.plans.split(","):
        plan = PLANS[name]
        stages, lm = build(plan, 48)
        x = mx.zeros((8,))
        for _ in range(5):
            mx.eval(step(stages, lm, x))
        t0 = time.perf_counter()
        nxt = step(stages, lm, x)
        mx.async_eval(nxt)
        tb = 0.0
        for _ in range(a.steps):
            y = nxt
            t1 = time.perf_counter()
            nxt = step(stages, lm, y.reshape(1))
            tb += time.perf_counter() - t1
            mx.async_eval(nxt)
            y.item()
        mx.eval(nxt)
        dt = (time.perf_counter() - t0) / (a.steps + 1)
        # GPU-only: one step, synchronous
        t1 = time.perf_counter()
        for _ in range(10):
            mx.eval(step(stages, lm, x))
        sync = (time.perf_counter() - t1) / 10
        gb = (sum(b for b, _ in plan) * 48 + 490 * MB) / 1e9
        print(f"{name}: {len(plan)} kernels/visit, {len(plan) * 48 + 2} nodes, {gb:.2f} GB/step: "
              f"pipelined {1000 * dt:.2f} ms/step ({1 / dt:.0f} tok/s), sync {1000 * sync:.2f} ms, "
              f"build {1000 * tb / a.steps:.2f} ms")
        del stages, lm


if __name__ == "__main__":
    main()
