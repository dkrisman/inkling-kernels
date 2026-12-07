#!/usr/bin/env python3
"""Skeleton of a persistent decode step: ONE kernel runs every phase of every layer visit,
with a grid-wide barrier (device atomic counter) between phases, versus one kernel per phase.

Phases stream the same per-visit byte budget as skeleton_bench.py's plans, with the same
dequant-like ALU work. All threadgroups must be co-resident (80 GPU cores on M5 Ultra).

  $OMLX_PY -I skeleton_persistent.py
"""
import argparse
import time

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools"]

import skeleton_bench as sb

SRC = """
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    device atomic_uint* cnt = (device atomic_uint*)counter;
    float seed = 1.0f;
    float total = 0.0f;
    uint base_target = atomic_load_explicit(cnt + 1, memory_order_relaxed);   // epoch base
    for (uint ph = 0; ph < NPH; ++ph) {
        uint off = meta[2 * ph], chunk = meta[2 * ph + 1];     // uint4 units per TG
        const device uint4* w4 = (const device uint4*)w + off + (size_t)tg * chunk;
        float acc = 0.0f;
        for (uint i = tid; i < chunk; i += 256) {
            uint4 v = w4[i];
            uint q[4] = {v.x, v.y, v.z, v.w};
            for (int u = 0; u < 4; ++u)
                acc += seed * float(q[u] & 0xff) + seed * float((q[u] >> 8) & 0xff)
                     + seed * float((q[u] >> 16) & 0xff) + seed * float(q[u] >> 24);
        }
        total += simd_sum(acc);
        // grid barrier
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
            uint target = (ph + 1) * NTG;
            while (atomic_load_explicit(cnt, memory_order_relaxed) < target) {}
        }
        threadgroup_barrier(mem_flags::mem_device);
        seed = seed * 0.999f;
    }
    if (tid == 0) out[tg] = total;
    // last threadgroup out resets the counter for the next launch
    if (tid == 0) {
        uint done = atomic_fetch_add_explicit(cnt + 2, 1u, memory_order_relaxed);
        if (done == NTG - 1) {
            atomic_store_explicit(cnt, 0u, memory_order_relaxed);
            atomic_store_explicit(cnt + 2, 0u, memory_order_relaxed);
        }
    }
"""
_k = mx.fast.metal_kernel(name="skel_persistent", input_names=["w", "meta", "counter"], output_names=["out"],
                          source=SRC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", default="k7,k11,k30")
    ap.add_argument("--ntg", default="80,160,240")
    ap.add_argument("--steps", type=int, default=50)
    a = ap.parse_args()
    MB = sb.MB
    for name in a.plans.split(","):
        plan = sb.PLANS[name] * 48 + [(490 * MB, 4096)]
        total_u4 = sum(int(b) // 16 for b, _ in plan)
        w = mx.zeros((total_u4 * 4 + 1024,), dtype=mx.uint32)
        mx.eval(w)
        for ntg in map(int, a.ntg.split(",")):
            meta, off = [], 0
            for b, _ in plan:
                chunk = max(1, int(b) // 16 // ntg)
                meta += [off, chunk]
                off += chunk * ntg
            meta = mx.array(meta, dtype=mx.uint32)
            counter = mx.zeros((1024,), dtype=mx.uint32)
            mx.eval(meta, counter)
            run = lambda: _k(inputs=[w, meta, counter], template=[("NPH", len(plan)), ("NTG", ntg)],
                             grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
                             output_shapes=[(ntg,)], output_dtypes=[mx.float32])[0]
            for _ in range(3):
                mx.eval(run())
            t = time.perf_counter()
            for _ in range(a.steps):
                mx.eval(run())
            dt = (time.perf_counter() - t) / a.steps
            print(f"{name}: persistent, {ntg} TGs, {len(plan)} phases: {1000 * dt:.2f} ms/step ({1 / dt:.0f} tok/s)")
        del w


if __name__ == "__main__":
    main()
