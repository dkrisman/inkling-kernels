#!/usr/bin/env python3
"""draftbatch.sample_rows against draftfuse's single-request candidate kernels, row by row.

Every row of a batch (different shapes of logits: flat, peaked, long-tailed, -inf padding; different top-p and
temperature per row) must give the same token, candidate ids and q as draftfuse's two kernels on that row alone
with the same seed. draftfuse's own test (test_draftfuse.py) checks those against a reference distribution. Then
us per draft position for B rows: B single-request calls against one batched call.

  $OMLX_PY -I tests/test_draftbatch.py
"""
import os
import sys
import time
import types
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import draftbatch  # noqa: E402
import draftfuse as F  # noqa: E402

V = 201024
rng = np.random.default_rng(3)


def row(kind):
    x = rng.standard_normal(V).astype(np.float32)
    if kind == "peaked":
        x *= 4.0
        x[rng.integers(0, V, 3)] += 25.0
    elif kind == "tail":
        x = -np.log(np.arange(1, V + 1, dtype=np.float32)) * 1.2 + 0.1 * x
        rng.shuffle(x)
    elif kind == "pad":
        x *= 3.0
        x[200058:] = -np.inf
    return x


def single(sampler, lg, lse, seed):
    """draftfuse._sample with a given seed (same kernels, same template)."""
    keep = draftbatch._keep(sampler)
    top_p = float(sampler.top_p)
    K = F._cand_kernels()
    nt = 256
    cv, ci = K["a"](inputs=[lg.reshape(-1)], template=[("V", V), ("NBA", F.NBA), ("NT", nt), ("PER_TG", F.PER_TG)],
                    grid=(F.NBA * nt, 1, 1), threadgroup=(nt, 1, 1),
                    output_shapes=[(F.NBA * F.PER_TG,), (F.NBA * F.PER_TG,)], output_dtypes=[mx.float32, mx.int32])
    nc = F.NBA * F.PER_TG
    ns = 1 << (nc - 1).bit_length()
    return K["b"](inputs=[cv, ci, lse.reshape(-1), mx.array([top_p, 1.0 / float(sampler.temp)], dtype=mx.float32), seed],
                  template=[("V", V), ("NC", nc), ("NS", ns), ("NT", 1024), ("KEEPN", keep),
                            ("TOP_P_ON", int(0.0 < top_p < 1.0))],
                  grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
                  output_shapes=[(1,), (F.KEEP,), (F.KEEP,)], output_dtypes=[mx.int32, mx.int32, mx.float32])


kinds = ["flat", "peaked", "tail", "pad", "peaked", "flat", "tail"]
settings = [(0.95, 1.0), (0.9, 0.7), (0.95, 1.3), (0.5, 1.0), (1.0, 1.0), (0.95, 0.6), (0.8, 1.0)]
bad = 0
for trial in range(4):
    lg = mx.array(np.stack([row(k) for k in kinds]))
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)
    samplers = [types.SimpleNamespace(top_p=p, temp=t, top_k=0) for p, t in settings]
    seeds = mx.array(rng.integers(0, 2**32, (len(kinds), 2), dtype=np.uint64).astype(np.uint32))
    tok, ids, logq = draftbatch.sample_rows(samplers, lg, lse, seeds)
    for r in range(len(kinds)):
        t1, i1, q1 = single(samplers[r], lg[r:r + 1], lse[r], seeds[r])
        same = (int(tok[r].item()) == int(t1.item()) and bool(mx.all(ids[r] == i1).item())
                and bool(mx.all((logq[r] == q1) | (mx.isinf(logq[r]) & mx.isinf(q1))).item()))
        bad += not same
        if not same:
            print(f"trial {trial} row {r} ({kinds[r]}, top-p {settings[r][0]}, temp {settings[r][1]}): MISMATCH "
                  f"token {int(tok[r].item())} vs {int(t1.item())}")
print(f"row-by-row equality: {'ok' if bad == 0 else f'{bad} mismatches'}", flush=True)


def timed(fn, reps=15):
    out = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn())
        out.append(time.perf_counter() - t0)
    return sorted(out)[reps // 2]


for b in (8, 16, 32):
    lg = mx.array(np.stack([row(kinds[i % len(kinds)]) for i in range(b)]))
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)
    mx.eval(lg, lse)
    smp = [types.SimpleNamespace(top_p=0.95, temp=1.0, top_k=0)] * b
    t_single = timed(lambda: [F._sample(smp[i], lg[i:i + 1], lse[i]) for i in range(b)])
    t_batch = timed(lambda: draftbatch.sample_rows(smp, lg, lse))
    print(f"{b} rows, one draft position: {b} single-request samplers {1e3 * t_single:.2f} ms, batched {1e3 * t_batch:.2f} ms")
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
