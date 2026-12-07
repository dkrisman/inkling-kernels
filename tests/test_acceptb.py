#!/usr/bin/env python3
"""accept.verify_packets (batched acceptance) against accept.verify_packet per request with the same seeds:
packets must be identical, request by request (different logits shapes, top-p and temperature per request). Then
ms for B requests: per-request calls (as a batched step runs them today, logprobs per request) against one batched
call (logprobs once).

  $OMLX_PY -I tests/test_acceptb.py
"""
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import accept  # noqa: E402

V, K, C = 201024, 2, 32
rng = np.random.default_rng(7)


def batch(b):
    x = rng.standard_normal((b, K + 1, V)).astype(np.float32) * rng.uniform(1.5, 4.0, (b, 1, 1)).astype(np.float32)
    for i in range(b):
        x[i, :, rng.integers(0, V, 5)] += rng.uniform(5, 20)
    logits = mx.array(x).astype(mx.bfloat16)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    top = mx.argsort(-lp[:, :K], axis=-1)[..., :C]                      # q on each draft row's 32 best tokens
    qlogq = mx.log(mx.softmax(mx.random.normal((b, K, C)) * 2.0, axis=-1))
    drafts = top[..., 0].astype(mx.uint32)
    params = [(float(rng.choice([0.95, 0.9, 0.8, 0.99])), float(rng.choice([1.0, 0.7, 1.2]))) for _ in range(b)]
    seeds = mx.array(rng.integers(0, 2**32, (b, 2), dtype=np.uint64).astype(np.uint32))
    mx.eval(logits, lp, top, qlogq, drafts, seeds)
    return logits, lp, drafts, top.astype(mx.int32), qlogq, params, seeds


bad = 0
for b in (1, 5, 12):
    logits, lp, drafts, qids, qlogq, params, seeds = batch(b)
    pb = accept.verify_packets(lp, drafts, qids, qlogq, [p for p, _ in params], [t for _, t in params], seeds)
    for i in range(b):
        accept._next_seed = lambda i=i: [int(v) for v in seeds[i].tolist()]
        p1 = accept.verify_packet(lp[i], drafts[i], qids[i], qlogq[i], params[i][0], params[i][1])
        same = bool(mx.array_equal(pb[i], p1).item())
        bad += not same
        if not same:
            print(f"{b} requests, request {i}: batched {pb[i].tolist()} vs single {p1.tolist()}  <-- MISMATCH")
print(f"packet equality: {'ok' if bad == 0 else f'{bad} mismatches'}", flush=True)
accept._next_seed = accept.__dict__["_next_seed"]


def timed(fn, reps=15):
    out = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn())
        out.append(time.perf_counter() - t0)
    return 1e3 * sorted(out)[reps // 2]


import importlib  # noqa: E402
importlib.reload(accept)
for b in (8, 16, 32):
    logits, lp, drafts, qids, qlogq, params, seeds = batch(b)
    tps, tts = [p for p, _ in params], [t for _, t in params]

    def per_request():
        return mx.stack([accept.verify_packet(logits[i] - mx.logsumexp(logits[i], axis=-1, keepdims=True), drafts[i],
                                              qids[i], qlogq[i], tps[i], tts[i]) for i in range(b)])

    def batched():
        return accept.verify_packets(logits - mx.logsumexp(logits, axis=-1, keepdims=True), drafts, qids, qlogq, tps, tts)

    print(f"{b} requests: per request {timed(per_request):.2f} ms, batched {timed(batched):.2f} ms", flush=True)
print("PASS" if bad == 0 else "FAIL")
sys.exit(0 if bad == 0 else 1)
