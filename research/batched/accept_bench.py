#!/usr/bin/env python3
"""Batched-step acceptance cost (E82): oMLX's per-request verify (accept.py's kernels per request, as a batched step
runs it today) against one-launch-per-kernel variants, on synthetic logits (no model load).

  $OMLX_PY -I research/batched/accept_bench.py [B ...]     (default 8 16 32; k = 2 drafts, 3 rows per request)
"""
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import accept  # noqa: E402

V, K, C = 201024, 2, 64
BS = [int(b) for b in sys.argv[1:]] or [8, 16, 32]


def logprobs(x):
    return x - mx.logsumexp(x, axis=-1, keepdims=True)


def timed(fn, reps=15):
    out = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        y = fn()
        t1 = time.perf_counter()
        mx.eval(y)
        t2 = time.perf_counter()
        out.append((t2 - t0, t1 - t0))
    out.sort()
    return out[reps // 2]


mx.random.seed(1)
for B in BS:
    logits = (2.5 * mx.random.normal((B, K + 1, V))).astype(mx.bfloat16)
    drafts = mx.random.randint(0, V, (B, K)).astype(mx.int32)
    qids = mx.random.randint(0, V, (B, K, C)).astype(mx.int32)
    qids = mx.concatenate([drafts[..., None], qids[..., 1:]], axis=-1)
    qlogq = logprobs(mx.random.normal((B, K, C)))
    mx.eval(logits, drafts, qids, qlogq)

    def per_request():
        return mx.stack([accept.verify_packet(logprobs(logits[i]), drafts[i], qids[i], qlogq[i], 0.95, 1.0)
                         for i in range(B)])

    def lp_once():
        lp = logprobs(logits)
        return mx.stack([accept.verify_packet(lp[i], drafts[i], qids[i], qlogq[i], 0.95, 1.0) for i in range(B)])

    def lp_only():
        return [logprobs(logits[i]).astype(mx.float32) for i in range(B)]

    def lp_batched():
        return logprobs(logits).astype(mx.float32)

    for name, fn in (("per request (today)", per_request), ("logprobs once, verify per request", lp_once),
                     ("logprobs per request only", lp_only), ("logprobs batched only", lp_batched)):
        t, host = timed(fn)
        print(f"{B} requests {name}: {1e3 * t:.2f} ms (host build {1e3 * host:.2f})", flush=True)
