#!/usr/bin/env python3
"""kvcore: where the packed decode path's fixed cost per full-attention visit goes.

A verify block's visit over a packed cache is three dispatches (kvattn.attention: the records' part kernel, oMLX's
bf16 part kernel on the 1,024-row tail, the fold). Timed here: each of them alone, the whole visit, and the dense
paths at the same context (`live`: what production runs under PACK_MIN; `flash`: oMLX's bf16 flash decode), once
per evaluation and eight in one evaluation (a decode cycle evaluates its 8 full-attention visits in one graph, so
the per-evaluation overhead is paid once). `null` is a kernel that writes one value: the cost of a dispatch.
Median ms per visit.

  $OMLX_PY -I research/kvcore/bench_fixed.py [--sizes 33000,45000,66000,131072] [--rows 3] [--profile fit4] [--n 25]
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("INKLING_VATTN_ATTN", "omlx")
root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root)]
import mlx.core as mx  # noqa: E402

import kvattn  # noqa: E402
import kvcore  # noqa: E402
import vattn  # noqa: E402
from omlx.patches.inkling2 import kernels as KN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default="33000,45000,66000,131072")
ap.add_argument("--rows", default="3")
ap.add_argument("--profile", default="fit4")
ap.add_argument("--n", type=int, default=25)
ap.add_argument("--only", default="")
ap.add_argument("--chunk", type=int, default=0, help="keys per partial of the records kernel (default: as configured)")
ap.add_argument("--tail-chunk", type=int, default=0)
ap.add_argument("--auto", action="store_true", help="INKLING_KV_CHUNK=auto")
ap.add_argument("--fold", default="", help="serial | tree (default: as configured)")
ap.add_argument("--fold-k", type=int, default=0)
a = ap.parse_args()
kvattn.REC_CHUNK, kvattn.TAIL_CHUNK, kvattn.AUTO = a.chunk, a.tail_chunk, a.auto or kvattn.AUTO
kvattn.FOLD = a.fold or ("tree" if kvattn.AUTO else kvattn.FOLD)
kvattn.FOLD_K = a.fold_k
HQ, HKV, D, R, SCALE = 24, 8, 128, 1024, 0.0883
print(f"host load {os.getloadavg()[0]:.2f}; tensor units {KN.is_nax_available()}; fold {kvattn.FOLD}; keys per partial "
      f"{'by the number of records' if kvattn.AUTO and not kvattn.REC_CHUNK else kvattn.rec_chunk(0)} (records), {kvattn.tail_chunk()} (tail)", flush=True)
NULL = mx.fast.metal_kernel(name="ik_null", input_names=["x"], output_names=["y"], source="y[0] = x[0];")


def timed(fn, n, reps):
    """Median ms per call of `fn`, `reps` calls built into one evaluation."""
    for _ in range(3):
        mx.eval([fn() for _ in range(reps)])
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval([fn() for _ in range(reps)])
        ts.append((time.perf_counter() - t0) / reps)
    return statistics.median(ts) * 1e3


for S in [int(x) for x in a.sizes.split(",")]:
    mx.random.seed(S)
    k = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    mx.eval(k, v)
    for L in [int(x) for x in a.rows.split(",")]:
        q = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        rel = (mx.random.normal((1, L, HQ, R)) * 2).astype(mx.bfloat16)
        sink = (mx.random.normal((1, L, HQ)) * 2).astype(mx.bfloat16)
        kc, vc = kvcore.profile(a.profile)
        c = kvcore.PackedKV(kc, vc, pack_min=0, tail=1024, mirror=False)
        c.update_and_fetch(k[..., :S - L, :], v[..., :S - L, :])
        c.flush()
        c.append(k[..., S - L:, :], v[..., S - L:, :])
        tk, tv = c.tk[..., :c.T, :], c.tv[..., :c.T, :]
        (po, pm, pl), ns_p = kvattn.packed_parts(q, c, SCALE)
        (to, tm, tl), ns_t = kvattn.tail_parts(q, tk, tv, rel, SCALE, c.P)
        one = mx.array([1.0])
        mx.eval(q, rel, sink, c.pk, c.pv, tk, tv, po, pm, pl, to, tm, tl, one)

        def fold():
            return kvattn.fold(po, pm, pl, ns_p, to, tm, tl, ns_t, sink, q)

        def check():        # the two folds on the same partials
            kvattn.FOLD, keep = "serial", kvattn.FOLD
            x = fold().astype(mx.float32)
            kvattn.FOLD = "tree"
            y = fold().astype(mx.float32)
            kvattn.FOLD = keep
            return float(mx.abs(x - y).max()), float(mx.abs(x).max())

        paths = {
            "live": lambda: vattn.verify_attention_sdpa(q, k, v, rel, sink, SCALE, 0),
            "flash": lambda: KN.gqa_flash_decode_attention(q, k, v, rel, sink, scale=SCALE, window=0),
            "packed visit": lambda: kvattn.attention(q, c, rel, sink, SCALE),
            "  records part": lambda: kvattn.packed_parts(q, c, SCALE)[0][0],
            "  tail part": lambda: kvattn.tail_parts(q, tk, tv, rel, SCALE, c.P)[0][0],
            "  fold": fold,
            "tail alone (flash, 1,024 keys)": lambda: KN.gqa_flash_decode_attention(q, tk, tv, rel, sink, scale=SCALE, window=0),
            "null": lambda: NULL(inputs=[one], grid=(1, 1, 1), threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.float32])[0],
        }
        extra = getattr(kvattn, "bench_paths", None)        # a later version of kvattn may add its own
        if extra:
            paths.update(extra(q, c, rel, sink, SCALE))
        diff, top = check()
        print(f"S={S} (records {c.P} in {ns_p} partials of {kvattn.rec_chunk(c.P)}, tail {c.T} in {ns_t}; fold {kvattn.FOLD}; the two folds differ "
              f"by at most {diff:.2e} of {top:.2f}) L={L}: ms per visit, one per evaluation / eight per evaluation", flush=True)
        for name, fn in paths.items():
            if a.only and not any(x in name for x in a.only.split(",")):
                continue
            try:
                print(f"  {name:32} {timed(fn, a.n, 1):7.3f} / {timed(fn, a.n, 8):7.3f}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  {name:32} failed: {str(exc)[:100]!r}", flush=True)
    del k, v, c
    mx.clear_cache()
