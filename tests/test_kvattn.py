#!/usr/bin/env python3
"""kvattn.attention (records + tail, in place) against attention over the same cache decoded to bf16.

  $OMLX_PY -I tests/test_kvattn.py

For each profile, block length (1-16 rows) and context length: a PackedKV is filled, packed, and given the block's
rows; kvattn.attention must agree with (a) a float32 reference in plain MLX ops on the decoded keys and values
(scores, relative-bias band, causal limits, sinks) and (b) oMLX's bf16 flash decode on them, to bf16 rounding.
Also: nothing packed (tail only) and a tail shorter than the band (the slow read) give the dense result.
"""
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import kvattn  # noqa: E402
import kvcore  # noqa: E402
from omlx.patches.inkling2 import kernels as KN  # noqa: E402

HQ, HKV, D, R, SCALE = 24, 8, 128, 1024, 0.0883
mx.random.seed(5)
bad = total = 0


def reference(q, k, v, rel, sink):
    L, S, g = q.shape[2], k.shape[2], HQ // HKV
    q, k, v = q.astype(mx.float32), mx.repeat(k.astype(mx.float32), g, axis=1), mx.repeat(v.astype(mx.float32), g, axis=1)
    sc = (q @ k.transpose(0, 1, 3, 2)) * SCALE                                   # [1, HQ, L, S]
    dist = (S - L + mx.arange(L))[:, None] - mx.arange(S)[None, :]               # [L, S]
    band = mx.take_along_axis(rel.astype(mx.float32).transpose(0, 2, 1, 3),
                              mx.broadcast_to(mx.clip(dist, 0, R - 1)[None, None], (1, HQ, L, S)), axis=3)
    sc = sc + mx.where(dist < 0, -mx.inf, mx.where(dist < R, band, 0.0))
    p = mx.softmax(mx.concatenate([sc, sink.astype(mx.float32).transpose(0, 2, 1)[..., None]], axis=-1), axis=-1)
    return p[..., :S] @ v


def build(prof, S, L, tail=1024, flush=True):
    kc, vc = kvcore.profile(prof)
    c = kvcore.PackedKV(kc, vc, pack_min=0, tail=tail, mirror=False)
    k = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    c.update_and_fetch(k[..., :S - L, :], v[..., :S - L, :])
    if flush:
        c.flush()
    assert c.append(k[..., S - L:, :], v[..., S - L:, :])
    return c


def check(name, c, L, tol):
    global bad, total
    q = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    rel = (mx.random.normal((1, L, HQ, R)) * 2).astype(mx.bfloat16)
    sink = (mx.random.normal((1, L, HQ)) * 2).astype(mx.bfloat16)
    got = kvattn.attention(q, c, rel, sink, SCALE).astype(mx.float32)
    k, v = c.fetch()
    ref = reference(q, k, v, rel, sink)
    dense = KN.gqa_flash_decode_attention(q, k, v, rel, sink, scale=SCALE, window=0).astype(mx.float32)
    den = mx.sqrt(mx.mean(ref * ref)).item()
    e_ref = mx.sqrt(mx.mean((got - ref) ** 2)).item() / den
    e_dense = mx.sqrt(mx.mean((dense - ref) ** 2)).item() / den
    worst = mx.max(mx.abs(got - ref)).item() / mx.max(mx.abs(ref)).item()
    ok = e_ref <= tol and worst <= 8 * tol
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} P {c.P:6d} T {c.T:5d}  rms error vs float32 {e_ref:.2e} (oMLX's bf16 kernel {e_dense:.2e}), worst {worst:.2e}", flush=True)


assert kvattn.supported((mx.zeros((1, HQ, 3, D))).astype(mx.bfloat16), build("fit4", 3000, 3)), "tensor units needed"
for prof, tol in (("nvfp4", 4e-3), ("fit4", 6e-3), ("fp8", 4e-3), ("i8", 6e-3), ("fp8:nvfp4", 4e-3), ("i8:fit4", 6e-3)):
    for S, L in ((2100, 3), (3333, 1), (5000, 4), (12345, 2), (33000, 3), (40000, 8), (20000, 16)):
        check(f"{prof} S={S} L={L}", build(prof, S, L), L, tol)
check("fit4, nothing packed", build("fit4", 900, 3, flush=False), 3, 4e-3)
c = build("fit4", 6000, 3)
c.trim(400)                                  # the tail is now shorter than the band: the slow read
check("fit4, tail shorter than the band", c, 3, 6e-3)
c = build("fit4", 9000, 4, tail=2048)
check("fit4, tail 2048", c, 4, 6e-3)


# INKLING_KV_CHUNK=auto: fewer keys per partial and the tree fold must give the same attention (to bf16 rounding)
def both(name, S, L, tol=6e-3):
    global bad, total
    c = build("fit4", S, L)
    q = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    rel = (mx.random.normal((1, L, HQ, R)) * 2).astype(mx.bfloat16)
    sink = (mx.random.normal((1, L, HQ)) * 2).astype(mx.bfloat16)
    k, v = c.fetch()
    ref = reference(q, k, v, rel, sink)
    den = mx.sqrt(mx.mean(ref * ref)).item()
    keep = (kvattn.AUTO, kvattn.FOLD, kvattn.REC_CHUNK, kvattn.TAIL_CHUNK)
    out = {}
    try:
        for mode, (auto, fold_) in (("default", (False, "serial")), ("auto", (True, "tree")), ("auto, serial fold", (True, "serial"))):
            kvattn.AUTO, kvattn.FOLD, kvattn.REC_CHUNK, kvattn.TAIL_CHUNK = auto, fold_, 0, 0
            if mode == "auto":
                rc = kvattn.rec_chunk(c.P)
            out[mode] = kvattn.attention(q, c, rel, sink, SCALE).astype(mx.float32)
    finally:
        kvattn.AUTO, kvattn.FOLD, kvattn.REC_CHUNK, kvattn.TAIL_CHUNK = keep
    err = {m: mx.sqrt(mx.mean((x - ref) ** 2)).item() / den for m, x in out.items()}
    apart = mx.sqrt(mx.mean((out["auto"] - out["default"]) ** 2)).item() / den
    folds = mx.max(mx.abs(out["auto"] - out["auto, serial fold"])).item() / mx.max(mx.abs(ref)).item()
    ok = all(e <= tol for e in err.values()) and err["auto"] <= err["default"] * 1.2 + 1e-4 and folds <= 8e-3
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} P {c.P:6d} in partials of {kvattn.CHUNK} / "
          f"{rc}: rms error vs float32 {err['default']:.2e} / {err['auto']:.2e}, "
          f"the two apart {apart:.2e}; tree against serial fold, worst {folds:.2e}", flush=True)


for S, L in ((1500, 3), (2100, 1), (12345, 3), (40000, 8), (50000, 3), (70000, 16), (99000, 2), (120000, 3)):
    both(f"auto: fit4 S={S} L={L}", S, L)
keep_max, kvattn.FOLD_MAX = kvattn.FOLD_MAX, 8                  # more partials than the tree fold holds: the serial one
both("auto, fold over its limit: S=40000 L=3", 40000, 3)
kvattn.FOLD_MAX = keep_max
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
