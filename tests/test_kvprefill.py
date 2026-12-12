#!/usr/bin/env python3
"""kvprefill.attention (prefill blocks over records decoded a segment at a time, then the tail) against attention
over the same cache decoded to bf16.

  $OMLX_PY -I tests/test_kvprefill.py

Block lengths 17 to 2,048 rows, contexts from one segment to three, a tail shorter than the bias band, nothing
packed. Compared with oMLX's own prefill kernel on the decoded cache (max and RMS difference in bf16 outputs) and,
where it fits in memory, with a float32 reference in plain MLX ops.
"""
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
import kvcore  # noqa: E402
import kvprefill  # noqa: E402
from omlx.utils import nax_attention as NA  # noqa: E402

HQ, HKV, D, R, SCALE = 24, 8, 128, 1024, 0.0883
mx.random.seed(9)
bad = total = 0


def reference(q, k, v, rel, sink):
    L, S, g = q.shape[2], k.shape[2], HQ // HKV
    q, k, v = q.astype(mx.float32), mx.repeat(k.astype(mx.float32), g, axis=1), mx.repeat(v.astype(mx.float32), g, axis=1)
    sc = (q @ k.transpose(0, 1, 3, 2)) * SCALE
    dist = (S - L + mx.arange(L))[:, None] - mx.arange(S)[None, :]
    band = mx.take_along_axis(rel.astype(mx.float32).transpose(0, 2, 1, 3),
                              mx.broadcast_to(mx.clip(dist, 0, R - 1)[None, None], (1, HQ, L, S)), axis=3)
    sc = sc + mx.where(dist < 0, -mx.inf, mx.where(dist < R, band, 0.0))
    p = mx.softmax(mx.concatenate([sc, sink.astype(mx.float32).transpose(0, 2, 1)[..., None]], axis=-1), axis=-1)
    return p[..., :S] @ v


def case(name, prof, S, L, tail=1024, flush=True, trim=0, f32=True):
    global bad, total
    kc, vc = kvcore.profile(prof)
    c = kvcore.PackedKV(kc, vc, pack_min=0, tail=tail, mirror=False)
    k = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    c.update_and_fetch(k[..., :S - L, :], v[..., :S - L, :])
    if flush:
        c.flush()
    if trim:
        c.trim(trim)
    c.append(k[..., S - L:, :], v[..., S - L:, :])
    q = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    rel = (mx.random.normal((1, L, HQ, R)) * 2).astype(mx.bfloat16)
    sink = (mx.random.normal((1, L, HQ)) * 2).astype(mx.bfloat16)
    assert kvprefill.supported(q, c) or not c.packed
    got = kvprefill.attention(q, c, rel, sink, SCALE).astype(mx.float32)
    kd, vd = c.fetch()
    dense = NA.nax_banded_sink_attention(q, kd, vd, rel, sink, scale=SCALE).astype(mx.float32)
    mx.eval(got, dense)
    den = mx.sqrt(mx.mean(dense * dense)).item()
    e_dense = mx.sqrt(mx.mean((got - dense) ** 2)).item() / den
    same = mx.mean((got == dense).astype(mx.float32)).item()
    note = ""
    ok = e_dense < 3e-3
    if f32:
        ref = reference(q, kd, vd, rel, sink)
        e_ref = mx.sqrt(mx.mean((got - ref) ** 2)).item() / den
        e_dref = mx.sqrt(mx.mean((dense - ref) ** 2)).item() / den
        note = f"; vs float32 {e_ref:.2e} (oMLX's kernel {e_dref:.2e})"
        ok = ok and e_ref < 1.5 * e_dref + 1e-4
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:40s} P {c.P:6d} T {c.T:5d}  vs oMLX's kernel on the decoded cache: rms {e_dense:.2e}, "
          f"{100 * same:.1f}% of outputs identical{note}", flush=True)


for prof in ("fit4", "fp8:nvfp4"):
    case(f"{prof} S=6000 L=17", prof, 6000, 17)
    case(f"{prof} S=9000 L=300", prof, 9000, 300)
    case(f"{prof} S=12000 L=2048", prof, 12000, 2048, f32=False)
    case(f"{prof} S=70000 L=100 (two segments)", prof, 70000, 100)
    case(f"{prof} S=140001 L=2048 (three segments)", prof, 140001, 2048, f32=False)
case("fit4, tail shorter than the band", "fit4", 9000, 64, trim=700)
case("fit4, nothing packed", "fit4", 3000, 500, flush=False)
case("fit4, records not a multiple of 32", "fit4", 9017, 77)
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
