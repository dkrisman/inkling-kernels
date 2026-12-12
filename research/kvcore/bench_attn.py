#!/usr/bin/env python3
"""kvcore M2: time per full-attention verify call by context length, for the dense paths and the packed kernel.

One call = one layer visit of an MTP verify block: q [1, 24, L, 128] over S keys of 8 KV heads (random bf16), the
relative bias over the last 1,024 keys, sinks. Median of N evaluated calls after a warm-up, in ms, and the GB/s the
call would need if it read K and V once (bf16: 512 bytes per key and head).

  $OMLX_PY -I research/kvcore/bench_attn.py [--sizes 32768,65536,...] [--rows 3] [--paths live,vfa,flash,long,q8,p1,pk:fit4]

Paths: live  vattn.verify_attention_sdpa (the dense mask + oMLX's sdpa_decode: what production runs on verify rows)
       vfa   the same kernel reading the relative bias in place (INKLING_VATTN_FA)
       flash oMLX's bf16 flash decode (gqa_flash_decode_attention)
       long  oMLX's long_decode_attention (its path from 32k keys)
       q8    oMLX's 8-bit kernel over an Affine8KVCache (tensor units)
       p1    vattn.verify_attention (one thread per key; the bf16 form of kvattn's first design)
       pk:PROFILE[:TAIL]  kvattn.attention over a PackedKV (records + bf16 tail)
"""
import argparse
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("INKLING_VATTN_ATTN", "omlx")
os.environ["INKLING_VATTN_FA"] = "1"
root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root)]
import mlx.core as mx  # noqa: E402

import vattn  # noqa: E402
import vfa  # noqa: E402
from omlx.patches.inkling2 import fused, kernels as KN  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sizes", default="32768,65536,131072,211000,524288,850000")
ap.add_argument("--rows", default="3")
ap.add_argument("--paths", default="live,vfa,flash,long,q8,p1")
ap.add_argument("--n", type=int, default=15)
a = ap.parse_args()
HQ, HKV, D, R, SCALE = 24, 8, 128, 1024, 0.0883
print(f"host load {os.getloadavg()[0]:.2f}; tensor units {KN.is_nax_available()}; vfa native {vfa.NATIVE is not None}", flush=True)


def timed(fn, n):
    for _ in range(3):
        mx.eval(fn())
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1e3, min(ts) * 1e3


for S in [int(x) for x in a.sizes.split(",")]:
    mx.random.seed(S)
    k = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)
    mx.eval(k, v)
    aff = pk = None
    for L in [int(x) for x in a.rows.split(",")]:
        q = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        rel = (mx.random.normal((1, L, HQ, R)) * 2).astype(mx.bfloat16)
        sink = (mx.random.normal((1, L, HQ)) * 2).astype(mx.bfloat16)
        mx.eval(q, rel, sink)
        out = []
        for p in a.paths.split(","):
            saved = vattn._VFA
            try:
                if p == "live":
                    vattn._VFA = None
                    fn = lambda: vattn.verify_attention_sdpa(q, k, v, rel, sink, SCALE, 0)
                elif p == "vfa":
                    fn = lambda: vfa.attention(q, k, v, rel, sink, SCALE)
                elif p == "flash":
                    fn = lambda: KN.gqa_flash_decode_attention(q, k, v, rel, sink, scale=SCALE, window=0)
                elif p == "long":
                    fn = lambda: fused.long_decode_attention(q, k, v, rel, sink, scale=SCALE)
                elif p == "p1":
                    fn = lambda: vattn.verify_attention(q, k, v, rel, sink, SCALE, 0)
                elif p == "q8":
                    if aff is None:
                        from omlx.affine4 import Affine8KVCache
                        from omlx.patches.turboquant_attention import apply_turboquant_attention_patch
                        apply_turboquant_attention_patch()
                        c = Affine8KVCache(bits=8.0)
                        aff = c.update_and_fetch(k, v)
                        mx.eval([x for st in aff for x in (st.indices, st.norms)])
                    fn = lambda: KN.gqa_flash_decode_attention_q8(q, aff[0], aff[1], rel, sink, scale=SCALE, window=0)
                elif p.startswith("pk:"):
                    import kvattn
                    import kvcore
                    _, prof, *tl = p.split(":")
                    if pk is None or pk[0] != p:
                        kc, vc = kvcore.profile(prof)
                        c = kvcore.PackedKV(kc, vc, pack_min=0, tail=int(tl[0]) if tl else 1024, mirror=False)
                        c.update_and_fetch(k[..., :S - L, :], v[..., :S - L, :])
                        c.flush()
                        c.append(k[..., S - L:, :], v[..., S - L:, :])
                        mx.eval(c.pk, c.pv, c.tk, c.tv)
                        pk = (p, c)
                    c = pk[1]
                    fn = lambda: kvattn.attention(q, c, rel, sink, SCALE)
                else:
                    raise SystemExit(f"unknown path {p}")
                med, best = timed(fn, a.n)
                out.append(f"{p} {med:7.3f} ms (min {best:.3f})")
            except Exception as exc:  # noqa: BLE001
                out.append(f"{p} failed: {str(exc)[:80]!r}")
            finally:
                vattn._VFA = saved
        gb = 2 * S * HKV * D * 2 / 1e9
        print(f"S={S:>7} L={L}: K+V {gb:5.2f} GB | " + " | ".join(out), flush=True)
    del k, v, aff, pk
    mx.clear_cache()
