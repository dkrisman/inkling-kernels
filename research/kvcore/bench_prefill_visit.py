#!/usr/bin/env python3
"""kvcore: where one full-attention visit of a prefill chunk spends its time, packed against dense (harness, GPU).

A history of S rows and a chunk of L = 2,048 new rows, random K / V:
  dense    oMLX's prefill kernel (nax_banded_sink_attention) over the bf16 arrays
  packed   PackedKV.append of the chunk (packs the rows that leave the tail: encode, record append, tail shuffle),
           then kvprefill.attention (records decoded 65,536 at a time into a transient slice, then the tail)
and, to split the packed side: the decode of every segment alone, and the kernel passes alone over an already
decoded history handed over in the same segments.

  $OMLX_PY -I research/kvcore/bench_prefill_visit.py [S ...]      (default 187000 738000)
"""
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
import kvcore  # noqa: E402
import kvprefill  # noqa: E402
from omlx.utils import nax_attention as NA  # noqa: E402

HQ, HKV, D, R, SCALE, L = 24, 8, 128, 1024, 0.0883, 2048


def timed(fn, n=5):
    out = []
    for _ in range(n):
        mx.synchronize()
        t = time.perf_counter()
        r = fn()
        mx.eval(r)
        mx.synchronize()
        out.append((time.perf_counter() - t) * 1000)
    return sorted(out)[len(out) // 2]


def main():
    sizes = [int(x) for x in sys.argv[1:]] or [187000, 738000]
    kc, vc = kvcore.profile("fit4")
    mx.random.seed(3)
    for S in sizes:
        k = (mx.random.normal((1, HKV, S + L, D)) * 0.6).astype(mx.bfloat16)
        v = (mx.random.normal((1, HKV, S + L, D)) * 0.6).astype(mx.bfloat16)
        q = (mx.random.normal((1, L, HQ, D)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        rel = (mx.random.normal((1, L, HQ, R)) * 2).astype(mx.bfloat16)
        sink = (mx.random.normal((1, L, HQ)) * 2).astype(mx.bfloat16)
        mx.eval(k, v, q, rel, sink)
        dense = timed(lambda: NA.nax_banded_sink_attention(q, k, v, rel, sink, scale=SCALE))

        def fresh():
            c = kvcore.PackedKV(kc, vc, pack_min=0, tail=1024, mirror=False)
            for a in range(0, S, 65536):
                c.append(k[..., a:min(a + 65536, S), :], v[..., a:min(a + 65536, S), :])
            c.flush()
            mx.eval(c.pk, c.pv, c.tk, c.tv)
            return c

        c = fresh()
        knew, vnew = k[..., S:, :], v[..., S:, :]
        appends = []
        for _ in range(5):                               # each append packs the previous chunk's 2,048 rows
            mx.synchronize()
            t = time.perf_counter()
            c.append(knew, vnew)
            mx.eval(c.pk, c.pv, c.tk, c.tv)
            mx.synchronize()
            appends.append((time.perf_counter() - t) * 1000)
        append = sorted(appends[1:])[len(appends[1:]) // 2]
        packed = timed(lambda: kvprefill.attention(q, c, rel, sink, SCALE))
        P = c.P
        segs = [(a, min(P, a + kvprefill.SEG_KEYS)) for a in range(0, P, kvprefill.SEG_KEYS)]
        decode = timed(lambda: [x for a, b in segs for x in (kc.decode(c.pk[..., a:b, :], mx.bfloat16), vc.decode(c.pv[..., a:b, :], mx.bfloat16))])
        enc = timed(lambda: [kc.encode(knew), vc.encode(vnew)])
        print(f"S {S}: dense kernel {dense:.1f} ms; packed: append + pack {append:.1f} ms (encode of 2,048 rows alone {enc:.1f}), "
              f"attention {packed:.1f} ms (decode of {len(segs)} segments alone {decode:.1f}); packed total {append + packed:.1f} ms = "
              f"{100 * (append + packed) / dense - 100:+.1f}% against dense", flush=True)
        del c, k, v
        mx.clear_cache()


if __name__ == "__main__":
    main()
