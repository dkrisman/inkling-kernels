"""Prefill attention over a packed KV cache (NOTES.md, "the packed KV cache"; kvpack.py uses it).

`attention(q, kv, rel, sink, scale)` is a full-attention layer visit for a prefill block (more than 16 rows, up
to a 2,048-row chunk) over a `kvcore.PackedKV` whose tail already holds the block's rows.

oMLX's prefill for these visits is MLX's tensor-unit flash-attention kernel run as key-range passes of 4,096 keys
that hand the fp32 online-softmax state of every query row from one dispatch to the next
(omlx/utils/nax_attention.py, `_run_edges`). This runs the same kernel, unedited, pass by pass over *segments*
instead of over one K/V array: the records are decoded SEG_KEYS keys at a time into a transient bf16 slice that
only its own passes read, and the last segment is the exact tail. Each pass gets its slice as the whole key array
and the query offset relative to the slice's first key, so the kernel's causal limit and relative-bias band are
computed from true distances. Nothing dense is held beyond one segment: 2 x 8 MB at 4,096 keys, whatever the
context length.

Against the dense call the only difference in arithmetic is where the 32-key tiles start in the tail (at its
first row instead of at a multiple of 32 from key 0).
"""
from __future__ import annotations

import struct

import mlx.core as mx

from omlx.utils import nax_attention as NA

SEG_KEYS = 4096         # records decoded at a time: one kernel pass (NA._BANDED_PASS_KEYS). The slice (2 x 8 MB) is still in
                        # the on-chip caches when its pass reads it; with 65,536 (the earlier value) the decode went out to
                        # memory and back: +4% per visit at 187k rows, +2% at 738k. Outputs are the same bit for bit.
_WN = 2                 # as NA._run_banded: head dims split over simdgroup pairs


def supported(q, kv) -> bool:
    return (q.shape[0] == 1 and q.shape[-1] == 128 and q.dtype in NA._METAL_TYPES and q.shape[2] > 8
            and kv.packed and NA.banded_check_passed(q.dtype))


def attention(q, kv, rel, sink, scale):
    """q [1, HQ, L, 128]; kv a packed PackedKV whose tail holds the block's L rows; rel [1, L, HQ, R];
    sink [1, L, HQ]. Returns [1, HQ, L, 128]."""
    B, H, qL, D = q.shape
    P, T = kv.P, kv.T
    off = P + T - qL                                  # the first query row's key position
    dt = q.dtype
    segs = [(a, min(P, a + SEG_KEYS), True) for a in range(0, P, SEG_KEYS)] + [(P, P + T, False)]
    bq = 16 * (NA._WM // _WN)
    NQ, NQ_al = (qL + bq - 1) // bq, qL // bq
    band = mx.contiguous(rel.astype(dt))
    sinks = mx.contiguous(sink.astype(dt))
    pad = mx.zeros((B,), dtype=mx.int32).view(mx.uint8)
    state_size = B * H * NQ * bq * (D + 2)
    state = mx.zeros((1,), dtype=mx.float32)
    plan = []                                         # (segment, first key block, last key block) per pass
    for si, (a, b, _) in enumerate(segs):
        nk = (b - a + NA._BK - 1) // NA._BK
        edges = NA._pass_edges(B * H, nk, NA._BANDED_PASS_KEYS, 0)
        plan += [(si, edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    out, cur, k = None, -1, None
    for i, (si, e0, e1) in enumerate(plan):
        a, b, packed = segs[si]
        n = b - a
        if si != cur:                                 # this segment's keys and values as bf16
            cur = si
            if packed:
                k, v = kv.kc.decode(kv.pk[..., a:b, :], dt), kv.vc.decode(kv.pv[..., a:b, :], dt)
            else:
                k, v = kv.tk[..., :T, :], kv.tv[..., :T, :]
        first, last = i == 0, i == len(plan) - 1
        nk, nk_al = (n + NA._BK - 1) // NA._BK, n // NA._BK
        params = struct.pack("<6if11i", B, H, D, qL, n, H // k.shape[1], float(scale), NQ, nk, NQ_al, nk_al,
                             qL - NQ_al * bq, n - nk_al * NA._BK, off - a, e0, e1, rel.shape[-1], 0)
        params = mx.concatenate([mx.array(memoryview(params), dtype=mx.uint8), pad])
        kernel = NA._kernel(dt, D, D, False, False, False, True, True, first, last, _WN, True, True)
        out, state = kernel(inputs=[q, k, v, band, sinks, state, params], grid=(NQ * NA._THREADS, H, B),
                            threadgroup=(NA._THREADS, 1, 1),
                            output_shapes=[(B, qL, H, D) if last else (1,), (1,) if last else (state_size,)],
                            output_dtypes=[dt, mx.float32])
        if not last and (i + 1) % NA._BANDED_EVAL_PASSES == 0:
            mx.async_eval(state)
    return out.transpose(0, 2, 1, 3)
