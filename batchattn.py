"""Batched verify attention with the K/V tile shared across a block's rows (INKLING_BATCH_KERNELS=attn).

oMLX's batched decode attention (kernels.gqa_flash_decode_attention: B > 1 or left-padded rows, fewer than 16
query rows) runs one threadgroup per (chunk of key distances, KV head, query row, sequence). Its tile is
indexed by distance from the row's own key, so the L rows of a verify block stage L tiles that are the same
keys shifted by one, and every K/V byte is read L times (at 16 requests x 3 rows: ~185 us per visit,
~3x the sequence windows' unique bytes).

Here one threadgroup serves all L rows of a (chunk, KV head, sequence): it stages BK + L - 1 keys per step
(keys S-1-d0-j, j = 0 .. BK+L-2) and gives every row its own simdgroup, which reads the shared tile at an
offset of L-1-pos. Each row then multiplies exactly the tile oMLX's own threadgroup for that row would stage
(same keys, same half conversion, same distance tiles and the same online-softmax steps), so its partials and
the fold's output are bit-identical (test_batchattn.py). Keys a row does not see may hold real values where
oMLX staged zeros; their probabilities are exactly 0, as in oMLX.

The kernel is oMLX 0.8.4's _DECODE_PART_SOURCE with the substitutions in _source() (each asserted to match).
oMLX 0.8.5 ships its own shared-tile verify kernel (#5760); batchkern leaves this module off there.

INKLING_BATCH_ATTN_FULL_CHUNK=256 (off by default) gives full-attention layers 256-key chunks instead of oMLX's
1,024: more threadgroups at short contexts, not bit-identical.
"""
from __future__ import annotations

import os

import mlx.core as mx

_K = {}
MAX_ROWS = 8
# key chunk for full-attention layers (oMLX: _DECODE_CHUNK = 1024, which leaves a 1k context two chunks per
# (sequence, KV head), one of them nearly empty). 0 keeps oMLX's chunk and the bit-identical result; 256 is faster at
# short contexts but folds other partials (not bit-identical).
FULL_CHUNK = int(os.environ.get("INKLING_BATCH_ATTN_FULL_CHUNK", "0") or 0)
STATS = {"calls": 0}          # Vs holds BK + 8 rows and LDK = BK + 8 columns: L - 1 extra keys fit up to L = 9


def _source(src: str) -> str:
    subs = [
        ("    const int pos = gy % L;\n    const int hk = gy / L;\n",
         "    // one simdgroup per verify row; the rest only stage\n"
         "    const bool row_sg = int(sg) < L;\n"
         "    const int pos = row_sg ? int(sg) : L - 1;\n"
         "    const int hk = gy;\n"
         "    const int shift = L - 1 - pos;\n"),
        ("    const int g = int(sg) * 8 + fm;\n    const bool row_ok = g < G;\n",
         "    const int g = fm;\n    const bool row_ok = row_sg && g < G;\n"),
        ("    const int d_end = min(d_begin + CHUNK, nk);\n",
         "    const int d_end = min(d_begin + CHUNK, nk);\n"
         "    // the last row sees the most keys: the shared loop runs to its end\n"
         "    int nk_last = S - lp;\n"
         "    if (WINDOW > 0) {\n        nk_last = min(nk_last, WINDOW);\n    }\n"
         "    const int d_stop = min(d_begin + CHUNK, nk_last);\n"
         "    const int BKS = BK + L - 1;\n"),
        ("    threadgroup half Vs[BK * LDV];\n", "    threadgroup half Vs[(BK + 8) * LDV];\n"),
        ("    for (int d0 = d_begin; d0 < d_end; d0 += BK) {\n",
         "    for (int d0 = d_begin; d0 < d_stop; d0 += BK) {\n"),
        ("            for (int c = tid; c < BK * D / 8; c += NT) {\n",
         "            for (int c = tid; c < BKS * D / 8; c += NT) {\n"),
        ("                if (d0 + r < d_end) {\n                    const int key = a - d0 - r;\n"
         "                    kw = *(const device uint4*)",
         "                const int key = S - 1 - d0 - r;\n                if (key >= lp && key >= 0) {\n"
         "                    kw = *(const device uint4*)"),
        ("            for (int c = tid; c < BK * D; c += NT) {\n",
         "            for (int c = tid; c < BKS * D; c += NT) {\n"),
        ("                if (d0 + r < d_end) {\n                    const int key = a - d0 - r;\n"
         "                    kv = float(",
         "                const int key = S - 1 - d0 - r;\n                if (key >= lp && key >= 0) {\n"
         "                    kv = float("),
        ("        if (int(sg) * 8 >= G) {\n            continue;\n        }\n",
         "        if (!row_sg || d0 >= d_end) {\n            continue;\n        }\n"),
        ("simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);",
         "simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8 + shift, LDK);"),
        ("simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);",
         "simdgroup_load(Vm, Vs + (kb * 8 + shift) * LDV + db * 8, LDV);"),
    ]
    for old, new in subs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


def _kernels():
    if not _K:
        from omlx.patches.inkling2 import kernels as KN
        _K["part"] = mx.fast.metal_kernel(
            name="ik_batchattn_part", input_names=["q", "k", "v", "rel", "dims", "scale"],
            output_names=["part_o", "part_m", "part_l"], source=_source(KN._DECODE_PART_SOURCE),
            ensure_row_contiguous=False)
        _K["fold"] = mx.fast.metal_kernel(
            name="ik_batchattn_fold", input_names=["part_o", "part_m", "part_l", "sink", "fdims"],
            output_names=["out"], source=KN._DECODE_FOLD_SOURCE, ensure_row_contiguous=False)
    return _K["part"], _K["fold"]


def ok(q, k) -> bool:
    length, hq, hkv = int(q.shape[2]), int(q.shape[1]), int(k.shape[1])
    return 2 <= length <= MAX_ROWS and hq % hkv == 0 and hq // hkv <= 8


def attention(q, k, v, rel, sink, *, scale, window, left_padding=None):
    """kernels.gqa_flash_decode_attention for 2..MAX_ROWS query rows (same arguments, same bits)."""
    from omlx.patches.inkling2 import kernels as KN
    part, fold = _kernels()
    b, hq, length, d = q.shape
    hkv, s = k.shape[1], k.shape[2]
    g = hq // hkv
    reach = min(s, window) if window else s
    chunk = KN._DECODE_SLIDING_CHUNK if window else KN._DECODE_CHUNK
    if not window and FULL_CHUNK:
        chunk = FULL_CHUNK
        STATS["calls"] += 1
    ns = max(1, -(-reach // chunk))
    nsg = max(length, KN._DECODE_STAGERS)
    dims = mx.array([length, s, ns] + [0] * b, dtype=mx.int32)
    if left_padding is not None:
        dims = mx.concatenate([dims[:3], left_padding.astype(mx.int32)])
    part_o, part_m, part_l = part(
        inputs=[q, k, v, mx.contiguous(rel), dims, mx.array([scale], dtype=mx.float32)],
        template=[("T", q.dtype), ("IS_BF16", q.dtype == mx.bfloat16), ("D", d), ("HQ", hq), ("G", g),
                  ("R", rel.shape[-1]), ("WINDOW", int(window)), ("CHUNK", chunk), ("NSG", nsg)],
        grid=(ns * nsg * 32, hkv, b),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(b, hq, length, ns, d), (b, hq, length, ns), (b, hq, length, ns)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return fold(
        inputs=[part_o, part_m, part_l, sink, mx.array([length, ns], dtype=mx.int32)],
        template=[("T", q.dtype), ("D", d), ("HQ", hq)],
        grid=(b * hq * length * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(b, hq, length, d)],
        output_dtypes=[q.dtype],
    )[0]
