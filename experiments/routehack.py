"""Timing experiment only (changes the model's output): override the expert routing of every
block so the number of distinct experts is fixed, to separate what the expert kernels pay for
bytes (distinct experts) from what they pay per (row, slot) pair.

INKLING_ROUTEHACK=same      every row uses row 0's experts (K distinct, rows * K pairs)
INKLING_ROUTEHACK=distinct  row r uses experts base + r * K + k (rows * K distinct)
INKLING_ROUTEHACK=pair2     rows 2j and 2j + 1 share experts (rows * K / 2 distinct)

Install as a kernel name after moe (``--kernels ...,routehack``).
"""

from __future__ import annotations

import os

import mlx.core as mx

MODE = os.environ.get("INKLING_ROUTEHACK", "")


def _remap(inds, e_count):
    rows, k = inds.shape
    if MODE == "same":
        return mx.broadcast_to(inds[:1], (rows, k))
    base = inds[:1, :1]
    r = mx.arange(rows, dtype=mx.uint32)[:, None]
    kk = mx.arange(k, dtype=mx.uint32)[None, :]
    if MODE == "distinct":
        return (base + r * k + kk) % e_count
    if MODE == "pair2":
        return (base + (r // 2) * k + kk) % e_count
    return inds


def install(model) -> int:
    import moe

    if not MODE or getattr(moe, "_routehack", False):
        return 0
    orig = moe.fused_experts_conv

    def conv(experts, x, inds, weights, *a, **kw):
        e_count = experts.w2.weight.shape[0]
        return orig(experts, x, _remap(inds.astype(mx.uint32), e_count), weights, *a, **kw)

    moe.fused_experts_conv = conv
    moe._routehack = True
    return 1
