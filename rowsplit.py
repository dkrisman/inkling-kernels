"""Split-K FP32 row matmuls for oMLX's batched verify forward (INKLING_ROWMM_SPLITK).

oMLX's `_row_matmul` runs the router logits (`[R, 2304] @ router_weight.T`, 128 columns) and, above 16 rows, the loop
controllers' message down projection (`[2n, R, 2304] @ [2n, 2304, 64]`) as FP32 matmuls. With 64-128 output columns
MLX's GEMM gets a handful of threadgroups that each walk K = 2304 alone: 48-68 us for 1.2-3.5 MB of weights, 20-60 GB/s
. Here K is split S ways: x [.., R, K] -> [.., S, R, K/S], w [.., K, N] -> [.., S, K/S, N] (a view: the 2-D
router weight is read through its untransposed form), one batched matmul, then a sum over S. Same FP32 arithmetic,
another summation order (~1e-6 relative).

Armed only inside oMLX's batched backbone call (`batch_generator._call_backbone_captured` with [B, L] inputs, B > 1,
L <= 8: batched verify blocks and batched decode); prefill keeps stock, so a prompt's cache is what stock builds (a
1,024-token prefill chunk is a 1,024-row router call: unarmed, it would move every K/V entry and the logits test would
measure that, not the verify forward). Within it, calls with MIN..MAX rows (default 17..1024), K >= 1024, K % S == 0,
N <= 256, outside oMLX's row-exact mode. (oMLX compiles per shape: a prefill call of the very shape a batched verify
block had would replay that graph; only the summation order would differ.)

  INKLING_ROWMM_SPLITK=1      on (off by default; installed by omlx_hook/conc.py and fable_bxr.py)
  INKLING_ROWMM_SPLITK_S      K split (default 16)
  INKLING_ROWMM_SPLITK_MIN / _MAX   row range (default 17 / 1024)
"""
from __future__ import annotations

import logging
import os

import mlx.core as mx

log = logging.getLogger("inkling_kernels")
ON = bool(os.environ.get("INKLING_ROWMM_SPLITK"))
S = int(os.environ.get("INKLING_ROWMM_SPLITK_S", "16"))
MIN_ROWS = int(os.environ.get("INKLING_ROWMM_SPLITK_MIN", "17"))
MAX_ROWS = int(os.environ.get("INKLING_ROWMM_SPLITK_MAX", "1024"))
STATS = {"calls": 0, "kernel": 0}
ARMED = [False]
# rowmm.py's one-kernel matmul (8x8 FP32 simdgroup products, K split 16 ways in one threadgroup; exact to ~4e-7
# where MLX's FP32 matmul is ~6e-4 off float64 on the router logits) for the router, and for the loop-message down
# projection up to KERNEL_LOOP_MAX rows (the split-K path is faster at 96 rows there).
KERNEL = os.environ.get("INKLING_ROWMM_KERNEL", "") not in ("", "0")
KERNEL_LOOP_MAX = int(os.environ.get("INKLING_ROWMM_KERNEL_LOOP_MAX", "64") or 64)


def eligible(x: mx.array, w: mx.array, s: int = S) -> bool:
    k, n = int(x.shape[-1]), int(w.shape[-1])
    rows = int(x.shape[-2]) if x.ndim >= 2 else 1
    return (x.dtype == mx.float32 and w.dtype == mx.float32 and x.ndim in (2, 3) and w.ndim == x.ndim
            and int(w.shape[-2]) == k and MIN_ROWS <= rows <= MAX_ROWS
            and k >= 1024 and k % s == 0 and n <= 256 and (x.ndim == 2 or int(w.shape[0]) == int(x.shape[0])))


def matmul(x: mx.array, w: mx.array, s: int = S) -> mx.array:
    """x @ w with K split s ways. x [R, K] or [G, R, K]; w [K, N] or [G, K, N]."""
    k, n = int(x.shape[-1]), int(w.shape[-1])
    xs = mx.swapaxes(x.reshape(*x.shape[:-1], s, k // s), -2, -3)          # [.., S, R, K/S]
    if w.ndim == 2:
        # the router passes router_weight.T: w.T is the contiguous [N, K] array, so this is a strided view
        ws = mx.transpose(w.T.reshape(n, s, k // s), (1, 2, 0))             # [S, K/S, N]
    else:
        ws = w.reshape(w.shape[0], s, k // s, n)                             # [G, S, K/S, N]
    return (xs @ ws).sum(axis=-3)


def install() -> bool:
    if not ON:
        return False
    from omlx.patches.inkling2 import model as M
    if getattr(M._row_matmul, "_ik_rowsplit", False):
        return True
    from omlx.patches.qwen35_verify_qmm import is_row_exact_armed
    import rowmm
    orig = M._row_matmul

    def row_matmul(x, w):
        if ARMED[0] and eligible(x, w) and not is_row_exact_armed():
            STATS["calls"] += 1
            if KERNEL and rowmm.eligible(x, w, 16, 2) and (w.ndim == 2 or int(x.shape[-2]) <= KERNEL_LOOP_MAX):
                STATS["kernel"] += 1
                return rowmm.matmul(x, w, 16, 2)
            return matmul(x, w)
        return orig(x, w)

    row_matmul._ik_rowsplit = True
    row_matmul._ik_orig = orig
    M._row_matmul = row_matmul
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    orig_cbc = bg._call_backbone_captured

    def call_backbone_captured(model, inputs, cache, n_confirmed=0, capture_layer_ids=None):
        if not (getattr(inputs, "ndim", 0) == 2 and inputs.shape[0] > 1 and inputs.shape[1] <= 8):
            return orig_cbc(model, inputs, cache, n_confirmed, capture_layer_ids)
        ARMED[0] = True
        try:
            return orig_cbc(model, inputs, cache, n_confirmed, capture_layer_ids)
        finally:
            ARMED[0] = False

    bg._call_backbone_captured = call_backbone_captured
    log.warning("inkling-kernels: split-K FP32 row matmuls for batched verify (router, loop messages; S %d, rows %d-%d)%s",
                S, MIN_ROWS, MAX_ROWS, f" (one kernel: router, loop messages up to {KERNEL_LOOP_MAX} rows)" if KERNEL else "")
    return True
