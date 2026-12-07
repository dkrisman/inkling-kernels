"""One-kernel FP32 row matmuls for oMLX's batched verify forward (prototype, not wired in).

rowsplit.py splits K of the router logits ([R, 2304] @ [2304, 128]) and the loop-message down projection
([6, R, 2304] @ [6, 2304, 64]) 16 ways with MLX ops: a batched matmul into [S, R, N] partials, then a sum, two launches
and a partial buffer per call. Here one threadgroup per (8-row block, 8·CB-column block, batch) splits K over S
simdgroups (8x8 FP32 simdgroup matrices, partials added in threadgroup memory) and writes the output directly. FP32
throughout; the summation order differs from stock (as rowsplit's does).
"""
from __future__ import annotations

import functools

import mlx.core as mx

_SOURCE = """
    constexpr int KS = K / S;
    const int bt = int(threadgroup_position_in_grid.z);
    const int r0 = int(threadgroup_position_in_grid.y) * 8;
    const int c0 = int(threadgroup_position_in_grid.x) * 8 * CB;
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int R = int(dims[0]);
    const int row = r0 + fm;
    const bool row_ok = row < R;
    const device float* xp = x + (ulong(bt) * R + (row_ok ? row : 0)) * K + sg * KS + fn;
    const device float* wb = w + ulong(bt) * K * N;
    simdgroup_float8x8 acc[CB];
    for (int c = 0; c < CB; ++c) {
        acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int k0 = 0; k0 < KS; k0 += 8) {
        simdgroup_float8x8 A;
        const float2 xv = row_ok ? *(const device float2*)(xp + k0) : float2(0.0f);
        A.thread_elements()[0] = xv.x;
        A.thread_elements()[1] = xv.y;
        const int kk = sg * KS + k0;
        #pragma clang loop unroll(full)
        for (int c = 0; c < CB; ++c) {
            simdgroup_float8x8 B;
            if (TRANS) {
                simdgroup_load(B, wb + ulong(c0 + 8 * c) * K + kk, K, ulong2(0, 0), true);
            } else {
                simdgroup_load(B, wb + ulong(kk) * N + c0 + 8 * c, N);
            }
            simdgroup_multiply_accumulate(acc[c], A, B, acc[c]);
        }
    }
    threadgroup float red[(S > 1 ? S - 1 : 1) * CB * 64];
    if (S > 1) {
        if (sg > 0) {
            for (int c = 0; c < CB; ++c) {
                red[((sg - 1) * CB + c) * 64 + lane * 2] = acc[c].thread_elements()[0];
                red[((sg - 1) * CB + c) * 64 + lane * 2 + 1] = acc[c].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0 && row_ok) {
        device float* yp = y + (ulong(bt) * R + row) * N + c0 + fn;
        for (int c = 0; c < CB; ++c) {
            float2 v = float2(acc[c].thread_elements()[0], acc[c].thread_elements()[1]);
            for (int o = 0; o < S - 1; ++o) {
                v.x += red[(o * CB + c) * 64 + lane * 2];
                v.y += red[(o * CB + c) * 64 + lane * 2 + 1];
            }
            *(device float2*)(yp + 8 * c) = v;
        }
    }
"""


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(name="ik_rowmm", input_names=["x", "w", "dims"], output_names=["y"], source=_SOURCE)


def eligible(x: mx.array, w: mx.array, s: int = 16, cb: int = 4) -> bool:
    k, n = int(w.shape[-2]), int(w.shape[-1])
    return (x.dtype == mx.float32 and w.dtype == mx.float32 and x.ndim == w.ndim and x.ndim in (2, 3)
            and k % (8 * s) == 0 and n % (8 * cb) == 0)


def matmul(x: mx.array, w: mx.array, s: int = 16, cb: int = 4) -> mx.array:
    """x @ w for x [R, K] / [B, R, K] FP32 and w [K, N] (a transposed view of a contiguous [N, K] is read as is) /
    [B, K, N]."""
    k, n = int(w.shape[-2]), int(w.shape[-1])
    r = int(x.shape[-2])
    bt = int(x.shape[0]) if x.ndim == 3 else 1
    trans = w.ndim == 2
    wk = w.T if trans else w          # [N, K] contiguous for the router's router_weight.T
    (y,) = _kernel()(
        inputs=[x, wk, mx.array([r], dtype=mx.int32)],
        template=[("K", k), ("N", n), ("S", s), ("CB", cb), ("TRANS", int(trans))],
        grid=(32 * s * (n // (8 * cb)), -(-r // 8), bt),
        threadgroup=(32 * s, 1, 1),
        output_shapes=[x.shape[:-1] + (n,)],
        output_dtypes=[mx.float32],
    )
    return y
