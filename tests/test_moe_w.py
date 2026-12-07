#!/usr/bin/env python3
"""Correctness of the experimental wide-load MoE kernels (moe_wide.fused_experts_w) on real weights.

Checks, for NVFP4 and affine layers and 1-4 rows with overlapping expert sets:
  - row-exact (each row equals that row run alone),
  - close to stock Inkling2Experts and to the live pair-major kernels (moe.fused_experts).

  $OMLX_PY -I tests/test_moe_w.py
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import moe  # noqa: E402
import moe_wide  # noqa: E402


def main():
    model, _ = db.load()
    layers = model.model.layers
    ok = True
    worst = 0.0
    for li in (0, 7, 13, 19, 20, 23):
        mlp = layers[li].mlp
        for rows in (1, 2, 3, 4):
            for overlap in (0.0, 0.3, 1.0):
                mx.random.seed(li * 100 + rows * 10 + int(overlap * 3))
                base = mx.random.normal((1, 2304))
                x = (base * overlap + mx.random.normal((rows, 2304)) * (1.0 - overlap) + 1e-3 * mx.random.normal((rows, 2304)))
                x = x.astype(mx.bfloat16)
                inds, w = mlp.route(x)
                inds = inds.astype(mx.uint32)
                got = moe_wide.fused_experts_w(mlp.experts, x, inds, w)
                v1 = moe.fused_experts(mlp.experts, x, inds, w)
                want = mlp.experts(x, inds, w)
                mag = mx.max(mx.abs(want))
                rel = (mx.max(mx.abs(want - got)) / mag).item()
                rel_v1 = (mx.max(mx.abs(want - v1)) / mag).item()
                rowx = all(mx.array_equal(moe_wide.fused_experts_w(mlp.experts, x[r:r + 1], inds[r:r + 1], w[r:r + 1]),
                                          got[r:r + 1]).item() for r in range(rows))
                worst = max(worst, rel)
                uniq = len(set(inds.reshape(-1).tolist()))
                bad = not rowx or rel > max(5e-3, 4 * rel_v1)
                ok &= not bad
                print(f"layer {li:>2} {mlp.experts.w13.mode:>6} rows={rows} uniq={uniq:>2}: row-exact={rowx} "
                      f"rel-vs-stock {rel:.1e} (v1 {rel_v1:.1e})" + ("  <-- FAIL" if bad else ""))
    print("PASS" if ok else "FAIL", f"worst rel vs stock {worst:.1e}")


if __name__ == "__main__":
    main()
