#!/usr/bin/env python3
"""attnres.attn_res_rms vs stock unit_rms + attn_res_mix, on real queries.

  $OMLX_PY -I tests/test_attnres.py
"""
import sys
from pathlib import Path
import mlx.core as mx
sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import attnres  # noqa: E402


def main():
    from omlx.patches.inkling2 import model as M
    model, _ = db.load()
    worst = 0.0
    unit = lambda x: mx.fast.rms_norm(x, None, 1e-6)
    for li in (1, 7, 13, 23):
        layer = model.model.layers[li]
        attnres.prepare(layer)
        for name in ("attn_input", "mlp_input"):
            q = getattr(layer, name)
            for rows, dt in ((1, mx.bfloat16), (3, mx.float32), (4, mx.bfloat16)):
                mx.random.seed(li + rows)
                p = (mx.random.normal((1, rows, 2304)) * 3).astype(dt)
                blocks = [unit(mx.random.normal((1, rows, 2304))) for _ in range(li // 6 + 1)]
                want_pn = M._unit_rms(p.astype(mx.float32))
                want = q(blocks, want_pn)
                got, pn = attnres.attn_res_rms(blocks, p, q.query, q._rms_scale)
                e1 = mx.max(mx.abs(want - got)).item()
                e2 = mx.max(mx.abs(want_pn - pn)).item()
                worst = max(worst, e1, e2)
                print(f"layer {li:>2} {name:<10} rows={rows} {str(dt):>14}: mix err {e1:.1e}, p_n err {e2:.1e}")
    print("PASS" if worst < 1e-4 else "FAIL", f"worst abs err {worst:.1e}")


if __name__ == "__main__":
    main()
