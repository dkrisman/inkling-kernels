#!/usr/bin/env python3
"""persist.run_full (one persistent kernel) vs the stock Inkling2Layer for full-attention
visits, on identical inputs and caches, decode (1 row) and verify (3 rows, row-exact armed).

  $OMLX_PY -I tests/test_full.py
"""
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import persist as PS  # noqa: E402


def main():
    from mlx_lm.models.cache import ArraysCache, KVCache
    from omlx.patches.qwen35_verify_qmm import set_verify_qmm_armed
    from omlx.patches.inkling2 import model as M
    model, _ = db.load()
    db.install_kernels(model, "loopmix,moe,preproj")
    tm = model.model
    PS.install_text_model(tm)
    unit = lambda x: mx.fast.rms_norm(x, None, 1e-6)
    H = 2304
    for visit in sorted(tm._ps_full):
        P = tm._ps_full[visit]
        layer = P.layer
        looped = tm._schedule[visit][1] > 0
        for L in (1, 3):
            for off in (700, 9000):
                mx.random.seed(visit + L + off)
                nb = P.idx // 6 + 1
                h = (mx.random.normal((1, L, H)) * 3).astype(mx.bfloat16)
                blocks = [unit(mx.random.normal((1, L, H))) for _ in range(nb)]
                st = [mx.random.normal((1, 3, c)) for c in (1024, 1024, H, H)]
                cap = ((off + L + 255) // 256) * 256
                keys = (mx.random.normal((1, 8, cap, 128)) * 0.1).astype(mx.bfloat16)
                vals = (mx.random.normal((1, 8, cap, 128)) * 0.1).astype(mx.bfloat16)
                bank = None
                msgs = None
                if looped:
                    bb = [unit(mx.random.normal((1, L, H)))]
                    bp = unit(mx.random.normal((1, L, H)))
                    bank = (bb, bp)
                    from omlx.patches.inkling2 import kernels as K
                    q48 = tm._fp_msg_query
                    arr = K._attn_res_kernel(1, 48)(
                        inputs=[bb[0], bp, q48, tm._fp_c_mix], template=[("H", H), ("Q", 48), ("TG", 256)],
                        grid=(L * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(L, 48, H)],
                        output_dtypes=[mx.float32])[0]
                    msgs = (arr, 48, 4 * tm._fp_core_pos[P.idx])
                mx.eval(h, blocks, st, keys, vals)

                def caches():
                    kv = KVCache()
                    kv.keys, kv.values, kv.offset = keys + 0, vals + 0, off
                    conv = ArraysCache(4)
                    for s in range(4):
                        conv[s] = st[s]
                    mx.eval(kv.keys, kv.values)
                    return kv, conv
                kv1, cv1 = caches()
                set_verify_qmm_armed(L > 1, row_exact=True)
                tau = layer.attn.log_tau(kv1, L)
                want = layer(h, list(blocks), cache=(kv1, cv1), bank=bank, tau=tau)
                mx.eval(want, kv1.keys)
                set_verify_qmm_armed(False)
                kv2, cv2 = caches()
                PS.kv_ready(kv2, L)
                params = mx.array([off, kv2.keys.shape[2], -(-(off + 4) // PS.NSP_FULL)], dtype=mx.int32)
                got = PS.run_full(P, tm._ps_states[visit], h, list(blocks), cv2, kv2, params, msgs, L)
                mx.eval(got, kv2.keys)
                d = lambda a, b: mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()
                rows = " ".join(f"{d(want[:, r], got[:, r]):.1e}" for r in range(L))
                kd = d(kv1.keys[:, :, off:off + L], kv2.keys[:, :, off:off + L])
                vd = d(kv1.values[:, :, off:off + L], kv2.values[:, :, off:off + L])
                sd = " ".join(f"{d(cv1[s], cv2[s]):.1e}" for s in range(4))
                print(f"visit {visit:>2} layer {P.idx} {'loop' if looped else 'plain'} L={L} off={off}: "
                      f"h rows [{rows}] k {kd:.1e} v {vd:.1e} states [{sd}] |h| {mx.max(mx.abs(want)).item():.1f}")
    print("flags", PS.error_flags(tm))


if __name__ == "__main__":
    main()
