#!/usr/bin/env python3
"""vfa.py (full-attention verify visits without the dense mask) against the masked
path it replaces, bit for bit, for both implementations (the native extension in native/lib and
the metal_kernel pair), on random inputs at 1k and 11k keys and 2-4 rows.

  tools/build_native.sh vfa            (once, for the native implementation)
  $OMLX_PY -I tests/test_vfa.py

Through the model: test_env.py "INKLING_VATTN_FA=0" "INKLING_VATTN_FA=1" 11000 30 (90 rows identical).
"""
import os
import sys
from pathlib import Path

os.environ["INKLING_VATTN_ATTN"] = "omlx"
os.environ["INKLING_VATTN_FA"] = "1"
sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import mlx.core as mx  # noqa: E402

import vattn  # noqa: E402
import vfa  # noqa: E402


def main():
    bad = 0
    impls = [("metal", None)] + ([("native", vfa.NATIVE)] if vfa.NATIVE is not None else [])
    if vfa.NATIVE is None:
        print("native extension not built (tools/build_native.sh vfa): testing the metal_kernel pair only")
    hq, hkv, R = 48, 8, 1024
    for S, L in ((1030, 2), (1030, 3), (1030, 4), (11030, 3), (11030, 4), (4100, 4)):
        mx.random.seed(S + L)
        q = (mx.random.normal((1, L, hq, 128)) * 0.5).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        kb = mx.random.normal((1, hkv, S + 64, 128)).astype(mx.bfloat16)
        vb = mx.random.normal((1, hkv, S + 64, 128)).astype(mx.bfloat16)
        k, v = kb[:, :, :S], vb[:, :, :S]                     # strided cache views
        rel = (mx.random.normal((1, L, hq, R)) * 2).astype(mx.bfloat16)
        sink = (mx.random.normal((1, L, hq)) * 2).astype(mx.bfloat16)
        saved = vattn._VFA
        vattn._VFA = None
        ref = vattn.verify_attention_sdpa(q, k, v, rel, sink, 0.0883, 0)
        vattn._VFA = saved
        assert vfa.ok(q, k, 0)
        res = []
        for name, nat in impls:
            vfa.NATIVE = nat
            got = vfa.attention(q, k, v, rel, sink, 0.0883)
            same = mx.array_equal(ref, got).item()
            bad += not same
            res.append(f"{name} {'identical' if same else 'DIFFERS'}")
        vfa.NATIVE = dict(impls).get("native")
        print(f"S={S:>5} L={L}: " + ", ".join(res))
    print("PASS" if not bad else f"FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
