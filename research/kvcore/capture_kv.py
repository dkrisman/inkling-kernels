#!/usr/bin/env python3
"""kvcore: keys and values of the 8 full-attention visits for the first N tokens of a stored sequence, as bf16 bits
(arrays k0..k7, v0..v7 of shape [1, 8, N, 128], uint16), for tests/test_kvcore.py.

  INKLING_MODEL=... $OMLX_PY -I research/kvcore/capture_kv.py SEQ.npz OUT.npz [N=4096]
"""
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "research" / "distill")]
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402
from gen_capture import prefill_captured  # noqa: E402
from mlx_lm.models.cache import KVCache, make_prompt_cache  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
tokens = [int(t) for t in np.load(src)["tokens"][:n]]
model, tok = db.load()
db.install_kernels(model, "")
cache = make_prompt_cache(model)
for s0 in range(0, len(tokens), 2048):
    logits, _ = prefill_captured(model, mx.array([tokens[s0:s0 + 2048]]), cache)
    mx.eval(logits)
kv = [c for c in cache if type(c) is KVCache]
arrs = {}
for i, c in enumerate(kv):
    arrs[f"k{i}"] = np.array(c.keys[..., :c.offset, :].view(mx.uint16))
    arrs[f"v{i}"] = np.array(c.values[..., :c.offset, :].view(mx.uint16))
np.savez(out, **arrs)
print(f"{len(kv)} visits, {len(tokens)} tokens, dtype {kv[0].keys.dtype} -> {out}")
