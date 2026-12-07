#!/usr/bin/env python3
"""E93b: is the one-scatter ragged write bit-identical? B requests, STEPS verify blocks with mixed rollbacks, logits saved.
  <0.8.5 python> -I e2e_check.py OUT.npz [fix]      then compare two files with numpy."""
import inspect, os, sys, textwrap
from pathlib import Path
import mlx.core as mx
from omlx.patches.inkling2 import cache as C
if len(sys.argv) > 2 and sys.argv[2] == "fix":
    src = textwrap.dedent(inspect.getsource(C.append))
    old = """    if buffer.tails:
        for row, tail in enumerate(buffer.tails):
            start = buffer.n - tail
            buffer.keys[row, :, start : start + length] = keys[row]
            buffer.values[row, :, start : start + length] = values[row]
"""
    new = """    if buffer.tails:
        idx = (mx.array([buffer.n - t for t in buffer.tails], dtype=mx.int32)[:, None]
               + mx.arange(length, dtype=mx.int32)[None, :])[:, None, :, None]
        idx = mx.broadcast_to(idx, keys.shape)
        buffer.keys = mx.put_along_axis(buffer.keys, idx, keys, axis=2)
        buffer.values = mx.put_along_axis(buffer.values, idx, values, axis=2)
"""
    assert src.count(old) == 1
    exec(compile(src.replace(old, new), "cache_append_fix", "exec"), C.__dict__)
K = Path.home() / "src/inkling-kernels"
sys.path[:0] = [str(K), str(K / "tools")]
import decode_bench as db
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
B, CTX, R, STEPS = 32, 1024, 3, 12
model, tok = db.load()
toks = tok.encode(open(K / "NOTES.md").read())
while len(toks) < CTX + 400 + 997 * B:
    toks = toks * 2
rows = []
for b in range(B):
    c = make_prompt_cache(model); mx.eval(model(mx.array([toks[997 * b:997 * b + CTX]]), cache=c)); rows.append(c)
cache = [type(rows[0][j]).merge([rc[j] for rc in rows]) for j in range(len(rows[0]))]
cache = model.restore_cache(cache) if hasattr(model, "restore_cache") else cache
pos = [CTX] * B
outs = []
for s in range(STEPS):
    acc = [(b + s) % 3 for b in range(B)]
    blk = mx.array([toks[997 * b + pos[b]:997 * b + pos[b] + R] for b in range(B)])
    out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
    mx.eval(out); outs.append(out.astype(mx.float32))
    model.rollback_speculative_cache(cache, None, acc, R)
    pos = [p + a + 1 for p, a in zip(pos, acc)]
mx.savez(sys.argv[1], logits=mx.stack(outs))
print("saved", sys.argv[1], mx.stack(outs).shape)
