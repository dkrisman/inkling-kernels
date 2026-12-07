#!/usr/bin/env python3
"""fastpath vs the current kernel stack on the same prompt: per-step logits for decode
(1 row) and a verify-like block (3 rows), plus which path ran.

  $OMLX_PY -I tests/test_fastpath.py
"""
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402


def run(model, ids, steps, block=None, serial=False):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    logits = model(mx.array([ids]), cache=cache)[:, -1, :]
    outs, toks = [], []
    for i in range(steps):
        t = int(mx.argmax(logits, axis=-1).item())
        toks.append(t)
        out = model(mx.array([[t]]), cache=cache)
        logits = out[:, -1, :]
        outs.append(out[0, -1].astype(mx.float32))
    if block and serial:   # the block's tokens one decode step at a time (what verify rows must match)
        for t in block:
            outs.append(model(mx.array([[t]]), cache=cache)[0, -1].astype(mx.float32))
    elif block:
        out = model(mx.array([block]), cache=cache)
        outs.extend(out[0].astype(mx.float32))
    mx.eval(outs)
    return outs, toks


def main():
    import fastpath
    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj")
    ids = tok.apply_chat_template([{"role": "user", "content": "Explain how a B-tree insert works."}],
                                  add_generation_prompt=True)
    serial, _ = run(model, ids, 24, block=[1000, 2000, 3000], serial=True)
    ref, toks = run(model, ids, 24, block=[1000, 2000, 3000])
    db.install_kernels(model, __import__("os").environ.get("FPK", "fastpath"))
    fastpath.STATS.update(fast=0, stock=0)
    got, toks2 = run(model, ids, 24, block=[1000, 2000, 3000])
    print("paths:", fastpath.STATS, "same greedy tokens:", toks == toks2)

    def kl(a, b):
        ok = mx.isfinite(a)
        a, b = mx.where(ok, a, -1e30), mx.where(ok, b, -1e30)
        la, lb = a - mx.logsumexp(a), b - mx.logsumexp(b)
        return mx.sum(mx.where(ok, mx.exp(la) * (la - lb), 0)).item()
    for r in range(3):
        i = 24 + r
        print(f"verify row {r}: KL vs serial decode: stock block {kl(serial[i], ref[i]):.2e}, "
              f"patched block {kl(serial[i], got[i]):.2e}")
    for i, (a, b) in enumerate(zip(ref, got)):
        ok = mx.isfinite(a)
        a, b = mx.where(ok, a, -1e30), mx.where(ok, b, -1e30)
        la = a - mx.logsumexp(a)
        lb = b - mx.logsumexp(b)
        kl = mx.sum(mx.where(ok, mx.exp(la) * (la - lb), 0)).item()
        print(f"step {i:>2}: max|dlogit| {mx.max(mx.where(ok, mx.abs(a - b), 0)).item():.3e}  KL {kl:.2e}  "
              f"top1 {int(mx.argmax(a).item())} vs {int(mx.argmax(b).item())}")


if __name__ == "__main__":
    main()
