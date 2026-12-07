#!/usr/bin/env python3
"""Batches of more than one sequence through the patched model (several concurrent requests in the
server): every kernel must either handle the batch or fall back to the stock path. Regression test for
the bug fixed on 2026-11-29: preproj's fused input stage computed only the first sequence
of a batch, so every other concurrent request decoded garbage.

  source tools/live_env.sh; $OMLX_PY -I tests/test_batch.py

Prefills B different texts of equal length in one batch, then runs a few batched decode steps, and
compares each sequence's logits with the same sequence run alone (batch 1, the kernels' fast path).
The two paths are allowed to differ by the kernels' numeric noise, not more. Limits: top-1
agree >= 90% and median KL < 0.01 catch broken batches (the batching bug, gave 12 / 36 top-1); the worst
single position may reach 0.25, because stock oMLX's own batched path differs from batch 1 by
up to 0.186 (and flips one top-1) on this text. The text is pinned in data/test_batch_text.md
(NOTES.md) so the inputs don't drift as NOTES.md grows.
"""
import os
import sys
from pathlib import Path

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import mlx.core as mx  # noqa: E402

import decode_bench as db  # noqa: E402


def kl(a, b):
    la = a - mx.logsumexp(a, axis=-1, keepdims=True)
    lb = b - mx.logsumexp(b, axis=-1, keepdims=True)
    fin = mx.isfinite(la) & mx.isfinite(lb)
    return mx.where(fin, mx.exp(la) * (la - lb), 0.0).sum(axis=-1)


def main(B=4, T=96, steps=8):
    from mlx_lm.models.cache import make_prompt_cache
    model, tok = db.load()
    db.install_kernels(model, os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"))
    text = (Path(__file__).resolve().parents[1] / "data" / "test_batch_text.md").read_text()
    ids = tok.encode(text)
    seqs = [ids[i * 5000: i * 5000 + T] for i in range(B)]
    nxt = [[ids[i * 5000 + T + s] for s in range(steps)] for i in range(B)]
    # batched
    cache = make_prompt_cache(model)
    outs_b = [model(mx.array(seqs), cache=cache)[:, -1].astype(mx.float32)]
    for s in range(steps):
        outs_b.append(model(mx.array([[nxt[i][s]] for i in range(B)]), cache=cache)[:, -1].astype(mx.float32))
    mx.eval(outs_b)
    worst, agree, n, kls = 0.0, 0, 0, []
    for i in range(B):
        cache = make_prompt_cache(model)
        outs = [model(mx.array([seqs[i]]), cache=cache)[0, -1].astype(mx.float32)]
        for s in range(steps):
            outs.append(model(mx.array([[nxt[i][s]]]), cache=cache)[0, -1].astype(mx.float32))
        for s, (a, b) in enumerate(zip(outs, outs_b)):
            k = kl(a, b[i]).item()
            worst = max(worst, k)
            kls.append(k)
            agree += int(mx.argmax(a).item() == mx.argmax(b[i]).item())
            n += 1
    med = sorted(kls)[len(kls) // 2]
    print(f"{B} sequences x {steps + 1} positions, batched vs alone: worst KL {worst:.2e}, median KL {med:.2e}, "
          f"top-1 agree {agree}/{n}")
    ok = worst < 0.25 and med < 0.01 and agree >= 0.9 * n
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
