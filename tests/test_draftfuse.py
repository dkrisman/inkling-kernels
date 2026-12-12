#!/usr/bin/env python3
"""draftfuse's sparse draft sampling must report exactly the distribution it samples from.

For logits rows of different shapes (flat, peaked, long-tailed, with -inf padding):
- q (ids, logq) equals a reference: true log-probs over the full vocabulary, the 32 best,
  top-p 0.95 on the exclusive prefix mass, temperature, renormalized;
- the drawn token is in q's support, and draw frequencies match exp(logq).

The greedy path is checked end to end against stock with draft_bench.py:
  draft_bench.py --temp 0 --dump a.txt; draft_bench.py --temp 0 --draft fuse --dump b.txt; cmp a.txt b.txt

  $OMLX_PY -I tests/test_draftfuse.py
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import compat  # noqa: E402
import draftfuse  # noqa: E402

V = 201024


def rows():
    rng = np.random.default_rng(0)
    pad = np.zeros(V, np.float32)
    pad[200058:] = -np.inf
    yield "flat", rng.normal(0, 1.0, V).astype(np.float32) + pad
    yield "normal*3", rng.normal(0, 3.0, V).astype(np.float32) + pad
    peaked = rng.normal(0, 2.0, V).astype(np.float32)
    peaked[rng.integers(0, 200000, 5)] += 14
    yield "peaked", peaked + pad
    tail = rng.normal(0, 2.0, V).astype(np.float32)
    tail[rng.integers(0, 200000, 300)] += 9    # nucleus larger than 32 tokens
    yield "wide nucleus", tail + pad
    one = rng.normal(0, 1.0, V).astype(np.float32)
    one[1234] += 40
    yield "one token", one + pad


def reference(logits, top_p, temp, keep):
    lse = np.logaddexp.reduce(logits.astype(np.float64))
    lp = logits.astype(np.float64) - lse
    order = sorted(np.argsort(-lp, kind="stable")[:keep].tolist(), key=lambda i: (-lp[i], i))
    vals = np.array([lp[i] for i in order])
    excl = np.concatenate([[0.0], np.cumsum(np.exp(vals))[:-1]])
    live = excl < top_p
    scaled = vals[live] / temp
    scaled -= np.logaddexp.reduce(scaled)
    return dict(zip([order[i] for i in np.nonzero(live)[0]], scaled))


def main():
    from omlx.utils.sampling import make_sampler

    ok = True
    for temp in (1.0, 0.7):
        sampler = make_sampler(temp=temp, top_p=0.95)
        for name, row in rows():
            lg = mx.array(row)[None]
            lse = mx.logsumexp(lg, axis=-1, keepdims=True)
            tok, ids, logq = draftfuse._sample(sampler, lg, lse)
            mx.eval(tok, ids, logq)
            got = {int(i): float(q) for i, q in zip(ids.tolist(), logq.tolist()) if np.isfinite(q)}
            ref = reference(row, 0.95, temp, draftfuse.KEEP)
            same_support = set(got) == set(ref)
            max_err = max(abs(got[i] - ref[i]) for i in ref) if same_support else float("inf")
            norm = float(np.logaddexp.reduce(np.array(list(got.values()))))
            in_support = int(tok.item()) in got
            # empirical frequencies over many draws vs exp(logq)
            n = 3000
            mx.random.seed(1)
            draws = [draftfuse._sample(sampler, lg, lse)[0] for _ in range(n)]
            mx.eval(draws)
            counts = {}
            for d in draws:
                counts[int(d.item())] = counts.get(int(d.item()), 0) + 1
            freq_err = max(abs(counts.get(i, 0) / n - np.exp(q)) for i, q in got.items())
            outside = sum(c for i, c in counts.items() if i not in got)
            good = same_support and max_err < 2e-4 and abs(norm) < 1e-4 and in_support \
                and freq_err < 0.035 and outside == 0
            ok &= good
            print(f"temp={temp} {name:13s} support {len(got):2d} (ref {len(ref):2d}) max|dlogq| {max_err:.1e} "
                  f"norm {norm:+.1e} freq err {freq_err:.3f} outside {outside} {'ok' if good else 'FAIL'}")
    ok &= acceptance()
    ok &= acceptance(nucleus=True)              # oMLX's nucleus fast path (INKLING_DRAFT=nucleus)
    ok &= acceptance(nucleus=True, flat=True)   # nucleus wider than 512 tokens: every cycle redraws
    ok &= acceptance(vocab=32768, trials=10000)  # wide enough for the two-kernel draft sampler
    print("PASS" if ok else "FAIL")


def acceptance(trials=20000, chunk=250, vocab=8192, nucleus=False, flat=False):
    """End to end through oMLX's acceptance: drafts sampled by draftfuse (sparse q) and
    verified by _verify_stochastic must emit tokens distributed as the target's filtered
    distribution (first and second emitted token). The total variation from the target is
    compared with that of the same number of direct draws from the target. ``nucleus`` runs
    oMLX's nucleus fast path and settles each packet as the server does (dense redraw on a
    miss); ``flat`` gives the second target row a nucleus wider than its 512 candidates."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import apply_top_p, make_sampler

    sampler = make_sampler(temp=1.0, top_p=0.95)
    sparse = draftfuse._sparse_steps_class()
    rng = np.random.default_rng(3)
    tgt = rng.normal(0, 2.5, (3, vocab)).astype(np.float32)
    tgt[:, rng.integers(0, vocab, 12)] += 6
    if flat:
        tgt[1] = rng.normal(0, 0.5, vocab)
    drf = (tgt[:2] + rng.normal(0, 1.5, (2, vocab))).astype(np.float32)   # an imperfect drafter
    t_lp = mx.array(tgt) - mx.logsumexp(mx.array(tgt), axis=-1, keepdims=True)
    p = np.array(mx.softmax(apply_top_p(t_lp, 0.95), axis=-1)).astype(np.float64)   # target filtered rows
    d = [mx.array(drf[j])[None] for j in range(2)]
    d_lse = [mx.logsumexp(x, axis=-1, keepdims=True) for x in d]
    first, second = np.zeros(vocab), np.zeros(vocab)
    mx.random.seed(7)
    for _ in range(trials // chunk):
        packets = []
        for _ in range(chunk):
            toks, ids, lqs = [], [], []
            for j in range(2):
                t, i, lq = draftfuse._sample(sampler, d[j], d_lse[j])
                toks.append(t), ids.append(i), lqs.append(lq)
            drafts = mx.concatenate(toks).astype(mx.uint32)
            q = sparse(ids, lqs, vocab)
            packets.append((compat.verify_caller(bg._verify_stochastic)(sampler, t_lp, drafts, q, allow_nucleus=nucleus),
                            drafts, q))
        mx.eval([pk for pk, _, _ in packets])
        for pk, drafts, q in packets:
            m, d0, d1, r0, r1, bonus = bg._settled_verify(pk.tolist(), sampler, t_lp, drafts, q)
            first[d0 if m >= 1 else r0] += 1
            if m >= 1:
                second[d1 if m >= 2 else r1] += 1
    ok = True
    for name, counts, row in (("first", first, p[0]), ("second", second, p[1])):
        n = counts.sum()
        tv = 0.5 * np.abs(counts / n - row).sum()
        ref = np.bincount(rng.choice(vocab, size=int(n), p=row / row.sum()), minlength=vocab)
        tv_ref = 0.5 * np.abs(ref / n - row).sum()
        outside = counts[row == 0].sum()
        good = tv < 1.5 * tv_ref + 0.005 and outside == 0
        ok &= good
        print(f"acceptance{' nucleus' if nucleus else ''}{' flat' if flat else ''} {name:6s} token: {int(n)} samples, TV to target {tv:.4f} "
              f"(direct draws {tv_ref:.4f}), outside support {int(outside)} {'ok' if good else 'FAIL'}")
    return ok


if __name__ == "__main__":
    main()
