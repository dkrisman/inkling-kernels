#!/usr/bin/env python3
"""accept.py block verification (INKLING_ACCEPT_BLOCK=1) must keep the target distribution.

Drafts from draftfuse's sparse sampler (an imperfect drafter), verified by the kernels through
oMLX's _verify_stochastic/_settled_verify, two drafts per cycle. Target rows do not depend on
the prefix, so the emitted pair (t1, t2) must follow p0 x p1: t2 is completed with a direct
target draw when the cycle emits only one token. Block acceptance couples the accept decision
with the second draft, so the second token is checked jointly with the first (not conditioned
on acceptance): TV of both marginals and of the joint over the 12 likeliest tokens of each row
(plus "other"), against the same number of direct draws. Also reports accepted drafts per cycle
for block vs tokenwise on the same rows, and a negative control (block acceptance with the
tokenwise residual) that must fail.

  $OMLX_PY -I tests/test_block.py [trials]
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import accept  # noqa: E402
import draftfuse  # noqa: E402

VOCAB = 8192
TOP = 12


def run(trials, block, seed=3, chunk=250):
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import apply_top_p, make_sampler

    accept.BLOCK = block
    sampler = make_sampler(temp=1.0, top_p=0.95)
    sparse = draftfuse._sparse_steps_class()
    rng = np.random.default_rng(seed)
    tgt = rng.normal(0, 2.5, (3, VOCAB)).astype(np.float32)
    tgt[:, rng.integers(0, VOCAB, 12)] += 6
    drf = (tgt[:2] + rng.normal(0, 1.5, (2, VOCAB))).astype(np.float32)
    drf[1] = tgt[1] * 0.6 + rng.normal(0, 1.0, VOCAB)     # second draft underconfident
    t_lp = mx.array(tgt) - mx.logsumexp(mx.array(tgt), axis=-1, keepdims=True)
    p = np.array(mx.softmax(apply_top_p(t_lp, 0.95), axis=-1)).astype(np.float64)
    p /= p.sum(axis=1, keepdims=True)
    d = [mx.array(drf[j])[None] for j in range(2)]
    d_lse = [mx.logsumexp(x, axis=-1, keepdims=True) for x in d]
    pairs = []
    ms = []
    mx.random.seed(7)
    draw = np.random.default_rng(11)
    for _ in range(trials // chunk):
        packets = []
        for _ in range(chunk):
            toks, ids, lqs = [], [], []
            for j in range(2):
                t, i, lq = draftfuse._sample(sampler, d[j], d_lse[j])
                toks.append(t), ids.append(i), lqs.append(lq)
            drafts = mx.concatenate(toks).astype(mx.uint32)
            q = sparse(ids, lqs, VOCAB)
            packets.append((bg._verify_stochastic(sampler, t_lp, drafts, q), drafts, q))
        mx.eval([pk for pk, _, _ in packets])
        for pk, drafts, q in packets:
            m, d0, d1, r0, r1, bonus = bg._settled_verify(pk.tolist(), sampler, t_lp, drafts, q)
            ms.append(m)
            if m == 0:
                pairs.append((r0, draw.choice(VOCAB, p=p[1])))
            elif m == 1:
                pairs.append((d0, r1))
            else:
                pairs.append((d0, d1))
    return np.array(pairs), np.array(ms), p


def copy_case(trials, block, K=4, chunk=250):
    """Copy-cycle shape: K one-hot drafts (context copy), C = 1. Emitted positions 1..K+1 must
    follow the (prefix-independent) target rows; missing positions completed by direct draws."""
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.utils.sampling import apply_top_p, make_sampler

    accept.BLOCK = block
    sampler = make_sampler(temp=1.0, top_p=0.95)
    rng = np.random.default_rng(21)
    tgt = rng.normal(0, 2.5, (K + 1, VOCAB)).astype(np.float32)
    tgt[:, rng.integers(0, VOCAB, 6)] += 7
    tgt[np.arange(K + 1), rng.integers(0, VOCAB, K + 1)] += 11   # copies mostly right
    t_lp = mx.array(tgt) - mx.logsumexp(mx.array(tgt), axis=-1, keepdims=True)
    p = np.array(mx.softmax(apply_top_p(t_lp, 0.95), axis=-1)).astype(np.float64)
    p /= p.sum(axis=1, keepdims=True)
    tops = [np.argsort(-p[j])[:4] for j in range(K)]
    draw = np.random.default_rng(5)
    seqs, ms = [], []
    for _ in range(trials // chunk):
        packets = []
        for _ in range(chunk):
            toks = [int(tops[j][0 if draw.random() < 0.75 else draw.integers(1, 4)]) for j in range(K)]
            q = bg.SparseDraftQ(mx.array(toks, dtype=mx.int32)[:, None],
                                mx.zeros((K, 1), dtype=mx.float32), VOCAB)
            drafts = mx.array(toks, dtype=mx.uint32)
            packets.append((bg._verify_stochastic(sampler, t_lp, drafts, q), drafts, q))
        mx.eval([pk for pk, _, _ in packets])
        for pk, drafts, q in packets:
            out = bg._settled_verify(pk.tolist(), sampler, t_lp, drafts, q)
            m = out[0]
            ms.append(m)
            emitted = list(out[1:1 + m]) + [out[1 + K + m] if m < K else out[1 + 2 * K]]
            while len(emitted) < K + 1:
                emitted.append(int(draw.choice(VOCAB, p=p[len(emitted)])))
            seqs.append(emitted)
    return np.array(seqs), np.array(ms), p


def bucket(tok, row):
    top = np.argsort(-row)[:TOP]
    lut = np.full(VOCAB, TOP)
    lut[top] = np.arange(TOP)
    return lut[tok], np.append(row[top], 1 - row[top].sum())


def tvs(pairs, p, rng):
    n = len(pairs)
    b0, w0 = bucket(pairs[:, 0], p[0])
    b1, w1 = bucket(pairs[:, 1], p[1])
    joint = np.zeros((TOP + 1, TOP + 1))
    np.add.at(joint, (b0, b1), 1)
    ref_joint = np.outer(w0, w1)
    out = {}
    out["first"] = 0.5 * np.abs(np.bincount(pairs[:, 0], minlength=VOCAB) / n - p[0]).sum()
    out["second"] = 0.5 * np.abs(np.bincount(pairs[:, 1], minlength=VOCAB) / n - p[1]).sum()
    out["joint"] = 0.5 * np.abs(joint / n - ref_joint).sum()
    # direct draws, same n
    a = rng.choice(VOCAB, n, p=p[0]); c = rng.choice(VOCAB, n, p=p[1])
    rb0, _ = bucket(a, p[0]); rb1, _ = bucket(c, p[1])
    rj = np.zeros((TOP + 1, TOP + 1)); np.add.at(rj, (rb0, rb1), 1)
    ref = {"first": 0.5 * np.abs(np.bincount(a, minlength=VOCAB) / n - p[0]).sum(),
           "second": 0.5 * np.abs(np.bincount(c, minlength=VOCAB) / n - p[1]).sum(),
           "joint": 0.5 * np.abs(rj / n - ref_joint).sum()}
    return out, ref


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
    accept.activate()
    rng = np.random.default_rng(0)
    ok = True
    res = {}
    for block in (False, True):
        pairs, ms, p = run(trials, block)
        out, ref = tvs(pairs, p, rng)
        res[block] = ms.mean()
        for k in ("first", "second", "joint"):
            good = out[k] < 1.5 * ref[k] + 0.004
            if k != "first" or block:
                ok &= good
            print(f"{'block' if block else 'token'} {k:6s}: TV {out[k]:.4f} (direct draws {ref[k]:.4f}) "
                  f"{'ok' if good else 'FAIL'}")
    print(f"accepted drafts per cycle: token {res[False]:.4f}, block {res[True]:.4f} "
          f"(+{res[True] - res[False]:.4f})")
    ok &= res[True] > res[False]
    for block in (False, True):
        seqs, ms, p = copy_case(trials // 2, block)
        n = len(seqs)
        line = []
        for j in range(seqs.shape[1]):
            tv = 0.5 * np.abs(np.bincount(seqs[:, j], minlength=VOCAB) / n - p[j]).sum()
            ref = 0.5 * np.abs(np.bincount(rng.choice(VOCAB, n, p=p[j]), minlength=VOCAB) / n - p[j]).sum()
            good = tv < 1.5 * ref + 0.004
            ok &= good
            line.append(f"{tv:.3f}/{ref:.3f}{'' if good else ' FAIL'}")
        b0, w0 = bucket(seqs[:, 0], p[0]); b1, w1 = bucket(seqs[:, 1], p[1])
        joint = np.zeros((TOP + 1, TOP + 1)); np.add.at(joint, (b0, b1), 1)
        jt = 0.5 * np.abs(joint / n - np.outer(w0, w1)).sum()
        rj = np.zeros((TOP + 1, TOP + 1))
        np.add.at(rj, (bucket(rng.choice(VOCAB, n, p=p[0]), p[0])[0], bucket(rng.choice(VOCAB, n, p=p[1]), p[1])[0]), 1)
        jr = 0.5 * np.abs(rj / n - np.outer(w0, w1)).sum()
        ok &= jt < 1.5 * jr + 0.004
        print(f"copy K=4 {'block' if block else 'token'}: TV per position (vs direct) {' '.join(line)}; "
              f"joint 1-2 {jt:.4f}/{jr:.4f}; accepted {ms.mean():.4f}")
    # negative control: block acceptance with the unweighted (tokenwise) residual
    src = accept._FINISH
    accept._FINISH = src.replace("float W = exp(lwr);", "float W = 1.0f;").replace(
        "float bo = b + lwr;", "float bo = b;")
    accept._K.clear()
    pairs, ms, p = run(trials, True)
    out, ref = tvs(pairs, p, rng)
    bad = out["joint"] > 1.5 * ref["joint"] + 0.004 or out["second"] > 1.5 * ref["second"] + 0.004
    print(f"negative control (unweighted residual): joint TV {out['joint']:.4f}, second {out['second']:.4f} "
          f"(direct {ref['joint']:.4f} / {ref['second']:.4f}) detected: {bad}")
    accept._FINISH = src
    accept._K.clear()
    ok &= bad
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
