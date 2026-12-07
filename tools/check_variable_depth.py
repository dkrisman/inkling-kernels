"""Exact check: is speculative verification still distribution-exact when the draft depth varies?

Enumerates every draft path on a small vocabulary with random prefix-dependent target (p) and
draft (q) conditionals, computes the exact distribution of what one cycle emits (accepted
prefix + one extra token), completes it with the target's own conditionals to a fixed length
and compares with the target's joint distribution. No sampling, no model, CPU only.

Depth rules
  fixed       always K drafts
  predictable draft position i+1 only if max q(. | x_<=i) >= thr: the decision reads the prefix
              and the draft distribution, never the token about to be drawn (a depth gate)
  peek        token-wise only: after drawing x_i, verify it only if q(x_i) >= thr, otherwise
              drop it and sample the position from p (a gate that looks at the drawn token)

Verifiers
  tokenwise   Leviathan / Chen
  block       Sun et al. 2024 (arXiv 2403.10444, Algorithm 2) as in accept.py: P_0 = 1,
              P_i = min(1, P_{i-1} p(x_i)/q(x_i)); residual at t ~ max(P_t p - q, 0) with mass S_t;
              tau = largest t with u_t <= h_t, h_K = P_K at the path's own last draft K,
              h_t = S_t / (S_t + 1 - P_t) before it
  block-bad   negative control: block rule with the unweighted residual max(p - q, 0)

Expected: every row ~1e-16 except 'peek' and 'block-bad'.
"""
import itertools

import numpy as np

V, KMAX = 3, 3


def tables(seed, sparse):
    rng = np.random.default_rng(seed)
    p, q = {}, {}
    for n in range(KMAX + 1):
        for pre in itertools.product(range(V), repeat=n):
            a = rng.dirichlet(np.ones(V) * 0.7)
            b = rng.dirichlet(np.ones(V) * 0.7)
            if sparse and rng.random() < 0.4:          # sparse draft support, sometimes one-hot
                keep = rng.random(V) < 0.5
                if not keep.any():
                    keep[rng.integers(V)] = True
                b = np.where(keep, b, 0.0); b /= b.sum()
            p[pre], q[pre] = a, b
    return p, q


def complete(out, p):
    """Extend every emitted string to length KMAX + 1 with the target's conditionals."""
    tot = {}
    for w, mass in out.items():
        for tail in itertools.product(range(V), repeat=KMAX + 1 - len(w)):
            m, pre = mass, w
            for y in tail:
                m *= p[pre][y]; pre = pre + (y,)
            tot[pre] = tot.get(pre, 0.0) + m
    return tot


def target_joint(p):
    tot = {}
    for w in itertools.product(range(V), repeat=KMAX + 1):
        m = 1.0
        for i, y in enumerate(w):
            m *= p[w[:i]][y]
        tot[w] = m
    return tot


def emit(out, pre, dist, mass):
    for y in range(V):
        if dist[y] > 0 and mass > 0:
            out[pre + (y,)] = out.get(pre + (y,), 0.0) + mass * dist[y]


def tokenwise(p, q, goes_on, peek_thr=None):
    out = {}

    def rec(pre, mass):
        if not goes_on(pre):
            return emit(out, pre, p[pre], mass)                    # bonus token from the target
        for x in range(V):
            qx = q[pre][x]
            if qx == 0:
                continue
            if peek_thr is not None and qx < peek_thr:             # drawn token dropped unverified
                emit(out, pre, p[pre], mass * qx)
                continue
            a = min(1.0, p[pre][x] / qx)
            rec(pre + (x,), mass * qx * a)
            res = np.maximum(p[pre] - q[pre], 0)
            if res.sum() > 0:
                emit(out, pre, res / res.sum(), mass * qx * (1 - a))

    rec((), 1.0)
    return out


def block(p, q, goes_on, weighted=True):
    out = {}

    def rec(pre, mass, P, hs, residuals):
        # hs[t], residuals[t] for the internal nodes t = 0 .. len(pre) - 1 above this one
        if not goes_on(pre):                                        # leaf: K = len(pre), h_K = P_K
            h = hs + [P[-1]]
            later = 1.0
            for t in range(len(pre), -1, -1):
                prob = h[t] * later
                later *= 1 - h[t]
                if t == len(pre):
                    emit(out, pre, p[pre], mass * prob)
                else:
                    emit(out, pre[:t], residuals[t], mass * prob)
            return
        res = np.maximum((P[-1] if weighted else 1.0) * p[pre] - q[pre], 0)
        S = res.sum()
        denom = S + 1 - P[-1]
        h_t = S / denom if denom > 0 else 1.0
        r_dist = res / S if S > 0 else np.zeros(V)
        for x in range(V):
            qx = q[pre][x]
            if qx == 0:
                continue
            rec(pre + (x,), mass * qx, P + [min(1.0, P[-1] * p[pre][x] / qx)], hs + [h_t], residuals + [r_dist])

    rec((), 1.0, [1.0], [], [])
    return out


def worst(make, sparse):
    err = 0.0
    for seed in range(40):
        p, q = tables(seed, sparse)
        got, want = complete(make(p, q), p), target_joint(p)
        err = max(err, max(abs(got.get(w, 0.0) - want[w]) for w in want))
    return err


def main():
    fixed = lambda K: (lambda p, q: (lambda pre: len(pre) < K))
    pred = lambda thr: (lambda p, q: (lambda pre: len(pre) < KMAX and (len(pre) == 0 or q[pre].max() >= thr)))
    pred0 = lambda thr: (lambda p, q: (lambda pre: len(pre) < KMAX and q[pre].max() >= thr))   # may draft nothing
    rows = []
    for sparse in (False, True):
        tag = "sparse q" if sparse else "dense q"
        for K in (1, 2, 3):
            rows.append((f"tokenwise fixed K={K}", tag, worst(lambda p, q: tokenwise(p, q, fixed(K)(p, q)), sparse)))
            rows.append((f"block     fixed K={K}", tag, worst(lambda p, q: block(p, q, fixed(K)(p, q)), sparse)))
        for thr in (0.5, 0.7):
            rows.append((f"tokenwise predictable thr={thr}", tag, worst(lambda p, q: tokenwise(p, q, pred(thr)(p, q)), sparse)))
            rows.append((f"block     predictable thr={thr}", tag, worst(lambda p, q: block(p, q, pred(thr)(p, q)), sparse)))
            rows.append((f"block     predictable thr={thr}, depth 0 allowed", tag, worst(lambda p, q: block(p, q, pred0(thr)(p, q)), sparse)))
        rows.append(("tokenwise PEEK thr=0.5 (illegal gate)", tag, worst(lambda p, q: tokenwise(p, q, fixed(3)(p, q), peek_thr=0.5), sparse)))
        rows.append(("block-bad fixed K=3 (negative control)", tag, worst(lambda p, q: block(p, q, fixed(3)(p, q), weighted=False), sparse)))
    for name, tag, err in rows:
        print(f"{name:<48} {tag:<9} max |P - target| = {err:.1e}   {'exact' if err < 1e-12 else 'NOT exact'}")
    bad = [r for r in rows if (r[2] >= 1e-12) != ("PEEK" in r[0] or "block-bad" in r[0])]
    print("ok" if not bad else f"UNEXPECTED: {bad}")


if __name__ == "__main__":
    main()
