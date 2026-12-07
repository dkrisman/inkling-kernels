#!/usr/bin/env python3
"""Exactness check (CPU-only) for a depth gate reading drawn prefix probabilities:
  - Deciding whether to verify d2 (len(pre)==1): may read H(q_0), H(q_1), AND q_0(d_0) (prefix token already drawn).
  - Deciding whether to verify d3 (len(pre)==2): may read H(q_0..2), AND q_0(d_0), q_1(d_1) (never q_2(d_2)!).
Negative control: reading q_i(d_i) of the token about to be verified (illegal peek under block verification).
"""
import sys
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import check_variable_depth as C


def ent(dist):
    p = dist[dist > 0]
    return float(-(p * np.log(p)).sum())


def prefix_prob_rule(thr1, thr2):
    """Legal predictable rule reading prefix drawn probs q(x_i) for i < len(pre) + current entropy."""
    def make(p, q):
        def goes_on(pre):
            if len(pre) == 0:
                return True
            if len(pre) >= C.KMAX:
                return False
            # Drawn prefix log-probs: ONLY i < len(pre)!
            lp_prefix = sum(np.log(max(q[pre[:i]][pre[i]], 1e-12)) for i in range(len(pre)))
            h_cur = ent(q[pre])
            if len(pre) == 1:
                return (h_cur - 0.5 * lp_prefix) <= thr1
            return (h_cur - 0.5 * lp_prefix) <= thr2
        return goes_on
    return make


def block_illegal_peek(p, q, thr):
    """Negative control: drops token x_i after drawing it if q(x_i) < thr (peeking at current token!)."""
    out = {}

    def rec(pre, mass, P, hs, residuals):
        if len(pre) >= C.KMAX:
            h = hs + [P[-1]]
            later = 1.0
            for t in range(len(pre), -1, -1):
                prob = h[t] * later
                later *= 1 - h[t]
                if t == len(pre):
                    C.emit(out, pre, p[pre], mass * prob)
                else:
                    C.emit(out, pre[:t], residuals[t], mass * prob)
            return
        res = np.maximum(P[-1] * p[pre] - q[pre], 0)
        S = res.sum()
        denom = S + 1 - P[-1]
        h_t = S / denom if denom > 0 else 1.0
        r_dist = res / S if S > 0 else np.zeros(C.V)
        for x in range(C.V):
            qx = q[pre][x]
            if qx == 0:
                continue
            if len(pre) >= 1 and qx < thr:
                # Illegal peek: abort before verifying x, treat pre as leaf!
                h = hs + [P[-1]]
                later = 1.0
                for t in range(len(pre), -1, -1):
                    prob = h[t] * later
                    later *= 1 - h[t]
                    if t == len(pre):
                        C.emit(out, pre, p[pre], mass * qx * prob)
                    else:
                        C.emit(out, pre[:t], residuals[t], mass * qx * prob)
                continue
            rec(pre + (x,), mass * qx, P + [min(1.0, P[-1] * p[pre][x] / qx)], hs + [h_t], residuals + [r_dist])

    rec((), 1.0, [1.0], [], [])
    return out


def main():
    for sparse in (False, True):
        tag = "sparse q" if sparse else "dense q"
        for thr1, thr2 in ((1.4, 1.2), (1.0, 0.9)):
            rule = prefix_prob_rule(thr1, thr2)
            e_tok = C.worst(lambda p, q, r=rule: C.tokenwise(p, q, r(p, q)), sparse)
            e_blk = C.worst(lambda p, q, r=rule: C.block(p, q, r(p, q)), sparse)
            print(f"tokenwise prefix-prob ({thr1},{thr2}) {tag:<9} max |P - target| = {e_tok:.1e}  {'EXACT' if e_tok < 1e-12 else 'NOT EXACT'}")
            print(f"block     prefix-prob ({thr1},{thr2}) {tag:<9} max |P - target| = {e_blk:.1e}  {'EXACT' if e_blk < 1e-12 else 'NOT EXACT'}")
        e_bad = C.worst(lambda p, q: block_illegal_peek(p, q, 0.4), sparse)
        print(f"block     ILLEGAL PEEK (0.4)   {tag:<9} max |P - target| = {e_bad:.1e}  {'EXACT' if e_bad < 1e-12 else 'NOT EXACT'}")


if __name__ == "__main__":
    main()
