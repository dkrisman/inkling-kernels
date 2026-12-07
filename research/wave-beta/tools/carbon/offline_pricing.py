#!/usr/bin/env python3
"""Step 3 offline pricing on existing captures (CPU only):
1. Exhaustive exactness verification for prefix-realized token probabilities pq_0..pq_{i-1}
   and depth-0 narrowing under Sun et al. block verification.
2. Depth-gate feature & policy exploration on cap-depth3-big (30,438 cycles, 60 requests):
   - Drawn-token surprise (-log pq0, -log pq1) vs distribution entropies (qent, dent)
   - Full-vocab vs top-32 draft confidence (dmax, dent, nq)
   - Nonlinear / logistic / GBT / MLP / 2D-grid policies (5-fold CV by request)
   - Depth-0 narrowing (keeping 0 drafts -> 1-row target step when H0 is very high)
   - Request-history / EMA features
3. Shortlist size & expert-union tilting bounds from cap-short and cap-sfx.
"""
import contextlib
import glob
import io
import itertools
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "~/src/inkling-kernels/tools")
import check_variable_depth as cvd
import gate_sim as G

# E21 measured in-server cycle costs (ms)
COSTS = {
    "base": {"code": 11.92, "prose": 11.78, "explain": 11.79, "longctx": 12.85, "edit": 12.42},
    "d3": 0.105,
    "r4": {"code": 1.49, "prose": 1.49, "explain": 1.46, "longctx": 1.45, "edit": 1.49},
    "s1": {"code": 1.05, "prose": 1.04, "explain": 1.09, "longctx": 1.37, "edit": 1.05},
}


def verify_exactness_pq_and_d0():
    print("=== 1. EXACTNESS PROOF: DRAWN-TOKEN PREFIX PROB (pq_{<i}) & DEPTH 0 ===")
    # Rule that uses q_0(x_0) to decide depth >= 2, and q_0(x_0)*q_1(x_1) to decide depth >= 3,
    # and max(q_0) to decide depth >= 1 (allowing depth 0!).
    def pq_rule(p, q):
        def goes_on(pre):
            k = len(pre)
            if k >= cvd.KMAX:
                return False
            if k == 0:
                return q[pre].max() >= 0.45  # depth 0 allowed using q_0(.)!
            if k == 1:
                # uses ALREADY-DRAWN token pre[0]'s probability q[()][pre[0]] AND q[pre] entropy/max!
                return q[()][pre[0]] * q[pre].max() >= 0.20
            if k == 2:
                return q[()][pre[0]] * q[pre[:1]][pre[1]] * q[pre].max() >= 0.10
            return False
        return goes_on

    for sparse in (False, True):
        err_tw = cvd.worst(lambda p, q: cvd.tokenwise(p, q, pq_rule(p, q)), sparse)
        err_bl = cvd.worst(lambda p, q: cvd.block(p, q, pq_rule(p, q)), sparse)
        print(f"  sparse={str(sparse):5s}: tokenwise err={err_tw:.2e}, block err={err_bl:.2e} -> {'EXACT' if max(err_tw, err_bl) < 1e-12 else 'FAIL'}")


def analyze_gate():
    print("\n=== 2. DEPTH GATE SIGNAL & DEPTH-0 EXPLORATION (cap-depth3-big) ===")
    with contextlib.redirect_stdout(io.StringIO()):
        r, _, _ = G.prepare(G.load(["~/src/inkling-research/cap-depth3-big"]), 0.2)

    g = r["_g"]
    prompt = r["_p"]
    keep = np.isin(prompt, ["code", "prose", "explain", "longctx"])
    r = {k: v[keep] for k, v in r.items()}
    g, prompt = g[keep], prompt[keep]
    prompts = ["code", "prose", "explain", "longctx"]
    n = len(g)
    print(f"Loaded {n} cycles across 4 chat prompts: " + ", ".join(f"{p}={int((prompt==p).sum())}" for p in prompts))

    # Block verification expected tokens per cycle at depth j = 0, 1, 2, 3:
    # Wait: for j=0, emitted tokens = 1.0!
    # For j=1: 1 + a320!
    # Wait: note a subtle point in gate_fit.py!
    # In gate_fit.py:
    #   P2 = min(1, min(1, r0) * r1)
    #   P3 = min(1, P2 * r2)
    #   tok = [1 + a320, 1 + a320 + P2, 1 + a320 + P2 + P3]
    #HOLD ON! Look at gate_fit.py line 55:
    # When a gate conditions j >= 2 on pq0 = q_0(d_0), d_0 has ALREADY been drawn!
    # Conditional on the drawn d_0, the expected tokens at j=1 is 1 + min(1, r0), NOT 1 + a320!
    # (For rules that do NOT depend on d_0, E[min(1, r0) | q_0, q_1] == E[min(1, r0) | q_0] ONLY IF q_1 didn't depend on d_0,
    # WAIT A SECOND! q_1 = q(. | d_0) ALREADY DEPENDS ON d_0!!
    # Let's check BOTH 1 + a320 AND 1 + min(1, r0)!)
    P1_realized = np.minimum(1.0, r["r0"])
    P2_realized = np.minimum(1.0, P1_realized * r["r1"])
    P3_realized = np.minimum(1.0, P2_realized * r["r2"])

    # Notice: in a real cycle, d_0, d_1, d_2 are drawn, then H1 = H(q(.|d_0)) ALREADY depends on d_0!
    # Let's check if E[P1_realized - a320 | H0 + H1 <= 2.8] != 0!
    H = [np.maximum(r[f"qent{j}"], 0.0) for j in range(3)]
    DH = [np.maximum(r[f"dent{j}"], 0.0) for j in range(3)]
    QM = [np.clip(r[f"qmax{j}"], 1e-6, 1.0) for j in range(3)]
    DM = [np.clip(r[f"dmax{j}"], 1e-6, 1.0) for j in range(3)]
    NQ = [np.maximum(r[f"nq{j}"], 1.0) for j in range(3)]
    PQ = [np.clip(r[f"pq{j}"], 1e-6, 1.0) for j in range(3)]
    LPQ = [-np.log(x) for x in PQ]

    sel_test = (H[0] + H[1]) <= 2.8
    print(f"  Check conditioning bias of a320 vs min(1, r0) when H0+H1<=2.8:")
    print(f"    overall mean: a320={r['a320'].mean():.4f}, min(1,r0)={P1_realized.mean():.4f}")
    print(f"    on H0+H1<=2.8: a320={r['a320'][sel_test].mean():.4f}, min(1,r0)={P1_realized[sel_test].mean():.4f}")
    print(f"    on H0+H1> 2.8: a320={r['a320'][~sel_test].mean():.4f}, min(1,r0)={P1_realized[~sel_test].mean():.4f}")

    # Notice! For ANY depth d in {0, 1, 2, 3} chosen from legal prefix inputs,
    # 1 + sum_{i=1}^d P_i_realized is ALWAYS an EXACT UNBIASED Monte Carlo estimator of emitted tokens
    # for EVERY legal policy (including policies reading pq0 for d>=2 and H1(d0) for d>=2)!
    # Whereas replacing P1_realized with a320 is ONLY unbiased when d>=1 is constant (always >=1),
    # because d>=2 only adds P2 and P3, not P1! (In gate_fit.py d is always >=1, so P1 is included in ALL arms,
    # hence using a320 simply reduces variance of P1 without biasing differences between d=1,2,3!
    # Whereas if d=0 is allowed and d>=1 depends only on q_0 (not d_0), E[P1_realized | q_0] = a320 is ALSO exact!)
    tok_d123 = np.stack([
        1.0 + r["a320"],
        1.0 + r["a320"] + P2_realized,
        1.0 + r["a320"] + P2_realized + P3_realized,
    ], axis=1)

    base = np.array([COSTS["base"][p] for p in prompt])
    r4 = np.array([COSTS["r4"][p] for p in prompt])
    s1 = np.array([COSTS["s1"][p] for p in prompt])
    ms_d123 = np.stack([
        base + COSTS["d3"] + (2.0 / 48.0) * r4 - s1,
        base + COSTS["d3"] + (2.0 / 48.0) * r4,
        base + COSTS["d3"] + r4,
    ], axis=1)

    # 5 folds by request
    fold = np.zeros(n, dtype=int)
    for p in prompts:
        for i, gid in enumerate(np.unique(g[prompt == p])):
            fold[g == gid] = i % 5

    def eval_depths_123(d):
        res = {}
        for p in prompts:
            m = prompt == p
            t = tok_d123[m, d[m] - 1].sum()
            ms = ms_d123[m, d[m] - 1].sum()
            t2 = tok_d123[m, 1].sum()
            ms2 = base[m].sum()
            res[p] = (t / ms) / (t2 / ms2) - 1.0
        return np.mean(list(res.values())), res

    # Oracle for d in {1, 2, 3}
    # Per prompt lambda ~ t2 / ms2
    lam_p = np.array([(tok_d123[prompt == p, 1].sum() / base[prompt == p].sum()) for p in prompts])
    p_idx = np.array([prompts.index(p) for p in prompt])
    lam_vec = lam_p[p_idx]
    d_oracle = 1 + np.argmax(tok_d123 - lam_vec[:, None] * ms_d123, axis=1)
    m_or, pp_or = eval_depths_123(d_oracle)
    m_live, pp_live = eval_depths_123(1 + ((H[0] + H[1]) <= 2.8).astype(int) + (((H[0] + H[1]) <= 2.8) & ((H[0] + H[1] + H[2]) <= 1.7)).astype(int))
    print(f"\n  Baseline live (2.8, 1.7): mean={100*m_live:+.2f}% | " + ", ".join(f"{p}={100*pp_live[p]:+.2f}%" for p in prompts))
    print(f"  True per-cycle ORACLE   : mean={100*m_or:+.2f}% | " + ", ".join(f"{p}={100*pp_or[p]:+.2f}%" for p in prompts))

    # How does r0 behave as a function of pq0 vs qmax0 on prose?
    mp = prompt == "prose"
    print("\n  Prose diagnostics — what happens when d_0 is a non-top1 / low-pq0 draw?")
    top_draw = PQ[0][mp] >= QM[0][mp] * 0.999
    print(f"    prose share where d_0 == argmax(q_0): {top_draw.mean()*100:.1f}%")
    print(f"    prose when d_0 == argmax: E[P1]={P1_realized[mp][top_draw].mean():.3f}, E[P2]={P2_realized[mp][top_draw].mean():.3f}, E[P3]={P3_realized[mp][top_draw].mean():.3f}")
    print(f"    prose when d_0 != argmax: E[P1]={P1_realized[mp][~top_draw].mean():.3f}, E[P2]={P2_realized[mp][~top_draw].mean():.3f}, E[P3]={P3_realized[mp][~top_draw].mean():.3f}")

    # Test candidate 1D/2D score families in 5-fold CV!
    # Notice: for deciding d >= 2 (keep d_1), legal features are:
    #   H0, QM0, DH0, DM0, NQ0, PQ0 (and LPQ0 = -log PQ0!), H1, QM1, DH1, DM1, NQ1
    # For deciding d >= 3 (keep d_2), legal features add:
    #   PQ1 (and LPQ1 = -log PQ1!), H2, QM2, DH2, DM2, NQ2
    families = {
        "live_Hsum": (-(H[0] + H[1]), -(H[0] + H[1] + H[2])),
        "lpq_H": (-(LPQ[0] + H[1]), -(LPQ[0] + LPQ[1] + H[2])),
        "lpq05_H": (-(0.5 * LPQ[0] + 0.5 * H[0] + H[1]), -(0.5 * (LPQ[0] + LPQ[1]) + 0.5 * (H[0] + H[1]) + H[2])),
        "pq_qmax": (PQ[0] * QM[1], PQ[0] * PQ[1] * QM[2]),
        "pq_dmax": (PQ[0] * DM[1], PQ[0] * PQ[1] * DM[2]),
        "dent_sum": (-(DH[0] + DH[1]), -(DH[0] + DH[1] + DH[2])),
        "lpq_dent": (-(LPQ[0] + DH[1]), -(LPQ[0] + LPQ[1] + DH[2])),
        "w_H": (-(0.7 * H[0] + 1.3 * H[1]), -(0.5 * H[0] + 0.8 * H[1] + 1.4 * H[2])),
        "gap_lpq": (-((LPQ[0] - np.log(QM[0]) ) + H[0] + H[1]), -((LPQ[0] - np.log(QM[0])) + (LPQ[1] - np.log(QM[1])) + H[0] + H[1] + H[2])),
    }

    # Also fit a ridge regression / linear predictor directly predicting P2_realized and P3_realized!
    X2 = np.column_stack([
        np.ones(n), H[0], H[1], DH[0], DH[1], QM[0], QM[1], DM[0], DM[1],
        np.log(NQ[0]), np.log(NQ[1]), PQ[0], LPQ[0], (PQ[0] >= QM[0] * 0.999).astype(float),
        H[0] * H[1], PQ[0] * QM[1], PQ[0] * DM[1], DH[0] - H[0], DH[1] - H[1],
    ])
    # Request-causal EMA of realized accepted count m from previous cycles in the same request!
    ema_m = np.full(n, 1.0)
    for gid in np.unique(g):
        idx = np.flatnonzero(g == gid)
        # sort by timestamp t
        idx = idx[np.argsort(r["t"][idx])]
        cur = 1.0
        for ii in idx:
            ema_m[ii] = cur
            cur = 0.85 * cur + 0.15 * r["m"][ii]
    X2_ema = np.column_stack([X2, ema_m])

    X3 = np.column_stack([
        X2_ema, H[2], DH[2], QM[2], DM[2], np.log(NQ[2]),
        PQ[1], LPQ[1], (PQ[1] >= QM[1] * 0.999).astype(float),
        PQ[0] * PQ[1] * QM[2], PQ[0] * PQ[1] * DM[2], DH[2] - H[2],
    ])

    print("\n  --- 5-fold Request-CV Comparison of Legal Gate Signals ---")
    for name, (s2, s3) in families.items():
        g2 = np.quantile(s2, np.linspace(0.05, 0.85, 41))
        g3 = np.quantile(s3, np.linspace(0.15, 0.98, 46))
        d_cv = np.zeros(n, dtype=int)
        for f in range(5):
            tr = fold != f
            best_sc = -1e9
            best_pair = (0.0, 0.0)
            # Vectorized grid evaluation per prompt on tr
            p_tr = prompt[tr]
            pmasks = [p_tr == p for p in prompts]
            t2_base = [tok_d123[tr][pm, 1].sum() / base[tr][pm].sum() for pm in pmasks]
            s2_tr, s3_tr = s2[tr], s3[tr]
            tk_tr, ms_tr = tok_d123[tr], ms_d123[tr]
            for a2 in g2:
                v2 = s2_tr >= a2
                v3_mat = v2[:, None] & (s3_tr[:, None] >= g3[None, :])
                d_mat = 1 + v2[:, None].astype(int) + v3_mat.astype(int)  # (ntr, ng3)
                # gather
                rows_idx = np.arange(len(s2_tr))[:, None]
                tk_m = tk_tr[rows_idx, d_mat - 1]
                ms_m = ms_tr[rows_idx, d_mat - 1]
                sc_vec = np.zeros(len(g3))
                for pm, tb in zip(pmasks, t2_base):
                    sc_vec += (tk_m[pm].sum(axis=0) / ms_m[pm].sum(axis=0)) / tb - 1.0
                sc_vec /= len(prompts)
                jbest = int(np.argmax(sc_vec))
                if sc_vec[jbest] > best_sc:
                    best_sc = sc_vec[jbest]
                    best_pair = (a2, g3[jbest])
            te = fold == f
            v2_te = s2[te] >= best_pair[0]
            v3_te = v2_te & (s3[te] >= best_pair[1])
            d_cv[te] = 1 + v2_te.astype(int) + v3_te.astype(int)
        mean_g, pp = eval_depths_123(d_cv)
        print(f"    {name:12s}: held-out {100*mean_g:+.2f}% (vs live {100*(mean_g - m_live):+.2f}%) | " +
              ", ".join(f"{p} {100*pp[p]:+.2f}%" for p in prompts))

    # Linear / Ridge learned score (out-of-fold predictions of P2 and P3!)
    for tag, F2, F3 in [("linear_no_ema", X2, X3[:, :X2.shape[1]]), ("linear_full", X2, np.column_stack([X2, X3[:, X2_ema.shape[1]:]])), ("linear_with_ema", X2_ema, X3)]:
        pred2 = np.zeros(n)
        pred3 = np.zeros(n)
        for f in range(5):
            tr, te = fold != f, fold == f
            reg = 10.0 * np.eye(F2.shape[1]); reg[0, 0] = 0.0
            w2 = np.linalg.solve(F2[tr].T @ F2[tr] + reg, F2[tr].T @ P2_realized[tr])
            reg3 = 10.0 * np.eye(F3.shape[1]); reg3[0, 0] = 0.0
            w3 = np.linalg.solve(F3[tr].T @ F3[tr] + reg3, F3[tr].T @ P3_realized[tr])
            pred2[te] = F2[te] @ w2
            pred3[te] = F3[te] @ w3

        # Evaluate threshold grid on pred2, pred3 within each fold cleanly (inner fit on tr using tr's own ridge!)
        d_cv = np.zeros(n, dtype=int)
        for f in range(5):
            tr, te = fold != f, fold == f
            reg = 10.0 * np.eye(F2.shape[1]); reg[0, 0] = 0.0
            w2 = np.linalg.solve(F2[tr].T @ F2[tr] + reg, F2[tr].T @ P2_realized[tr])
            reg3 = 10.0 * np.eye(F3.shape[1]); reg3[0, 0] = 0.0
            w3 = np.linalg.solve(F3[tr].T @ F3[tr] + reg3, F3[tr].T @ P3_realized[tr])
            s2_tr, s3_tr = F2[tr] @ w2, F3[tr] @ w3
            s2_te, s3_te = F2[te] @ w2, F3[te] @ w3
            g2 = np.linspace(0.05, 0.45, 41)
            g3 = np.linspace(0.10, 0.55, 46)
            p_tr = prompt[tr]
            pmasks = [p_tr == p for p in prompts]
            t2_base = [tok_d123[tr][pm, 1].sum() / base[tr][pm].sum() for pm in pmasks]
            tk_tr, ms_tr = tok_d123[tr], ms_d123[tr]
            best_sc, best_pair = -1e9, (0.2, 0.3)
            for a2 in g2:
                v2 = s2_tr >= a2
                v3_mat = v2[:, None] & (s3_tr[:, None] >= g3[None, :])
                d_mat = 1 + v2[:, None].astype(int) + v3_mat.astype(int)
                rows_idx = np.arange(len(s2_tr))[:, None]
                tk_m = tk_tr[rows_idx, d_mat - 1]
                ms_m = ms_tr[rows_idx, d_mat - 1]
                sc_vec = np.zeros(len(g3))
                for pm, tb in zip(pmasks, t2_base):
                    sc_vec += (tk_m[pm].sum(axis=0) / ms_m[pm].sum(axis=0)) / tb - 1.0
                sc_vec /= len(prompts)
                jbest = int(np.argmax(sc_vec))
                if sc_vec[jbest] > best_sc:
                    best_sc = sc_vec[jbest]
                    best_pair = (a2, g3[jbest])
            v2_te = s2_te >= best_pair[0]
            v3_te = v2_te & (s3_te >= best_pair[1])
            d_cv[te] = 1 + v2_te.astype(int) + v3_te.astype(int)
        mean_g, pp = eval_depths_123(d_cv)
        print(f"    {tag:15s}: held-out {100*mean_g:+.2f}% (vs live {100*(mean_g - m_live):+.2f}%) | " +
              ", ".join(f"{p} {100*pp[p]:+.2f}%" for p in prompts))
        print(f"      R^2 out-of-fold: P2={1 - np.var(P2_realized - pred2)/np.var(P2_realized):.3f} (vs H0+H1 R^2={np.corrcoef(H[0]+H[1], P2_realized)[0,1]**2:.3f}), "
              f"P3={1 - np.var(P3_realized - pred3)/np.var(P3_realized):.3f} (vs Hsum R^2={np.corrcoef(H[0]+H[1]+H[2], P3_realized)[0,1]**2:.3f})")

    # Test Depth-0 narrowing! (Allowing j = 0 when H0 > thr0!)
    # Even more interesting: if H0 > thr0 BEFORE predraft finishes? No, after visit 2 (saves s0_extra beyond s1),
    # OR if we skip predraft/verify completely when target's OWN bonus entropy on previous cycle was high? Wait: target's bonus distribution IS known at accept time!
    print("\n  --- Depth-0 Narrowing (j=0 -> 1-row verify step on high-entropy H0) ---")
    for s0_extra in (1.0, 1.3, 1.8):  # 1.0-1.3 ms if narrowed after visit 2; ~1.8-2.5 ms if decided before verify!
        tok_0123 = np.column_stack([np.ones(n), tok_d123])
        ms_0123 = np.column_stack([ms_d123[:, 0] - s0_extra, ms_d123])
        best_gain = -1e9
        best_thr0 = 99.0
        for thr0 in (1.8, 2.2, 2.5, 2.8, 3.0, 3.2, 3.5, 4.0, 99.0):
            v1 = H[0] <= thr0
            v2 = v1 & ((H[0] + H[1]) <= 2.8)
            v3 = v2 & ((H[0] + H[1] + H[2]) <= 1.7)
            d = v1.astype(int) + v2.astype(int) + v3.astype(int)
            res = []
            for p in prompts:
                m = prompt == p
                t = tok_0123[m, d[m]].sum()
                ms = ms_0123[m, d[m]].sum()
                t2 = tok_d123[m, 1].sum()
                ms2 = base[m].sum()
                res.append((t / ms) / (t2 / ms2) - 1.0)
            mg = float(np.mean(res))
            if mg > best_gain:
                best_gain = mg
                best_thr0 = thr0
                best_pp = dict(zip(prompts, res))
                best_sh = np.mean(d == 0)
        print(f"    s0_extra={s0_extra:.1f} ms: best H0<={best_thr0:.1f} (d=0 share {100*best_sh:.1f}%) -> {100*best_gain:+.2f}% "
              f"(delta vs live {100*(best_gain - m_live):+.2f}%) | " + ", ".join(f"{p} {100*best_pp[p]:+.2f}%" for p in prompts))


def analyze_expert_tilt_bound():
    print("\n=== 3. EXPERT-UNION TILTING ORACLE BOUND (cap-sfx) ===")
    # In cap-sfx we have 26k cycles with q1ids (up to 32 candidates), q1lq, p1ids (top 64), p1pr, r0, a320!
    # Suppose each candidate v in q1's support had a KNOWN TRUE marginal expert count delta_E(v) in [0, 8] per visit!
    # From E18 (routehack.py), 1 distinct expert per visit across 48 visits costs 0.126 ms per block!
    # Wait: how much do different plausible tokens at position 1 ACTUALLY vary in marginal distinct experts per visit?
    # Even if two tokens had independent random top-8 of 128 experts (which overstates variance vs semantically similar candidates!):
    # Given 15.5 distinct experts already in rows 0..1, a random 8-set adds Binomial-like ~8 * (1 - 15.5/128) = 7.03 experts,
    # with standard deviation across random tokens of sqrt(8 * (15.5/128) * (1 - 15.5/128)) = 0.92 experts on ONE visit,
    # and across 48 visits (even with 3-pass correlation -> ~16 independent layers), std of the 48-visit mean is 0.92 / sqrt(16) = 0.23 experts!
    # Wait: let's test BOTH sigma_E = 0.25 experts/visit AND a generous sigma_E = 0.60 experts/visit (if embeddings correlate across layers),
    # AND assume an ZERO-COST ORACLE tells the drafter the EXACT target-realized expert count of each candidate v!
    recs = []
    for f in sorted(glob.glob("~/src/inkling-research/cap-sfx/cap_*.npz")):
        try:
            d = np.load(f)
            if len(d["req"]):
                recs.append({k: d[k] for k in ("k", "r0", "a320", "q1ids", "q1lq", "p1ids", "p1pr")})
        except Exception:
            continue
    r0 = np.concatenate([x["r0"] for x in recs])
    a320 = np.concatenate([x["a320"] for x in recs])
    q1ids = np.concatenate([x["q1ids"] for x in recs])
    q1lq = np.concatenate([x["q1lq"] for x in recs])
    p1ids = np.concatenate([x["p1ids"] for x in recs])
    p1pr = np.concatenate([x["p1pr"] for x in recs])
    k = np.concatenate([x["k"] for x in recs])
    ok = (k >= 2) & np.isfinite(r0) & np.isfinite(a320)
    r0, a320, q1ids, q1lq, p1ids, p1pr = r0[ok], a320[ok], q1ids[ok], q1lq[ok], p1ids[ok], p1pr[ok]
    # Subsample 5000 cycles for fast exact computation
    rng = np.random.default_rng(42)
    idx = rng.choice(len(r0), min(5000, len(r0)), replace=False)
    a_vec = np.minimum(1.0, r0[idx])
    base_e2 = np.zeros(len(idx))
    pv_mat = np.zeros((len(idx), 32))
    qv_mat = np.zeros((len(idx), 32))
    live_mat = q1ids[idx] >= 0
    for i, ii in enumerate(idx):
        pdict = dict(zip(p1ids[ii][p1ids[ii] >= 0].tolist(), p1pr[ii][p1ids[ii] >= 0].tolist()))
        for j in range(32):
            cid = int(q1ids[ii, j])
            if cid >= 0 and np.isfinite(q1lq[ii, j]):
                qv = float(np.exp(q1lq[ii, j]))
                qv_mat[i, j] = qv
                pv_mat[i, j] = pdict.get(cid, 0.0)
        # deduplicate padding ids if any
        seen = set()
        for j in range(32):
            cid = int(q1ids[ii, j])
            if cid in seen:
                qv_mat[i, j] = 0.0
                pv_mat[i, j] = 0.0
            elif cid >= 0:
                seen.add(cid)
        s = qv_mat[i].sum()
        if s > 0:
            qv_mat[i] /= s
        base_e2[i] = np.minimum(qv_mat[i], a_vec[i] * pv_mat[i]).sum()

    base_tok = 1.0 + a320[idx].mean() + base_e2.mean()
    base_ms = 12.00  # ms/cycle
    for sigma_e in (0.25, 0.50, 1.00):
        # Uncorrelated cost per candidate ~ Normal(0, sigma_e) experts/visit -> * 0.126 ms/expert
        cost_ms = rng.normal(0.0, sigma_e * 0.126, size=(len(idx), 32))
        best_net = -1e9
        best_beta = 0.0
        for beta in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
            # q'(v) proportional to q(v) * exp(-beta * cost_ms(v))
            w = qv_mat * np.exp(-beta * cost_ms)
            z = w.sum(axis=1, keepdims=True)
            qp = np.where(z > 0, w / np.maximum(z, 1e-30), qv_mat)
            e2 = np.minimum(qp, a_vec[:, None] * pv_mat).sum(axis=1).mean()
            saved_ms = -(qp * cost_ms).sum(axis=1).mean()  # positive = ms saved
            tok_new = 1.0 + a320[idx].mean() + e2
            ms_new = base_ms - saved_ms
            gain = (tok_new / ms_new) / (base_tok / base_ms) - 1.0
            if gain > best_net:
                best_net = gain
                best_beta = beta
                best_dtok = tok_new - base_tok
                best_dms = -saved_ms
        print(f"  Oracle expert cost std={sigma_e:.2f} experts/visit ({sigma_e*0.126:.3f} ms std): "
              f"best beta={best_beta:4.1f} -> net {100*best_net:+.3f}% (dtok={best_dtok:+.4f}, dms={best_dms:+.4f} ms)")


if __name__ == "__main__":
    verify_exactness_pq_and_d0()
    analyze_gate()
    analyze_expert_tilt_bound()
