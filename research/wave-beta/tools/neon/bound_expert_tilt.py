#!/usr/bin/env python3
"""Exact ORACLE upper bound on Astra 4 / Carbon 8 (expert-overlap-tilted 2nd drafts).

For 16 real verify states at context 1024:
1. Run 2-row prefix [anchor, d1] to get exact target distribution p(d2 | anchor, d1) and top-8 candidates.
2. Hook every MoE router to record the exact 8 routed experts per row across all 48 visits.
3. Run [anchor, d1, cand] for each of the top-8 candidates cand (exact full-model routing!).
4. Compute exact new distinct experts added by row 2 across all 48 visits for every candidate.
5. Compute:
   - Spread (mean - min) of new experts across top-8 candidates, priced at 2.6 us/expert (BRIEF.md).
   - Optimal distribution tilt q' over the top-8 (assuming perfect drafter q=p!) maximizing
     (1 + P1 + sum_c min(p_c, q'_c)) / (ms_base + 0.0026 * sum_c q'_c * (new_exp_c - mean_new_exp)).
"""
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx

REPO = "~/src/inkling-research/wave-beta/neon-scratch/inkling-kernels"
sys.path.insert(0, REPO)
import decode_bench as db
from mlx_lm.models.cache import make_prompt_cache
from omlx.patches.inkling2 import model as M


def main():
    mx.disable_compile()
    model, tok = db.load()
    # Install only stock/light path — we hook postmix/router directly via M.Inkling2MoE.route
    # Actually stock Inkling2MoE.route runs on every visit when moe/postmix aren't installed!
    recorded = []
    orig_route = M.Inkling2MoE.route

    def hooked_route(self, x):
        inds, w = orig_route(self, x)
        recorded.append(inds)
        return inds, w

    M.Inkling2MoE.route = hooked_route

    ids = tok.encode((Path(REPO) / "NOTES.md").read_text())
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids[:1024]]), cache=cache))
    pos = 1024

    n_states = 16
    K_CAND = 8
    COST_PER_EXPERT_MS = 0.0026   # 2.6 us/expert/visit (BRIEF.md line 122)
    CYCLE_MS = 11.70
    BASE_TOK_BEFORE_D2 = 1.65     # 1 + E[P1] (representative prose/code avg)

    all_spreads = []
    all_means = []
    all_mins = []
    all_maxs = []
    all_v0_corr = []
    # For optimal tilt calculation across all states
    opt_gains = []
    best_single_gains = []

    for s in range(n_states):
        anchor, d1 = ids[pos], ids[pos + 1]
        # Get p(d2 | anchor, d1)
        recorded.clear()
        lg2 = model(mx.array([[anchor, d1]]), cache=cache)[0, 1]
        p2_full = mx.softmax(lg2.astype(mx.float32), axis=-1)
        top_idx = mx.argsort(-p2_full)[:K_CAND]
        top_p = p2_full[top_idx]
        mx.eval(top_idx, top_p)
        cands = top_idx.tolist()
        probs = np.array(top_p.tolist(), dtype=np.float64)
        # Roll back [anchor, d1] (2 rows -> trim 2? No, rollback keeps 1 row, so keep anchor only? Wait:
        # easier: keep cache at pos by trimming 2? Let's use mtp_partial_rollback(-1) or snapshot!)
        # Actually we can advance cache by 1 (anchor), then run [d1, cand] or rollback 1 from [anchor, d1]!
        assert model.mtp_partial_rollback(cache, 0, 1)  # commits anchor, drops d1!
        # Wait: now cache is at pos+1 (after anchor). Let's test [d1, cand] as rows 0, 1, or even better:
        # we want 3-row block [anchor, d1, cand]! So let's keep anchor committed and test [d1, d2, cand] (3 rows):
        # We already have anchor committed. Run [d1, d2] first? Let's just use d0=ids[pos+1], d1=ids[pos+2]!
        d0, d1 = ids[pos + 1], ids[pos + 2]
        # Get p(d2 | anchor, d0, d1): run [d0, d1] and rollback 1? No, we need cache at pos+1 for ALL cands!
        # If we run [d0, d1, cand] and rollback(accepted=0, num_drafts=2), that commits d0! We want cache UNCHANGED!
        # Wait: can we rollback all 3? mtp_partial_rollback(cache, -1, 2) -> keep = 0!
        # Check model.py: keep = accepted + 1; rejected = num_drafts - accepted = 2 - (-1) = 3!
        # padded[:, 0:3] is EXACTLY the original pre-block conv state!!
        # Let's verify that works!
        lg2 = model(mx.array([[d0, d1]]), cache=cache)[0, 1]
        p2_full = mx.softmax(lg2.astype(mx.float32), axis=-1)
        top_idx = mx.argsort(-p2_full)[:K_CAND]
        top_p = p2_full[top_idx]
        mx.eval(top_idx, top_p)
        cands = top_idx.tolist()
        probs = np.array(top_p.tolist(), dtype=np.float64)
        assert model.mtp_partial_rollback(cache, -1, 1)  # drops both d0 and d1, restores cache to pos+1!

        new_exp_total = np.zeros(K_CAND)
        new_exp_v0 = np.zeros(K_CAND)
        base_exp_total = 0.0
        for ci, c in enumerate(cands):
            recorded.clear()
            out = model(mx.array([[d0, d1, c]]), cache=cache)
            mx.eval(out, *recorded)
            assert len(recorded) == 48, f"expected 48 visits, got {len(recorded)}"
            tot_new = 0
            tot_base = 0
            for v, ind_arr in enumerate(recorded):
                arr = np.array(ind_arr)  # (3, 8)
                s01 = set(arr[0].tolist()) | set(arr[1].tolist())
                s2 = set(arr[2].tolist())
                tot_base += len(s01)
                add = len(s2 - s01)
                tot_new += add
                if v == 0:
                    new_exp_v0[ci] = add
            new_exp_total[ci] = tot_new
            base_exp_total = tot_base
            assert model.mtp_partial_rollback(cache, -1, 2)  # restores cache to pos+1!

        # Advance cache by 3 tokens to get a fresh state next iteration
        mx.eval(model(mx.array([ids[pos + 1:pos + 17]]), cache=cache))
        pos += 16

        # Probability-weighted mean over top-8 (normalized within top-8)
        w = probs / probs.sum()
        mean_new = float((w * new_exp_total).sum())
        min_new = float(new_exp_total.min())
        max_new = float(new_exp_total.max())
        spread = mean_new - min_new
        all_means.append(mean_new)
        all_mins.append(min_new)
        all_maxs.append(max_new)
        all_spreads.append(spread)
        if np.std(new_exp_v0) > 0 and np.std(new_exp_total) > 0:
            all_v0_corr.append(float(np.corrcoef(new_exp_v0, new_exp_total)[0, 1]))

        # Optimal tilt q' over top-8 (assuming perfect drafter q=p on top-8, mass_top8 = probs.sum()):
        # Moving delta mass from token i to cheaper token j changes:
        #   d_tokens = -delta (if q'_j >= p_j, you lose 100% of acceptance on moved mass; wait:
        #   if q = p, ANY movement away from p reduces sum min(p, q') by exactly TV(p, q') = delta!)
        #   d_ms = -delta * (new_exp[i] - new_exp[j]) * COST_PER_EXPERT_MS
        # Moving delta from i to j ONLY improves tok/ms if:
        #   (E_tok - delta) / (CYCLE_MS - delta * d_ms_per_unit) > E_tok / CYCLE_MS
        #   <=> d_ms_per_unit > CYCLE_MS / E_tok  (i.e. > 11.70 / 2.2 = 5.3 ms saved per 1.00 lost token!!)
        # Let's check exact optimization over q' in simplex!
        p_rem = max(0.0, 1.0 - probs.sum())
        e_tok_base = BASE_TOK_BEFORE_D2 + probs.sum()  # upper bound if q=p on top-8
        best_ratio = e_tok_base / CYCLE_MS
        # Try shifting each token i fully to min-expert token j_min
        j_min = int(np.argmin(new_exp_total))
        q_opt = probs.copy()
        for ci in range(K_CAND):
            if ci == j_min:
                continue
            saved_ms = (new_exp_total[ci] - new_exp_total[j_min]) * COST_PER_EXPERT_MS
            if saved_ms > CYCLE_MS / e_tok_base:
                q_opt[j_min] += q_opt[ci]
                q_opt[ci] = 0.0
        tok_opt = BASE_TOK_BEFORE_D2 + np.minimum(probs, q_opt).sum()
        ms_opt = CYCLE_MS + ((q_opt - probs) * new_exp_total).sum() * COST_PER_EXPERT_MS
        opt_gains.append((tok_opt / ms_opt) / (e_tok_base / CYCLE_MS) - 1.0)
        # Also check forcing 100% mass on j_min (extreme tilt)
        tok_min = BASE_TOK_BEFORE_D2 + probs[j_min]
        ms_min = CYCLE_MS - (mean_new - min_new) * COST_PER_EXPERT_MS
        best_single_gains.append((tok_min / ms_min) / (e_tok_base / CYCLE_MS) - 1.0)

        print(f"state {s:2d}: top8_mass={probs.sum():.3f} base_exp={base_exp_total:3.0f}/48 "
              f"new_exp mean={mean_new:.1f} min={min_new:.0f} max={max_new:.0f} "
              f"spread={spread:.1f} exp ({spread*COST_PER_EXPERT_MS*1000:.0f} us) "
              f"opt_gain={opt_gains[-1]*100:+.4f}%")

    print("\n=== ORACLE SUMMARY (Astra 4 / Carbon 8) ===")
    print(f"States: {n_states}, candidates/state: {K_CAND}")
    print(f"New distinct experts added by row 2 (sum over 48 visits): "
          f"mean={np.mean(all_means):.1f}, min={np.mean(all_mins):.1f}, max={np.mean(all_maxs):.1f}")
    print(f"Mean ORACLE spread (mean - min among top-8): {np.mean(all_spreads):.1f} experts = "
          f"{np.mean(all_spreads)*COST_PER_EXPERT_MS*1000:.1f} us ({np.mean(all_spreads)*COST_PER_EXPERT_MS/CYCLE_MS*100:.2f}% of cycle)")
    print(f"Max possible single-token swap saving (max - min): {(np.mean(all_maxs)-np.mean(all_mins))*COST_PER_EXPERT_MS*1000:.1f} us")
    print(f"Break-even saving needed to justify losing 1.0 token of acceptance: {CYCLE_MS/2.2*1000:.0f} us (5.3 ms/tok!)")
    print(f"Oracle optimal tilt gain (even knowing all 48 visits' routing): {np.mean(opt_gains)*100:+.4f}% (nonzero on {sum(g>0 for g in opt_gains)}/{n_states} states)")
    print(f"Forcing min-expert token among top-8: {np.mean(best_single_gains)*100:+.2f}% (HURTS hugely due to acceptance loss)")
    if all_v0_corr:
        print(f"Visit-0 overlap vs 48-visit total overlap correlation r = {np.mean(all_v0_corr):+.3f}")


if __name__ == "__main__":
    main()
