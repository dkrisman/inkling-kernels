# Research wave beta: synthesis and plan

**Status, 29 November.** Phase 1 is live (NOTES E25): the stack, layer 0 and the head measured
-0.474 ±0.007 ms per cycle (-4.0%), chat +3.3% ±0.75, edit +3.1% ±2.0; production 176.4 tok/s.
Phase 3's host question is answered in the same A/B: the host diet alone is +0.014 ±0.007 ms,
so no native cycle path. Phase 2 is live too (E26): Carbon's rule refit on a fresh capture,
tokens/cycle +1.95%, chat +0.95% ±0.66; production 179.8 tok/s. Phase 4 (E27-E29) built nothing
that pays: o_proj is 0.42 ms per block; the 11k mask, ported out of oMLX's kernel bit-identically
(also natively), leaves whole 11k blocks unchanged (the calls are bound by cold key/value reads);
pre-decoded scales < ~0.08 ms. Plan complete.

29 November 2026. Four reports against `ab68831` (production at about 172 tok/s chat mean):
`RESEARCH-FABLE.md`, `RESEARCH-NEON.md`, `RESEARCH-CARBON.md`, `RESEARCH-ASTRA.md` in this
folder. Their scratch folders (raw runs, traces, clones) stay in
`~/src/inkling-research/wave-beta/<name>-scratch/`; the patches, tools and result summaries are
copied here (`README.md` has the index). Nothing in the repo or in production was changed by the
agents; this note changes nothing either.

## 1. What is measured and ready

| Item | Source | Measured | Fidelity | Status |
|---|---|---|---|---|
| **Neon verify stack**: gate + o_proj as one wide kernel (`INKLING_POSTMIX_OPROJ=1`, "op_fast1024"), router weights read as BF16 (`INKLING_POSTMIX_PR_BF16=1`), 16-lane K2E rows after the gate at 4 rows (`INKLING_MOE_K2E_HALF=4`), Python host diet (`INKLING_HOST_DIET=1`) | Neon 1 | ms/cycle **-0.282 ±0.021** (Neon's A/B, mix-adjusted), **-0.305 ±0.021** (Astra's independent A/B); blocks -0.34 / -0.23 / -0.38 ms at 2 / 3 / 4 rows | PR_BF16 and host diet bit-identical; op_fast and K2E half within noise (`check_logits` KL 8.9e-4 vs stock, live is 1.4e-3); narrowed = plain, 208 / 208 | `patches/neon-wave-beta.patch`, all switches default off |
| **Two-stage verify LM head** (`INKLING_HEAD2=4096`): the drafter's 4-bit head copy screens the vocabulary, ~4,096 tokens per row rescored exactly, a per-cycle certificate, exact redraw when it fails | Fable 3.1 | ms/cycle **-0.156 ±0.009** (Fable, 4 rounds), -0.142 and -0.145 (Fable, earlier code), **-0.165 ±0.04** on top of Neon (Astra); edit -0.151 ±0.012 | **Not exact.** Every kept token carries the exact logit; the top-p line can move by one group of tied logits in 0.02% of live rows. Same seed on 94,708 live cycles (Fable) and 3,461 (Astra): no cycle emitted anything different. Log-probabilities returned to clients differ by up to 1.3e-3 nats | `patches/head2-two-stage.patch`; turning it on is the owner's decision |
| **Both together** | Astra 1 | chat **+3.42% ±0.75 tok/s**, ms/cycle **-0.446 ±0.021** (adjusted; -3.7%), every round positive; edit (12 per arm) cycle -4.35%, tok/s +2.1% (95% -2.6 to +6.9) | as above | `patches/verify-stack-combined.patch` (= Neon + head2, byte for byte) |
| **Layer 0 on the fused input path** (`INKLING_LAYER0_FUSE=1`): layer 0 runs at full 4-row width on every gated cycle on the stock path (row-exact qmv reads its 20 MB in_proj once per row) | Carbon 2 | blocks -0.050 ms at 4 rows, -0.075 at 3 (every round) | `check_logits` KL 4.5e-4; narrowed = plain 158 / 158 | in `patches/carbon-wave-beta.patch`, measured on `ab68831` only (see 4) |

So about **-0.5 ms per cycle (+4%) is built, tested and replicated**, plus whatever the gate adds.
The four reports agree on these numbers where they overlap: Neon's stack measured -0.28 and
-0.30 ms in two independent A/Bs, the head -0.14 to -0.17 in five.

## 2. Converging but not yet confirmed

**A better depth-gate signal: the drafter's probability of tokens already drawn.** Three agents
found the same thing independently. Deciding whether to keep draft j may read q_i(d_i) for
i < j-1 (tokens drawn before the one being decided) without breaking exactness; all three proved
it by exhaustive enumeration with a negative control (Neon `check_pq_exact.py`, Carbon
`offline_pricing.py`, Astra `gate-exactness.txt`). A non-argmax first draw (33% of prose cycles)
halves the chance that the later drafts survive, which the entropy cannot see.

| Rule | Held-out gain over the live (2.8, 1.7) | Prose |
|---|---|---|
| Fable: learned, all legal inputs | +0.48% | +1.0 |
| Neon: earlier-draw probabilities + request EMA | +0.30% (E21 costs), +0.38% (Neon costs) | +0.9 to +1.0 |
| Carbon: `u = (H + -log q(d)) / 2`, implemented (`INKLING_GATE_SCORE=lpq`) | +0.46 to +0.52% | +0.9 |
| Server A/B of Carbon's rule (with layer-0 fusion) | +1.52% ±0.89 and -0.98% ±1.20 (pooled +0.48%) | |

Fable's bound: a signal that knew each position's true overlap with the target would earn +3.4%
over the live rule; with every legal drafter input the R² of the survival prediction goes 0.36 to
0.42 against 0.63 with the target. The drafter's own signal is nearly used up. All fits ran on
`cap-depth3-big`, which predates the shortlist and uses E21's costs; both change with section 1.

## 3. Where the reports disagree, and what settles it

**The host (brief question E).** Neon and Carbon read 0.56 to 0.84 ms of GPU idle per cycle in
Metal traces and propose recovering it (Neon 9, a native primitive for the cycle: +2.5 to +4%,
2.5 to 3.5 days; Carbon 6, fewer post-gate submits: +0.8 to +1.4%). Fable and Astra say the
traced idle is made by the trace. Fable's evidence is untraced and causal: the trace slows the
host by ~30% (8.6 vs 6.7 ms of thread CPU), GPU busy time in the traced run equals the untraced
cycle, and seven host-side changes (precomputed rollback, starting the first visit early,
`gc.freeze`, more early submits, a later gate read) recovered nothing at ±0.01 to 0.03 ms. Added
host work costs 1:1 up to about visit 8 and nothing after visit 12, so the host is exactly
sufficient early in the cycle and ahead later. Neon's host diet cuts 0.37 ms of host CPU alone,
bit-identical, but was only measured bundled with GPU changes.
- **Settles it**: an A/B of the Neon stack with and without `INKLING_HOST_DIET` (host-only,
  identical GPU work). Astra's bar: at least 0.12 ms per cycle before anyone builds a native
  cycle path. If it reads ~0, drop question E; Fable is right and the GPU paces the cycle.

**E23's "1.7 ms of GPU waiting for the host" was wrong** (Fable 2.5, Neon). In `chaincost.py`'s
pipelined mode consecutive blocks run on the GPU at the same time (15.0 ms of command buffers per
9.97 ms of GPU busy), so 9.96 ms is not what one block costs. A cycle that syncs cannot overlap
that way. Carbon adds why early submits looked costly there: two blocks in flight hit MLX's
10-buffer cap. Corrected in NOTES E24.

**The LM head is bandwidth-bound, not compute-bound** (Fable, Carbon): a row adds 25 us to its
464 us, and Carbon's column-major head (kernel A2's structure) measured +0.009 to +0.027 ms. Only
fewer bytes help, which is what the two-stage head does. E18's "the stock LM head too" is
corrected in NOTES E24.

**o_proj.** Carbon found the gate + o_proj at 0.82 ms per 3-row block, the largest unoptimized
item, and proposed a split-K kernel (estimated -0.18 to -0.28 ms). Neon's op_fast1024 already
measures -0.23 ms on the same call. Re-price the call after Neon's stack before building a
second version.

## 4. Integration notes

- The four delivered patches apply to `ab68831` alone. Neon and the head are disjoint (Astra
  combined them). Carbon's patch merges with them (`git apply -3`, no conflict), but **its
  layer-0 path breaks under Neon's host diet**: with `INKLING_HOST_DIET=1`,
  `preproj.attn_inputs` takes a fast path that reads `self.attn_input` before Carbon's
  `layer_idx == 0` branch, and layer 0 has no `attn_input`. Move the layer-0 branch first, and
  check that the diet's cached `_pp_proj_fast` is built for layer 0 too.
- `chaincost-alt-ctx.patch` (Fable: `alt:` variants, `sdpas` / `sdpaf` targets, `CHAIN_CTX`)
  applies on top of the stack.
- Small fixes found along the way:
  - **Stale draft after a redraw** (Fable). After an acceptance overflow oMLX redraws the cycle
    but adopts the next block, drafted from the discarded packet. It happens 2 times in 100,000
    cycles; forced on every cycle it took acceptance from 56% to 39%. The head patch redrafts
    after its own redraws; `accept.py` should do the same.
  - `tools/ab_analyze.py`'s gate shares come from each server's last 2,000-cycle line (Fable);
    `INKLING_PROBE_DELAY_US` fires on a quarter of cycles with the gate on, and `gpu_gaps.py`
    miscounts cycles (Fable, Astra); `chaincost.py`'s `epi2` counts 0 calls because the first
    block after a 1,024-token prefill resizes the window (Carbon).
  - Fable's `analysis/ab_adjust.py` regresses ms per cycle on the cycle-shape mix and resolves an
    arm to ±0.01 to 0.02 ms in 3-4 rounds, where `ab_analyze.py` gives ±0.3%. It needs a
    per-request gate-mix line (Fable's `fable_probe.py` logs it); without it it falls back to
    tokens per cycle (±0.02 ms). Adopt it, and log that line from `depthgate.py`.

## 5. Dead (measured; don't repeat)

| Idea | Who | Result |
|---|---|---|
| Sliding attention reshaped for MLX's matrix path (Fable 5) | Fable, Neon, Carbon | +4 to +5 ms per block: 8 threadgroups on 80 cores |
| Split-K NAX verify attention; grouped attention at 11k | Neon | +0.7 to +0.9 ms at 1k, +0.2 at 11k; `sdpa_decode` already at the multiply-add rate |
| Python mask-free 2-pass attention at 11k | Carbon | +0.7 ms serially (wins only in parallel microbenchmarks) |
| Expert dedup kernels (K2D, sub-simdgroup K1G, atomic-ticket K2G), K2E with fewer simdgroups at the barrier, K2E hoisted activations, K1G lane-major walk | Neon, Carbon, Astra, Fable | +0.1 to +1.9 ms; the occupancy finding below |
| Weights and scales co-located (8 / 16-word tiles, 11.5 GB), uint4 gate+up repack, pre-dequantized BF16 | Astra, Neon | +0.055 to +0.115 ms; bytes x2-4 for BF16 |
| Row-shared loopmix and PR, small-grid o_proj (A2 / NAX shapes) | Neon, Carbon | +0.13 to +1.1 ms |
| Column-major or wide-grid LM head | Carbon, Fable | +0.01 to +0.03 ms (bandwidth-bound) |
| Host: precomputed rollback, early first visit, `gc.freeze`, more early submits, later gate read, `OVERLAP_EVERY` 6 / 8, dropping early submit 1 | Fable, Neon, Carbon | 0 to +0.1 ms worse |
| Expert-union-tilted second drafts | Astra, Neon, Carbon | oracle bounds +0.0 to +0.21% (Astra's best band); measured slope 167 us per extra expert at every visit (3 rows) |
| Shorter draft block (8 -> 4 inputs) | Astra, Neon, Fable | chat -0.31% ±0.67 (A/B); calibration breaks (pos 2 TV 0.6) |
| Depth 0 (verify no draft) | Fable, Neon, Carbon | <= +0.11% |
| Previous-cycle features, proposer agreement, structural / suffix gate signals | Fable, Neon, Astra | +0.00 to +0.05% |
| An 11k KV-cache copy bug | Neon | none; the 11k cost is 8 full-attention reads plus fuller sliding windows |

**The occupancy finding** (Neon, confirmed by every kernel result above): on this GPU, kernels
that shrink their grid to share weights across rows lose, because those weights already sit in
the cache across concurrent threadgroups. What won kept >= 2,000 simdgroups and removed a launch
(op_fast1024), halved bytes without shrinking the grid (PR_BF16), or cut idle lanes (K2E half).

## 6. Proposed plan

Ordered by measured gain per day. Phases 1 and 3 need only measurements this wave already has a
method for; 2 needs a fresh capture; 4 is new work.

**Phase 1: land the measured stack (about 1 day).**
1. Apply `verify-stack-combined.patch` (Neon + head) and `chaincost-alt-ctx.patch` to the repo,
   switches off. Run `test_head2.py`, `test_head2_guard.py`, `test_depthgate.py`, `test_k2c.py`,
   `test_attnfuse.py`, `test_preproj.py`, `test_overlap.py`, `check_logits.py`.
2. Port Carbon's layer-0 fusion on top with the host-diet fix; `inmodel_ab.sh` at 3 and 4 rows
   against the stack (kill below 0.04 ms); `test_depthgate.py`.
3. Fix the stale draft after a redraw in `accept.py`; adopt `ab_adjust.py` and the per-request
   gate-mix log line; fix the tool bugs in section 4.
4. One A/B, 4 rounds, chat and edit: stack (+ layer 0) against today's production, analyzed with
   `ab_adjust.py`. Expected about -0.5 ms per cycle; Neon's kill condition is a regression on
   edit. Then production, with or without `INKLING_HEAD2` (owner's decision; the head is
   two-thirds of a point at M = 16,384 if a stricter setting is wanted).

**Phase 2: the gate on the new stack (about 1.5 days).**
5. Re-measure per-depth cycle costs (`INKLING_GATE_FORCE=1|2|3` arms) on the Phase 1 stack.
6. Take a fresh depth-3 capture with the shortlist (`DRAFT_SHORTLIST=...`), 60+ requests.
7. Refit three candidates on it, held out by request: the sum rule, Carbon's `lpq` rule (already
   built), and a two-table learned rule with earlier-draw probabilities (Fable / Neon). Extend
   `tools/check_variable_depth.py` to the rule chosen.
8. A/B the winner, 6 rounds. Kill below +0.3% held out or a code regression over 0.5%.
   Expected +0.3 to +0.5% (prose about +1%).

**Phase 3: settle the host question (half a day).**
9. A/B the Phase 1 stack with and without `INKLING_HOST_DIET` (bit-identical, host only), and
   Carbon's post-gate submit schedule (submits at visits 1, 2, 8, 14, ...; 5 lines in
   `overlap.py`). Under 0.12 ms per cycle for the diet: question E is closed and no native
   cycle path is built. Above it: price Neon 9 properly.

**Phase 4: the remaining kernel candidates, measured before built.**
10. Re-price gate + o_proj after op_fast1024 (`chain_live.sh` with an `oproj` target). Build
    Carbon's split-K version only if the call is still over ~0.5 ms per block.
11. Long context: Carbon measured the full-attention float mask (91% zeros at 11k) at 51 to 58 us
    per visit inside `sdpa_decode`, about -0.45 ms per 11k block (+3.5% on longctx, +0.4% on the
    chat mean). The fix is in oMLX's C++ `sdpa_decode` (a mask-free branch for far keys) or a way
    to pass only the near-key mask; it means patching and rebuilding the installed oMLX
    extension. First: confirm the per-visit mask cost in the block at 11k (`CHAIN_CTX=11000`).
12. Pre-decoded scales alone (without co-location, which lost): one in-model test. E18 bounds it
    at ~5 us per call per kernel; Astra's packed-layout loss suggests it is smaller.

**Decision for the owner: the drafter.** All four agents conclude that drafter acceptance is the
only lever left above about 2%. Fable recommends un-parking distillation; Neon estimates +10 to
25% from closing tokens per cycle toward 2.6-3.2. Every non-training idea this wave is at or under
~1% except the Neon stack and the head. If more than Phases 1-4 (about +4.5 to +5% together) is
wanted, that is where it is.

Expected after Phases 1-3: about -0.5 to -0.55 ms per cycle and +0.3 to +0.5% from the gate,
i.e. +4.5 to +5% chat, about 180 tok/s, if the head is on; about +3% without it.
