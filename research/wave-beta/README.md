# Research wave beta: index

- `BRIEF.md`: what the four agents were asked (28 November 2026).
- `RESEARCH-FABLE.md`, `RESEARCH-NEON.md`, `RESEARCH-CARBON.md`, `RESEARCH-ASTRA.md`: the reports
  as delivered. Paths in them (`$S/...`, `neon-scratch/...`, relative links) refer to
  `~/src/inkling-research/wave-beta/`, where the raw runs, traces and kernel clones stay
  (about 1.4 GB; manifest in `../DATA.md`).
- `SYNTHESIS.md`: what is measured, where the reports disagree, what is dead, and the plan.

## Patches (`patches/`), all against `ab68831`, every new path behind a switch that is off by default

| File | What | Status |
|---|---|---|
| `neon-wave-beta.patch` | Neon's verify stack: `INKLING_POSTMIX_OPROJ=1`, `INKLING_POSTMIX_PR_BF16=1`, `INKLING_MOE_K2E_HALF=4`, `INKLING_HOST_DIET=1` (attnfuse, moe, overlap, postmix, preproj) | measured, ready |
| `head2-two-stage.patch` | Fable's two-stage verify LM head, `INKLING_HEAD2=M` (head2.py, tests, one line in draftq.py, hook block) | measured, ready; not exact, owner's decision |
| `verify-stack-combined.patch` | the two above together (Astra; identical to applying both) | measured, ready |
| `carbon-wave-beta.patch` | Carbon's prefix-surprise gate `INKLING_GATE_SCORE=lpq` and layer-0 fusion `INKLING_LAYER0_FUSE=1` | measured on `ab68831`; merges with the stack via `git apply -3`, but the layer-0 path needs a fix under `INKLING_HOST_DIET` (SYNTHESIS 4) |
| `chaincost-alt-ctx.patch` | Fable's cost-tool additions: `alt:` variants, `sdpas` / `sdpaf`, `CHAIN_CTX` | tool, ready |
| `record/*.patch` | dead experiments kept for the record: Fable's K2E hoist and K1G lane-major, Carbon's K2G / oproj_a2 / lmhead_a2 / gqa_mat / vattn_gqa_rel, Astra's K2E simdgroup geometry, short draft block, co-located weights and scales | slower; do not apply |

## Tools (`tools/<agent>/`), copied as delivered

They expect to run from their scratch folder or a clone with the patches applied; read the
header of each before use.

- **fable**: `hook/` (side-server hook modules: `fable_probe.py` head timing and the per-request
  gate-mix line, `fable_shadow.py` same-seed shadow heads, `fable_vdelay.py`, `fable_prerb.py`,
  `fable_prestart.py`, `fable_gc.py`, `fable_seed.py`), `analysis/ab_adjust.py` (mix-adjusted
  A/B analysis, ±0.01-0.02 ms per arm), `shadow_summary.py`, `gate_signal.py`, `depth0.py`,
  `gap_timeline.py`, `cb_profile.py`, `trace_blocks.py`; `tools/ab_fable.sh` (refuses an output
  folder that holds results), `side_fable.sh`, `inmodel_fable.sh`, `trace_blocks.sh`;
  `tests/head2_price.py` (swap-in-place pricing of a head), `test_prerb.py`, `test_prestart.py`,
  `head_twostage.py`, `draft_block_bench.py`, `block_modes.py`.
- **carbon**: `clean_audit.py` (full accounting of the block at 1k and 11k), `offline_pricing.py`
  (gate exactness enumeration and CV, tilt bound), `audit_step2.py` (mask cost in `sdpa_decode`),
  `run_metal_trace.py`, `verify_final_patch.py`, `bench_step4*.py`, `lmhead_prototype.py`,
  `run_ab_*.py`.
- **neon**: `full_accounting.py`, `analyze_gate.py`, `check_pq_exact.py` (exactness of
  earlier-draw gate inputs), `bound_expert_tilt.py`, `profile_host.py`, `dump_cycle.py`,
  `trace_live.sh`, and the kernel experiments `test_*.py`.
- **astra**: `combined_ab.py` (counterbalanced A/B runner with startup checks),
  `combined_fidelity.py` (multi-row KL on identical positions), `canonical_fidelity.py`,
  `gate_evidence.py`, `route_*.py` (expert-reuse pricing), `trace_cycles.py`, `trace_side.py`.

## Results (`results/<agent>/`)

Text summaries copied from the scratch folders, plus three re-analyses made for the synthesis
with Fable's `ab_adjust.py`: `fable/ab-twostage-3-adjusted.txt`, `neon/ab-neon-adjusted.txt`,
`astra/combined-ab-adjusted.txt`.
