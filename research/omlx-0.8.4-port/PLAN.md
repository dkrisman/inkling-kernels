# Porting inkling-kernels to oMLX 0.8.4: status and plan

Branch `omlx-0.8.4` in the clone `~/src/inkling-research/port-084` (production keeps running 0.8.3
from `this repository`). oMLX 0.8.4 lives in `~/src/inkling-research/omlx-084-env` (MLX 0.32.5).
Stock 0.8.4 vs production on our benchmarks: NOTES E48.

## 1. Where the remaining gain is (measured 1 Dec, `port/blocks.txt`)

Verify-block time, real text, 1,024 context, ms per block (decode_bench, production buffer settings):

| Rows | Stock 0.8.3 | Stock 0.8.4 | Our kernels on 0.8.3 (production) | Our kernels minus loopmix, on 0.8.4, unported |
|---:|---:|---:|---:|---:|
| 1 | 21.55 | 10.40 | 8.56 | 9.82 |
| 3 | 26.08 | 14.10 | 11.14 | 12.80 |
| 4 | 28.63 | 15.79 | 12.38 | 14.07 |

- 0.8.4's fused kernels closed most of the stock gap: its 3-row block is 14.1 ms where 0.8.3's was 26.1.
- Ours are still 21-22% faster per verify block (3.0 ms at 3 rows, 3.4 ms at 4 rows). The rest of
  production's +52% over stock 0.8.4 (E48) comes from the cycle side: drafter fusion and shortlist, depth
  gate, two-stage head, copy depth, acceptance kernels, routing drafter.

## 2. Patch sites (`tools/patch_sites.py`; `port/compare.txt`)

62 distinct oMLX attributes are patched, at 108 sites:
- **39 unchanged in 0.8.4**: nearly all of the MTP cycle and drafter: `batch_generator`
  (`_call_backbone_captured`, `_predraft`, `_settled_verify`, `_verify_stochastic`,
  `_context_copy_drafts`, `_run_verify_cycle_batched`, ...), `DFlashDrafter`, `context_copy`,
  `fused_batch.advance`, `dspark`. The cycle-side work should port with little change.
- **16 changed**. These are the model-layer functions the kernels replace:
  - `Inkling2Layer._pre`, now 0.8.4's fused attn-res + norm + loop path, `_mix_messages_normed`;
  - `Inkling2Layer._post`, now `_post_attn` / `mlp.unreduced` / `_post_mlp`;
  - `Inkling2Layer.__call__`, which now builds `_omlx_norm_w` and the bf16 loop weights;
  - `Inkling2MoE.__call__`, now `moe_sum(*unreduced(...))`;
  - `Inkling2TextModel.__call__`, `cache_layout` and `visit_caches`;
  - `banded_sink_attention`, `Model.logits_from_hidden`, `Model.mtp_partial_rollback`;
  - on the cycle side: `_run_verify_cycle_chain`, `_chain_next_drafts`, `BatchPolicy.observe_mtp`,
    `fused_batch._verify_rows_together`, `selection.select_markov`.
- **1 gone**: `Model._omlx_drafter_single_row`. `conc.py` (`slice`) keys on it; 0.8.4 sets the flag
  generically in `drafter_target.py`.

## 3. Smoke test (`port/smoke-check_logits.txt`, `port/bisect.txt`)

Teacher-forced logits, 128 steps, against stock 0.8.4 (prefill floor KL 6.0e-4):

| Kernel group alone on 0.8.4 | KL mean | Top-1 | Reading |
|---|---:|---:|---|
| all (production list) | 5.0e-2 | 96.1% | broken |
| loopmix | **1.6** | **54.7%** | broken: converts `loop_down` / `loop_gain_forget` to its own layout and replaces `_mix_messages`, but 0.8.4's `_pre` now reads those weights through `_mix_messages_normed` and its bf16 cache |
| preproj, attnres, postmix, fullproj | 4.9-5.8e-4 | 100% | numerically fine (at the floor); still need to check that they engage on the paths 0.8.4 calls |
| moe | 0 | 100% | probably **not engaged**: 0.8.4's `_post` calls `mlp.unreduced`, not `MoE.__call__` |
| vattn, attnfuse, overlap | 0 | 100% | bit-identical by design, or not engaged; need checking |

## 4. Plan

1. **Make every kernel group engage correctly on 0.8.4**, one at a time, checked by `check_logits`
   against stock 0.8.4 plus an install count or engagement probe:
   - loopmix: replace `_mix_messages_normed` too, or keep the original weight layout for 0.8.4's path;
   - moe: hook `Inkling2MoE.unreduced` / the experts call that 0.8.4's `_post_mlp` uses;
   - preproj / fullproj / attnres: re-attach to the new `_pre`, with 0.8.4's fused attn-res as the
     baseline to beat;
   - postmix: re-attach to `_post_attn` / `_post_mlp`;
   - attnfuse / overlap / vattn: check that they engage.
2. **Price each group against 0.8.4's own kernel for the same stage** (`inmodel_ab` with the 0.8.4
   interpreter). Where 0.8.4 is as fast, drop ours. Fewer patch sites means an easier upstream story.
3. **Cycle side**: depthgate, head2, draftfuse, draftshort, copyk, accept, draftw (routing), conc.
   Re-check the 5 changed cycle functions, then run the full test suite: `test_depthgate`,
   `test_head2`, `test_batch`, `test_env`, `check_logits` multilingual.
4. **Side-server A/B** against stock 0.8.4 and against production; then production moves to 0.8.4
   with the owner's yes.
5. Then the release work (HANDOFF section 6) and Inkling 2 Small, both against 0.8.4.

## 5. Status, 2 Dec

Done on the branch (`14428fa` and after):
- loopmix: 0.8.4's own loop path (`_mix_messages_normed`, `_bf16_loop_weights`) now falls back to ours.
- Cache trim: overlap's fast rollback and the depth gate's narrowing pass per-row counts to 0.8.4's
  `windows.trim`. Per-row rollback and LoopCD thinking flags go to the stock rollback.
- Results:
  - kernels on 0.8.4: verify blocks 11.07 / 12.34 ms at 3 / 4 rows, as on 0.8.3;
  - logits KL 5.5e-4 against stock 0.8.4;
  - suite passes: attnfuse, k1n, k2c, depthgate (158/158), head2 (certificates), batch, env;
  - side server clean: gate, head2, shortlist, routing and `slice` all active.
- `slice` is still the better concurrency mode on 0.8.4: 175 tok/s at 2 requests, against 137 for
  0.8.4's own batch MTP with our kernels.

Side-server measurements against production (`port/ab-port.txt`, `port/ab-port084-chat-analyze.txt`):

| | Production (0.8.3) | Port (0.8.4) | Stock 0.8.4 |
|---|---:|---:|---:|
| Uncached 11k prefill, tok/s | 2,690 | 3,200 (+19%) | 3,950 |
| Chat A/B, 4 rounds, tok/s | 183.5 | -1.76% ±0.76 | (E48: 119.9) |

Open gaps, in order:
1. **Code prompt -4.8%**: tokens/cycle -4.5% with fewer copy cycles (3.6 vs 8.4 per request). Copy
   drafting behaves differently on 0.8.4: check `_context_copy_drafts` callers and the new
   `materialize_boundary_emit` / `draft_jobs` handling in `_run_verify_cycle_chain`.
2. **ms/cycle +1.3% (+0.15 ms)**: presync +0.3 ms, build -0.35 ms. Block timing is equal, so the cost
   is in the cycle. Suspects: overlap's `TextModel.__call__`, which is 0.8.3 logic against 0.8.4's
   (+11 lines), and 0.8.4's new per-cycle work (`verify_packet`, `prepare_block`).
3. **Prefill**: we keep part of 0.8.4's prefill gain (3,200 of 3,950). Hand long prefill chunks to
   0.8.4's stock path (its fused loop path, attn-res and experts) where it is faster.

## 6. Status, 2 Dec (later)

- **Prefill**: loopmix keeps its kernel layout beside the original weights (callers read it through
  `_LW`), so 0.8.4's fused loop path works on prefill. attnres hands chunks over 16 rows to 0.8.4's
  `_post`. Uncached 11k prefill: 3,900 tok/s (stock 0.8.4 3,916; production 2,690; +45%).
- **Long context**: 0.8.4 sends full-attention visits with >= 32K keys to its own long-decode
  attention. vattn now takes row-exact verify rows back. 3-row blocks:
  - 64K context: 13.60 ms (0.8.3 with our kernels 13.62; stock 0.8.4 17.34);
  - 128K context: 16.73 ms (stock 0.8.4 19.62; ours on 0.8.3 failed at 128K in decode_bench, with a
    TypeError in a kernel call).
- **Gated cycles**: overlap's fast rollback now also takes narrowed (depth-gated) cycles. Exact
  (`test_depthgate` 158/158); `INKLING_OVERLAP_FAST_GATED=0` turns it off.
- **Chat A/Bs against production**: -1.52% ±0.83 (before the gated rollback), +0.25% ±0.80, -0.01%
  ±1.00. Tokens per cycle are +2.1-2.4% in the last two.
  - Mix-adjusted ms/cycle is +0.19 ±0.01 ms in all three. It is spread thin: synced verify +0.08 ms,
    drafter +0.03, oMLX cache and sampler steps +0.03. That points at runtime overhead (MLX 0.32.5 /
    0.8.4's loop), not at one patch. 0.8.4 does not run on MLX 0.32.4, so the two cannot be separated.
- **Edit A/B**: +2.94% ±3.67.

Before production moves:
- the join test (`tools/join_bench.py`) on the port;
- the greedy output check, multilingual `check_logits` against stock 0.8.4, and the full
  production benchmark on a side server;
- then the owner's yes. the service script would point at a 0.8.4 install, and the hook repo would
  become this branch merged into main.

## 7. Final checks, 2 Dec (`port/final.txt`, `port/greedy-route.sh`)

- **Multilingual logits, 9 languages, 256 steps.** Port against stock 0.8.4 is in the same class as
  production against stock 0.8.3:
  - top-1 is 94.9-97.7% (production 95.3-98.8%);
  - mean KL is 4.9e-3 to 3.0e-2 (production 4.3e-3 to 3.4e-2);
  - the port is lower on es, ar, ja and higher on zh, ko, hi. Single-position spikes appear in both.
- **Join test**: a request joining at 11k context stalls the running one 0.12-0.56 s. Both finish in
  8.7-13.1 s.
- **Temperature-0 isolation**: 0/15 joined requests identical, as on production (E45/E46: 0-3/15).
- **Concurrency (`slice`)**: 2 requests 161-176 tok/s, 4 requests 171-177; a short request
  finishes in 0.50 s. No server errors.
- **Greedy, interleaved on the side server**: port matches or beats production (code 190.0 vs 190.4,
  prose 175.7 vs 169.8, explain 174.3 vs 171.6). The full-benchmark gap against E43 came from
  comparing the side server with the production server.
- **Open: routing has no effect on 0.8.4.**
  - On 0.8.3: greedy longctx 172.2 with routing vs 166.4 without (tokens/cycle 2.10 vs 2.03).
  - On 0.8.4: 163.3 vs 165.6 (2.02 vs 2.05).
  - The long trunk is applied (debug counter: ~500 routed drafts per request), the drafter code is
    identical in both versions, and the prefill path is ruled out (`INKLING_ATTNRES_STOCK_PREFILL=0`).
    The trunk drafts no better on 0.8.4. Cause not found yet.
