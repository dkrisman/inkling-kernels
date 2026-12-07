# ASTRA · Wave beta decode research

| Rank | Idea | Expected gain on the four chat prompts | Remaining effort, days | Fidelity | Confidence and basis |
|---|---|---|---:|---|---|
| 1 | Combine NEON’s verify kernels with FABLE’s two-stage output head | **+3.42% ±0.75% measured tok/s.** Cycle time fell **0.458 ms**, or **3.77% ±0.30%** | 0.25 to reproduce and review | Numeric-noise class on tested settings | High for these four chat prompts. Throughput improved in every round, and the incremental head saving reproduced against the NEON-only arm. |
| 2 | Extend the fused attention input path to layer zero | About +0.4% estimated from CARBON’s measured 0.050 ms per four-row block | 0.25–0.5 to check with the combined patch | Numeric-noise class in CARBON’s test | Moderate. Both standalone rounds improved. Its incremental server cost on the combined patch is open. |
| 3 | Use the probability of an earlier draft draw in the depth gate | +0.38% to +0.52% modeled in peer analyses, about +1% on prose | 0.5–1.5 to validate | Exact in distribution for prefix-legal decisions | Low to moderate. The captures predate the shortlist and the server comparisons changed several switches. |
| 4 | Favor second drafts that need fewer additional experts | About +0.21% for a hindsight policy applied only where the live gate surely keeps two drafts. The two target-free rules tested were near zero | 0.5 to screen a new predictor | Exact in distribution when the sampler receives the proposal law actually used | High for the small return in this gate band. The timing covers 736 sampled prefixes. A cheaper predictor that captures the gain remains open. |

I measured single-stream decode of Inkling-2-Mini-oQ4e-mtp on the M5 Ultra on 28–29 November 2026. All experiments used the local model, the brief’s production environment and checkout `ab68831e8872e5b68d54a6ab6700838d25c0bb12`. The chat metric weights code, prose, explain and 11k context equally. The 4,096-token edit workload has its own result. Error bars on server A/Bs are one propagated standard error unless indicated. The estimates of remaining effort are my judgment. [Research brief](BRIEF.md)

## 1. Combine the verify kernels and output head

NEON’s patch fuses the attention gate with its output projection, caches BF16 router weights, uses half-SIMD rows in the expert down-projection at four rows, and reduces Python work building the verify graph. FABLE’s patch scores the vocabulary with the drafter’s 4-bit head and rescores about 4,096 candidate tokens with the full head. The two patches apply to different files. NEON previously measured +2.10% ±0.72% chat throughput. FABLE measured 0.156 ±0.009 ms less per cycle for the head on its own. [NEON’s report](RESEARCH-NEON.md) · [FABLE’s report](RESEARCH-FABLE.md)

I applied both peer patches to a fresh checkout and compared three arms on the untraced side server. Four rounds balanced each arm’s average position in the run order. Each arm served eight 1,024-token requests per chat prompt and four 4,096-token edits, for 108 timed requests. Startup checks verified the imported kernel tree and switch values. The sampler used temperature 1.0 and top-p 0.95. [Combined patch](astra-scratch/verify-stack-combined.patch) · [Runner](astra-scratch/combined_ab.py) · [Joined A/B results and round effects](astra-scratch/combined-results.txt)

| Chat workload | Baseline tok/s | NEON tok/s | Combined tok/s | Baseline → combined ms/cycle |
|---|---:|---:|---:|---:|
| Code | 199.6 | 206.2 | 204.5 | 12.42 → 11.98 |
| Prose | 170.8 | 173.8 | 177.6 | 11.72 → 11.29 |
| Explain | 165.5 | 169.3 | 171.5 | 11.71 → 11.23 |
| 11k context | 151.7 | 157.9 | 157.2 | 12.74 → 12.26 |

NEON alone saved 0.293 ms per chat cycle in this run. Adding the head saved a further **0.165 ms**, or **1.38% ±0.32%** relative to NEON, with a cycle-time saving in all four rounds. The incremental raw throughput difference was +0.54% ±0.83%. Against the original baseline, combined chat throughput rose in every round (+2.73%, +4.73%, +4.32%, +1.94%) and tokens per cycle changed −0.48% ±0.92%. The combined arm used the two-stage head on 21,711 blocks, including warm-up. It redrew three from the full head and redrafted the following block each time. Two redraws were acceptance overflows and one hit the boundary of the exact candidate set. [Per-request logs](astra-scratch/combined-ab) · [Head counters](astra-scratch/combined-results.txt)

**Copy-heavy edit.** The first four requests per arm gave −2.06% ±4.73% throughput. I ran a separate counterbalanced comparison with eight more requests per arm. Across all **12 edits per arm**, throughput went from **208.8 to 213.2 tok/s** (+2.10%, 95% round-bootstrap interval **−2.55% to +6.90%**). Cycle time fell from **13.86 to 13.26 ms** (−4.35%, interval −6.99% to −1.85%). The baseline averaged 88.8 copy cycles per request and the combined arm 79.2. The evidence supports cheaper edit cycles. The throughput gain remains uncertain at this sample size. [Pooled edit results](astra-scratch/combined-edit-results.txt) · [Dedicated repeat](astra-scratch/combined-edit-only-results.txt)

**Fidelity.** I compared the full and two-stage heads at identical NEON hidden states and random seeds on the side server. All **3,461** sampled cycle outcomes agreed, spanning **10,370** rows, including 1,462 edit cycles. A separate 180-row test found one row where the top-p token set changed at its boundary. Every rescored value matched the full head, and the certificate caught every case with an approximate retained logit in deliberately smaller candidate sets. The head can therefore change the sampling distribution. FABLE’s larger shadow run observed the top-p boundary move on about 0.02% of rows. [Same-seed results](astra-scratch/combined-shadow-results.txt) · [Rescore and certificate tests](astra-scratch/combined-head-test.txt) · [Sampler guard tests](astra-scratch/combined-head-guard.txt)

On the brief’s original **256-step** `check_logits.py` test, mean KL versus stock was **0.000889** for the combined checkout, **0.00140** for the current live stack, and **0.00131** for stock prefill versus stock stepping. Top-1 agreement was 98.8% for the combined checkout and 99.2% for live. This test exercises the single-row path, where the full head runs. [Canonical fidelity results](astra-scratch/canonical-fidelity.txt)

I also compared the entire vocabulary on **360 identical token positions** from ten real requests, two per workload, using 40 blocks each at widths two, three and four. Relative to stock stepping, mean KL was **0.003102** for the current live stack and **0.002933** for the combination. Top-1 agreement was **98.33%** and **98.61%**, respectively. Mean KL between the combined and live stacks was **0.000669**. On the edit rows alone the combination’s KL rose from 0.00273 to 0.00308 versus stock. On this fixture the current live stack also exceeds the canonical 0.0014 reference, and stock’s row-exact verify matched stock stepping. [All multirow results](astra-scratch/combined-fidelity.txt) · [Per-token measurements](astra-scratch/combined-fidelity) · [Test code](astra-scratch/combined_fidelity.py)

For a workload with a different language, sampler or context mix, repeat the paired timing and same-seed shadow test with representative prompts. Reject a candidate if its certificate permits an approximate retained logit or its drift materially exceeds the live baseline on matched inputs. The combined artifact contains the two peer patches as supplied. For the measured side-server arm, its five switches were `INKLING_HOST_DIET=1`, `INKLING_POSTMIX_OPROJ=1`, `INKLING_POSTMIX_PR_BF16=1`, `INKLING_MOE_K2E_HALF=4` and `INKLING_HEAD2=4096`. [Verified combined patch](astra-scratch/verify-stack-combined.patch)

## 2. Extend the fused attention input path to layer zero

The live gate processes layer zero at all four rows before it decides how many to keep. CARBON adapted the first layer’s input normalization so it could use the existing fused projection and attention path. Its fresh-process comparison saved **0.050 ms at four rows** and **0.075 ms at three**. That puts a standalone gain of about 0.4% in reach on this gate. NEON also changes the projection code. The next test is the four-row block with the combined patch as control, followed by a gated-width and logits check. A repeat saving below 0.05 ms would put the server effect below this wave’s practical resolution. [CARBON’s measurements and patch tests](carbon-scratch/verify_final_patch.txt) · [Mechanism](RESEARCH-CARBON.md)

## 3. Improve the decision to verify a third draft

The useful signal in the peer results was the probability the drafter assigned to a token **already drawn** at an earlier position. It provides information beyond the entropy of the whole distribution. NEON’s rule with earlier draws and a running request statistic modeled +0.38%. FABLE’s learned rule with legal inputs modeled +0.5%. A fresh shortlist capture and fixed per-width costs from the chosen verify stack are the inexpensive first tests. For a benchmark candidate, verify prefix legality with `tools/check_variable_depth.py`, then compare against an entropy-only rule fitted on the same requests. Stop if the new features fail to earn about 0.5% on held-out requests or the four-round server comparison reverses the gain. [NEON’s gate analysis](RESEARCH-NEON.md) · [FABLE’s gate analysis](RESEARCH-FABLE.md)

CARBON has an implementation of the earlier-draw rule. Its experiments pooled to +0.48% throughput, with layer-zero fusion also enabled. The two individual multi-switch comparisons gave +1.52% ±0.89% and −0.98% ±1.20%. Their spread and the shared kernel change leave the gate’s standalone server contribution uncertain. [Three-round comparison](carbon-scratch/ab_step5_summary.txt) · [Two-round comparison](carbon-scratch/ab_lpq_l0_summary.txt)

I tested two additional signals. One measures proposal mass on whitespace, punctuation and symbols. The other looks up the empirical successor of a matching suffix in the committed history, including the first draft, and measures its agreement with the second proposal. I varied one gate decision at a time in five folds split by entire request, using 18,134 cycles from 40 requests. At the third draft the structural signal earned **+0.033%** over a matched entropy-only fit (95% request bootstrap −0.001% to +0.069%). Suffix agreement earned **+0.004%** (−0.002% to +0.011%). On prose, refitting entropy alone earned +0.473% over the live setting, compared with +0.438% for the structural rule. Only 3.8% of prose cycles had a matching suffix of four or more tokens. At the second draft both signals slightly reduced modeled throughput. These figures price a change in the gate without charging for feature computation. [Held-out results](astra-scratch/gate-evidence.txt) · [Feature and fold definitions](astra-scratch/gate_evidence.py) · [Exactness check with negative controls](astra-scratch/gate-exactness.txt)

## 4. Price expert reuse before building a proposer

I replayed 16 randomly chosen prefixes from each of 46 requests in `cap-sfx`, drawn from 26,149 eligible cycles. For each prefix I held the anchor, first draft and cache fixed, verified **every second token with positive proposal probability**, and counted how many of its eight experts were new relative to the first two rows at each of the 48 layer visits. This covered **10,806 candidate branches**. The first two rows’ routes were invariant across candidates. All 736 repeat branches reproduced their routes, and the freshly replayed target’s top token belonged to the capture’s top tie group on 723/736 prefixes. The capture predates the current shortlist. Inference about acceptance uses its recorded probabilities. [Replay and checks](astra-scratch/route_choices.py) · [Request-level evidence](astra-scratch/route-candidates)

I then timed ordinary three-row verify blocks with compilation enabled and route collection removed. Each comparison put the sampled proposal and the candidates requiring the fewest and most new experts at the same prefix. Each distinct candidate received a warm pass and two timed passes in opposite orders. The average cheapest-to-most-expensive gap was **240 µs** (95% request bootstrap 226–254). The endpoints differed by 1.44 new experts per visit, implying **167 µs per block for one extra expert at every visit**. The original E18 four-row estimate was 126 µs. A token’s cost can also reflect which particular experts it activates. This is an empirical three-row slope. [Timed blocks](astra-scratch/route-measured.txt) · [Timing harness](astra-scratch/route_timing.py)

| Price of the second-draft policy | Forced two drafts | Apply only where the live gate guarantees two, averaged over all cycles |
|---|---:|---:|
| Move every draw to the candidate with fewest new experts, ignoring acceptance | 108.9 µs, +0.90% | 33.3 µs, +0.28% |
| Move only proposal mass that can be taken without reducing expected second acceptance | **82.7 µs, +0.68%** (95% 0.61–0.75%) | **25.5 µs, +0.21%** (95% 0.16–0.27%) |

The latency differences are paired block measurements. The throughput translations hold token yield fixed and use the brief’s server cycle times. Always choosing the cheapest candidate actually loses **0.134 expected accepted tokens per cycle**, for a modeled **5.85% throughput loss** at fixed depth two. For the second row of the table, let `a = min(1, p₀(d₀)/q₀(d₀))`. Conditional expected second acceptance is `Σ min(q(v), a·p(v))`. Moving only mass above `a·p(v)` at its source can preserve or increase that sum. I used the captured 64th target probability as an upper bound for any missing token, and weighted the timed differences by the movable fraction. The gate band is `1.7 < H₀ + H₁ ≤ 2.8`, with the original gate score retained. Other bands would require pricing the discarded third row or its effect on third acceptance. Intervals resample requests within prompt. They describe repeated runs of these prompts. [Paired calculation](astra-scratch/route_timing_price.py) · [Cost-only acceptance loss](astra-scratch/route-history.txt) · [Raw request timings](astra-scratch/route-timings)

An independent calculation optimized the whole supported distribution at the same expected acceptance. With E18’s slope it gives +0.54% at fixed depth two and +0.16% in the gate band. Using the measured three-row slope raises those estimates to +0.72% and +0.21%. The timed results above use a particular mass-transfer policy and a sampled draw. The optimizer uses a linear cost model and the full proposal law. Both require advance knowledge of routing and target probabilities. [Original slope](astra-scratch/route-price.txt) · [Three-row slope](astra-scratch/route-price-three.txt)

A target-free test multiplied the probabilities of recently seen tokens by 1.5 and normalized the proposal. Matching the anchor or first draft moved 0.22% of mass and modeled −0.010% at fixed depth. Matching any of the last 16 tokens moved 2.68% and modeled −0.026%. In the guaranteed-two band, the latter rule modeled +0.028% overall (95% range −0.010% to +0.068%). Any future predictor can be screened against the saved branches on held-out requests. I would require a measurable net saving after scoring cost or a separately demonstrated benefit in the four-row band before building an online path. [Target-free policies](astra-scratch/route-history.txt) · [Pricing code](astra-scratch/route_history_price.py)

## What I checked and dropped

### Shorten the DSpark input from eight rows to four

This checkpoint uses one anchor and seven mask rows. I removed four unused mask positions, retained the trained 1,031-slot ring capacity, and let the existing drafter supply its actual proposal probabilities to acceptance. The initial four-row target verify and the entropy gate still allowed all three drafts. The shorter input can change the retained proposals because the drafter attends across its block. The fidelity class is exact in distribution under the existing verifier and legal depth rule. [Patch](astra-scratch/short-draft-experiment.patch) · [Activation and fallback checks](astra-scratch/draft-block-guard.txt)

| 1,024-token workload | Original tok/s | Four-input-row tok/s | Change |
|---|---:|---:|---:|
| Code | 193.7 | 201.7 | +4.2% |
| Prose | 171.9 | 166.3 | −3.3% |
| Explain | 172.4 | 170.1 | −1.3% |
| 11k context | 152.4 | 151.2 | −0.8% |

The untraced side server ran four counterbalanced rounds, eight timed requests per prompt and arm. The mean throughput change was **−0.31% ±0.67%**. Cycle time fell 0.41% ±0.30%, while tokens per cycle fell 0.69% ±0.89%. The one/two/three-draft shares went from 29/46/25% to 35/44/21% in the logged cumulative counts. On prose the shorter input lost 0.030, 0.036 and 0.018 accepted drafts per cycle at the first, second and third positions. Code copy cycles rose from 2.0 to 8.1 per request. I would keep the trained block length as the default. A code-specific policy would need replication on different code prompts. A setup check rejected an earlier pilot before its candidate ran. Its baseline is excluded. [A/B results](astra-scratch/draft-block-results.txt) · [Position counters](astra-scratch/draft-depth-counts.txt) · [Raw runs](astra-scratch/draft-block-4) · [Runner](astra-scratch/draft_ab.py)

### Keep fewer SIMDgroups waiting at the K2E barrier

The baseline uses 32 SIMDgroups per four-row threadgroup. I let 16 or eight groups perform multiple row/slot dots while keeping the sum and convolution in the same kernel. The baseline four-row block averaged **13.19 ms**. At eight output channels per group the 16- and eight-group versions took **13.36 and 13.38 ms**. Reducing the output tile to four channels in the 16-group version reached **13.25 ms**. Two rounds reversed the order and used 300 text blocks per arm. The three variants passed exact-logit and convolution-window comparisons across rollback. The best variant missed the 0.05 ms improvement needed to continue. NEON’s half-SIMD four-row variant uses a different mapping and has separate positive measurements. [Block times and tests](astra-scratch/geometry-four.txt) · [Experimental patch](astra-scratch/k2e-sg-experiment.patch)

### Store each block of NVFP4 weight codes beside its original scale bytes

I tested tiles of eight or sixteen 32-bit weight words, followed by their four or eight scale bytes. The kernels read directly from these contiguous tiles with their existing threadgroup geometry and arithmetic. K1G’s up/gate projection used an extra **7.64 GB** and K2E’s down-projection used **3.82 GB**, or **11.47 GB total** with the original layout retained for fallbacks. Both layouts reproduced every packed code and scale byte in all 20 physical NVFP4 layers. All logits matched byte for byte over 108 verify rows per layout through partial rollback. The call counters confirmed use on 44 of the 48 visits at each width. [Eight-word checks](astra-scratch/pack-check-8.txt) · [Sixteen-word checks](astra-scratch/pack-check-16.txt) · [Patch and test](astra-scratch/weight-scales-experiment.patch)

At four rows the original block averaged **13.125 ms**. Packing only K1G at eight words cost 0.055 ms. Packing only K2E saved 0.005 ms. With both projections packed, the eight- and sixteen-word tiles **cost 0.070 and 0.055 ms**. At three rows the original averaged **11.665 ms** and packing both cost **0.095 and 0.115 ms**, respectively. Each measurement used two rounds in opposite order and 300 real-text blocks per arm. I would drop these layouts. CARBON’s proposal also predecodes scale values to FP16 and rearranges the gate/up weights. Its estimated 2–3% return depends on work beyond this tested layout and needs its own block measurement. [Four-row runs](astra-scratch/packed-four.txt) · [Three-row runs](astra-scratch/packed-three.txt) · [CARBON’s distinct proposal](RESEARCH-CARBON.md)

### Treat traced idle as a measurement of the traced server

I counted complete cycles between consecutive verify-cycle entry events during four separate Metal recordings. A denominator based on settled-call callbacks saw 118 events. The cycle-entry denominator counted **693 full cycles**, including narrowed verifies. The table reports intervals during which the side process had no GPU work executing. Other observed processes accounted for 3–19 µs per cycle inside those intervals. [Trace analysis](astra-scratch/trace-complete-cycles.txt) · [Counter and phase definitions](astra-scratch/trace_cycles.py)

| Prompt | Full cycles | Traced cycle | Gap | Waiting for a late commit | After late commit, before GPU start | Work already queued |
|---|---:|---:|---:|---:|---:|---:|
| Code | 169 | 13.11 ms | 641 µs, 4.89% | 256 µs | 268 µs | 105 µs |
| Prose | 181 | 12.24 ms | 607 µs, 4.96% | 171 µs | 282 µs | 140 µs |
| Explain | 177 | 12.41 ms | 540 µs, 4.35% | 176 µs | 253 µs | 98 µs |
| 11k context | 166 | 13.37 ms | 568 µs, 4.25% | 190 µs | 252 µs | 113 µs |

The three attribution columns cover gaps of at least 20 µs. Smaller gaps account for another 13–14 µs per cycle. The traced verify used 7.89–8.24 ms of thread CPU, versus roughly 6.7 ms in the brief’s ordinary run. FABLE’s untraced rollback reordering, early start and GC variants earned no speedup. NEON’s package saves time and changes both GPU and host work. The independent gain from a native cycle primitive remains unmeasured. Before spending multiple days on one, demonstrate at least 0.12 ms per cycle from a controlled untraced reduction in host work with identical GPU kernels. [Trace recordings](astra-scratch/trace-live) · [FABLE’s host controls](RESEARCH-FABLE.md) · [NEON’s package](RESEARCH-NEON.md)

## Reproduction

Commands below run from `wave-beta/astra-scratch` with `PY=$HOME/.local/share/uv/tools/omlx/bin/python` and `source kernels/tools/live_env.sh`. Use fresh output directories for reruns. The collectors check the side port and run one GPU workload at a time. The archived results are linked from each section.

```sh
"$PY" -IB combined_ab.py combined-repeat
"$PY" -IB combined_summary.py combined-repeat
"$PY" -IB combined_ab.py combined-edit-repeat --edit-only
"$PY" -IB edit_summary.py combined-repeat combined-edit-repeat
"$PY" -IB combined_ab.py combined-shadow-repeat --shadow
"$PY" -IB ../fable-scratch/analysis/shadow_summary.py combined-shadow-repeat
"$PY" -IB combined_fidelity.py combined-fidelity-repeat
"$PY" -IB canonical_fidelity.py
(
    export INKLING_HOST_DIET=1 INKLING_POSTMIX_OPROJ=1
    export INKLING_POSTMIX_PR_BF16=1 INKLING_MOE_K2E_HALF=4
    "$PY" -IB combined-kernels/test_head2_guard.py
    "$PY" -IB combined-kernels/test_head2.py 20
)
"$PY" -IB draft-kernels/test_draftblock_guard.py
"$PY" -IB draft_ab.py draft-repeat --rounds 4 --runs 2 --block 4
"$PY" -IB kernels/tools/ab_analyze.py draft-repeat base
"$PY" -IB geometry_ab.py geometry-repeat --rows 4 --unit
for words in 8 16; do
    INKLING_MOE_PACK_K1="$words" INKLING_MOE_PACK_K2="$words" "$PY" -IB expert-kernels/test_packlayout.py
done
"$PY" -IB geometry_ab.py pack-four-repeat --rows 4 --arms live k1p8 k2p8 both8 both16
"$PY" -IB geometry_ab.py pack-three-repeat --rows 3 --arms live both8 both16
"$PY" -IB gate_evidence.py ../../cap-sfx
"$PY" -IB kernels/tools/check_variable_depth.py
"$PY" -IB trace_side.py trace-repeat
for prompt in code prose explain longctx; do
    "$PY" -IB kernels/tools/gpu_gaps.py "trace-repeat/$prompt" trace-repeat/events
done
"$PY" -IB trace_cycles.py trace-repeat
for first in 0 4 8 12 16 20 24 28 32 36 40 44; do
    "$PY" -IB route_choices.py routes-repeat --start "$first" --limit-requests 4 || break
done
for first in 0 4 8 12 16 20 24 28 32 36 40 44; do
    "$PY" -IB route_timing.py routes-repeat timing-repeat --start "$first" --count 4 || break
done
"$PY" -IB route_timing_price.py routes-repeat timing-repeat
"$PY" -IB route_price.py routes-repeat --slope-us 166.607
"$PY" -IB route_history_price.py routes-repeat
```

## Other avenues checked

FABLE measured the proposed attention reshape at about seven times the cost of the deployed attention kernel. Its full-attention timing accounts for about 0.47 ms of the three-row block’s increase from 1k to 11k context. NEON’s split-K attention test also lost at 11k. Those results take precedence over estimates based on unique KV bytes. I kept drafter training parked as requested. These experiments establish neither a training gain nor a reason to reopen it. [FABLE’s attention measurements](RESEARCH-FABLE.md) · [NEON’s long-context comparison](RESEARCH-NEON.md)
