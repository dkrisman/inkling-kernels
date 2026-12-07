# ASTRA — wave gamma replication of questions A–E

## Combined A/B against production settings

**The combined stack gained 1.73% on chat, 1.75% on the code suite and 4.82% on edit.** It uses NEON’s exact kernels, CARBON’s routed four-draft gate and FABLE’s slice scheduler. It preserved bit identity in all three five-row narrowing tests. It failed the brief’s independent-output requirement under concurrent load. Enabling NEON’s three fast-math switches raised chat throughput to +3.41% but broke five-row narrowing equivalence.

| Workload | Requests per arm | Production settings, tok/s | Combined with NEON exact, tok/s | Gain | Combined with fast math, tok/s | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Chat, 4 prompts | 32 | 181.0 | 184.2 | +1.73% ± 0.87% | 187.4 | +3.41% ± 1.05% |
| Code suite, 8 prompts | 32 | 211.4 | 215.0 | +1.75% ± 1.14% | 218.5 | +3.43% ± 1.24% |
| Edit, 4,096 tokens | 6 | 214.5 | 224.8 | +4.82% ± 2.84% | 223.8 | +4.34% ± 3.61% |

Each gain is the mean of the per-prompt ratios. Each ± is one standard error from the specified analyzer. On chat, combining CARBON and slicing with NEON exact changed throughput by −0.12% ± 0.81% relative to NEON exact alone. The gains from the individual patches did not add on this workload. [Chat](astra-scratch/ab-chat/analyze.txt) · [Code suite](astra-scratch/ab-code/analyze.txt) · [Edit](astra-scratch/ab-edit/analyze.txt) · [Direct comparison](astra-scratch/ab-chat/shape-exact.json)

## Fidelity

| Independent check | Result | Interpretation |
|---|---|---|
| English teacher-forced logits against stock, 256 steps | Production settings, NEON exact and combined exact-kernel arm each gave 99.2% top-1 and 0.00146 mean KL. Standalone and combined fast math gave 98.8% and 0.00146. CARBON’s separate 128-step test matched its 99.2% and 0.000782. | Reproduced. Live head and draft decisions require the separate tests below. |
| NEON verify logits against production, 2/3/4 rows | Exact arm had zero differing logits across 20/30/40 rows. Fast math gave mean KL 0.000756/0.00271/0.00110 and 180/180 top-1. | Exact path reproduced bit for bit. Fast math changes the target numerically. |
| Full4 verify narrowed from five rows to two, three and four | CARBON and combined exact-kernel arm each matched **158/158 arrays at every width**. Combined fast math matched **0/158 at every width**. | Fast math passes NEON’s original four-row test and fails the combined five-row test. |
| Five-row head on teacher-forced blocks | CARBON and combined exact-kernel arm had zero differing rescored logits out of 1,756,135 and zero nucleus changes in 150 five-row positions. Combined fast math also passed. No missed certificates at budgets 256/1,024/4,096. | Confirms the head on its own hidden rows, including the new width. |
| Same-seed head shadow on sampled requests | CARBON 1,876 cycles, combined exact-kernel arm 1,728, combined fast math 1,737. These included 70/145/143 five-row cycles. **Zero packet differences, outcome differences or missed certificates**. Exact controls matched. | Exact and 4,096-token heads saw the same hidden states and seed. The comparison does not test differences introduced earlier in the backbone. |
| Same-seed shadow on actual concurrent lane packets | FABLE 4,632 cycles, 13,667 rows, one changed nucleus row. FABLE + NEON exact 4,663 cycles, 13,744 rows, three changed nucleus rows and one uncertified cycle. **Zero missed certificates or differing comparable outcomes**. | The lane’s worker-produced head reached the real acceptance call. The one dense/redraw cycle is excluded from the packet comparison. |
| Batched vs alone, 36 teacher-forced positions | **FAIL** on pristine, FABLE, NEON exact, CARBON and combined exact-kernel arm. Identical result in each case, 36/36 top-1 and worst KL 0.0675 against a 0.05 limit. Fast math passed at 35/36 and 0.0149. | Reproduces FABLE’s baseline finding. Matching that baseline does not constitute a test pass. |
| Concurrent vs alone, temperature zero, 400 tokens | Alone repeats matched for all three prompts in every mode. Joined outputs matched in **0/15** baseline, **1/15** slice, **0/15** lanes, **1/15** combined slice, **1/15** NEON + lanes. | No tested scheduler met the brief’s output-isolation requirement. |

The same-seed checks and the concurrent-output check answer different questions. The former replay one draw on the same hidden rows. The latter include prefill, joins, cache handling and all subsequent cycles. Passing the head shadow leaves the full-request divergence unresolved. [Fidelity logs](astra-scratch/fidelity) · [Shadow and concurrency counts](astra-scratch/server-summary.json) · [Staggered request logs](astra-scratch/concurrency)

With an edit and a short code prompt arriving together under combined slicing, **1,319 shadowed cycles** ran while both requests were active. This included 266 five-row cycles. The exact control differed on 0 packets, the 4,096-token head differed on 0 of 1,319 comparable emitted outcomes, and the certificate missed 0 times. The side log confirmed both drafter routes. [Concurrent shadow](astra-scratch/concurrency/shadow-mixed.txt) · [Per-cycle records](astra-scratch/concurrency/shadow-mixed.jsonl)

## FABLE — concurrent throughput and output isolation

Each cell gives mean aggregate tok/s with mean per-stream decode tok/s in parentheses. Three rounds at each level rotated the prompt mix. The short request started one second into two long requests. The last column is its mean completion latency over three trials.

| Scratch side-server setting | 1 request | 2 | 3 | 4 | 6 | Short latency |
|---|---:|---:|---:|---:|---:|---:|
| Production settings | 181.7 (182.6) | 114.4 (57.5) | 147.0 (49.3) | 176.3 (44.4) | 217.6 (36.7) | 0.61 s |
| FABLE slice | 179.9 (180.8) | 172.1 (92.2) | 167.7 (59.4) | 171.6 (45.5) | 170.2 (30.6) | 0.56 s |
| FABLE lanes:2 | 173.8 (174.7) | 194.9 (104.4) | 183.1 (65.2) | 196.0 (52.3) | 196.2 (35.1) | 0.55 s |
| NEON exact + CARBON + slice | 189.4 (190.4) | 171.1 (88.6) | 171.9 (60.8) | 174.9 (47.2) | 174.4 (30.9) | 0.51 s |
| NEON exact + lanes:2, production gate | 184.9 (185.9) | 191.6 (101.3) | 182.3 (64.2) | 201.3 (53.4) | 200.8 (35.5) | 0.56 s |

FABLE’s two-request throughput reproduced. Slicing increased aggregate speed by **50.4%**, from 114.4 to 172.1, versus its reported 115 to 171. Lanes increased it by **70.4%** to 194.9, 5.9 tok/s above the report. At four requests lanes matched the reported 196. At six both modes trailed the contemporaneous baseline. The historical two-copy results were 238 at two and 244 at four. The best tested single-process result still trailed both. [Concurrent measurements](astra-scratch/server-summary.json)

The two-thread timing reproduced at **16.67 vs 22.66 ms** sequential for two three-row blocks, compared with FABLE’s 16.6 vs 22.5. The four-request, one-row proxy cost 12.44 ms wide vs 21.32 ms on the actual batch path. The four-request, three-row proxy cost 29.31 ms wide vs 34.14 ms batched. The wide proxy shares a single attention context. Its timing cannot establish multi-sequence fidelity. For the two-thread comparison 308/308 blocks matched the recorded argmax/max signature. The log’s sum-difference statistic was NaN, so it supplies no additional full-logit identity evidence. [Two-thread test](astra-scratch/fidelity/proxy-2x3.txt) · [Four-request proxy](astra-scratch/fidelity/proxy-4x1.txt)

FABLE reported 3/15 greedy matches for each new scheduler and attributed them to last-arriving requests. That result did not reproduce. For example, the first two-request baseline code reply diverged at character 446, and the corresponding lanes reply diverged at 627. A specific underlying cause is unproven. [Lanes output check](astra-scratch/concurrency/lanes.txt) · [Control](astra-scratch/concurrency/reference.txt)

## NEON — exact kernels and optional fast math

| Standalone measurement | NEON | ASTRA | Difference |
|---|---:|---:|---:|
| Exact, adjusted chat ms/cycle | −0.139 ± 0.015 | −0.137 ± 0.010 | +0.002 ms |
| Fast math, adjusted chat ms/cycle | −0.240 ± 0.015 | −0.261 ± 0.010 | −0.021 ms |
| Exact, chat throughput | +1.56% ± 0.84% | +1.85% ± 0.84% | +0.29 percentage points |
| Fast math, chat throughput | +2.27% ± 0.73% | +2.25% ± 0.80% | −0.02 percentage points |

Three fresh processes per setting and width put the exact timing changes at **−0.140/−0.163/−0.243 ms** at two/three/four rows, against NEON’s −0.127/−0.170/−0.230. The all-fast-math changes were −0.240/−0.283/−0.407 ms. NEON’s attention and expert tests passed. Its four-row gate narrowed bit for bit in 208/208 arrays for both widths with exact kernels and with fast math. The K1G-only fast-math variant also reproduced the reported 95% top-1 at four rows. [Standalone adjusted A/B](astra-scratch/ab-chat/adjust-neon/adjust.txt) · [Increment over exact](astra-scratch/ab-chat/adjust-increment/adjust.txt) · [Test outputs](astra-scratch/fidelity)

Multilingual results below show mean KL against stock, followed by top-1 agreement. Standalone and combined fast math agreed to the precision printed by the checker on every language. Fast math raised KL on four languages and lowered it on four. Chinese top-1 fell 0.8 percentage points. On German, production settings already exceeded the stock batched-vs-step KL floor. The English KL alone understates the range of observed differences. [Prompts and fixed continuations](astra-scratch/pristine/research/fidelity/langs.json) · [Per-language checks](astra-scratch/fidelity)

| Language | Stock batched vs step | Production settings | Fast math |
|---|---:|---:|---:|
| Chinese | 0.01130 / 95.7% | 0.00947 / 95.3% | 0.00998 / 94.5% |
| Japanese | 0.00700 / 98.4% | 0.00550 / 96.9% | 0.00590 / 96.5% |
| Korean | 0.00332 / 98.8% | 0.00605 / 95.3% | 0.00596 / 95.3% |
| Spanish | 0.00350 / 99.2% | 0.01490 / 98.0% | 0.00998 / 98.4% |
| German | 0.00991 / 97.6% | 0.02050 / 96.8% | 0.02070 / 97.2% |
| Russian | 0.00431 / 97.3% | 0.00433 / 98.8% | 0.00530 / 98.8% |
| Arabic | 0.00957 / 96.5% | 0.02010 / 96.5% | 0.01030 / 96.5% |
| Hindi | 0.00430 / 98.0% | 0.00445 / 96.9% | 0.00411 / 96.9% |

## CARBON — five-row verify, the routed drafter and edit throughput

The five-row verify reduction reproduced. Two fresh-process rounds measured **15.55 → 14.46 ms/block**, a saving of **1.09 ms** against the reported 1.07 ms. The separate four-row control averaged 12.58 ms in NEON’s block run. CARBON’s four-draft prefix enumeration reproduced to machine precision. Its gate units passed in modes `1`, `full` and `full4`. The directly tested NVFP4 and affine expert layers had zero K1G bit differences at every width from five to eight. [Five-row block runs](astra-scratch/fidelity) · [Actual expert formats](astra-scratch/fidelity/real-formats-carbon.txt) · [Prefix enumeration](astra-scratch/prefix-enumeration.log)

| CARBON standalone throughput | Reported | ASTRA, original matched design | ASTRA minus reported |
|---|---:|---:|---:|
| Four-prompt chat | +0.69% ± 0.81% | +0.75% ± 0.86% | +0.06 pp |
| Eight-prompt code suite | +0.83% ± 1.20% | +2.40% ± 1.11% | +1.57 pp |
| Edit, 4,096 tokens | +6.60% ± 2.99% | +1.36% ± 3.50% | −5.24 pp |

The first independent edit run had 214.5 → 217.4 tok/s. Its accepted DSpark proposals lifted tokens per non-copy cycle by **7.49% ± 4.19%**, versus the reported 12.40%. Its fourth-draft share was **24.2%**, close to the reported 23.6%. The gate was active even in the run with the smaller throughput gain. On chat, CARBON alone gave prose −1.1%, explain −0.4%, code +3.7% and long context +0.8%. The reported prompt ordering did not persist. [Edit arm details](astra-scratch/ab-edit/shape-base.json) · [Chat arm details](astra-scratch/ab-chat/shape-base.json)

A second two-arm edit A/B used five rotated rounds and ten requests per arm. CARBON moved throughput by **+5.02% ± 2.34%**, with pure DSpark tokens/cycle +9.98% ± 2.48%. Across both independent ASTRA runs, weighting the within-run percentage gains by their three and five rounds gives **+3.65% ± 1.96% throughput** and **+9.04% ± 2.21% pure DSpark tokens/cycle**. The pooled throughput estimate differs from CARBON’s +6.60% by -2.95 percentage points. The propagated standard error treats the two runs as independent. [Confirmation A/B](astra-scratch/edit-confirmation/analyze.txt) · [Confirmation adjustment](astra-scratch/edit-confirmation/adjust.txt) · [Depth and copy counts](astra-scratch/edit-confirmation/shape-base.json)

**Trunk routing alone** gained **6.01% ± 2.65% on edit** with the production gate, versus the report’s 4.1–5.0% drawn from earlier distillation runs. The scratch-regenerated graft matched the delivered checkpoint byte for byte. Recomputing the 13,152 held-out anchors from checkpoints reproduced the long-context subset’s 2.75% increase in importance-weighted depth-three tokens/cycle, 1.54% modeled gain at live thresholds and 1.74% after refitting. With the separately trained step-1600 checkpoint, the modeled long-context gain reproduced at 1.88%. The live long-context replay with that checkpoint gave +2.07% ± 1.12% throughput and −2.84% ± 0.48% ms/cycle, against reported +0.42% ± 1.13% and −2.94% ± 0.76%. The latency effect reproduced closely. We evaluated the supplied weights and independently rebuilt the graft. [Graft hashes](astra-scratch/graft-check.txt) · [Fresh anchor evaluation](astra-scratch/anchor-replay/eval_cal_drafter.log) · [Calibrated live run](astra-scratch/ab-cal/analyze.txt)

## Patch conflicts and test discrepancies

1. **NEON K1G ballot vs CARBON wide dispatch.** All three diffs applied cleanly at the text level. CARBON changes the outer K1G eligibility limit from 32 to as many as 64 slots. NEON’s one-ballot path can represent only the first 32. A mechanical merge would select it on five-to-eight-row blocks. The delivered combination restores `rows * k <= 32` on the NEON branch, sending larger inputs through CARBON’s wide implementation. The merged patch applies cleanly to the original base. [Merged dispatch](astra-scratch/combined/moe.py) · [Both weight formats and all wide widths](astra-scratch/fidelity/real-formats-combined.txt)
2. **Fast math vs full4 narrowing.** Even with correct dispatch, a five-row forward uses CARBON’s precise K1G, while the two-to-four-row forward can use NEON’s fast SwiGLU. Keeping K1G fast math off and enabling only loopmix/oproj fast math restored **158/158** at every narrowing width. Enabling only K1G fast math reproduced **0/158** at each width. With all three enabled, mean KL over the eight follow-on decode steps was 0.000691/0.000954/0.000995, and top-1 agreed on all 24 steps. The shipped test’s failure diagnostic called an unavailable `mx.log_softmax` after recording the mismatch. The scratch diagnostic used log-sum-exp on the same outputs. This is a real loss of bit identity, even though the observed tail KL was small. [All three](astra-scratch/fidelity/diag-all.txt) · [Without K1G fast math](astra-scratch/fidelity/diag-no-k1.txt) · [K1G fast math alone](astra-scratch/fidelity/diag-only-k1.txt)
3. **FABLE lanes vs CARBON’s variable proposal count.** FABLE’s lane pre-gate calls `kept_drafts(score)`. CARBON’s ordinary gate supplies the active count and updates the per-request EMA at visit two. With full4 enabled, a three-proposal score can therefore be parsed with width four in the lane, and the lane skips the ordinary EMA update. A concrete three-proposal score yielded two kept drafts in the lane and three in the ordinary gate. Full4 was measured with FABLE slicing. The combined lane measurements used the production three-draft gate. The all-three lane/full4 configuration is excluded. [Reproducible width comparison](astra-scratch/gate-width-witness.py) · [Measured arm definitions](astra-scratch/server-job.sh)
4. **CARBON’s wide-kernel helper stops before checking the head.** On both fresh checkouts the supplied helper asserted at 17,200 differing outputs in the forced eight-row single-launch A2 comparison. In an isolated repeat the delivered five-row cap matched the four-row-chunk reference on all 43,000 outputs for each input type. Forcing the unshipped eight-row A2 path yielded 17,200/68,800 differences with BF16-representable inputs and 17,199/68,800 with FP32 inputs. A separate run reached the five-row exact-head budget check and confirmed zero bit differences. CARBON’s original helper also labels layer 0 affine. The loaded model identifies layer 0 as NVFP4, so the separate check includes affine layers 20 and 23. [Original assertion](astra-scratch/fidelity/carbon-wide-kernels.txt) · [Width and head probes](astra-scratch/fidelity/wide-probes.txt) · [Actual layer formats](astra-scratch/fidelity/real-formats-carbon.txt)

## Measurement record

Each author’s patch was applied to a separate local clone of `88e30cfad58c66e0f12d42ec03eddc6bde55be5d`. All files modified by each standalone patch matched its author’s checkout byte for byte. The control loaded the pristine clone’s hook. Every server arm selected its own checkout using `SIDE_PYPATH`, with `tools/live_env.sh` as its starting settings. All GPU jobs and complete server lifetimes took the shared ASTRA lock. The only benchmark endpoint was loopback port 8011. The production service and kernel checkout received no research changes. [Patch provenance](astra-scratch/provenance.txt) · [Combined patch](astra-scratch/combined-astra.patch)

The scratch copy of `tools/ab_host.sh` retained rotation, prompts, warm-up and timing. Its local adaptations isolated the benchmark JSONL and restricted teardown to the server PID it started. The main runs used `RUNS=2 ROTATE=1`, with four rounds for chat, three for edit, two for the code suite and four for calibrated long context. The analyses joined every expected request to its MTP and gate logs. [A/B driver](astra-scratch/run-ab.sh) · [Settings](astra-scratch/config.sh) · [Requested analyzers and validation](astra-scratch/post-ab.py)

The standard adjusted chat fit gave **−0.085 ± 0.022 ms/cycle** for the combined exact-kernel arm and **−0.161 ± 0.022** with fast math. Its gate covariates omit the new fourth-draft share. A separate paired-arm fit including that share gave **−0.117 ± 0.010** and **−0.219 ± 0.013**. These describe latency at comparable cycle shapes. Actual unadjusted changes were +0.022 and +0.014 ms/cycle as the patch chose deeper cycles. The main table uses measured throughput across those decisions. [Standard chat adjustment](astra-scratch/ab-chat/adjust.txt) · [Four-depth adjustment](astra-scratch/ab-chat/shape-base.json) · [Code adjustment](astra-scratch/ab-code/adjust.txt) · [Edit adjustment](astra-scratch/ab-edit/adjust.txt)

The fidelity driver records the command, clone, switches, output and exit status for each test. The wave-beta shadow was used for CARBON’s extended head. The lane shadow instead sampled the actual worker-head packet and its exact alternative on the generation thread, restoring the same seed counter for the control and reference draws. We counted emitted outcomes only when both packets were valid. Concurrency used `tools/concurrency_bench.py --levels 1,2,3,4,6 --rounds 3`, the short-request test and three staggered greedy trials. [Fidelity commands](astra-scratch/run-fidelity.py) · [Lane instrumentation](astra-scratch/lane-shadow/sitecustomize.py) · [Server commands](astra-scratch/server-job.sh)

## Checked and dropped

NEON exact has the clearest replicated single-request gain with bit-identical verify logits. CARBON’s five-row block saving and drafter gains reproduced, with wider uncertainty on edit throughput. FABLE’s two-stream speedup reproduced, but no tested scheduler passed greedy request isolation. The full4 plus K1G fast-math combination failed exact narrowing. Small-model port estimates, a future training corpus, whole-cycle worker lanes, two-copy deployment and version upgrades were outside the delivered Mini patches.
