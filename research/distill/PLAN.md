# Distilling the DSpark drafter: plan

29 November 2026. Unparked by the owner after wave beta: every non-training lever measured is at or
under ~1%, and the cycle is mostly fixed cost (one row 9.1 ms, each further row ~1.1-1.4 ms), so
accepted tokens per cycle is the large lever left. Each +0.05 in first-draft acceptance is worth
about +4% (prose and explain sit near p(d1) 0.62), each +0.05 in p(d2 | d1) about +1.6%.

## Status

- **Decisions (owner, 29 November)**: broad mix; GPU jobs may run while production stays up; first
  round ~2M tokens, 1-2 epochs.
- **D0 done**: `dspark_train.py` (batched, differentiable forward) matches oMLX's drafter on the same
  weights (`test_train_forward.py`: anchors 64 / 700 / 1400, KL <= 3e-4 per draft position, top-1 equal).
- **Tools done**: `make_prompts.py` (the target writes prompts for a seed grid on the side server;
  ~15% of seeds held out), `finalize_prompts.py` (thinking-effort mix 60 / 20 / 20, ~8% long-context
  prompts from oMLX's bundled corpora), `gen_capture.py` (the target generates at temperature 1.0,
  top-p 0.95 with the production kernels and stores, per token, the drafter's context row and the
  target's top-64 next-token log-probabilities), `train.py` (KL on draft positions 1-3 over the
  shortlist, fp32 masters, checkpoints in the Intuit layout; overfits two sequences as it should),
  `eval_accept.py` (offline acceptance as production runs the drafter: 4-bit layers and head copy,
  8-bit fold, shortlist + history, top-32 + top-p).
- Baseline on the two smoke sequences (code): a1 0.70, a2 0.59, a3 0.57, 2.40 tokens per cycle at
  depth 3 (teacher-forced proxy).
- Found on the way: concurrent requests decoded garbage (preproj had no batch guard; fixed, E30).
- Prompt set: 2,305 prompts (1,920 train, 385 held out; code 680, explain 397, prose 319, chat 270,
  math 249, structured 220, long context 170; effort 0.9 / low / none = 1,378 / 457 / 470).
- Generation with 4 workers hung the Mac at 17:45 after 2,154 sequences (GPU resource leak, NOTES E31;
  fixed with `gpuguard.py`). Early D2 on 94 held-out sequences, Intuit drafter: a1 0.659, a2 0.561,
  a3 0.492, 2.38 tokens per cycle; explain weakest (a1 0.52, 1.97); prose had only 2 sequences.
- Generation finished (all 2,305 sequences) after the E31 fixes; the guard never fired.
- **D2 baseline** (Intuit drafter, 385 held-out sequences, production quantization):
  2.414 tokens per cycle at depth 3 (a1 0.669, a2 0.572, a3 0.511); explain 2.02, prose 2.08, chat and
  long context 2.27, code 2.49, structured 2.69, math 2.81 (`results/d2-baseline-intuit.txt`).
- **Round 1 (forward KL, 12,000 steps, lr 1e-5, 0.40 s/step)**: held-out KL 1.275 -> 1.036, but
  acceptance flat to worse; production measure 2.402 at step 12,000 (a1 +0.001, a2 -0.008,
  a3 -0.014; explain +0.011, prose -0.007). Fails the gate. Reading: forward KL rewards covering the
  teacher's tail (q near 0 where p > 0 costs a lot), which acceptance sum min(p, q) does not value
  (`results/d2-r1-kl.txt`, `results/train-r1-kl.txt`).
- **Loss probes (2,000 steps, lr 1e-5)**, production measure: total variation (`--loss tv`) 2.428
  (+0.014 over the baseline; every category up: prose +0.033, long context +0.029, explain +0.024,
  chat +0.016, code +0.010, structured +0.009, math +0.001); TV + 0.1 KL 2.427; KL alone at the same
  step 2.382. The acceptance objective is the right one; the gain is still too small for the gate
  (+0.04 on prose and explain) and still rising (`results/d2-r2-tv-mix-2000.txt`).
- Learning rate (TV, 2,000 steps): 1e-5 2.428, 3e-5 2.409, 1e-4 2.314 (`results/d2-r2-tv-lr.txt`).
- **Round 3 (TV, 12,000 steps, lr 1e-5) passes the offline gate**: step 12,000 = 2.4465 tokens per
  cycle (+0.033 over the Intuit drafter, +1.4%), a1 0.678 / a2 0.584 / a3 0.523 (+0.009 / +0.012 /
  +0.012); prose +0.057, explain +0.048 (gate: +0.04), long context +0.061, chat +0.038, code +0.023,
  structured +0.022, math +0.012; no category worse. Steps 4,000 / 8,000: 2.435 / 2.443 (still rising,
  flattening). Checkpoint `~/src/inkling-research/distill/train-r3-tv/step-12000/mtp.safetensors`
  (`results/d2-r3-tv.txt`, `results/train-r3-tv.txt`).
- **D4 live A/B, production gate unchanged** (Intuit vs round 3; chat 6 rounds x 2 runs, edit 4
  rounds): chat tok/s -0.55% +-0.67 (tokens per cycle +1.66% +-0.87, explain +4.3, long context +2.2,
  prose +1.3, code -1.2; ms per cycle +2.21% +-0.26); edit +4.1% +-3.4 (tokens per cycle +7.8%). The
  gate keeps 3 drafts in 41% of chat cycles instead of 30% (1 / 2 / 3: 23 / 36 / 41 vs 34 / 36 / 30%):
  the new drafter is more confident, the lpq thresholds were fitted to the old one's entropies, and
  the extra rows (~1.5 ms each) eat the extra tokens (`results/ab-distill-tv*.txt`).
- **Gate refit** for the round-3 drafter (`cap-depth3-tv`, 13,680 cycles, 26 requests; E25 costs):
  lpq (2.716, 1.571) vs production (2.78, 2.23); the simulator predicts only ~+0.1% over keeping
  production's thresholds (`results/gate-fit-tv.txt`).
- **D4 live A/B with the refit gate**: chat -0.42% +-0.62 (tokens per cycle +0.42% +-0.76, ms per
  cycle +0.83% +-0.25; gate 25 / 46 / 29% vs 33 / 36 / 31%), edit +5.0% +-2.5 (tokens per cycle
  +7.7%) (`results/ab-distill-tvfit*.txt`).
- **Verdict on round 3: not shipped.** Edit gains in both A/Bs (+4.1%, +5.0%), chat is flat in both
  (-0.55%, -0.42%). The offline +1.4% tokens per cycle is real but too small: the more confident
  drafts make the gate keep more rows, which costs about as much as the extra accepted tokens.
  Per-prompt live tokens per cycle swing by several percent between A/Bs (explain +4.3% then -2.2%),
  so the chat benchmark cannot resolve a gain this size.

- **Round 2 (owner: "yes, start round 2"; code speed is a hard bar)**: code suite in chat_bench
  (`--prompts codesuite`, 8 prompts) and a code-suite line in `ab_analyze.py`; second generation pass
  (`gen-b`, seed 11, 3 guarded workers). Probes at 2,000 steps (TV, lr 1e-5), production measure:
  round-1 settings 2.428; position weights 1 / 0.3 / 0.15: 2.427; `--qat`: 2.430; both: 2.428 (code
  2.502 in all) (`results/d2-r2-probes-wpos-qat.txt`). Neither lever matters; round 2 = `--qat` and
  twice the data, 24,000 steps (`run_round2.sh`). Expected offline: about +1.6-1.9%, short of the
  +2-3% first hoped for.
- **Round 2 offline** (TV, `--qat`, gen + gen-b = 3,840 training sequences, 24,000 steps): steps
  8,000 / 16,000 / 24,000 = 2.444 / 2.456 / **2.460 (+1.9% over Intuit)**, every category up: code
  2.527 (+0.035), prose 2.154 (+0.076), explain 2.087 (+0.066), chat 2.328 (+0.059), long context
  2.345 (+0.080) (`results/d2-r4-tv-qat.txt`, `results/train-r4.txt`).
- **Gate refit** (`cap-depth3-r4`: 69 requests incl. 6 x the code suite, 30,382 cycles; E25 costs):
  lpq (2.629, 1.869), predicted ~+0.1% over production's (2.78, 2.23) (`results/gate-fit-r4.txt`).
- **Live A/B, Intuit vs round 2 with the refit gate** (`run_ab_r4.sh`, arms rotated): code suite 8
  rounds x 8 prompts x 2 runs: tok/s **-0.64% +-0.67** (tokens per cycle +0.26% +-0.93, ms per cycle
  +0.95% +-0.27); chat 6 rounds: -0.80% +-0.67 (tokens per cycle +0.57%, ms per cycle +1.39%); edit 4
  rounds: +2.6% +-2.8 (tokens per cycle +4.0%). Gate 1 / 2 / 3 on chat 25 / 40 / 35% vs 34 / 37 / 29%
  (`results/ab-distill-r4*.txt`).
- **Verdict on round 2: not shipped**, and drafter distillation stops here. Code is within 1 SE of
  level but chat does not gain, so the ship condition fails. Twice the data took offline tokens per
  cycle from +1.4% to +1.9%, but live tokens per cycle moved only +0.3-0.6% in both rounds: the
  teacher-forced measure overstates what survives the live gate, and each extra depth-3 row the more
  confident drafter earns costs ~1.5 ms, so ms per cycle rises about as much as tokens per cycle.
  Another round of data would buy offline tenths, not a live gain.

## What is being trained

The DSpark drafter (`~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors`, Apache-2.0,
318M parameters; oMLX `omlx/patches/inkling2/dspark.py` and `omlx/speculative/dflash/drafter.py`):
- **Inputs**: the target's hidden states at layers 5, 23, 41, 48 for every committed token (the
  "taps"), each layer mixing them with its own softmax weights (`fuse_weight` [4, 4]) and an RMS
  norm, then projecting to context keys and values (`k_proj_ctx`, `v_proj_ctx`); RoPE at absolute
  positions; the newest 1023 positions are attended (oMLX gives every layer that window).
- **Block**: the last committed token (the anchor, embedded with the target's normalized embedding)
  plus 7 mask slots (`mask_embed`), bidirectional attention within the block, 3 pre-norm layers
  (24 / 8 heads, MLP 9216). Mask slot j's final hidden state goes through the target's LM head:
  the base logits for token anchor + j.
- **Markov head**: an RNN over the drafted tokens (rank 256): step j reads its state, the embedding
  of the previous token (`markov_w1`, 201k x 256), mask j's hidden state and the newest committed
  tap mix, and adds a bias `lm_head(hidden_out(latent))` to the base logits.
- Production runs it with 8-bit draft layers at load, then `draftq.py` (4-bit layers, 8-bit Markov
  fold, the 4-bit LM-head copy) and `draftshort.py` (32k-token shortlist plus history), 3 proposals
  per cycle, top-32 sparse sampling at the request's temperature and top-p.

Only proposals change: acceptance reads each draft's real distribution, so a retrained drafter
keeps the output distribution exact whatever its quality. The risk is speed, not correctness.

## Feasibility (measured 29 November)

- MLX gradients run through every op the drafter uses (SDPA with a boolean mask, `rms_norm`,
  quantized matmuls w.r.t. their input). bf16 matmul throughput ~59 TFLOP/s.
- Full fine-tuning holds weights, gradients and Adam state in ~4.5 GB.
- 2.9 TB of free disk. Taps are 4 x 2304 bf16 = 18 KB per token: 2M tokens is ~37 GB.
- Compute is set by the LM head, not the layers: 3 draft positions x vocabulary per training
  anchor. Over the 32k shortlist (the production head is already restricted to it), 300k
  anchors x 3 positions is ~3e17 FLOP forward and backward: roughly 1.5-3 hours per epoch. The
  draft layers themselves are minutes.

## Phases

**D0. A training-mode forward that equals the inference drafter (0.5-1 day).** A clean batched
forward (many anchors of one sequence at once, each block attending its own context window and
itself through a boolean mask), the Markov head teacher-forced. Test: on real taps, its logits for
draft positions 1-3 equal the production drafter's (unquantized weights) to bf16 noise, and with
the production quantization applied, its proposals' distributions equal `draftfuse`'s. Nothing is
trained until this holds: a mismatch between the training and inference forward would train the
wrong function.

**D1. Data (0.5 day + generation time).** Sequences the target itself writes, sampled as production
samples (temperature 1.0, top-p 0.95), so the drafter learns the distribution it is verified
against:
- prompts: a broad mix (see decision 1), with every benchmark prompt and a held-out slice of each
  category kept out of training;
- generation on the side server (port 8011, ~200 tok/s: about 1.5 hours per million tokens);
- an offline pass that prefills each sequence through the target and stores, per token, the 4
  taps and the target's top-64 next-token probabilities with their log-normalizer (the
  production verify sees top-p 0.95 of these).
The captured taps come from the production (oQ4e, kernel stack) target, so the drafter also adapts
to the quantized target it actually serves.

**D2. Offline evaluation (0.5 day).** On held-out sequences, with the drafter quantized exactly as in
production: expected acceptance per draft position under the production sampler and block
verification (the replay capture's overlap measure, `replaycap.py`), turned into tokens per cycle
with the live gate and E26's costs (`tools/gate_fit.py`). Baseline: today's Intuit drafter, measured
the same way. Also per category, including the other-language prompts, to see regressions.

**D3. Training (1-2 days).** Loss: KL(target || draft) on draft positions 1-3 (weighted toward 1),
teacher-forced Markov steps; first a full fine-tune of the draft layers, `fuse_weight`, the
norms and the Markov head at a low learning rate with early stopping on the held-out set; LoRA
on the projections if full fine-tuning overfits. Re-quantize to the production layout after
training and evaluate there (D2), never the bf16 weights alone.

**D4. Ship gate (0.5 day).** Offline: at least +0.04 tokens per cycle on prose and explain, code and
long context not worse, no category in the held-out mix worse by more than noise. Then the usual
side-server A/B (chat 6 rounds, edit), loaded through `draftw.py` (`INKLING_DSPARK_WEIGHTS`), which
already swaps drafter checkpoints. The gate's thresholds are refit afterwards (the drafts'
entropies will shift).

Total: about 3-5 days of work, plus generation and training time.

## Decisions for the owner

1. **Training mix.** The concern when this was parked: a drafter tuned on one mix generalizes
   poorly to others. Proposal: a broad mix by design (code in many languages, prose, explanations,
   structured output, multi-turn chat, long context, six or more natural languages; the 97
   prompts of `tools/vocab_prompts.json` as a seed, extended to a few thousand), held-out
   categories to measure transfer, and a ship gate that rejects any category regressing.
2. **GPU time.** Generation, tap capture and training run on the GPU production serves from. Either
   while production stays up (it slows during runs; nothing else changes), or in windows you pick.
3. **Size of the first round.** Proposal: ~2M generated tokens and one or two training epochs, enough
   to see whether the offline metric moves before investing more.

## Risks

- **Teacher forcing vs drafted inputs.** At inference the Markov head and positions 2-3 see the
  drafter's own earlier tokens; training on the target's tokens is the standard choice, but it may
  need a second phase with sampled drafts.
- **Quantization**: gains in bf16 can shrink under the 4-bit layers and the shortlist; measured in
  D2 after re-quantizing.
- **The window**: inference attends the newest 1023 positions with oMLX's ring; training must use the
  same window (E11 found the drafter does not use more).
- **Overfitting the mix** (decision 1).
