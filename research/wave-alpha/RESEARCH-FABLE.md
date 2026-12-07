# Inkling 2 Mini decode speed: research round "Fable"

Written 2026-11-28. Host: Mac Studio M5 Ultra, oMLX 0.8.3, MLX 0.32.4, production at MTP fixed
depth 2 (~158 tok/s). All work is in `/tmp/inkling-research/` (scratch, lost on reboot; copy what
you want to keep). Nothing in `this repository` was changed; the combined patch applies
cleanly (`git apply --check`).

## 1. Summary

1. **A per-cycle depth gate is the one idea that survived measurement, and it is small.** Choosing
   1, 2 or 3 drafts per cycle from the drafter's own entropy is worth about **+2.2%** on the chat
   prompts (90% interval +2.0 to +2.4), about +4.3% on code and roughly +7% on the edit task
   (edit borrows code's cycle costs, so approximate). My first estimate of +5.2% was too high.
2. **The narrow-only half (1 or 2 drafts) is built, exact and tested.** A block narrowed
   mid-forward is bit-identical to a two-row verify (208 of 208 arrays). In a side-server A/B it
   gave +0.41% ±0.65 tok/s: cycles 4.87% shorter, tokens per cycle 4.46% lower. The corrected
   model says +1.3%. I would not ship it alone.
3. **The widening half (third draft on confident cycles) is costed, not built.** A third draft
   costs 0.105 ms per cycle; the fourth verify row costs 2.04 to 2.18 ms in the server. Widening
   alone is +1.0% (+3.3% on code, about zero elsewhere).
4. **Row 4 is what limits the gate.** Row 3 costs 1.66 ms, row 4 costs 2.02 ms standalone. If row
   4 cost what row 3 does, the full gate would be +3.2% (code +5.7%).
5. **Things killed by measurement:** lossless weight compression (codes are at 95 to 99% of their
   bit width), a gate that decides from the previous cycle (+0.05%), a static drafter vocabulary
   shortlist from generic text (nets about +1% at best), fixed depth 3 (−6.0% ±0.7).
6. **Method findings worth keeping:** block verification stays exact with a gate-chosen depth
   (checked exhaustively); a gate must not read the drawn token's own probability; a host read of
   a tiny array scheduled with the draft costs about 0.03 ms and does not drain the GPU queue;
   side-server settings writes would change production (shared `~/.omlx`), so depth was forced
   in-process.

## 2. What was touched

- **Production (:8000):** never driven, restarted or reconfigured. Same process throughout (pid
  3900); its pinned `mtp_fixed_depth` is still 2.
- **Side server (:8011):** used for one capture and four A/B runs, only after being asked. Stopped
  after each run.
- **Repo `this repository`:** unchanged. New code was loaded through `PYTHONPATH` from the
  scratch folder.
- **`the author's service repository`:** the A/Bs call `chat_bench.py` as `tools/ab_host.sh` does, so they appended about
  300 lines (labels `base-r*`, `gate-r*`, `gateread-r*`, `d3v2-r*`, `depth3-r*`) to the
  uncommitted `bench/results/chat-mlx-community--Inkling-2-Mini-oQ4e-mtp.jsonl`. Nothing
  else there was touched.
- **Secrets:** the API key file was read only by `chat_bench.py` itself; never printed or copied.

## 3. The eight candidate ideas, with their status now

Gains are for this setup. "Measured" means a number from this round; the rest are estimates.

| # | Idea | First estimate | Status after this round |
|---|---|---|---|
| 1 | Per-cycle depth gate from draft entropy | +2 to +5% | Measured: full gate +2.2%, narrow-only +1.3% (A/B +0.4 ±0.65). Narrow half built. |
| 2 | Drafter vocabulary shortlist (FR-Spec) | +1.5 to +2% | Measured with a generic static list: tokens per cycle −1.3% at 31k, against about 2.4% of cycle time saved, so about +1%. Needs a list fitted to chat history plus context tokens to be worth more. |
| 3 | Proposer agreement (copy + DSpark) as depth signal | edit +1 to 2%, code +0.5 to 1% | Not tested. |
| 4 | Cross-request suffix store | 0 on the benchmark | Not tested; needs real session history. |
| 5 | Sliding attention through MLX's matrix attention kernel | 0 to +3.6% | Not tested. Still the cheapest kernel-side probe (about 2 hours). |
| 6 | Metal 4 tensor operations for many-row kernels | +0.8%, long shot +4% | Not tested. |
| 7 | Shorter draft block (anchor + 2 or 3 masks) | +0.5 to 1% | Not tested. |
| 8 | Cache prior mixed into the draft distribution | 0 to +1% | Not tested. |

### Idea 1 in one paragraph

Each cycle verifies `[next_main, d1, d2]`. The third row pays only if both drafts are accepted
often enough; the fourth (a third draft) only on very confident cycles. The entropy of the
production top-32 draft distributions predicts this well: in the capture, the lowest entropy
decile has P(d1 and d2 accepted) of 0.91 and the highest 0.07. Related work: AdaEDL (arXiv
2410.18351) and SVIP (2411.18462) stop drafting on an entropy bound; Cascade (2506.20675) gates
speculation by utility for MoE targets. oMLX's own `_DepthController` only tracks a slow
acceptance average, which is why adaptive depth lost: confidence does not persist across cycles
(correlation 0.37 between consecutive scores).

### Ideas 5 to 8, the untested ones, in brief

- **Idea 5.** The rows-as-heads layout sends 72 single-query heads to MLX's vector kernel, and
  each streams its KV head's K and V: 38 MB of cache reads for 4.2 MB of unique data, which
  matches the 24 us per call. Reshaping q to `[1, 8, 9, D]` (no copy; `vattn.py` already orders by
  KV head) with sinks on a reserved zero key should route to `steel_attention_nax`, present in
  MLX 0.32.4. I could not read the dispatch condition from the binary. Equally likely to be
  slower. Test: a variant under `INKLING_ATTNFUSE_ATTN`, `decode_bench.py --rows 3 --text`.
- **Idea 6.** `mpp::tensor_ops::matmul2d` reaches the M5 per-core accelerators; int4/int8
  operands arrived in a macOS 26 update and fp4/fp8 in macOS 27. MLX 0.32.5 reportedly adds
  `qmv_nax` for 6 to 16 rows. Targets: the 8-row draft MLP, 5 to 16-row copy blocks, and K2 as
  the long shot. llama.cpp reports generation flat with the tensor API.
- **Idea 7.** `_draft_batched` runs anchor + 7 masks through all three draft layers while two
  positions are used. Fewer masks changes proposals (still exact) and saves about 0.1 ms.
- **Idea 8.** Keep, per previous token, the top successors seen in verified target rows and mix
  them into q (Token Recycling, 2408.08696). E9 found the draft's tail worse than nothing.

## 4. Measurements

### 4.1 Weight-code entropy (CPU only): lossless compression is dead

Script: `/tmp/inkling-research/entropy.py` (reads safetensors headers, memmaps 64 MB samples).

| Tensor | Format | Entropy per code |
|---|---|---|
| `lm_head.weight` | 8-bit affine | 7.74 of 8 bits (96.7%) |
| `layers.7.attn.in_proj.weight` | 8-bit affine | 7.72 (96.5%) |
| `layers.7.attn.o_proj.weight` | 8-bit affine | 7.72 (96.6%) |
| `layers.7.mlp.experts.w13.weight` | NVFP4 | 3.97 of 4 bits (99.2%) |
| `layers.7.mlp.experts.w2.weight` | NVFP4 | 3.97 (99.2%) |
| `layers.21.mlp.experts.w13.weight` | affine 4-bit | 3.78 (94.5%) |
| `layers.7.mlp.experts.w13.scales` | NVFP4 block scales, U8 | 3.81 of 8 bits |

Pair entropy is no lower. Only the NVFP4 block scales compress, and they are about 11% of expert
bytes, so the ceiling is about 1% even with a free decoder. This rules out DFloat11 / ZipServ /
Huff-LLM style ideas here.

### 4.2 Exactness of a gate-chosen depth (CPU only)

Script: `/tmp/inkling-research/patch/tools/check_variable_depth.py`. Exhaustive enumeration on a
3-token vocabulary with random prefix-dependent p and q (dense and sparse), up to 3 drafts.

- Token-wise and block verification (Sun et al., 2403.10444, Algorithm 2) are exact (error about
  1e-16) for fixed depth and for a depth decided from the prefix and the draft distribution,
  including depth 0.
- A gate that verifies a drawn token only if its own draft probability is high is **not** exact
  (error 8e-2). Legal inputs for the decision at position j: q at positions up to j, and tokens
  drawn before j.
- The unweighted-residual negative control fails, as it should.

No published proof of block verification under a variable length was found; this check is the
evidence. The argument is local: P(at least i drafts accepted | drafts) equals the running weight
P_i at every node, whatever lies below it.

### 4.3 Depth-3 replay capture

- Patched capture: `/tmp/inkling-research/patch/replaycap.py`. New per-position fields `qmax`,
  `qent`, `dmax`, `dent`; optional shortlist overlaps `as<i>`; `INKLING_REPLAY_KMAX`;
  `INKLING_REPLAY_DEPTH` (forces depth in this process only).
- Driver and launcher: `/tmp/inkling-research/patch/tools/replay_drive.py`,
  `/tmp/inkling-research/patch/tools/capture_depth3.sh`.
- Data: `/tmp/inkling-research/cap-depth3/` (208 chunks, 13,312 cycles, all with three positions;
  24 standard requests and 2 edit requests). Smoke run: `/tmp/inkling-research/cap-smoke/`.
- Sanity: simulated fixed depth 2 gives 2.20 / 1.98 / 1.94 / 1.85 / 2.32 tokens per cycle for
  code / prose / explain / longctx / edit, against the notes' 2.19 / 1.96 / 1.95 / 1.90 / 2.31.

### 4.4 Simulator, first pass (token-wise acceptance, E8 row costs)

Script: `/tmp/inkling-research/patch/tools/gate_sim.py`; report in
`/tmp/inkling-research/gate_sim.out`; sensitivity in `/tmp/inkling-research/sens.py`.

- Entropy gate: +5.2% pooled (code +5.2, prose +2.3, explain +4.2, longctx +3.9, edit +8.3);
  oracle bound +10.0%. Thresholds stable across folds.
- Narrow-only +2.3%, widen-only +2.8%.
- **These figures are superseded by section 4.8.** They assumed a full two-row saving, E8's row
  costs and token-wise acceptance.

### 4.5 Drafter shortlist (idea 2)

- Coverage proxy on local text: `/tmp/inkling-research/vocab_cover.py`. A 16k list from 4.6M
  tokens of local code and docs misses 1.5 to 1.7% of held-out tokens; 0.4 to 1.05% once tokens
  already in the context are added.
- In the capture, with static lists built by `/tmp/inkling-research/build_proxy_shortlist.py`
  (`/tmp/inkling-research/short-proxy-{8192,16384,31492}.npy`): tokens per cycle at depth 2 fall
  5.65% / 2.86% / 1.28% for 8k / 16k / 31k.
- The head (0.275 ms at 2 rows) plus the Markov fold (about 0.1 ms) would save about 0.31 ms at
  31k rows, 2.4% of the cycle. Net about +1%.
- A proper test needs a list fitted to chat generations
  (`/tmp/inkling-research/patch/tools/make_shortlist.py` builds one from `INKLING_COPY_DUMP`
  histories) and the dynamic context part, which the capture does not model.

### 4.6 A gate that uses only the previous cycle: worthless

Script: `/tmp/inkling-research/lag.py`. Deciding from the previous cycle's entropy and outcome
gives +0.05% (the current-cycle score gives +2.3% under the same model). So the decision needs
the current drafts, which exist only after the drafter has run.

### 4.7 Narrow-only gate: design, tests, A/B

Module: `/tmp/inkling-research/patch/depthgate.py` (`INKLING_GATE=1`; knobs `INKLING_GATE_HMAX`
default 2.2 nats, `INKLING_GATE_VISIT` default 2, `INKLING_GATE_FORCE`).

**Design.** The host must not wait for the drafter before submitting the first verify visits (a
drained GPU queue costs about 0.3 ms, E10). So the block starts three rows wide. The score
H0 + H1 is scheduled with the draft's own q arrays. After visit 2 (the last early submit) the host
reads it and a low-confidence block drops its third row. At that point only `h` and layer 0's
completed attention-residual block carry rows (first tap is visit 5, loop prelude visit 6).

oMLX's cycle keeps believing it verified two drafts, so the narrowed forward is presented in that
shape:

- logits, hidden and drafter taps are padded with a third row that is never read;
- the stochastic verify runs with one draft on rows 0 and 1, and its packet
  `[m, d1, res0, bonus, exact]` is re-laid as `[m, d1, d2, res0, bonus, bonus, exact]` with m
  capped at 1;
- before rollback, visits 0 and 1 (which appended three rows) drop their third key/value row and
  re-cut their conv windows; then `mtp_partial_rollback` runs as a one-draft verify.

Not gated: temperature 0, copy cycles, logits processors, batched verifies, adaptive depth.

**Tests.**

| Test | Path | Result |
|---|---|---|
| CPU unit tests (acceptance distribution with row 2 poisoned, rollback equality on real window caches, wrapper control flow) | `/tmp/inkling-research/patch/test_depthgate_unit.py` | pass |
| Model-level: narrowed block vs two-row verify, then decode steps | `/tmp/inkling-research/patch/test_depthgate.py` (output in `/tmp/inkling-research/test_model.out`) | 208 of 208 arrays bit-identical |
| Block timing in the same harness | same | 12.32 ms three rows, 10.72 ms narrowed, 10.69 ms two rows |

**A/B** (`/tmp/inkling-research/patch/tools/gate_ab.sh`; data in `/tmp/inkling-research/ab-gate/`;
analysis `/tmp/inkling-research/ab_analyze.py`). Three rounds, nine requests per prompt per arm,
no probe.

| Arm | tok/s vs base | Tokens per cycle | ms per cycle |
|---|---|---|---|
| gate, HMAX 2.2 | +0.41% ±0.65 | −4.46% ±0.66 | −4.87% ±0.17 |
| reads the score, never narrows | −0.77% ±0.77 | −0.52% ±0.79 | +0.24% ±0.19 |

- The gate narrowed 42 to 48% of cycles (simulator: 43%). No errors, fallbacks or dense redraws
  over about 60k gated cycles.
- The score read costs about 0.03 ms per cycle; the GPU queue does not drain.
- A narrowed cycle saves 1.42 ms in the server, not the 1.65 ms assumed: the first two visits
  still run three rows, and the padded row and packet re-lay add a little.
- Production's block verification makes a kept d2 worth more than the token-wise model said.
- Corrected prediction (`/tmp/inkling-research/predict_narrow.py`): tokens per cycle −5.9% prose,
  −3.6% explain, −4.0% longctx; the A/B measured −5.8%, −4.3%, −3.5%.
- `INKLING_PROBE=3` misreads the gate's mid-forward read as a sync, so its sync-to-sync figure is
  not comparable across arms. Use ms per cycle from the MTP log lines (`ab_analyze.py` does this).

### 4.8 Widening costs and the re-scored gate

Measurement switches: `/tmp/inkling-research/patch/forcedepth.py` (`INKLING_FORCE_VERIFY`,
`INKLING_FORCE_DRAFT`), loaded by `/tmp/inkling-research/patch/gatehook/sitecustomize.py`. Data:
`/tmp/inkling-research/ab-depth/` and `/tmp/inkling-research/ab-depth3/`.

| Arm | tok/s vs base | Tokens per cycle | ms per cycle |
|---|---|---|---|
| third draft produced, not verified | −0.62% ±0.66 | +0.20% ±0.72 | +0.83% ±0.14 (0.105 ms) |
| fixed depth 3 | −5.99% ±0.70 | +10.00% ±0.85 | +17.01% ±0.14 (about 2.2 ms) |

- Fourth row in the server: 2.04 (code), 2.11 (prose), 2.07 (explain), 2.18 (longctx) ms.
- Standalone `decode_bench.py --rows N --text`: 10.77 / 12.43 / 14.45 ms for 2 / 3 / 4 rows.
- In `ab-depth/`, the arm labelled `depth3` did **not** take effect (the switch imported the
  repo's capture module); it is a second base arm (+0.2% ±0.18 per cycle). The valid depth-3 arm
  is in `ab-depth3/`.

Re-scored with these costs and block verification (`/tmp/inkling-research/rescore.py`; thresholds
fitted on half the requests, scored on the other half):

| Policy | code | prose | explain | longctx | Mean (90% interval) |
|---|---|---|---|---|---|
| Fixed 3 drafts | −1.2% | −5.8% | −7.1% | −7.2% | −5.3% (A/B: −6.0% ±0.7) |
| Narrow-only | +1.0% | +1.0% | +1.9% | +1.4% | +1.3% (+1.2, +1.5) |
| Widen-only | +3.3% | +0.1% | +0.3% | +0.1% | +1.0% (+0.7, +1.2) |
| Full gate | +4.3% | +1.0% | +2.2% | +1.4% | +2.2% (+2.0, +2.4) |

- Depth mix of the full gate: 33% / 45% / 22% of cycles at 1 / 2 / 3 drafts. Fitted thresholds:
  verify d2 if H0 + H1 ≤ about 2.7 to 3.0; verify d3 if also H0 + H1 + H2 ≤ about 1.6 to 1.9.
- The model predicts depth-3 tokens per cycle of 2.54 / 2.21 / 2.12 / 2.02 (code / prose /
  explain / longctx); the A/B measured 2.56 / 2.20 / 2.15 / 2.08.
- With edit included at code's costs: full gate about +7% on edit, mean +3.2%.
- If row 4 cost 1.66 ms: full gate +3.2% (code +5.7, prose +1.9, explain +3.0, longctx +2.2).

## 5. Checked and dropped (by arithmetic or reading the code)

- **Wavefront / staggered loop decoding** (LoopSpec 2609.17184, WaveFront 2609.23033, PackLoop
  2611.30205 draft from an early pass and stagger tokens one pass apart). Here: 3 passes, 12 of 24
  layers outside the loop, and a one-row visit costs about 75% of a three-row visit. About 7 ms
  per token at 100% acceptance against 6.0 to 6.7 today.
- **Mid-forward row pruning from a pass-2 probe.** Exact in principle; saves about 0.2 ms against
  about 0.3 ms for a mid-forward sync on a target-side signal.
- **Two-stage LM head** (low-bit screen, exact rescoring). A rigorous error bound is about 60
  times the typical error, so the top-p cutoff cannot be certified. A third-party attempt (tqllm
  PR #64) was throughput-neutral.
- **Starting the drafter before acceptance, or folding its head into the target's LM-head pass.**
  The draft block is anchored on the bonus token, and one tap is the final norm
  (`target_layer_ids` 5, 23, 41, 48).
- **A better single-chain verifier.** Block verification is already optimal for one chain;
  traversal verification (2505.12398) equals it there.
- **GPU performance-state control.** No API; production is at Maximum 99%.
- **Diagonal batching across verify rows.** Dense reads rise about 50%.

## 6. Suggestions, in order

1. **Decide whether +2% (+4% on code) justifies a second code path in the cycle.** If yes, build
   the widening half on the same pattern: block starts four rows wide, three-draft packet re-lay,
   rollback for the two wide visits, third draft always produced. About two to three days with
   the same tests. If no, drop the gate; narrow-only alone is not worth carrying.
2. **Find out why row 4 costs 2.02 ms when row 3 costs 1.66 ms** (`chaincost.py` at 4 rows; K2E's
   `rows x 8 x 32` threads hit 1024 at 4 rows). It is worth about one point to the gate and also
   helps copy cycles.
3. **Run the 2-hour attention reshape test (idea 5).** It is the only kernel-side item here with
   a real upside (up to 0.48 ms per block) and it is cheap to rule out.
4. **If the gate is built, retune on chat history.** The thresholds are flat between 2.2 and 3.0
   nats for narrowing, so tuning is forgiving, but the calibration came from 26 requests.
5. **Drafter shortlist only with a fitted list and context tokens.** A generic static list is not
   enough.
6. **Leave the rest** (ideas 3, 4, 6, 7, 8) until one of the above moves the baseline; each is
   under about 1% here or workload-specific.

Operational notes for whoever continues:

- Side-server settings writes go to `~/.omlx`, which production shares. Force depth in-process
  (`INKLING_REPLAY_DEPTH`, `INKLING_FORCE_VERIFY`), never through the admin API.
- `chat_bench.py` defaults to :8000 when `OMLX_URL` is unset. `replay_drive.py` refuses any port
  but 8011.
- The capture is fast (about 100 tok/s), despite the docstring's warning.
- When a switch is loaded by module name, confirm it took effect in the log before trusting an
  arm (the first depth-3 arm silently ran as base).

## 7. Files

All under `/tmp/inkling-research/`.

### Patch for `this repository`

- `/tmp/inkling-research/patch/inkling-depth-gate.patch`: everything below as one patch (1,533
  lines). Modifies `replaycap.py` and `omlx_hook/sitecustomize.py`; adds `depthgate.py`,
  `test_depthgate.py`, `test_depthgate_unit.py` and seven files in `tools/`.
- `/tmp/inkling-research/patch/README.md`: knobs, run order, measured results.

### Gate

- `/tmp/inkling-research/patch/depthgate.py`: narrow-only depth gate.
- `/tmp/inkling-research/patch/test_depthgate_unit.py`: CPU unit tests.
- `/tmp/inkling-research/patch/test_depthgate.py`: model-level bit-identity and block timing.
- `/tmp/inkling-research/patch/omlx_hook/sitecustomize.py`: the repo's hook plus the
  `INKLING_GATE` block (what the patch produces).
- `/tmp/inkling-research/patch/gatehook/sitecustomize.py`: runs the repo's hook, then the gate and
  the measurement switches; lets a side server load all this without applying the patch.
- `/tmp/inkling-research/patch/forcedepth.py`: measurement-only depth switches (not in the patch).

### Capture and simulation

- `/tmp/inkling-research/patch/replaycap.py`: patched capture.
- `/tmp/inkling-research/patch/tools/capture_depth3.sh`: side-server capture run.
- `/tmp/inkling-research/patch/tools/replay_drive.py`: request driver, writes `requests.json`.
- `/tmp/inkling-research/patch/tools/gate_sim.py`: offline gate simulator (token-wise model).
- `/tmp/inkling-research/patch/tools/test_gate_sim.py`: synthetic check of the simulator.
- `/tmp/inkling-research/patch/tools/check_variable_depth.py`: exhaustive exactness check.
- `/tmp/inkling-research/patch/tools/make_shortlist.py`: shortlists from copy-dump histories.
- `/tmp/inkling-research/patch/tools/gate_ab.sh`: side-server A/B (`ARMS`, `VARIANTS`, `PROBE`).

### Analysis scripts (not in the patch)

- `/tmp/inkling-research/rescore.py`: block-aware re-scoring with measured costs (section 4.8).
- `/tmp/inkling-research/predict_narrow.py`: token cost of the narrow gate by threshold.
- `/tmp/inkling-research/ab_analyze.py`: joins `chat_bench` rows with MTP log lines.
- `/tmp/inkling-research/sens.py`: staging and cost sensitivity of the first-pass simulator.
- `/tmp/inkling-research/lag.py`: previous-cycle gate evaluation.
- `/tmp/inkling-research/entropy.py`: weight-code entropy.
- `/tmp/inkling-research/vocab_cover.py`, `/tmp/inkling-research/build_proxy_shortlist.py`:
  shortlist coverage and proxy lists.
- `/tmp/inkling-research/smoke_measure.py`: CPU smoke test of the patched capture's new fields.

### Data and logs

- `/tmp/inkling-research/cap-depth3/`: depth-3 capture (9.8 MB) with `requests.json` and
  `side.log`. `/tmp/inkling-research/cap-smoke/`: smoke capture.
- `/tmp/inkling-research/ab-gate/`: gate A/B (base, gate, gateread).
- `/tmp/inkling-research/ab-depth/`: base, third-draft-only, and an invalid depth-3 arm.
- `/tmp/inkling-research/ab-depth3/`: base against valid fixed depth 3.
- `/tmp/inkling-research/ab-smoke/`: one-round smoke A/B (ran with the probe).
- `/tmp/inkling-research/gate_sim.out`, `test_model.out`, `ab-gate.out`, `ab-depth.out`,
  `ab-depth3.out`, `full.out`, `smoke.out`: command outputs.

## 8. Reproduce

Interpreter: `~/.local/share/uv/tools/omlx/bin/python -I`.

```bash
# CPU only
python -I /tmp/inkling-research/patch/tools/check_variable_depth.py
python -I /tmp/inkling-research/patch/tools/test_gate_sim.py
python -I /tmp/inkling-research/patch/test_depthgate_unit.py
python -I /tmp/inkling-research/patch/tools/gate_sim.py /tmp/inkling-research/cap-depth3
python -I /tmp/inkling-research/rescore.py '{"base": {"code": 12.80, "prose": 12.67, "explain": 12.64, "longctx": 13.78}, "d3": {"code": 0.10, "prose": 0.10, "explain": 0.11, "longctx": 0.11}, "r4": {"code": 2.04, "prose": 2.11, "explain": 2.07, "longctx": 2.18}, "s1": 1.42}'

# loads the model (standalone)
python -I /tmp/inkling-research/patch/test_depthgate.py 1024 40 --time

# side server on :8011
/tmp/inkling-research/patch/tools/capture_depth3.sh
OUT=/tmp/inkling-ab-gate RUNS=3 /tmp/inkling-research/patch/tools/gate_ab.sh 3
OUT=/tmp/inkling-ab-depth RUNS=3 ARMS="base: d3v2:INKLING_FORCE_DRAFT=3 depth3:INKLING_FORCE_VERIFY=3" \
  /tmp/inkling-research/patch/tools/gate_ab.sh 3
```

## 9. Caveats

- **Citations.** Paper ids dated after mid-2026 and the upstream MLX PR numbers came from
  web-search agents and were not read by me. Older ones (Sun et al. 2403.10444, AdaEDL 2410.18351,
  SVIP 2411.18462, FR-Spec 2502.14856, Token Recycling 2408.08696, SAM-Decoding 2411.10666,
  SuffixDecoding 2411.04975, Cascade 2506.20675) had their ids and venues confirmed by the agent.
- **Sample size.** The gate's calibration rests on 13k cycles from 26 requests of five prompt
  types. Intervals are bootstrap over requests and do not cover prompt-type choice.
- **Edit task.** Not in the A/Bs; its gate figure borrows code's cycle costs and excludes copy
  cycles.
- **Temperature.** Everything here is at temperature 1.0, top-p 0.95. The gate is off at
  temperature 0.
- **Narrow-only A/B.** +0.41% ±0.65 does not distinguish the predicted +1.3% from zero.
- **Scratch location.** `/tmp` is cleared on reboot.
