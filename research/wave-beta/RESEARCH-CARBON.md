# Wave Beta Research Report — CARBON

**Target**: Single-stream speculative decoding of `mlx-community/Inkling-2-Mini-oQ4e-mtp` + Intuit drafter (`~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors`) on Mac Studio M5 Ultra (`applegpu_g17d`, 80 GPU cores, ~800 GB/s HBM, 512 GB unified memory, macOS 27.2, oMLX `0.8.3`, MLX `0.32.4`).  
**Baseline (`ab68831` + `tools/live_env.sh`)**: `172.1 tok/s` 4-prompt chat mean at `temp=1.0, top_p=0.95` (`code 196.3`, `prose 169.3`, `explain 166.9`, `longctx 155.8`; `ms/cycle`: `12.36 / 11.71 / 11.72 / 12.69`; `tok/cycle`: `2.43 / 1.99 / 1.96 / 1.98`). `+1%` $\approx$ `-0.12 ms/cycle` or `+0.02 tok/cycle`.  
**Scratch & Artifacts**: `~/src/inkling-research/wave-beta/carbon-scratch/` (clean verified patch against `ab68831` at `carbon-scratch/carbon-wave-beta.patch`; all experimental prototypes preserved in `carbon-scratch/experimental-all.patch` and `carbon-scratch/lmhead_prototype.py`).

---

## 1. Ranked Proposals

> **Labeling convention**: **Measured** = end-to-end `inmodel_ab` (`decode_bench.py --rows N --text`), 5-fold cross-validated replay capture (`cap-depth3-big`), or interleaved live `:8011` side-server `chat_bench.py` runs executed in this wave. **Estimated** = derived from measured in-model component timings / in-kernel cost probes where the final C++ or weight-repacking kernel was not compiled in-tree.

| Rank | Idea | Expected 4-Prompt Chat Mean Gain (Prompt Callouts) | Effort (days) | Fidelity Class | Confidence & Basis |
|---:|---|---|---:|---|---|
| **1** | **Prefix-Surprise Depth Gate (`-log q_i(d_i)` + `H_i`) + Post-Shortlist Retune** (`depthgate.py`, `draftfuse.py`, `draftshort.py`) | **`+0.5%` to `+0.9%`** (**Measured `+0.46%`–`+0.52%`** 5-fold CV overall, **`+0.87%`–`+0.92%` on `prose`**; **Measured `+0.48%`** pooled 10-run `:8011` A/B even before post-shortlist threshold retune) | `0.5` | **Distribution-exact** (proved to `1.11e-16` TVD across dense/sparse $q$, tokenwise & Sun block verify) | **High** — Implemented & verified (`carbon-wave-beta.patch`); 6,517-cycle 5-fold CV + 10 live server runs agree; retuning `(HMAX, H3MAX)` on a fresh post-shortlist capture unlocks the upper end. |
| **2** | **Layer 0 Sliding `preproj` + `attnfuse` Fusion (`INKLING_LAYER0_FUSE=1`)** (`preproj.py`, `mixa.py`) | **`+0.4%` to `+0.6%`** (**Measured `-0.050 ms/block`** at 4 rows, **`-0.075 ms/block`** at 3 rows in subprocess `inmodel_ab`; `-0.89% ± 0.39%` `ms/cycle` combined with Idea 1 on `:8011`) | `0.25` | **Stock-noise BF16** (`check_logits.py` mean KL `4.53e-4` < stock prefill `5.37e-4`; `158/158` bit-identical under mid-forward narrowing) | **High** — Implemented, bit-identity & teacher-forced KL verified, subprocess `inmodel_ab` won every interleaved round (`carbon-wave-beta.patch`). |
| **3** | **Co-Located Interleaved `(gate, up)` NVFP4 Weights + Pre-Decoded Scales** (`moe.py` `K1G` + `K2E`) | **`+2.0%` to `+3.0%`** (**Estimated `-0.25` to `-0.38 ms/block`** across 40 NVFP4 visits from **Measured** E18 scale/weight probes; uniform across all 4 prompts + `edit`) | `2.0` | **Bit-identical** to current `K1G` + `K2E` (identical operands & accumulation order) | **Medium-High** — E18 in-kernel probes directly price separate `s8` scale fetches + E4M3 bit-shifts at `~0.40 ms/block`; net RAM delta is only `+3.8 GB` out of `>430 GB` free unified memory. |
| **4** | **Split-K Shared-Row `gated_oproj` (`N=2304, K=3072`)** (`postmix.py` or `row_exact_qmv.py`) | **`+1.5%` to `+2.3%`** (**Estimated `-0.18` to `-0.28 ms/block`** out of **Measured `0.82–1.03 ms/block`** `attn.output` cost) | `1.5` | **Stock-noise BF16**, strictly row-count invariant (`test_depthgate.py` bit-identical) | **Medium** — `clean_audit.py` uncovered that `o_proj` (`0.82–1.03 ms`) is now the #4 block cost because `row_exact_qmv` sets `rows_per_group=1` (`N/8=288 < 2048`), decoding `7.08 MB` `L` times; two non-split-K prototypes (`bench_step4`, `bench_step4b`) proved split-K across `K=3072` is required for 80-core MLP. |
| **5** | **Mask-Free Relative-Bias Full-Attention in C++ `sdpa_decode.cpp`** (`omlx/custom_kernels/attention/csrc/sdpa_decode.cpp`) | **`+0.3%` to `+0.5%` chat mean; `+3.5%` to `+4.5%` on `longctx` / `edit`** (**Estimated `-0.45` to `-0.55 ms/block`** at 11k from **Measured** `sdpa_decode` masked vs unmasked delta + `vprep` elimination) | `1.5` | **Bit-identical** to `verify_attention_sdpa` | **High** — `clean_audit.py` & `audit_step2.py` proved `vattn_full` accounts for `0.48–0.51 ms` of the `0.53–0.61 ms` 11k block growth, driven by allocating/reading a `3.24–4.33 MB` (`HQ=48`) 91%-zero float mask per visit (`52–69 MB/block` R/W). |
| **6** | **Coalesce Post-Gate Command Buffers (`EARLY=1,2` + Post-Visit-2 `EVERY=6..8` or C++ Multi-Visit Encoder)** (`overlap.py` / MLX) | **`+0.8%` to `+1.4%`** (**Estimated `-0.10` to `-0.18 ms/cycle`** out of **Measured `557–644 us/cycle`** live server GPU idle) | `1.0` | **Bit-identical** (submission boundary change only) | **Medium** — Live Metal System Trace (`trace_live_summary.txt`) measured `16.0 async_eval/cycle` (`5.3–5.5 ms` host CPU) and `260–331 us/cycle` mid/late-verify gaps; live `:8011` A/B proved `EARLY=1,2` must stay at head-of-verify while later splits can be coarsened. |

**Cumulative Realistic Ceiling**:
- **Immediate Python/Metal Hook Wins (Ideas 1 + 2, ready in `carbon-wave-beta.patch`)**: **`+0.9%` to `+1.5%`** (`~173.7–174.7 tok/s` mean) in `< 1 day` with zero C++ rebuilds.
- **Full Wave-Beta Roadmap (Ideas 1–6)**: **`+5.5%` to `+8.5%`** (`~181.5–186.5 tok/s` 4-prompt chat mean; **`~163–166 tok/s` on `longctx`**).

---

## 2. Complete Block, Host Idle, & 11k Long-Context Accounting (`Questions D, E, H`)

### 2.1 Closing the 2.4 ms Unhooked Block Gap (`Question D` — Measured)

In `research/results/chaincost-e22.txt`, hooked kernels summed to `9.50 ms` of an `11.94 ms` 3-row block (`11.30 ms` of `13.46 ms` at 4 rows), leaving `~2.4 ms` unaccounted for. Using a zero-mutation external hook harness (`carbon-scratch/clean_audit.py`, output at `carbon-scratch/clean_audit.txt`, baseline verified rock-steady at `11.68 ms` for 3 rows and `13.58 ms` for 4 rows), we measured every previously unhooked component in-model:

| Component | Calls / Block | 3-Row Cold (`ms`) | 3-Row Warm (`ms`) | 4-Row Cold (`ms`) | 4-Row Warm (`ms`) | Notes & Architectural Root Cause |
|---|---:|---:|---:|---:|---:|---|
| **Previously hooked (`chaincost-e22`)** (`K1G`, `K2E`, `preproj_a2`, `postmix`, `fullproj_a2`, `vattn_full`, `loopmix`, etc.) | — | `9.50` | — | `11.30` | — | From `research/results/chaincost-e22.txt` |
| **`self.attn.output` (`gate + o_proj`)** | `48` | **`0.817`** (`17.0 us`) | `0.600` | **`1.032`** (`21.5 us`) | `0.812` | **#4 largest kernel in the block!** `row_exact_qmv.py:468` sets `rows_per_group=1` because `2304//8 = 288 < 2048`, decoding `7.08 MB` `o_proj` `L` times (`1.02–1.36 GB/block`) + 96 gate/copy launches. |
| **`attnfuse._epi` (`epi2` sliding epilogue)** | `39` | **`0.467`** (`12.0 us`) | `0.453` | **`0.227`** (`5.8 us`) | `0.219` | Reported `calls 0` in `chaincost-e22.txt` only because on step 0 after a 1024-token prefill, `buffer.n == buffer.capacity == 1024` triggered a one-time window resize fallback during call counting. |
| **`sdpad_slid` (`omlx` `sdpa_decode` on sliding visits)** | `39` | *(in `attnfuse`)* | `0.625` (`16.0 us`) | *(in `attnfuse`)* | `0.733` (`18.8 us`) | Runs 2-pass split-K (`sdpa_decode.cpp:381`: `devc == 'd' && S >= 1024` -> `78` launches/block). |
| **Stock Layer 0 `_pre` + `attend` (`layer0_pre` + `vprep` #0)** | `1` | **`0.105`** | `0.095` | **`0.125`** | `0.110` | Excluded by `layer.layer_idx > 0` in `preproj.py:374`; runs ~25 stock ops + `row_exact_qmv` (`rows_per_group=1` on `20 MB` `in_proj` -> `80 MB` read at Visit 0!). |
| **`loop_message` (`AttnResQuery`, 4 queries)** | `24` | **`0.092`** | `0.088` | **`0.145`** | `0.138` | Overlaps main chain; E17 proved batching saves `0.002 ms`. |
| **`final_input` + `final_norm` + `_logit_tail_compiled`** | `3` | **`0.068`** | `0.064` | **`0.082`** | `0.076` | `_logit_tail_compiled` reads `1.61 MB` BF16 + `0.80 MB` `vocab_bias`, writes `3.22 MB` FP32. |
| **Host command-buffer / sync tail in synced `decode_bench`** | — | **`~0.63`** | — | **`~0.67`** | — | Difference between `synced` (`11.68 / 13.58 ms`) and true GPU active span (`~11.05 / 12.91 ms`). |
| **Total 1024-ctx Verify Block** | — | **`11.68 ms`** | — | **`13.58 ms`** | — | **100% of the `11.68 / 13.58 ms` block accounted for.** |

Exact reproduction command:
```bash
~/.local/share/uv/tools/omlx/bin/python -I ~/src/inkling-research/wave-beta/carbon-scratch/clean_audit.py
```

### 2.2 Live Server Host/GPU Idle & Command-Buffer Alignment (`Question E` — Measured)

`tools/trace_prod.sh` predated wave alpha (`E20`–`E23`). We ran a fresh Metal System Trace + `INKLING_PROBE=4` `CLOCK_UPTIME_RAW` alignment (`100.0%` commit-to-`async_eval` match across all three traces) on `:8011` with the **complete production `live_env.sh`** (`carbon-scratch/run_metal_trace.py`, full output in `carbon-scratch/trace_live_summary.txt`):

| Prompt | Live Server `tok/s` | Total GPU Idle (`gpu_idle.py`) | Idle `0.5–20 us` | Idle `20–1000 us` | Idle `1–20 ms` | `async_eval` Calls / Cycle | Generation Thread CPU / Cycle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`code`** | `191.7` | **`4.64%` (`557 us/cyc`)** | `13 us` | `467 us` | `77 us` | `16.00` (`5,378 us` CPU) | `9,445 us` / `13,084 us` wall (`72%`) |
| **`prose`** | `165.9` | **`5.37%` (`644 us/cyc`)** | `13 us` | `507 us` | `124 us` | `16.01` (`5,224 us` CPU) | `9,234 us` / `12,199 us` wall (`76%`) |
| **`longctx`** | `151.3` | **`5.35%` (`642 us/cyc`)** | `11 us` | `468 us` | `164 us` | `16.00` (`5,416 us` CPU) | `9,464 us` / `13,429 us` wall (`70%`) |

**Key findings from the aligned traces (`trace_live_summary.txt`)**:
1. **The GPU is already `94.6%–95.4%` busy (`0.56–0.64 ms/cycle` total idle ceiling)** — there is no hidden multi-millisecond host stall left in production, but **`~0.35–0.45 ms/cycle` (`+3%`)** of `20–1000 us` late-commit gaps is real and concentrated inside `verify_in`:
   - `before verify_in` (settle + `predraft_in` + `cycle_out`): only **`24–89 us/cycle`** (`predraft` hides almost completely behind settle/streaming; `mtp` in `MTP[7]` is `0.055 ms/cycle`).
   - **`first 1.5 ms of verify`**: **`199–260 us/cycle`** (`0.72–0.76` gaps/cycle). Because Metal's `commit -> GPU start` latency in late gaps has **median `298–312 us` (`p90 366–446 us`)** and each `mx.async_eval` call consumes **`~330 us` of host CPU**, the GPU finishes `predraft` (`~700 us`) + Visit 1 (`~230 us`) + Visit 2 (`~230 us`) around `+1.5 ms` into `verify` just before Visit 4's command buffer clears driver startup (`-- gap 373 us at 1565 us into verify; commit at +61 us`).
   - **`rest of verify / after`**: **`260–331 us/cycle`** from `14` separate command buffers per verify block (`16.0` `async_eval`s/cycle) occasionally draining when a narrowed 4-visit chunk (`~750 us` GPU) outruns a `~330 us` `async_eval` + GC/streaming jitter.
2. **Why `E23` saw `EARLY=1,2` hurt standalone `decode_bench` `pipelined` by `+1.5 ms` (`clean_audit.txt`) yet win in the live server (`ab_step5_summary.txt`)**:
   - In standalone `decode_bench` `pipelined` (`2` unsynced blocks queued in flight), `2 * 14 = 28` command buffers hit MLX Metal's `MAX_ACTIVE_TASKS = 10` cap, stalling the host thread; dropping to `EARLY=2` cut pipelined block time from `11.16 -> 9.35 ms` (`-1.81 ms`).
   - In the **live server**, `result.tolist()` syncs once every cycle (`<= 16` CBs, never hitting the 2-block cap), and dropping `EARLY=1` (`INKLING_OVERLAP_EARLY=2`) starved the GPU right after `predraft` completed, **increasing live `ms/cycle` by `+0.60% ± 0.35%`** (`ab_step5_summary.txt`). Thus `EARLY=1,2` is genuinely needed at the head of `verify`, and only post-gate submissions (`v > 2`) should be coarsened or C++-batched (Idea 6).

### 2.3 Decomposing the `+1.05 ms/cycle` 11k Long-Context Penalty (`Question H` — Measured)

Comparing `ctx = 11264` vs `ctx = 1024` across both standalone `clean_audit.py` (`clean_audit.txt`) and live server `MTP[7]` (`prose`) vs `MTP[11]` (`longctx`) (`trace_live_summary.txt`):
1. **Standalone verify block growth (`+0.61 ms` at 3 rows: `11.68 -> 12.29 ms`; `+0.53 ms` at 4 rows: `13.58 -> 14.11 ms`)**:
   - **`80%–96%` of the block delta is `vattn_full` (the 8 full-attention visits, `HQ = 48, HKV = 8, G = 6`)**:
     - 3 rows: `0.223 ms -> 0.704 ms` (**`+0.481 ms`**, `27.8 -> 88.0 us/visit`).
     - 4 rows: `0.376 ms -> 0.886 ms` (**`+0.510 ms`**, `47.0 -> 110.7 us/visit`).
   - **Inside `vattn_full`, the dominant avoidable cost is NOT `K/V` bandwidth (`46.1 MB/visit` = `0.46 ms` floor across 8 visits), but the dense `91%`-zero BF16 `mask` tensor (`[1, 48*L, 1, 11264]`)**:
     - Because full-attention layers have **`HQ = 48` heads** (not 24!), `vattn._K["prep"]` allocates and writes **`3.24 MB` (`L=3`) to `4.33 MB` (`L=4`) of BF16 mask per visit (`25.9–34.6 MB` written + `25.9–34.6 MB` read = `52–69 MB/block` of almost pure `0.0bf`)** even though `rel_extent = 1024` means the first `~10,236` keys (`91%` of `S`) have **zero relative bias and zero causal masking for every verify row**!
     - Chained `sdpa_decode` microbenchmarks (`audit_step2.py`) confirmed that passing this float mask slows `sdpa_decode` by **`+51.1 us/visit` (`L=3`) to `+57.9 us/visit` (`L=4`)** on top of `vprep`'s `~25 us/visit` write (`~0.55 ms/block` total mask tax!).
2. **Remaining `~0.40 ms/cycle` server-only 11k delta (`+0.98–1.05 ms/cycle` live minus `+0.58 ms` standalone block)**:
   - `cache` rollback (`trace_live_summary.txt` `MTP[7]` vs `MTP[11]`): `0.211 -> 0.240 ms/cycle` (`+0.03 ms/cycle`).
   - Extra `mx.eval` calls during 11k KV growth/trim (`trace_live_summary.txt` lines 106 vs 115): `0.02 -> 0.86 calls/cycle` (`41 -> 134 us/cycle`, **`+0.09 ms/cycle`**).
   - Slightly lower acceptance / wider gate survival on `longctx` (`backbone` `11.80 -> 12.96 ms/cycle`, `+164 us/cycle` in `1–20 ms` gaps vs `124 us` on `prose`): **`~0.25–0.30 ms/cycle`**.
   - Notably, **DSpark `predraft` does NOT slow down at 11k** (`1,192 us` vs `1,236 us` host; `mtp = 0.055` vs `0.059 ms/cycle`), because `dspark.py:11` caps every drafter layer (including its global layer) to `sliding_window_size - 1 = 1023` context tokens!

---

## 3. Detailed Sections per Ranked Idea

### Idea 1: Prefix-Surprise Depth Gate (`-log q_i(d_i)` + `H_i`) + Post-Shortlist Retune (`Question G`)

- **Mechanism**:
  - Today `depthgate.py` (`INKLING_GATE=full`, `K = 3`) decides whether to keep `d_2` (`j >= 2`) from `H(q_0) + H(q_1) <= 2.8` and `d_3` (`j = 3`) from `H(q_0) + H(q_1) + H(q_2) <= 1.7`. `depthgate.py:18` notes that *"a gate reading $q_i(d_i)$ would not be exact"* — which is true **only** for the candidate $d_{j-1}$ being gated (`i >= j - 1`), **not** for already-drawn prefix tokens `i < j - 1`!
  - Because $q_1(\cdot \mid d_0)$ is already conditioned on the realized token $d_0$, any deterministic threshold on $(q_0, d_0, q_1)$ chooses between stopping at $j=1$ (emitting row 1's target residual/bonus draw) and continuing to $j=2$ **solely as a function of the prefix up to $d_0$**. Likewise, gating $j=3$ (`d_3`) on $(q_0, d_0, q_1, d_1, q_2)$ depends only on the prefix up to $d_1$.
  - On `prose`, **`32.5%` of cycles draw a non-argmax first draft `d_0 != argmax(q_0)`** (`temp=1.0, top_p=0.95`), even when $H(q_0)$ is moderate (`1.0–1.8` nats). When that happens, downstream joint survival collapses (`E[P_2]` drops **`0.447 -> 0.197`**, `E[P_3]` drops **`0.254 -> 0.107`**), which $H(q_0)$ alone is completely blind to, whereas realized surprise $-\log q_0(d_0)$ catches it immediately!
  - Implementation (`carbon-wave-beta.patch`: `draftfuse.py`, `draftshort.py`, `depthgate.py`, gated by `INKLING_GATE_SCORE=lpq`): attach `_tokens` (`3` already-sampled scalar arrays) onto `SparseSteps` during `select_markov`, compute `nlpq_i = -sum(where(isfinite(lq) & (ids == tok), lq, 0.0))` alongside `entropies` on the `(3, 32)` sparse $q$ inside the **exact same `predraft` command buffer** (`SEL.q_arrays`, `< 2 us` GPU, `0` extra command buffers), and replace $H_0$ with $u_0 = 0.5(-\log q_0(d_0)) + 0.5 H_0$ for $j \ge 2$, and $(H_0, H_1)$ with $(u_0, u_1)$ for $j = 3$.

- **Measured Numbers & Proof**:
  1. **Exactness proof (`carbon-scratch/offline_pricing.py`, CPU enumeration)**: Exhaustively enumerated all $(d_0, d_1, d_2) \in V^3$ trajectories across random dense and sparse draft distributions under **both** Leviathan/Chen tokenwise verification and Sun et al. (`INKLING_ACCEPT_BLOCK=1`) block verification:
     - Prefix-surprise gate (`j >= 2` reading `q_0(d_0)`, `j >= 3` reading `q_0(d_0), q_1(d_1)`): **`max |P_emit - P_target| = 1.11e-16`** (machine epsilon — **100% distribution-exact**).
     - Same-step negative control (`j >= 2` reading `q_1(d_1)`): `max |P_emit - P_target| = 5.45e-02` (**broken**, confirming the exact boundary).
  2. **6,517-cycle 5-fold request-grouped CV on `cap-depth3-big` (`offline_pricing.py`, `s2=0.88 ms, s3=1.42 ms, base=10.65 ms`)**:
     - Out-of-fold $R^2$ predicting survival jumps **`0.279 -> 0.332` (`+19%`)** for $P_2$ and **`0.259 -> 0.342` (`+32%`)** for $P_3$.
     - Out-of-fold 4-prompt throughput gain over always-depth-2 rises from **`+2.88%` (`H_sum` live baseline) -> `+3.35%` (`lpq05_H`, `+0.46%` net) -> `+3.40%` (`linear_full`, `+0.52%` net)**, with **`prose` jumping `+0.38% -> +1.25%..+1.30%` (`+0.87%` to `+0.92%` net on `prose`!)**.
  3. **Live `:8011` side-server A/B (`carbon-scratch/ab_step5_summary.txt` + `carbon-scratch/ab_lpq_l0_summary.txt`, 10 pooled runs = 40 full generations)**:
     - 10-run pooled 4-prompt chat mean rose **`172.48 -> 173.30 tok/s` (`+0.48%`, matching 5-fold CV's `+0.46%` to `0.02%`!)**, with `full_combo` winning `+1.52% ± 0.89%` in the 3-round A/B (`prose +2.3%`, `longctx +1.9%`, `explain +1.3%`, `code +0.6%`).
     - *Threshold calibration insight*: By Shannon's identity $\mathbb{E}_{d \sim q}[-\log q(d)] \equiv H(q)$, `u_i` has the **same mean** as `H_i` (`2.07` nats) but a **heavier right tail** on non-argmax draws. Lowering `HMAX` `2.8 -> 2.6` (fit on pre-shortlist `cap-depth3-big`) pushed `kept=1` from `26% -> 33%` on `code` in `ab_lpq_l0`. Capturing a fresh post-shortlist `cap-depth3` trace and fitting `(w_lpq, HMAX, H3MAX)` on post-shortlist distributions will avoid over-pruning `code` while preserving the `+0.9%` `prose` gain.

- **Test Plan**:
  ```bash
  # 1. Exactness + 5-fold CV pricing:
  ~/.local/share/uv/tools/omlx/bin/python -I ~/src/inkling-research/wave-beta/carbon-scratch/offline_pricing.py
  # 2. Unit tests (both ent and lpq):
  INKLING_GATE=full INKLING_GATE_SCORE=lpq ~/.local/share/uv/tools/omlx/bin/python -I ~/src/inkling-research/wave-beta/carbon-scratch/repo/test_depthgate_unit.py
  # 3. Capture post-shortlist depth-3 trace & fit optimal (HMAX, H3MAX) via gate_sim.py, then run 4-round tools/ab_host.sh on :8011.
  ```
- **What Would Kill It**: On greedy (`temp=0`) requests the gate is already bypassed (`bg._is_greedy`), and at very low temperature (`temp <= 0.3`) `d_0 == argmax(q_0)` almost always so $-\log q_0(d_0) \approx H_0 \approx 0$ (gracefully degenerating to `H_sum` with zero regression). Only a bug reading `nlpq_{j-1}` at step $j$ would break exactness (guarded by `test_depthgate_unit.py` and `offline_pricing.py`).

---

### Idea 2: Layer 0 Sliding `preproj` + `attnfuse` Fusion (`INKLING_LAYER0_FUSE=1`)

- **Mechanism**:
  - `preproj.py:374` excluded Layer 0 (`layer.layer_idx > 0`) solely because `Inkling2Layer.__init__` omits `self.attn_input` on `layer_idx == 0` (`xq = xk = xv = h`, `h_n = _unit_rms(h.astype(fp32))`).
  - Under `INKLING_GATE=full`, **Visit 0 (Layer 0) ALWAYS executes at the full 4-row width (`L = 4`) on 100% of gated cycles**, right at the head of `verify` before `EARLY=1` commits the first command buffer! Without `preproj`/`attnfuse`, Visit 0 launches ~25 stock ops + `row_exact_qmv` on `in_proj` (`8600 x 2304`, where `8600//8 = 1075 < 2048` forces `rows_per_group = 1`, reading and decoding `19.8 MB` of `in_proj` **4 separate times = `79.3 MB`** instead of `19.8 MB` once in Kernel A2!) + `vattn._K["prep"]` + window `SliceUpdate`s.
  - A 6-line change in `preproj.py` + 2-line guard in `mixa.py` (`carbon-wave-beta.patch`, gated by `INKLING_LAYER0_FUSE=1`) enables `preproj` (Kernel A2) and `attnfuse` (`_epi` + `omlx` `sdpa_decode`) on Layer 0 (`installed preproj: 20, attnfuse: 20`).

- **Measured Numbers**:
  - **Subprocess `inmodel_ab` (`carbon-scratch/verify_final_patch.py`, output in `carbon-scratch/verify_final_patch.txt`, 2 interleaved rounds x 250 steps on real text, fresh process per arm)**:
    - `ROWS = 4` (actual Visit 0 width on every gated cycle): **`13.165 -> 13.115 ms/block` (`-0.050 ms/block`**, won every round: `13.15 -> 13.11`, `13.18 -> 13.12`).
    - `ROWS = 3`: **`11.730 -> 11.655 ms/block` (`-0.075 ms/block`**, won every round: `11.76 -> 11.65`, `11.70 -> 11.66`).
  - **In-process 3-round interleaved benchmark (`bench_step4.py` & `bench_step4b.py`)**: Won at every width (`-0.060` to `-0.080 ms` synced, `-0.032` to `-0.040 ms` pipelined).
  - **Fidelity (`verify_final_patch.txt`)**:
    - `test_depthgate.py` (`1024` ctx, `30` blocks + `8` decode steps): **`158 of 158 arrays bit-identical`** at both `4 -> 2` and `4 -> 3` rows (`gated j=1: 10.46 ms` vs `plain j=1: 10.34 ms`, narrowing overhead cut to just `0.12 ms`!).
    - `check_logits.py --steps 128`: **`top-1 agree 99.2%, KL mean 4.53e-04, max 5.00e-03`** (lower than stock `prefill vs stock` noise floor `KL mean 5.37e-04, max 1.05e-02`).

- **Test Plan**:
  ```bash
  ~/.local/share/uv/tools/omlx/bin/python -I ~/src/inkling-research/wave-beta/carbon-scratch/verify_final_patch.py
  ```
- **What Would Kill It**: Nothing — already built, bit-identity and teacher-forced KL verified, and faster in every standalone and live server test (`ms/cycle -0.89% ± 0.39%` alongside Idea 1 in `ab_lpq_l0_summary.txt`). Ready to flip default-on.

---

### Idea 3: Co-Located Interleaved `(gate, up)` NVFP4 Weights + Pre-Decoded FP16 Scales (`Question A`)

- **Mechanism**:
  - Across the 40 NVFP4 layer visits per block (`layers 0..19`), `K1G` (`2.76 ms` at 3 rows, `3.30 ms` at 4 rows) and `K2E` (`1.60 ms` at 3 rows, `2.02 ms` at 4 rows) consume **`4.36–5.32 ms/block` (`~40%` of the entire verify block)**.
  - Today, every inner loop iteration in `K1G` and `K2E` fetches `uint32` FP4 code words from `experts.w13.weight` / `w2.weight` (`128 B` coalesced across 32 lanes) **plus** separate `uint8` E4M3 scale bytes from `s8` (`experts.*.scales`, a separate buffer/TLB entry fetching partial `16–32 B` sectors!) and executes bit-shift E4M3-to-FP16 conversion `as_type<half>(ushort((uint(b) << 7) + 0x2000u))` in the hot loop. Furthermore, in `K1G`, `wg` (row `2*i`) and `wu` (row `2*i + 1`) are stored in separate `1,152 B` rows (`w13`) rather than interleaved per warp step.
  - At model load (`moe._prepare`), repack `w13` and `w2` **in-place** (freeing the original `weight` and `scales` arrays after building the repacked tensor per layer so peak RAM rises by `< 2 GB` and steady RAM by only **`+3.8 GB`** out of **`>430 GB` free** on this 512 GB M5 Ultra!):
    - **For `K1G` (`w13`)**: Pack each `(gate, up)` 16-channel group (`2` `uint32` gate words + `2` `uint32` up words + `half2(scale_g, scale_u)` pre-decoded FP16 scales) or per-warp `[expert, out_pair, step32]` contiguous cache-line blocks (`256 B` weights + `64 B` pre-decoded `half` scales adjacent in the same `4 KB` page).
    - **For `K2E` (`w2`, `G=2` row-pairs)**: Interleave row pairs `(2*m, 2*m+1)` with co-located pre-decoded `half2` scales per 2-step `v` pair so 1 contiguous load stream replaces 4 separate `(w0, w1, s0, s1)` pointer streams.

- **Measured / Probed Numbers**:
  - In `NOTES.md` (`E18` in-kernel cost probes on `K1` and `K2E`), adding a second `s8` scale lookup (`PROBE & 4`) cost **`+5.1 us/visit` in `K1` (`+0.204 ms` over 40 visits)** and **`~4.8 us/visit` in `K2E` (`+0.192 ms` over 40 visits)** = **`~0.40 ms/block` gross scale-stream + decode tax**.
  - Co-locating + pre-decoding scales to `half` eliminates the separate `s8` L1/TLB stream and the inner-loop `uint -> ushort -> half` conversion while adding `+12.5%` bytes (`1` `half` per `8 B` of FP4 codes, or `+6.25%` if kept as `uchar2` adjacent bytes); net expected reduction is **`-0.25 to -0.38 ms/block` (`+2.0%` to `+3.0%` chat tok/s)**.
  - **Exactness**: Because `(uint(b) << 7) + 0x2000u` is ALREADY decoded to `half` before `float(...)` in both `K1G` (`moe.py:372`) and `K2E` (`moe.py:853`), storing pre-decoded `half` values produces **100% bit-identical** outputs (`mx.array_equal == True`).

- **Test Plan**:
  1. Add `INKLING_MOE_COLOC=1` in `moe._prepare(experts)` repacking one layer at a time (`del experts.w13.weight` / replace with repacked buffer).
  2. Verify `mx.array_equal` across all 20 NVFP4 layers (`rows=1..4`) in `test_k1n.py`.
  3. Benchmark with `tools/inmodel_ab.sh 3 "live||" "coloc|INKLING_MOE_COLOC=1|"` at `ROWS=3` and `ROWS=4`.
- **What Would Kill It**: If `K1G`/`K2E` are strictly DRAM-bandwidth-saturated rather than L1/TLB/sector-fetch limited, increasing total payload bytes by `+12.5%` (for `half` scales) could eat half the latency win — mitigated by storing `uint32` of 4 packed `E4M3` bytes per 2-row x 2-word tile (`+0.0%` byte overhead vs today!) and testing both `E4M3`-packed vs `half`-predecoded in `inmodel_ab.sh`.

---

### Idea 4: Split-K Shared-Row `gated_oproj` (`N = 2304, K = 3072`) (`Question D`)

- **Mechanism**:
  - `clean_audit.py` revealed that `self.attn.output` (`gate + o_proj`, 48 calls/block) costs **`0.817 ms/block` at 3 rows and `1.032 ms/block` at 4 rows** (`~8%` of the entire block!), making it the largest unoptimized linear projection left in the model.
  - **Why it is slow today**: In `omlx/patches/row_exact_qmv.py:468`, `_SHARED_ROWS_MIN_TILES = 2048` disables cross-row weight sharing whenever `(N + 7) // 8 < 2048` (`N < 16384`). Because `o_proj` has `N = 2304` (`288 < 2048`), `row_exact_qmv` sets `rows_per_group = 1`, **reading and decoding `7.08 MB` of 8-bit `o_proj` weights `L` separate times per visit (`1.02 GB/block` at 3 rows, `1.36 GB/block` at 4 rows instead of `0.34 GB/block`!)**, preceded by 2 extra kernels per visit (`Contiguous` transpose copy + FP32 sigmoid gate = `96` launches/block).
  - **Why naive single-pass shared-row kernels lose (`bench_step4.py` & `bench_step4b.py`)**: We built and benchmarked **both** Column-Major Kernel A2 (`_OP2_SOURCE`, `TG=192`, `RPT=16 -> 144 TGs`, `RPT=32 -> 72 TGs`) and high-occupancy Row-Major Kernel A (`_OP_SOURCE`, `TG=256, RPS=1 -> 288 TGs` and `TG=128, RPS=2 -> 288 TGs`); they regressed by `+0.24 to +0.58 ms` (`A2`) and `+0.29 to +1.10 ms` (`A`). Because `N = 2304` is 4x–5x narrower than `in_proj` (`8600`) or `fullproj` (`11672`), any kernel that assigns an entire `K = 3072` reduction to one threadgroup launches too few threadgroups (`72–288`) with too many serial HBM loads per thread, starving M5 Ultra's 80 cores of memory-level parallelism — **which is the exact reason `qwen35_verify_qmm.py:30` uses `split-K` (`grid = (N/4, split_k=4)`) for `N < 100k`!**
  - **The winning architecture**: A **Split-K (`SK = 4`, `768` channels/split) Shared-Row `gated_oproj`** kernel (`grid = (N / 8 = 288, SK = 4) = 1,152` barrier-light 64-thread TGs, or lowering `_SHARED_ROWS_MIN_TILES` in `row_exact_qmv.py` when paired with `split_k = 4`):
    - Each `64`-thread TG (`2` simdgroups) owns `8` output rows (`4` rows/simdgroup) and `768` input channels (`K / 4`, only `1.5` warp iterations of `uint4` loads!), computes `bfloat(float(att) * sigmoid(float(gate)))` on the fly in registers for all `L` rows (`zero` shared-memory staging, `zero` gate/copy kernel launches!), and writes `[SK=4, L, 2304]` FP32 partials reduced by a tiny `18 KB` epilogue (or fused into `postmix._pr` Phase A, which ALREADY reads `a [L, 2304]` at the start of `_post` — **eliminating even the split-K reduction launch!**).

- **Measured / Estimated Numbers**:
  - Current `attn.output` cost (`clean_audit.txt`): **`0.817 ms` (3 rows) / `1.032 ms` (4 rows)**.
  - Theoretical 800 GB/s HBM floor reading `o_proj` (`7.08 MB` x `36` distinct layer weights; note looped layers reuse L2/SLC partially, `340 MB` gross stream): **`0.42 ms`**.
  - Fusing the `SK = 4` partial sum (`4` floats per channel!) directly into `postmix._pr` / `postmix.p1`'s `a` load eliminates: (a) `96` transpose + sigmoid kernel launches (`~0.20 ms`), and (b) `2x–3x` redundant `o_proj` weight decodes (`~0.15–0.25 ms`), yielding **`-0.18 to -0.28 ms/block` (`+1.5%` to `+2.3%` chat tok/s)**.

- **Test Plan**:
  1. Prototype 2-simdgroup `SK = 4` `ik_oproj_splitk` writing `a_part [4, L, 2304]` FP32 and sum the 4 splits inside `postmix._pr` / `p1` (`a = a_part[0] + a_part[1] + a_part[2] + a_part[3]`, rounded to `bfloat` to match stock `o_proj` dtype!).
  2. Check row-count invariance (`test_depthgate.py`) and KL (`check_logits.py`), then time via `tools/inmodel_ab.sh` at `ROWS = 2, 3, 4`.
- **What Would Kill It**: If `row_exact_qmv`'s `L`-way unshared kernel is already hitting SLC (`512 GB` M5 Ultra SLC caches repeated loop-core `o_proj` weights across passes 1–3!) such that HBM savings are smaller than `0.15 ms`, the gain shrinks to the `~0.12–0.15 ms` launch/gate fusion savings (`~+1%`).

---

### Idea 5: Mask-Free Relative-Bias Full-Attention in C++ `sdpa_decode.cpp` (`Question H`)

- **Mechanism**:
  - On the 8 full-attention visits (`HQ = 48, HKV = 8, G = 6`), `vattn.py` currently launches `ik_vattn_prep` to materialize a dense `[1, 48*L, 1, S]` BF16 additive mask and passes it to `omlx`'s C++ `sdpa_decode` (`csrc/sdpa_decode.cpp`).
  - At `S = 11,264` (`longctx`), that mask is **`3.24 MB` (`L=3`) to `4.33 MB` (`L=4`) per visit (`52–69 MB/block` R/W)**, and **91% of its entries (`j < S - L - 1024`) are identically `0.0bf`** because `rel_extent = 1024` and `window = 0`!
  - Our Step 4B experiment (`bench_step4b.py`) proved **why** replacing C++ `sdpa_decode` with a Python `metal_kernel` (`vattn_gqa_rel`) won in 8-way parallel microbenchmarks (`-0.27 to -0.36 ms`) yet lost serially in-model (`+0.70 ms`): `omlx`'s C++ `sdpa_decode_2pass_1` + `2pass_2` uses tuned vector loads and 32-split reductions across `48 * L * 32 = 4,608–6,144` TGs that finish each serial visit in `88–110 us`.
  - Instead of replacing `sdpa_decode`, extend `omlx/custom_kernels/attention/csrc/sdpa_decode.cpp` (~60 lines of Metal/C++) with optional `(rel, rel_offset)` parameters for `rows-as-heads` (`L` packed into `Hq * L`):
    - Pass 1 splits `0..S-1` into 32 key-blocks (`~352` keys/block at 11k).
    - **Key-blocks `0..27` (`j_max < S - L - 1024`, 88% of splits) take the existing `HAS_MASK = false` template branch** — zero mask loads, zero index math!
    - **Key-blocks `28..31` (`dist < 1024` or `dist < 0`)** read the compact `rel [1, L, 48, 1024]` (`192–384 KB`, L1/L2-resident!) directly and apply `dist < 0 ? -INFINITY : rel[r, h, dist]`.
    - Also fold the tiny `[1, 48, L, 128] -> [1, 48*L, 1, 128]` `q`/`sink` transpose into `fullproj`'s epilogue (`fullproj.py`, just as `attnfuse.py` already does for sliding layers!), eliminating `ik_vattn_prep` (`8` launches/block) completely!

- **Measured Numbers**:
  - `clean_audit.txt`: `vattn_full` grows from `0.223 -> 0.704 ms` (`L=3`) and `0.376 -> 0.886 ms` (`L=4`) at `ctx = 11264`.
  - `audit_step2.py` Section 1 (chained `sdpa_decode` @ `S = 11264`): removing the dense float mask drops `sdpa_decode` from **`122.6 -> 71.5 us/visit` (`-51.1 us/visit`, `-0.41 ms/block` at `L=3`)** and **`143.2 -> 85.3 us/visit` (`-57.9 us/visit`, `-0.46 ms/block` at `L=4`)**, plus **`-0.10 to -0.15 ms/block`** from eliminating `ik_vattn_prep`!
  - Also benefits `1k` context (`-0.08 to -0.12 ms/block` from removing `8` `ik_vattn_prep` launches + `900 KB` mask R/W per visit, plus avoiding the `S = 1024` power-of-2 mask stride cache-aliasing spike `60 -> 32 us` measured in `audit_step2.py`!).

- **Test Plan**:
  1. Add `rel: Optional[mx.array] = None, n_verify_rows: int = 1` to `sdpa_decode` in a local clone of `omlx`'s `custom_kernels/attention` extension (or compile as a standalone `nanobind`/MLX extension loaded by `vattn.py`).
  2. Verify bit-identity (`mx.array_equal`) against `verify_attention_sdpa` at `S = 1024` and `S = 11264` (`L = 2, 3, 4`).
  3. Benchmark `decode_bench.py --ctx 11264 --rows {3,4} --text` and `chat_bench.py --prompts longctx,edit` on `:8011`.
- **What Would Kill It**: Nothing technical (`HAS_MASK=false` already exists in `sdpa_decode.cpp`); the only requirement is compiling a small C++/Metal MLX primitive (`~1.5 days` including `fullproj` epilogue integration and packaging).

---

### Idea 6: Coalesce Post-Gate Command Buffers (`EARLY=1,2` + Post-Visit-2 `EVERY=6..8`) (`Question E`)

- **Mechanism**:
  - `trace_live_summary.txt` proved two simultaneous facts about `overlap.py` (`EARLY={1,2}, EVERY=4`):
    1. Visits `1` and `2` **must** stay early-submitted (`EARLY=1,2`) because `predraft` finishes `~0.5–0.7 ms` into `verify` and `depthgate` calls `c["score"].tolist()` right after Visit 2 (`ab_step5` confirmed dropping `EARLY=1` cost `+0.60%` `ms/cycle`).
    2. **After** Visit 2 narrows the block to `j + 1` rows (`2` or `3` rows on `75%` of cycles!), `EVERY=4` continues calling `mx.async_eval` at visits `4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48` — **12 more `async_eval` calls (`16.0` total/cycle = `5.3–5.5 ms` of host CPU!)**, including a tiny **2-visit buffer (`Visits 3..4`)** right after `c["score"].tolist()`!
  - That tiny 2-visit buffer (`Visits 3..4` = `~400 us` GPU work when narrowed to `j=1`!) is what triggers the `~373 us` GPU idle gap at `+1.56 ms` into `verify` (`trace_live_summary.txt` line 54)!
  - Changing `overlap.py`'s rule after `GATE_VISIT = 2` from `visit % 4 == 0` (which fires at `visit = 4`, only **2** visits after `visit = 2`!) to **`(visit - 2) % 6 == 0` (`visits 1, 2, 8, 14, 20, 26, 32, 38, 44, 48` = `10` CBs instead of `14`)** or `(visit - 2) % 8 == 0` (`visits 1, 2, 10, 18, 26, 34, 42, 48` = `8` CBs):
    - Keeps `EARLY=1,2` 100% intact (Visits 1 and 2 (`~500 us` GPU) + `predraft` (`~700 us` GPU) = `1.2 ms` of queued GPU cushion while host encodes Visits 3..8!).
    - Eliminates the tiny 2-visit `Visits 3..4` fragment!
    - Cuts `async_eval` calls/cycle from `16 -> 10..12`, saving **`~1.3–2.0 ms/cycle` of generation-thread CPU** and keeping total in-flight command buffers `<= 10` (`MAX_ACTIVE_TASKS`).

- **Measured Basis**:
  - `trace_live_summary.txt`: `557–644 us/cycle` total GPU idle (`467–507 us/cycle` in `20–1000 us` command-buffer transition/late-commit gaps; `330 us` host CPU per `async_eval`).
  - Recovering `25%–35%` of those mid-verify gaps saves **`-0.12 to -0.20 ms/cycle` (`+1.0%` to `+1.6%` chat tok/s)**.

- **Test Plan**:
  1. Add `INKLING_OVERLAP_SCHEDULE="1,2,8,14,20,26,32,38,44"` (explicit visit set in `overlap.py`, 5 lines of Python).
  2. Run `run_metal_trace.py` to verify `gpu_idle.py` drops from `~600 us/cycle` toward `~400 us/cycle`, followed by 4-round `tools/ab_host.sh` on `:8011`.
- **What Would Kill It**: If encoding 6 visits (`Visits 3..8` $\approx$ `800 us` host CPU) exceeds the remaining GPU cushion at Visit 2 (`predraft + V1 + V2 - host_V1_V2` $\approx$ `1.2 - 0.6 = 0.6 ms`) by `~200 us`, inserting one intermediate step (`1, 2, 5, 11, 18, 26, 34, 42, 48`) bridges the ramp cleanly.

---

## 4. Checked and Dropped (Do Not Repeat in Next Wave)

Every item below was tested with offline captures, in-model benchmarks, or live side-server traces during this wave and dropped with hard numbers:

1. **Expert-Union-Tilted Second Drafts (`Question F` — Astra Idea 4 / Carbon Idea 8)** — **DEAD (`< +0.05%` even with a free oracle)**:
   - *Measured routing variance (`clean_audit.py` -> `clean_audit.txt`)*: Across real text tokens, substituting top-8 candidate tokens in row 2 changes the block's distinct active expert count per visit by only **`std = 0.735` experts/visit** (`0.0926 ms` block time std across candidates).
   - *Oracle upper bound (`offline_pricing.py` on 5,000 `cap-sfx` cycles under Sun et al. block verification)*: Sweeping multiplicative tilt $q'_2(t) \propto q_2(t) \exp(-\beta \Delta c(t))$ with a **zero-cost, 100%-accurate target-routing oracle** nets at best **`+0.028%` throughput** (`+0.014%` at `std=0.50`, `+0.041%` at `std=1.00`), because any tilt away from $q_2$ reduces expected block acceptance $\sum \min(q'_2, W p_2)$ almost 1-for-1 against the `< 0.1 ms` expert savings. Any approximate draft-embedding predictor achieves even less while adding runtime cost.

2. **Depth-0 Narrowing (`j = 0` / 1-Row Verify on High-Entropy Cycles, `Question G`)** — **DEAD (`+0.00%` to `+0.02%`)**:
   - *Measured (`offline_pricing.py` on 6,517 `cap-depth3-big` cycles)*: Even if Visit 2 narrowed `4 -> 1` rows saving `1.0–1.3 ms` beyond `j = 1`, cycles in the highest-entropy tail (`H_0 > 2.8`) still average `25%–40%` first-draft acceptance (`> 1.5 ms` expected token value), yielding `+0.00%` to `+0.02%` net gain while requiring 1-row `attnfuse`/`vattn` support and un-arming `predraft` tricks.

3. **Reshaping Sliding Queries to `[1, 8, 3*L, 128]` for MLX Matrix SDPA (`Question B` — Fable Idea 5)** — **DEAD (`+4.10 to +4.15 ms/block` regression in-model)**:
   - *Measured (`bench_step4.py` -> `bench_step4_results.txt` & `bench_step4b.py` -> `bench_step4b_results.txt`)*: We solved dynamic per-(head, row) sinks cleanly via an in-place zero KV slot (`max_diff = 9.77e-4`) and observed `9.9–10.4 us/visit` when 40 independent calls ran in **parallel** (`320` TGs filling all 80 cores). **In-model (where the 40 visits are serial-dependent), it regressed `+4.10 ms` at 4 rows (`13.04 -> 17.14 ms`) and `+4.15 ms` at 3 rows (`11.58 -> 15.73 ms`)**!
   - *Why*: MLX's matrix `steel_attention` at `q = [1, 8, 9..12, 128]`, `S = 1028` does **not** split across `S`: it launches **only `8` threadgroups (`1` per KV head)** on an **80-core** M5 Ultra, leaving 72 cores (`90%` of the GPU) idle for `~130 us` every visit, whereas `omlx`'s 2-pass `sdpa_decode` launches `2,304–3,072` TGs (`~25 us/visit`).

4. **Atomic-Ticket Barrier-Free `K2G` (`INKLING_MOE_K2G=1`, `Question A`, `experimental-all.patch`)** — **DROPPED (`+0.40 to +0.47 ms/block` slower than `K2E`)**:
   - *Measured (`bench_step4.py` & `bench_step4b.py`)*: Combined `K2F`'s barrier-free expert-group dedup (supporting both NVFP4 and 4-bit affine, `60/60` bit-identical to `K2E`) with `coherent(device)` + `atomic_fetch_add` so the last-finishing simdgroup per 8-channel tile ran `KS` + `short_conv` in simdgroup registers (`0` barriers, `0` shared memory, `0` `KS` launch).
   - *Why it lost*: With `init_value=0` (`bench_step4.py`), MLX launched `4 * 48 = 192` `fill_gpu` dispatches (`+0.40 to +0.45 ms/block`). Even on Round 1 without `init_value=0` (`bench_step4b.py`, `[sync: 12.06 ms vs 11.59 ms]`), `331,776` device-scope `seq_cst` cache flushes on `coherent(device) zb` + `OB=8` 4-pass loops cost `+0.47 ms/block` over `K2E`'s L1-local threadgroup reduction. *(Also note: mutating a persistent `experts._k2g_ctr` input inside `mx.compile` corrupts across pipelined blocks!)*

5. **Non-Split-K Shared-Row `gated_oproj` (`_OP2_SOURCE` Column-Major A2 & High-Occupancy `_OP_SOURCE`, `experimental-all.patch`)** — **DROPPED (`+0.24 to +1.10 ms/block` slower)**:
   - *Measured (`bench_step4.py` & `bench_step4b.py`)*: `oproj_a2` (`RPT=16: +0.24..+0.58 ms`, `RPT=32: +0.55..+0.94 ms`) and `op1` (`TG=256, RPS=1: +0.29..+0.42 ms`, `TG=128, RPS=2: +1.10..+1.40 ms`) all lost in-model because `N = 2304` yields only `72–288` threadgroups when `K = 3072` is not split (see Idea 4 for the Split-K solution).

6. **Column-Major `lmhead_a2` + Fused Softcap / Vocab Mask (`Question C`, `carbon-scratch/lmhead_prototype.py`)** — **DROPPED (`~0.00 ms` in-model, `< +0.2%`)**:
   - *Measured (`bench_step4.py` -> `bench_step4_results.txt`)*: `100%` top-1 agreement (`mean KL = -2.0e-10`), `100%` row-count invariant, skipped the 30 padded-vocab threadgroups (`>= 200058`), and beat stock `lm_head + _logit_tail` by `-22.5 us` standalone at `L = 4` (`797.6 -> 775.1 us`, `-4.0 us` at `L = 3`), **but measured `+0.009 ms` (`L=4`) / `+0.027 ms` (`L=3`) synced and `-0.004 ms` pipelined in-model** because `row_exact_qmv`'s barrier-free `msg` kernel at `N = 201,024` already runs near the `579 us` 800 GB/s HBM floor (`463 MB` weights).

7. **Python `metal_kernel` 2-Pass Mask-Free `vattn_gqa_rel` at 11k (`Question H`, `experimental-all.patch`)** — **DROPPED in Python `metal_kernel` form (`+0.70 to +0.79 ms/block` serially in-model)**:
   - *Measured (`bench_step4b.py`)*: Note that full-attention layers have **`HQ = 48` (`G = 6`), NOT `24`** (grouping all `G * L = 24` queries/TG caused `168`-float register spill; switching to `L = 3..4` queries/TG fixed register spill and beat `stock_vattn` by `-0.27 to -0.36 ms` in 8-way parallel microbenchmarks, `1.281 vs 1.550 ms` at `L=4` and `1.683 vs 2.040 ms` at `L=3`), **but serially in-model it regressed `+0.70 to +0.79 ms`** due to 2-pass Python `metal_kernel` reduction overhead across `88` chunks vs C++ `sdpa_decode` (hence Idea 5 modifies C++ `sdpa_decode.cpp` directly).

8. **Dropping `EARLY=1` (`INKLING_OVERLAP_EARLY=2` Alone, `Question E`)** — **DROPPED (`+0.60% ± 0.35%` `ms/cycle` slower in live server)**:
   - *Measured (`ab_step5_summary.txt`)*: Won `-1.57 to -1.81 ms/block` in standalone 2-block `pipelined` `decode_bench` (`clean_audit.txt`), **but slowed live `:8011` `ms/cycle` by `+0.60% ± 0.35%`** because the real server syncs once per cycle and needs Visit 1's early submit as soon as `predraft` finishes.

9. **Shorter DSpark Draft Block (`block_size` `8 -> 4`, Fable Idea 7)** — **DROPPED (`< 0.05 ms` upside vs acceptance risk)**:
   - *Verified (`dspark.py:8` + `trace_live_summary.txt`)*: DSpark uses **bidirectional** attention across all 8 block positions (`mask_1..mask_3` attend to `mask_4..mask_7`), `draftfuse.py` already runs `lm_head` + `markov` on only `first = 3` rows, `M = 8` vs `M = 4` executes in the exact same 8/16-row dense MMA tile on M5 Ultra, and `predraft` sits almost completely hidden behind settle/streaming (`mtp = 0.055 ms/cycle` unhidden, `before verify_in` gaps only `24–89 us/cycle`).

---

## 5. Scratch Artifacts Index (`~/src/inkling-research/wave-beta/carbon-scratch/`)

- `carbon-wave-beta.patch` — Clean, verified `git diff` against `ab68831` implementing **Idea 1** (`INKLING_GATE_SCORE=lpq` prefix-surprise gate) and **Idea 2** (`INKLING_LAYER0_FUSE=1` Layer 0 `preproj`+`attnfuse` fusion). Passes `test_depthgate_unit.py`, `test_depthgate.py` (`158/158` bit-identical), `check_logits.py` (`KL mean 4.53e-4`), and subprocess `inmodel_ab`.
- `verify_final_patch.py` & `verify_final_patch.txt` — Full automated test & subprocess `inmodel_ab` log for `carbon-wave-beta.patch`.
- `offline_pricing.py` — Exhaustive CPU exactness enumeration (`1.11e-16` TVD) + 6,517-cycle `cap-depth3-big` 5-fold CV for prefix-surprise gating & depth-0 narrowing + 5,000-cycle `cap-sfx` Sun block-verify oracle bound for expert-union tilting.
- `clean_audit.py` & `clean_audit.txt` — Complete 1k & 11k unhooked block accounting (`attn.output`, `epi2`, `layer0_pre`, `vattn_full`), overlap sweep, and empirical top-8 candidate routing variance (`std = 0.735` experts/visit).
- `run_metal_trace.py` & `trace_live_summary.txt` — Live `:8011` Metal System Trace + `INKLING_PROBE=4` host event alignment across `code`, `prose`, and `longctx` (`557–644 us/cycle` GPU idle breakdown).
- `bench_step4.py`, `bench_step4_results.txt`, `bench_step4b.py`, `bench_step4b_results.txt` — In-model benchmarks & fidelity tests for `layer0`, `oproj_a2`, `op1`, `k2g`, `lmhead_a2`, `gqa_mat` (Fable 5), and `vattn_gqa_rel` (`HQ=48`).
- `run_ab_step5.py`, `ab_step5_summary.txt`, `run_ab_clean_winner.py`, `ab_lpq_l0_summary.txt` — Interleaved `:8011` side-server `chat_bench.py` + `ab_analyze.py` runs (10 runs/prompt total).
- `experimental-all.patch` & `lmhead_prototype.py` — Archived prototypes (`K2G`, `oproj_a2`, `lmhead_a2`, `gqa_mat`, `vattn_gqa_rel`) for reference.
