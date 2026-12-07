# Single-Stream LLM Decoding Research: Inkling 2 Mini on Apple M5 Ultra

**Date:** 2026-11-27  
**Target system:** Mac Studio M5 Ultra (512 GB unified memory, 80 GPU cores, 947 GB/s measured sustained read bandwidth, 64–96 MB SLC at ~1.5 TB/s), oMLX 0.8.3, MLX 0.32.4  
**Target model:** `mlx-community/Inkling-2-Mini-oQ4e-mtp` (looped MoE: 24 physical layers run as 48 visits = 6 prelude + 12 core × 3 passes + 6 tail; 128 experts, top-8, NVFP4 layers 0–19 / affine-4 g64 layers 20–23; 40 sliding-window + 8 full-attention visits; 8-bit attention projections & 0.49 GB LM head; vocab 201,024)  
**Drafter:** Intuit DSpark (`intuit-Inkling-2-Mini-dspark/mtp.safetensors`, 3 layers, `block_size=8`, `sliding_window_size=1024`, `local_layer_ids=[0, 2]`, RNN Markov head rank 256; quantized via `head4,fold8,layers4`)  
**Constraint:** Lossless (bit-identical, distribution-exact, or within stock model numeric noise KL ~1e-3), training-free, generalizable where possible.

---

## 1. Baseline & Bottleneck Accounting

### Current Production State (MTP fixed depth 2, 3-row verify, temp 1.0, top-p 0.95)
- **Throughput:** ~158 tok/s mean (code 176, prose 163, explain 157, 11k context 137; edit task ~188 tok/s at 4096 tokens with `INKLING_COPY_K=7` + `moe_dd`). Stock oMLX at the same MTP setting is 81.8 tok/s (~1.93× speedup already banked).
- **Cycle time:** ~13.23 ms sync-to-sync (GPU-bound; GPU at `Maximum` performance state 99% of steady decode; generation thread pinned to Super cores; ~300 us of cycle-head host slack):
  - 3-row verify forward: ~11.0 ms GPU (~12.5 ms synced standalone)
  - DSpark `predraft`: ~1.06 ms GPU (on critical path: draft layers ~0.55 ms, `head4` 0.275 ms, `fold8` × 2 + sampling ~0.23 ms)
  - Exact acceptance kernels (`accept.py`, Sun et al. block verification): ~0.17 ms GPU
  - Host verify graph build: ~7.7 ms thread CPU (overlapped via `overlap.py` + `MLX_MAX_MB_PER_BUFFER=4000`, `MLX_MAX_OPS_PER_BUFFER=1000`, `INKLING_OVERLAP_EARLY=1,2`)
- **Tokens per cycle:** code 2.19, prose 1.96, explain 1.95, 11k context 1.90, edit 2.31 (`p(d1)` ≈ 0.71 code, 0.62 prose/explain, 0.58 11k; `p(d2|d1)` ≈ 0.68 code, 0.54–0.55 prose/explain, 0.53 11k).
- **Amortized value of one accepted token:** `13.23 ms / 2.00 tok ≈ 6.6 ms/tok` (so every **+0.10 tok/cycle** at fixed cycle time is **+5.0%**, and every **-0.13 ms/cycle** at fixed acceptance is **+1.0%**).

### Verify-Block Cost by Width (`decode_bench.py --rows N --text`, live wide path + `moe_dd`)
| Verify rows ($k+1$) | Drafts ($k$) | Verify block (ms) | Marginal row cost (ms) | Break-even marginal $\Delta$tok (at 6.6 ms/tok) |
|---:|---:|---:|---:|---:|
| 2 | 1 | 10.85 | — | — |
| **3 (live)** | **2** | **12.50** | **+1.65** (row 3 vs 2) | **0.25** (to justify keeping $d_2$) |
| 4 | 3 | 14.56 | +2.06 (row 4 vs 3) | 0.31 (+draft cost → ~0.33) |
| 5 | 4 | 18.00 | +3.44 (row 5 vs 4) | 0.52 |
| 8 | 7 | 22.33 | +1.44/row avg | copy cycles only |
| 16 | 15 | 39.04 | +2.09/row avg | verbatim copy runs only |

### Per-Kernel In-Chain Cost (3-row verify, 48 visits)
| Kernel | us/call | Calls | ms/block | Bandwidth floor | Gap (ms/block) |
|---|---:|---:|---:|---:|---:|
| Experts K1 (`w13` + SwiGLU) | 54 | 48 | 2.59 | ~47 us (2.26 ms) | 0.33 |
| Experts K2E (`w2` + sum + conv) | ~39 | 48 | 1.87 | ~23 us (1.10 ms) | **0.77** |
| Sliding `in_proj` (kernel A, 8-bit) | 27 | 39 | 1.05 | ~22 us (0.86 ms) | 0.19 |
| SDPA (MLX 2-pass, rows-as-heads) | 24 (84 at 11k full) | 48 (40+8) | 1.15 (1.63 at 11k) | ~4.4 us (47.5 us at 11k) | **0.94** |
| Full-attn input stage (`fullproj` A / B) | 24 / 13 | 8 | 0.30 | — | — |
| Routing (`PR`) / loop `P1` | 13.5 / 12.6 | 48 / 24 | 0.95 | — | — |
| `gate + o_proj` | 12 | 48 | 0.58 | ~8 us (0.38 ms) | 0.20 |
| `loopmix` (`down` + `up`) | ~12.6 | 48 | 0.60 | — | — |
| `attnres` / kernel `B'` | ~5 / ~8 | 47 / 39 | 0.55 | — | — |
| LM head (8-bit, 0.49 GB) | 537 | 1 | 0.54 | 517 us (96% BW) | 0.02 |
| **Per dependent launch floor** | **~2–3** | **~550 links** | **~1.2–1.6** | — | — |

### Where Headroom Actually Lives
1. **Acceptance & per-cycle verify allocation** (`T = 1.90–2.31` tok/cycle): biggest unconstrained lever, especially on `11k context` (where DSpark's 1024-token window makes it blind to the prompt) and bimodal confidence cycles.
2. **Drafter critical path** (`1.06 ms` = 8.0% of cycle): dominated by full-201k vocab `head4 + fold8` (`~0.48 ms`) and 8-row scalar `DraftMLP` (`~0.36 ms`, running at ~500 GB/s).
3. **SDPA** (`1.15 ms` at 1k, `1.63 ms` at 11k): 9 queries per KV head re-read K/V independently in stock MLX SDPA, while oMLX already ships a compiled GQA+row-sharing decode kernel (`omlx_sdpa_decode`) that is unused on Inkling 2.
4. **K2E expert gap** (`0.77 ms` over bandwidth floor): `~610 GB/s` vs `K1`'s `~825 GB/s`, with separate `s8` streams and a 144-word half-warp tail (`4.5 × 32`).
5. **Dependent launch/barrier overhead** (`~2–3 us × ~550 links`) and **pass-invariant loop work** (`bank` fixed across all 12 core layers of Passes 1 and 2).

---

## 2. Candidate Ideas (Ranked)

---

### Idea 1: Per-Cycle Confidence-Scheduled Verify Width ($k \in \{1, 2, 3, 4\}$)

1. **Mechanism & citations**
   - Grounded in **DSpark** (*Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation*, Cheng et al., Jul 2026, `arXiv:2607.05147`—the exact drafter family already running here), **SVIP** (*Self-Verification Length Policy*, Zhang et al., EMNLP 2025, `arXiv:2502.07855`), **AdaEDL** (*Adaptive Entropy-based Draft Length*, Agrawal et al., 2024, `arXiv:2408.08111`), and **SpecDec++** (Huang et al., 2024, `arXiv:2405.19715`).
   - DSpark's 3-layer backbone *already* computes hidden states for all 8 block positions (`anchor + 7 masks`) on every cycle. Instead of always verifying $k=2$ drafts (3 rows), compute a per-position survival estimate $\hat{s}_j = \hat{P}(\text{accept } d_j \mid q_j(d_j), H(q_j))$ using a lightweight online-calibrated lookup/isotonic curve (zero training, updated from observed acceptance ratios), and choose $k \in \{1, 2, 3, 4\}$ **for this specific cycle** by adding draft $j$ iff:
     $$\prod_{i=1}^{j} \hat{s}_i \;\ge\; \frac{\Delta t_{\text{verify}}(j+1) + \Delta t_{\text{draft}}(j)}{t_{\text{cycle}} / E[\text{tok}]}$$
   - **Files touched:**
     - `draftfuse.py` (emit per-position confidence features `q_j(d_j)`, top-1 mass, entropy `H(q_j)` alongside sampled tokens; evaluate up to $k_{\max}=4$ Markov steps conditionally or unconditionally when paired with Idea 2).
     - `replaycap.py` (extend `KMAX` from 2 to 4 for offline calibration/pricing).
     - New module `schedk.py` hooking `_clip_block_drafts` / `_run_verify_cycle_chain` in `omlx/patches/mlx_lm_mtp/batch_generator.py`.

2. **Why it is new relative to "already tried"**
   - oMLX's adaptive depth (`_DepthController`, `batch_generator.py:2674`) is a slow **request-level EMA** of past cycle acceptance rates and wall times—it effectively picks one static depth for an entire prompt and has no visibility into the *current* draft block's confidence.
   - Fixed depth 3 failed because the *unconditional* mean $P(d_1, d_2, d_3)$ is `0.14` (prose) to `0.28` (code), below the `0.31` break-even. Per-cycle conditioning exploits the strong variance across tokens: *shrinking* uncertain cycles down to $k=1$ (2 rows, `10.85 ms`, saving `1.65 ms`) AND *expanding* confident boilerplate/syntax cycles to $k=3..4$ (4–5 rows).

3. **Expected gain & arithmetic**
   - From measured row costs (`10.85 / 12.50 / 14.56 / 18.00 ms`) and baseline `6.6 ms/tok`:
     - **Shrink $k=2 \to 1$**: saves `1.65 ms` verify time → wins whenever $\hat{s}_1 \hat{s}_2 < 1.65 / 6.6 = 0.25$.
     - **Expand $k=2 \to 3$**: costs `+2.06 ms` verify (+`~0.12 ms` extra head/Markov, or `+0.02 ms` with Idea 2) → wins whenever $\hat{s}_1 \hat{s}_2 \hat{s}_3 \ge 0.33$.
     - **Expand $k=3 \to 4$**: costs `+3.44 ms` verify → wins on high-confidence runs whenever $\prod_{i\le 4} \hat{s}_i \ge 0.52$.
   - Illustrative bimodal mix (representative of real LLM token entropy):
     - ~30–35% uncertain content-word cycles with $E[a_2 \mid q] \approx 0.10$: shrinking to $k=1$ saves `0.35 × (1.65 - 0.10 × 6.6) = 0.35 ms/cycle` (`+2.6%`).
     - ~20–30% confident syntax/phrase/code cycles with $E[a_3 \mid q] \approx 0.70$: expanding to $k=3$ adds `0.25 × (0.70 - 0.33) = +0.09` net tok/cycle (`+4.5%` code, `+2–3%` prose).
     - ~5–10% near-certain runs expanding to $k=4$ adds another `+0.5–1.5%` on code/edit.
   - **What has to be true:** DSpark's `q_j(d_j)` and `H(q_j)` must cleanly separate low-acceptance (<0.25) and high-acceptance (>0.35) tokens on Inkling 2 Mini.
   - **What would kill it (main risk — be skeptical):**
     1. **Cycle-head host sync on `k`:** Currently `predraft` runs asynchronously on GPU (`1.06 ms`) while the host runs rollback (`0.27 ms`) + scheduler (`0.33 ms`) = `0.60 ms`, leaving `~0.46 ms` before `predraft` finishes and `~0.30 ms` of slack before the GPU runs dry. To build a variable-width verify graph (`2..5` rows), the host must read `k` (1 int) from `predraft` before emitting visits `1..4`. If waiting for `predraft` to finish exposes `0.25–0.45 ms` (host build of visit 1 + possible `0.19 ms` GPU restart if queue drains), that eats **`2–4%`**. *Mitigation:* Pair with Idea 2 (FR-Spec cuts `predraft` head+Markov from `0.48 ms → ~0.10 ms`, shrinking total `predraft` to `~0.68 ms`, nearly matching the `0.60 ms` post-sync host window!) and/or run `predraft` up to position 4 in one pass and read `k` via a fast tiny sync right before verify visit 1.
     2. Poor calibration of DSpark's `q_j` vs target `p_j` (i.e., overconfident misses).
   - **Net expected gain (after conservative sync & Markov overhead):** **+2.5% to +6.0%** (higher on code/edit, lower on prose).

4. **Exactness**
   - **Distribution-exact.** Only changes how many drafts $k$ are passed to the verifier; `accept.py` reads the exact `SparseDraftQ` sampled by DSpark and preserves the exact target distribution (including block verification).

5. **Cheapest decisive test ($\le 0.5$ day)**
   - **Step 1 (15 min, zero GPU runs):** Use existing E9 `replaycap.py` captures (`cap_*.npz`), which **already store `pq0, pq1, r0, r1`** (`replaycap.py:135`). Fit a binned/isotonic predictor of $E[\min(1, r_0) \cdot \min(1, r_1) \mid pq_0, pq_1]$ with leave-one-request-out CV and simulate $k \in \{1, 2\}$ against fixed $k=2$ (`10.85` vs `12.50 ms`).
   - **Step 2 (2–3 hours):** Run one side-server (`:8011`) replay capture at `KMAX=4` (recording `pq0..3`, `H0..3`, `r0..3`) across all 5 prompts. Simulate the optimal threshold policy over $k \in \{1, 2, 3, 4\}$ using exact measured row costs + a conservative `0.30 ms` per-cycle sync penalty.
   - **Go / stop:** **Go** if cross-validated simulated gain (net of `0.30 ms` sync penalty) is **$\ge +2.5\%$** mean across prompts; **stop** if **$< +1.0\%$**.

6. **Engineering effort & generality**
   - **Effort:** Medium (2–3 days: online calibration table, variable-length `predraft` / `accept.py` $k \in \{1..4\}$, `INKLING_PROBE=4` Metal trace check of the `k`-read timing).
   - **Generality:** High—transfers directly to any DFlash/DSpark/MTP/EAGLE drafter on any MoE model where verify cost increases steeply with row count.

7. **Measurement needed from user first**
   - Path to the existing E9 `replaycap.py` `cap_*.npz` directory (if retained) for the instant 15-minute $k \in \{1, 2\}$ check; otherwise one `KMAX=4` side-server capture.

---

### Idea 2: Context-Augmented Vocabulary Shortlist for the DSpark Drafter (`FR-Spec` + Dynamic Prompt Union)

1. **Mechanism & citations**
   - Grounded in **FR-Spec** (*Frequency-Ranked Speculative Sampling*, Zhao et al., ACL 2025, `arXiv:2502.14856`, `thunlp/FR-Spec`), **VocabTrim** (2025), and **SpecVocab** (2025/2026).
   - Large-vocabulary models spend a disproportionate fraction of draft time projecting into all $V$ tokens (`V = 201,024` here). Restrict the **drafter's** `head4` LM head (`[V, 2304]`) and `fold8` Markov matrix (`[V, 256]`) to a static frequency-ranked shortlist $S_{\text{freq}}$ of $V_{\text{draft}} = 32{,}768$ (or $49{,}152$) tokens, **augmented per request** with the small set $S_{\text{prompt}} \setminus S_{\text{freq}}$ of unique OOV token IDs appearing in the prompt (~500–2,000 rows, gathered once at prefill so prompt identifiers/names/code tokens are never missed).
   - Map top-32 shortlist indices back to true vocabulary IDs via a 1D lookup table when constructing `SparseDraftQ._ids` inside `draftfuse._sample`.
   - **Files touched:**
     - `draftq.py` (pre-slice `w4, s4, b4` and `_fold_q` to $S_{\text{freq}}$ at load time; keep full table for rare prompt-token gather).
     - `draftfuse.py` (run `head4`/`fold8` on $S_{\text{freq}}$ + tiny prompt-extra slice, run `K_a`/`K_b` over $V_{\text{active}} \approx 34\text{k}$, remap `ids` to full vocab).

2. **Why it is new relative to "already tried"**
   - `draftq.py` quantized all 201,024 rows (`head4` = 245 MB, `fold8` = 54 MB read twice per cycle), and `draftfuse.py` only capped *sampled* candidates at top-32 *after* computing all 201,024 logits. Pre-matmul draft vocabulary shortlisting (`FR-Spec`) + dynamic prompt-token union has never been tried.

3. **Expected gain & arithmetic**
   - Current draft vocabulary overhead per cycle (on critical path):
     - `head4` (2 rows × 245 MB): `~0.275 ms`
     - `fold8` (2 sequential steps × 54 MB = 108 MB): `~0.14 ms`
     - `K_a` top-k + `logsumexp` over 201k × 2 steps: `~0.06 ms`
     - **Total:** `~0.48 ms` (`3.6%` of `13.23 ms` cycle).
   - With $V_{\text{draft}} = 32{,}768$ (+ ~2k prompt extras = `34.8k`, `17.3%` of `201k`):
     - `head4` shrinks from `245 MB → 42 MB`; `fold8` shrinks from `54 MB → 9.4 MB`.
     - **Crucial M5 Ultra SLC effect:** `42 + 9.4 = 51.4 MB` fits **inside the M5 Ultra's 64–96 MB SLC** (measured hot at `~1.5 TB/s`, `NOTES.md:693`), so `fold8` step 2 and back-to-back cycles hit SLC instead of DRAM!
     - Projected draft tail cost: `0.48 ms → ~0.09–0.12 ms`, saving **`0.36–0.39 ms/cycle` (`+2.8% to +3.0%` cycle speed)**.
   - Acceptance tradeoff:
     - In FR-Spec on Llama-3 (128k) and Qwen-2 (152k), 32k covers `96–98.5%` *without* prompt union; adding prompt unique tokens typically pushes coverage to **`98.5–99.5%`**.
     - A `1.0%` OOV rate costs at most `~0.01 × 0.62 × (1 + 0.55) / 2.0 ≈ -0.48%` tokens/cycle.
     - **Net expected gain:** **`+1.8% to +2.8%`** standalone.
   - **Compound synergy with Idea 1:** Shrinks marginal cost of evaluating extra Markov+head steps (`d3, d4`) from `~0.12 ms` to `~0.02 ms` and cuts total `predraft` from `1.06 ms → ~0.68 ms` (nearly eliminating the Idea-1 `k`-sync bubble!).
   - **What has to be true:** Coverage of 32k–48k frequency-ranked tokens + prompt union $\ge 98.5\%$, and MLX's 4-bit/8-bit `quantized_matmul` scales down cleanly at $N \approx 32\text{k}$.
   - **What would kill it:** High OOV rate (>4% even at 48k + prompt union on Inkling 2's reasoning/code outputs), or unexpectedly poor small-$N$ kernel dispatch scaling in MLX.

4. **Exactness**
   - **Distribution-exact.** Target model still computes full 201,024-token logits; OOV tokens simply have $q(v)=0$, causing clean rejection and exact draw from the residual $\max(p-q, 0)$.

5. **Cheapest decisive test ($\le 0.5$ day)**
   - Build a frequency-ranked token list (e.g., BPE merge-ID prefix—in BPE tokenizers, lower merge IDs are roughly frequency-ordered—or counts from a small public English+code text sample, **not** benchmark prompts) and measure coverage (with and without prompt-token union) on saved `INKLING_COPY_DUMP` sequences for $V_{\text{draft}} \in \{16\text{k}, 32\text{k}, 48\text{k}, 64\text{k}\}$.
   - Benchmark sliced `head4` (`[32768, 2304]`) + `fold8` (`[32768, 256]`) in `draft_bench.py` to measure real GPU ms saved.
   - **Go / stop:** **Go** if `saved_ms / 13.23 - 0.5 × oov_rate >= +1.5%`; **stop** if `< +0.8%`.

6. **Engineering effort & generality**
   - **Effort:** Low–Medium (1–2 days). Pre-slice static shortlist at bind time; for the ~0.5–2k prompt-only tokens, gather rows once at prefill into a tiny auxiliary `[P_extra, 2304]` / `[P_extra, 256]` matmul (`< 5 us`) and concatenate logits before `K_a`.
   - **Generality:** Very high—training-free, applies to every large-vocab LLM (Qwen, Gemma, DeepSeek, Inkling).

7. **Measurement needed from user first**
   - Token ID coverage of BPE-prefix / frequency shortlist on `chat_bench.py` dumps (5 min offline).

---

### Idea 3: Wire Up oMLX's Pre-Compiled Native `omlx_sdpa_decode` (`ml-explore/mlx#4294`) for Verify Attention

1. **Mechanism & citations**
   - oMLX 0.8.3 *already bundles and compiles* a native C++/Metal decode attention kernel in `omlx/custom_kernels/attention/csrc/sdpa_decode.cpp` (`omlx_attention_kernels.metallib`, exposed as `omlx.custom_kernels.attention.fast.sdpa_decode`, ported from `ml-explore/mlx#4294`—tiled online softmax, vectorized KV loads, FP32 partials, and `'d'`-class Ultra adaptive 2-pass block scaling). Currently it is called **only** by `qwen4_exp/qsa_fast.py`, never by Inkling 2 (`vattn.py` / `attnfuse.py` call stock `mx.fast.scaled_dot_product_attention`).
   - Verified ABI compatibility directly in `sdpa_decode.cpp:195-305, 414-456`:
     - Under `vattn.py`'s rows-as-heads layout: `q = [1, 72, 1, 128]`, `k, v = [1, 8, S, 128]`, `mask = [1, 72, 1, S]` (BF16 additive mask), `sinks = (72,)` (per-`(head, row)`).
     - `gqa_factor = 72 / 8 = 9`, `qL = 1`, `qL * gqa_factor = 9 <= 32` → **`sdpa_decode_supported` returns `True`** (works all the way up to `L = 10` verify rows since `3 × 10 = 30 <= 32`; falls back cleanly for `L > 10`).
     - In `sdpa_decode_2pass`, `group_dims = (32, 9, 1)` = **9 simdgroups (288 threads) in ONE threadgroup per `(KV head, block)`**, so all 9 queries (`3 GQA heads × 3 verify rows`) **share one vectorized K/V read** instead of re-reading K/V 9× as stock MLX SDPA does!
     - On `'d'`-class Ultra GPUs (`devc == 'd'`, `sdpa_decode.cpp:214-220`), `blocks` scales **per call** with sequence length $N$ (`32` blocks at `S=1024` sliding, `64–256` at `4k–32k` full attention), directly solving MLX's global eval-time `MLX_SDPA_BLOCKS` limitation (`NOTES.md:687`).
   - **Files touched:** `vattn.py` (line 249) and `attnfuse.py` (3-line swap with independent toggles for sliding vs full visits).

2. **Why it is new relative to "already tried"**
   - `vattn2.py` and `gqattn.py` were custom `mx.fast.metal_kernel` prototypes with unvectorized/different merge designs that lost at `S≈1030` (and `gqattn.py` was never tested at 11k, `HANDOFF.md:204-206`). `omlx_sdpa_decode` is a native compiled C++/Metal extension already on disk that has never been tested on Inkling 2.

3. **Expected gain & arithmetic**
   - Current SDPA in-chain cost: `24 us × 48 = 1.15 ms` at 1k (`5.5×` over the `4.4 us` K/V floor); at 11k, the 8 full-attention visits cost `84 us × 8 = 0.67 ms` (true K/V read at 11k is `2 × 8 × 11000 × 128 × 2 B = 45 MB` → `47.5 us` BW floor vs `84 us` actual because of 9× K/V re-reading).
   - **11k full attention (8 visits):** Eliminating 9× K/V re-reads + `64–128` adaptive blocks should drop `84 → ~50–55 us` (`-0.25 ms`, **`+1.8%` at 11k**, growing to **`+4–8%` at 32k+**).
   - **Sliding visits (40 visits, `S=1024`):** If vectorized loads + K/V sharing trim `24 → 16–19 us`, that saves another `0.20–0.32 ms` (**`+1.5% to +2.5%` across all prompts**).
   - **What has to be true:** `omlx_sdpa_decode`'s `float_mask=true` path must not lose its K/V-sharing advantage to reading the `[1, 72, 1, S]` BF16 additive mask.
   - **What would kill it:** On `S=1024`, `blocks=32 × 8 KV heads = 256` TGs (~3.2/core on M5 Ultra) plus a 1024-thread pass-2 merge launch could tie or trail stock MLX SDPA on sliding visits while still winning on 11k full-attention visits (hence test `full`-only vs `both` separately!).
   - **Expected gain:** **+1.5% to +3.0%** mean (**+2.5% to +4.5%** at 11k context).

4. **Exactness**
   - **Within numeric noise** (FP32 partials, exact same math contract as stock MLX SDPA; verify with `test_vattn.py` and `check_logits.py`).

5. **Cheapest decisive test ($\le 1$ hour)**
   - Swap `mx.fast.scaled_dot_product_attention` → `omlx.custom_kernels.attention.fast.sdpa_decode` behind an env var (`off|full|both`) in `vattn.py` and `attnfuse.py`.
   - Run `test_vattn.py`, `decode_bench.py --rows 3 --text` at `ctx=1024` and `ctx=11000`, and `chaincost.py --targets sdpa`.
   - **Go / stop:** **Go** if `full` saves $\ge 0.20\text{ ms}$ at 11k or `both` saves $\ge 0.15\text{ ms}$ at 1k with KL $\le 1.3\times 10^{-3}$; **stop** if flat/slower on both.

6. **Engineering effort & generality**
   - **Effort:** Trivial (< 0.25 day).
   - **Generality:** Very high—applies to every GQA verify model in oMLX.

7. **Measurement needed from user first**
   - None—ready to run immediately.

---

### Idea 4: Entropy-Gated Suffix-Tree Distribution Fusion (`q_mix`, Zero Extra Rows) + Uncapping DSpark Layer 1's 1024-Token Window

1. **Mechanism & citations**
   - Local code inspection exposed a major structural blind spot in DSpark: in `config.json` (`local_layer_ids: [0, 2]`, `sliding_window_size: 1024`, `rope_theta: 1e6`, `max_position_embeddings: 1048576`) and `dspark.py:11-12` / `drafter.py:201-203`, **all 3 DSpark layers—including full-attention Layer 1—are truncated to `ring_slots = 1023`**. Consequently, DSpark is completely blind to any entity, variable, filename, or quote earlier than 1023 tokens ago—explaining why `11k context` is the slowest prompt (`137 tok/s`, `p(d1)=0.58`) and got `+0.0 tok/s` from the Intuit drafter while prose gained `+7%` (`NOTES.md:831-836`).
   - Two complementary training-free fixes:
     - **(4a) Entropy-gated suffix-tree soft mixture (`q_mix`)**: Drawing on **SuffixDecoding** (Oliaro et al., NeurIPS 2025 Spotlight, `arXiv:2411.04975`; vLLM / Arctic Inference), **REST** (He et al., NAACL 2024), **SuffixSpec** (2026), and **Multi-Drafter Mixture/Ensemble Speculation** (`MetaSD` / `MFD`, 2025–2026), index the *entire* prompt + generation history (and optionally cross-turn session history) in a lightweight CPU suffix tree / frequency-counting n-gram map. For matches of length $L \in [2, 11]$, construct an empirical continuation distribution $q_{\text{suf}}$ over the top 1–4 observed continuations and **soft-mix** it into DSpark's top-32 sparse distribution:
       $$q_{\text{mix}} = (1 - \alpha(L, H))\, q_{\text{DSpark}} + \alpha(L, H)\, q_{\text{suf}}$$
       where $\alpha$ increases with match length $L$, match count, and DSpark's entropy $H(q_{\text{DSpark}})$ (so confident DSpark predictions stay untouched while uncertain entity/identifier recalls are rescued)—**still verifying the exact same 3 rows (zero extra verify cost!)**.
     - **(4b) Uncap DSpark Layer 1's full-attention ring**: Allow Layer 1 (`layer_index == 1`, not in `local_layer_ids`) to retain a wider context ring (e.g., `4k–16k` tokens) while Layers 0 and 2 stay masked to `1023`.
   - **Files touched:** `copyk.py`, `draftfuse.py`, `omlx/speculative/dflash/drafter.py` (hooked for Layer-1 ring size).

2. **Why it is new relative to "already tried"**
   - `E8` (`INKLING_COPY_TIERS`) tested *binary replacement* with a *one-hot* copy ($q(c)=1$) at $L \ge 6$ that *added a 4th verify row* (`+2.06 ms`) and discarded DSpark's 31 other candidates (losing whenever temperature 1.0 spreads mass or the copy misses by 1 token). Soft probability fusion (`q_mix`) inside 3 rows, entropy-gated by DSpark's uncertainty, empirical frequency distributions from a suffix tree, and uncapping DSpark Layer 1 beyond 1023 tokens are all untried.

3. **Expected gain & arithmetic**
   - **4a (`q_mix`):** `0 ms` extra verify time. On `11k context` (`p(d1) = 0.58`), rescuing 10–15% of misses on prompt-grounded entities/phrases (`+0.04 to +0.07` on $p(d_1)$) adds `~0.06–0.11` tok/cycle on `T=1.90` = **`+3% to +6%` on `11k`**, **`+1.5% to +3%` on code/edit**, **`+0.5% to +1%` on prose** (~**`+1.5% to +3.0%` mean**).
   - **What would kill 4a:**
     1. **`predraft` timing:** `predraft` samples `d1, d2` on GPU before the host knows `anchor`. Updating `d1` post-sync with `q_suf(anchor)` leaves `d2` conditioned on the old `d1` unless you re-run the single `~0.07 ms` Markov step 2 (or `< 0.02 ms` with Idea 2!) **only** on the ~15–25% of cycles where a high-entropy suffix hit actually fires (amortized `< 0.02 ms`).
     2. If DSpark already puts near-optimal probability on short-match continuations on `code`/`prose`.
   - **4b (Layer 1 uncapped):** At 11k context, one extra full-attention draft layer reads `45 MB` of KV (`~50 us`, `-0.4%` cycle cost), so it pays off if `p(d1)` on 11k rises by just `+0.008` (`+0.4%`). **What would kill 4b:** if the Intuit DSpark checkpoint was trained strictly at context $\le 1024$ so RoPE positions $> 1024$ hurt Layer 1's attention quality.

4. **Exactness**
   - **Distribution-exact.** `accept.py` verifies against the exact `q_mix` (or uncapped-Layer-1 `q`) actually sampled from.

5. **Cheapest decisive test ($\le 0.5$ day)**
   - **For 4a:** Extend `replaycap.py` to save per-cycle `(top32_ids, top32_q, p_at_top32, p_at_suffix_candidates)` alongside token history (`INKLING_COPY_DUMP`) for 1 run per prompt; offline-compute exact $\Delta \sum_v \min(p(v), q_{\text{mix}}(v))$ across $\alpha(L, H)$ grids. **Go** if $\Delta T / T \ge +1.5\%$ mean or $\ge +3\%$ on `11k`; **stop** if $< +0.8\%$.
   - **For 4b:** 15-line patch overriding Layer-1 `ring_slots` to `16384` (keeping Layers 0/2 at `1023`), run `chat_bench.py --prompts longctx` on `:8011` and inspect the `MTP` log's `p(d1), p(d2|d1)` and cycle time. **Go** if `11k` `p(d1)` rises by $\ge +0.02$ (`0.58 → 0.60+`); **stop** if flat or worse.

6. **Engineering effort & generality**
   - **Effort:** Medium (2–3 days) for 4a (fast C/Cython suffix tree + conditional Markov-2 refresh on high-entropy hits); Low (0.5 day) for 4b.
   - **Generality:** Very high—helps every long-context, RAG, code, and multi-turn agentic workload across all models.

7. **Measurement needed from user first**
   - One `replaycap` capture saving top-32 `(ids, q)` + prompt token history.

---

### Idea 5: Load-Time Co-Located, Cache-Line-Tiled NVFP4 Weight+Scale Repacking for Experts (`K2E` / `K1`)

1. **Mechanism & citations**
   - Grounded in **Marlin** (Frantar et al., 2024), **llama.cpp interleaved block-quant structs (`Q4_K`/`IQ4_NL`)**, **BaseRT** (2026), and oMLX's own `qwen35_packed_linear` layout (`nax_skinny_qmm.py:13-14`).
   - Direct inspection of `moe.py:535-580` explains why `K2E` sits at **`39 us/call` vs a `23 us` bandwidth floor** (`0.77 ms` gap across 48 visits, `~610 GB/s` vs `K1`'s `~825 GB/s`):
     1. In NVFP4 (`layers 0–19` = 42 of 48 visits), weights `w` (`340 MB`) and 1-byte E4M3 scales `s8` (`42.5 MB`) live in **separate strided tensors**, doubling address streams and issuing poorly coalesced 1-byte reads on `s8`.
     2. `I/8 = 144` words (`576 B/row`) is **not** 128B cache-line aligned and takes `4.5` 32-lane loop iterations, leaving **lanes 16–31 idle on 20% of the inner loop (`v = 128..143`)**.
     3. `FP4_FAST` is off (`0`), so each `uint32` word issues 8 threadgroup `lut2` reads (16 per lane per step in `K2E`), and `768` threads per TG yield only `288` TGs across 80 GPU cores (`3.6 TGs/core`) with 94% of threads idle during the sum+conv tail.
   - **Repack `w2` (and optionally `w13`) in memory once at model load time** (replacing `w` and `s8` in place: `0 GB` extra steady-state RAM, like `loopmix.py`'s weight transpose) into **128B-aligned contiguous micro-tiles** `[E, H/8, 9, ...]` that **co-locate 8 output channels × 128 K-elements (512B codes + 64B E4M3 scales)** into one linear stream per simdgroup. All 32 lanes stay 100% utilized across `8 × 144 = 1152 = 36 × 32` words with zero separate `s8` stream and ALU E2M1 decode (`FP4_FAST`).
   - **Files touched:** `moe.py` (install-time repack + tiled `K2E`/`K1`), `moe_dd.py`.

2. **Why it is new relative to "already tried"**
   - `moe_wide.py` tested wider `uint4` loads and ALU decode on the **original** un-repacked `[E, H, I/8]` + separate `s8` layout. In-memory load-time weight+scale co-location and `(O, K)` cache-line micro-tiling to eliminate the `s8` stream, 576B misalignment, and 144-word half-warp tail have never been tried.

3. **Expected gain & arithmetic**
   - Lifting `K2E` from `~610 GB/s` (`39 us`) to `~750–800 GB/s` (`30–32 us`) saves **`0.34–0.43 ms/block` (`+2.6% to +3.3%`)**.
   - Applying `(w, s8)` co-location to `K1` (`54 → 51–52 us`) adds `~0.10–0.14 ms` (`+0.8% to +1.1%`).
   - **What has to be true:** `K2E`'s `16 us` gap above its `23 us` floor must come substantially from separate `s8` streams, 576B misalignment, half-warp waste, and `lut2` bank contention.
   - **What would kill it (skeptical check):** In `NOTES.md:218-221`, MLX's own chained dense 13.3 MB 8-bit qmv ran at `21 us` (`633 GB/s`), close to `K2E`'s `~610 GB/s` on `~24 MB`. If small-footprint chained kernels on an 80-core M5 Ultra are fundamentally ramp/drain-limited at `~650 GB/s`, repacking `w2` will only gain `~2–3 us` (`~+1%`). Test `K2E` alone first before touching `K1`!
   - **Expected gain:** **+2.0% to +4.0%** (bimodal: ~+3.5% if layout/tail-waste dominates, ~+0.8% if 24 MB ramp dominates).

4. **Exactness**
   - **Bit-identical** if per-output-channel `v`-order reduction is preserved, or **within numeric noise** (`KL < 1e-3`) if K-tiling alters lane summation order.

5. **Cheapest decisive test ($\le 0.5–1$ day)**
   - Build a standalone 100-line `moe_pack.py` prototype repacking `w2 + s8` in place on the 20 NVFP4 layers with a tiled `K2E` kernel; time on real routing with `decode_bench.py --rows 3 --text`, `chaincost.py --targets k2c`, and `test_k2c.py`.
   - **Go / stop:** **Go** if `K2E` drops by **$\ge 5\text{ us/call}$** (`\ge 0.24 ms/block`); **stop** if **$< 2.5\text{ us/call}$**.

6. **Engineering effort & generality**
   - **Effort:** Medium (2–4 days: NVFP4 + affine-4 repacking, keeping `moe_dd` compatible for 5–16 rows).
   - **Generality:** High—transfers to any NVFP4/MXFP4/affine-4 MoE model on Apple Silicon.

7. **Measurement needed from user first**
   - None.

---

### Idea 6: Metal 4 M5 Neural Accelerators (`matmul2d` / `omlx_nax`) for DSpark 8-Row Draft Layers & Wide Copy Verify (Plus `M=3` Probe)

1. **Mechanism & citations**
   - Apple M5 GPUs embed dedicated matrix-multiply **Neural Accelerators (NAX)** in every GPU core, exposed via Metal 4 MPP `tensor_ops::matmul2d` (WWDC 2025, MLX `steel/gemm/nax.h` & `fp_quantized_nax.h`, **BaseRT** 2026).
   - oMLX *already* ships a JIT NAX skinny quantized matmul kernel—`omlx/custom_kernels/nax_skinny_qmm.py` using `omlx_nax::BaseNAXFrag` (`nax_tiles.py`)—for `M = 9..48`, `group_size = 64`, `bits ∈ {4, 5, 6, 8}`, including tile-packed 4-bit weights (`packed=True`).
   - Three targets here:
     - **(6a) DSpark 8-row `DraftMLP` (`M=8`, 4-bit, `[8, 2304] @ [2304, 9216]`):** Currently runs scalar `sg8` at only `~500 GB/s` (`~120 us/layer × 3 = 0.36 ms`, `NOTES.md:350`)—just **1 row below `nax_skinny_qmm.MIN_ROWS = 9`**. Lowering `MIN_ROWS` to `8` (same `RF=1` 16-row NAX fragment) + `packed=True` lets the NAX pipe execute FMAs concurrently with scalar ALU 4-bit dequantization.
     - **(6b) Wide copy verify (`M = 8..16`):** `preproj.py:258` currently runs `kernel A` in **4-row scalar chunks** (re-reading the `21 MB` `in_proj` 2–4×, costing `3.9 ms` at 16 rows!). Routing `M = 8..16` `in_proj` / `fullproj` / `o_proj` through `nax_skinny_qmm` reads each 8-bit weight matrix **once**.
     - **(6c) Exploratory `M=3` verify probe:** Test whether offloading FMAs to `matmul2d` inside `kernel A` (8-bit `in_proj`) or `K2E` (4-bit `w2`) closes ALU/register stalls despite 3/16 tile fill.
   - **Files touched:** `draftq.py`, `preproj.py`, `fullproj.py`, `moe.py`.

2. **Why it is new relative to "already tried"**
   - `NOTES.md:547` only probed legacy M1–M4 `simdgroup_multiply_accumulate` (10.9 TMAC/s FP32, 14.9 BF16), **never** M5's separate Metal 4 `matmul2d` NAX pipe—and oMLX's existing `nax_skinny_qmm` has never been tested on DSpark or Inkling 2.

3. **Expected gain & arithmetic**
   - **6a (DSpark 8-row layers):** 3 draft layers = `~131 MB` 4-bit weights (`0.14 ms` BW floor vs `~0.55 ms` actual). Lifting `DraftMLP` + projections from `~500 → ~750 GB/s` saves **`0.15–0.22 ms/cycle` (`+1.1% to +1.7%` across all prompts)**.
   - **6b (Wide verify `M = 8..16`):** Cuts `1.0–2.5 ms` off 8/16-row copy blocks (`+0.5–1.5%` on edits, and makes 5–8 row blocks cheaper for Idea 1).
   - **6c (`M=3` probe):** Speculative `+0.15–0.30 ms` (`+1–2%`) only if ALU/register pressure (not DRAM ramp) limits `K2E`/`in_proj`.
   - **What would kill it:** `nax_skinny_qmm`'s K-split threadgroup reduction barrier (`nax_skinny_qmm.py:169-195`) and K-permutation dequant overhead could wash out the FMA offload at `M=8` (and very likely at `M=3`). Also partially overlaps Idea 7 (`block=8 → 3`).

4. **Exactness**
   - **Distribution-exact** for 6a (drafter only); **within numeric noise** for 6b/6c (row-independent K-split: `nax_skinny_qmm.py:19` guarantees identical bits across row counts).

5. **Cheapest decisive test ($\le 0.5$ day)**
   - Call `nax_skinny_qmm` (`MIN_ROWS=8`, `packed=False` and `packed=True`) on DSpark's `DraftMLP` in `draft_bench.py` and on 8/16-row `in_proj` in `decode_bench.py --rows 8 --text` (1–2 hours).
   - **Go / stop:** **Go** if `draft_bench.py` drops by $\ge 0.12\text{ ms}$ or 8-row verify drops by $\ge 0.8\text{ ms}$; **stop** if flat.

6. **Engineering effort & generality**
   - **Effort:** Low (1 day) for 6a + 6b (reusing oMLX's `nax_skinny_qmm`); Medium (3 days) for 6c.
   - **Generality:** High—applies to all M5+ Apple Silicon models.

7. **Measurement needed from user first**
   - Confirm `omlx.custom_kernels.nax.is_nax_available()` returns `True` on this host's macOS/MLX build (the read-only sandbox could not open the Metal device).

---

### Idea 7: Dead-Row Pruning Inside DSpark's 3 Draft Layers (Bit-Identical Layer-2 Slice + Testing `block_size` $8 \to 3..4$)

1. **Mechanism & citations**
   - In `omlx/speculative/dflash/drafter.py:608-850`, DSpark runs all 3 draft transformer layers on **`block = 8` rows** (`[anchor, mask_1..mask_7]`) every cycle, then discards rows `0` and `3..7` before the LM head at fixed depth 2.
   - **(7a) Bit-identical Layer-2 pruning:** After Layer 2, rows `0` and `3..7` are never read! Computing Layer 2's `q_proj`, SDPA queries (`192 → 48` query heads), `o_proj`, and `DraftMLP` (`120 us`) on **only rows `[1, 2]`** (while keeping all 8 keys/values for Layer 2's attention) is **100% bit-identical** to stock DSpark at depth 2.
   - **(7b) Truncating `block` $8 \to 3$ (or $4$) across all 3 layers:** Because DSpark uses bidirectional block attention (`drafter.py:750`), rows `1, 2` attend to masks `3..7` in Layers 0–1, so dropping them may slightly shift `q`, while staying **100% distribution-exact** after target verification.
   - **Files touched:** `draftfuse.py` (wrapping `DFlashDrafter._draft_batched`).

2. **Why it is new relative to "already tried"**
   - `draftfuse.py` only sliced the *LM head* to 2 rows (`_RowLogits`), and `NOTES.md:347-351` only tested `mx.compile` + QKV fusion at full `block = 8`, leaving all 3 layers' 8-row `DraftMLP` and Layer-2 dead rows untouched.

3. **Expected gain & arithmetic**
   - Draft layers cost `~0.55 ms` (`~0.36 ms` for 3× 8-row `DraftMLP` + `~0.19 ms` attention/projections).
   - **7a (bit-identical Layer-2):** `DraftMLP` drops `~120 → ~65 us`, Layer-2 `q/o_proj` + SDPA drops `~45 → ~20 us` = **`~0.08 ms` (`+0.6%`)** with zero acceptance loss.
   - **7b (all 3 layers `block=3`):** Cuts `~0.20–0.24 ms` (**`+1.5% to +1.8%`**) if acceptance holds within `0.005` tok/cycle.
   - **What would kill 7b:** If removing trailing mask tokens in Layers 0–1 drops `p(d1)` by $\ge 0.02$ (`-1.5%`). Note also that 7b conflicts with Idea 1 for $k > 2$ (unless sized to `block = k_max + 1 = 5`) and partially overlaps Idea 6a.

4. **Exactness**
   - **Bit-identical** (7a) / **Distribution-exact** (7b).

5. **Cheapest decisive test ($\le 2$ hours)**
   - Test Layer-2 slice (`2` rows) and `block = 3, 4` in `draft_bench.py` for GPU ms, then measure `replaycap.py` overlap vs `block = 8` on 1 run of `code` and `prose`.
   - **Go / stop:** **Go** on 7a if `draft_bench` saves $\ge 0.06\text{ ms}$; **Go** on 7b if `speedup% - accept_drop% >= +1.0%`.

6. **Engineering effort & generality**
   - **Effort:** Low (0.5 day).
   - **Generality:** Medium–High—applies to any DFlash/DSpark block drafter verifying fewer tokens than `block_size`.

7. **Measurement needed from user first**
   - None.

---

### Idea 8: Pass-Invariant Loop-Controller Hoisting (`bank` → Batched `loop_message` + `m`-Half of `loopmix_down`)

1. **Mechanism & citations**
   - Exploits Inkling 2 Mini's looped-core recurrence (`omlx/patches/inkling2/model.py:820, 912-919` and `loopmix.py:68-79`). At the entry to Pass 1 (visit 18) and Pass 2 (visit 30), the message `bank` (`3` completed blocks from the prior pass) is **invariant across all 12 core layers (`layers 6..17`)**.
   - Currently, every loop visit serially runs `m = self.loop_message(*bank)` (`24` calls) and computes `low = bf16(unit_rms(x)) @ Wd[:, 0] + bf16(unit_rms(m)) @ Wd[:, 1]` (`48` calls, `~0.60 ms` total). Because both `m` and the entire `m`-half `low_m = bf16(unit_rms(m)) @ Wd[:, 1]` depend **only on `bank`**, hoist them out of the 12-layer serial loop and compute all 12 layers' `m` and `low_m` in **one batched pass-entry step** (reading `bank` once instead of 12×, and running one `144`-row NAX-friendly GEMM against the `7.0 MB` `Wd[:, 1]` stack in `~10–15 us` total!).
   - Inside each of the 24 loop visits, `loopmix_down` then reads only `x` and `Wd[:, 0]` (halving weight reads and eliminating `unit_rms(m)` completely), and full-attention loop visits (`layers 11, 17`, currently un-fused per `HANDOFF.md:207`) benefit too.
   - **Files touched:** `loopmix.py`, `inkling_hook.py` (wrapping `Inkling2TextModel.__call__` at pass boundaries).

2. **Why it is new relative to "already tried"**
   - `loopfuse.py` tried folding `attnres`/`P1` *into* `loopmix_down` (which delayed weight streaming), and `INKLING_LOOPMIX_INPLACE` only removed stack/transpose copies. Hoisting the pass-invariant `bank` → `loop_message` + `Wd[:, 1]` half out of the serial chain has never been tried.

3. **Expected gain & arithmetic**
   - `loopmix` (`down + up`) is `~12.6 us × 48 = 0.60 ms` (`down` ≈ `6 us × 48 = 0.29 ms`, `up` ≈ `6.7 us × 48 = 0.32 ms`), plus any exposed part of the `24` `loop_message` calls (~`0.05–0.10 ms`; note MLX may already overlap `loop_message` with the previous layer's `K2E` since `bank` is ready early).
   - Halving `loopmix_down` weight reads and removing `unit_rms(m)` across 48 serial calls saves `~2.5–3.5 us × 48 = 0.12–0.17 ms` (minus `~0.03 ms` for the 2 batched pass-entry calls) = **`~0.10–0.20 ms` (`+0.8% to +1.6%`)**, up to **`~+2.0%`** if paired with splitting `loopmix_up`'s 64-term sum (`HANDOFF.md:216`).
   - **What would kill it:** `loopmix_down` (`6 us`) is already near the `~2–3 us` launch+reduction floor (`probe_cost.py`), and `144 KB` per call fits in L2/SLC, so halving its reads may only save `1–1.5 us/call` (`~0.06 ms`, below chat resolution).

4. **Exactness**
   - **Bit-identical** (same `float(bfloat(sum_x + sum_m))` if `sum_m` is kept in FP32; within 1 BF16 ulp if rounded early).

5. **Cheapest decisive test ($\le 0.5$ day)**
   - In a 40-line `loopmix.py` variant, drop the `m`-half inside `_DOWN_SOURCE` (adding a precomputed `low_m` tensor) and time `decode_bench.py --rows 3 --text` + `chaincost.py --targets lmdown`.
   - **Go / stop:** **Go** if `lmdown` drops by $\ge 2.5\text{ us/call}$ (`\ge 0.12 ms/block`); **stop** if $< 1.5\text{ us/call}$.

6. **Engineering effort & generality**
   - **Effort:** Low–Medium (1–2 days).
   - **Generality:** Low–Medium—specific to looped/recurrent-depth transformers with pass-invariant message banks (Inkling 2 Mini and future looped models).

7. **Measurement needed from user first**
   - Current `chaincost.py --targets lmdown,lmup` (and whether `loop_message` shows up on the critical path).

---

### Idea 9: Native C++ MLX `Primitive` + Metal 4 (`MTL4`) Fine-Grained Resource Barriers

1. **Mechanism & citations**
   - Grounded in Apple **Metal 4** (macOS 26 / WWDC 2025: `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, explicit resource-scoped producer/consumer barriers), **BaseRT** (2026), and oMLX's own native `GroupedExpert` primitive (`omlx/custom_kernels/quant_matmul/csrc/grouped_expert.cpp`).
   - Every verify block currently dispatches ~650–800 Python `mx.fast.metal_kernel` primitives through MLX's `CommandEncoder` (`mlx/include/mlx/backend/metal/device.h:134-148`), which issues global `MTLBarrierScopeBuffers` barriers between dependent dispatches—measured at **`~2–3 us` per dependent link** (`probe_cost.py`, totaling `~1.2–1.6 ms` across ~550 links)—and consumes **`7.7 ms` of host thread CPU** (`HANDOFF.md:229`).
   - Wrapping a whole layer visit (or sub-chain) into a native C++ MLX `Primitive` calling precompiled `.metallib` PSOs directly enables: (a) testing targeted `memoryBarrierWithResources:` or Metal 4 `MTL4ComputeCommandEncoder` + `MTL4ArgumentTable` barriers instead of full `MTLBarrierScopeBuffers` flushes, and (b) cutting host graph-build CPU from `7.7 ms → ~1.5 ms` (eliminating cycle-head tail stalls and removing the host wall as GPU time drops further).
   - **Files touched:** New C++/Obj-C++ MLX extension (following `omlx/custom_kernels/attention/`), hooking `Inkling2Layer.__call__`.

2. **Why it is new relative to "already tried"**
   - Every prior kernel used Python `mx.fast.metal_kernel` on MLX's Metal 3 `CommandEncoder` (`MTLBarrierScopeBuffers`). Neither targeted resource barriers, Metal 4 `MTL4` encoders, nor native C++ multi-kernel visit primitives have been tested.

3. **Expected gain & arithmetic**
   - **Barrier angle (high ceiling, high uncertainty):** Shaving `0.5–1.0 us` per dependent link across ~550 links = **`0.28–0.55 ms` (`+2.2% to +4.3%`)**.
   - **Host-CPU angle (certain, small today):** Cutting `7.7 → 1.5 ms` host CPU recovers `~0.1 ms` of cycle-head tail (`+0.8%`, per E10 slack test) today, and becomes critical once GPU time drops another ~20–30%.
   - **What would kill the barrier angle:** If the `2–3 us` dependent-launch floor is Apple GPU hardware command-processor/drain latency rather than `MTLBarrierScopeBuffers` cache flush, targeted barriers and `MTL4` will show `0 ms` GPU gain—making a 5–8 day C++ rewrite premature today.

4. **Exactness**
   - **Bit-identical** (dispatches the exact same Metal kernels in the exact same order).

5. **Cheapest decisive test ($\le 0.5$ day)**
   - Standalone 150-line Obj-C++ microbenchmark in `/tmp` (interleaved with MoE-sized work so the GPU stays at `Maximum` clock) timing 500 chained trivial dispatches (`h * 1`, matching `probe_cost.py`) under: (a) `MTLComputeCommandEncoder` + `MTLBarrierScopeBuffers`, (b) `memoryBarrierWithResources:` on the 1 dependent buffer, and (c) Metal 4 `MTL4ComputeCommandEncoder` + `MTL4ArgumentTable` + resource barrier.
   - **Go / stop:** **Go** if (b) or (c) beats (a) by **$\ge 0.5\text{ us/dispatch}$** (`\ge 0.25 ms` across 500 links); **stop** (defer until GPU time $< 9\text{ ms}$) if **$< 0.2\text{ us/dispatch}$**.

6. **Engineering effort & generality**
   - **Effort:** High (5–8 days for full native visit primitive + `.metallib` build).
   - **Generality:** Very high—any barrier/`MTL4` win applies directly upstream to MLX across all models on macOS 26+.

7. **Measurement needed from user first**
   - None—run the standalone `/tmp` Obj-C++ probe first.

---

## 3. Plausible 2025–2026 Ideas Explicitly Killed by Arithmetic

To save time, here are prominent recent ideas we evaluated against Inkling 2 Mini's actual numbers and ruled out:

1. **Looped-transformer self-speculation & wavefront pipelining (`LoopSpec` `arXiv:2609.17184`, `LoopAhead` Oct 2026):**
   - Unlike Ouro/Raven/Huginn (which train per-loop early-exit LM heads), Inkling 2 Mini has a 6-layer tail and no calibrated Pass-0/1 exit readout.
   - Running a 3-stage, 1-row-per-wave core pipeline (sharing layers `6..17` weights across Pass 0/1/2 of 3 consecutive tokens) takes `~6.0 ms/tick` steady-state (`6 prelude + 12 core [3 rows] + 6 tail + LM head`), *but* every rejection (`29–38%` of tokens) flushes 2 pipeline stages (`~16.9 ms` to refill + drafter). At $p_1 = 0.70$, average streak length is `3.33` tokens in `16.9 + 2.33 × 6.0 = 30.9 ms` = **`9.3 ms/tok` (`107 tok/s`)**, substantially slower than current `6.6 ms/tok` (`158 tok/s`).
2. **Mid-forward row-3 early pruning (`LoopSkim` `arXiv:2611.19896`):**
   - Even an impossible zero-cost oracle knowing at visit 18 (after Pass 0) whether `d1` will reject only saves `0.38 × (30/48 × 1.65 ms) = 0.39 ms` on prose—less than the `0.54 ms` LM head (or `0.25 ms` 4-bit head) + `0.24 ms` GPU-queue-drain sync required to decide it.
3. **Lossless 3-stage `MoE-Spec` cascade (`MoE-Spec`, Feb 2026 + exact target verify):**
   - Even capping experts to $B=8$ in Stage 2 (`~2.5 ms` experts) still pays `~12.3 ms` for the non-expert half of an 8-row forward (`~14.8 ms` total) plus `~20 ms` for the lossless Stage-3 verify = `~35 ms`. That needs `> 5.3` accepted tokens/cycle just to tie `6.6 ms/tok`, whereas DSpark's 7-draft greedy mean is `4.36` (and lower on temp-1.0 prose).
4. **Speculative-of-Speculative (`SSD` / `PEARL`) predraft on ANE or CPU:**
   - DSpark's `predraft` needs `anchor`, which is unknown until acceptance finishes (`0.17 ms` after LM head). Predicting `anchor = d3` from the prior block hits only `p(d1)p(d2|d1)p(d3) ≈ 14–28%` of cycles, while reading `~430 MB` of drafter weights over shared Unified Memory competes with the target verify's DRAM bandwidth.
5. **M5 GPU clock/DVFS control & multi-drafter bandit (`MetaSD` on Bundled vs Intuit):**
   - E10's Metal trace already confirmed the GPU sits in `Maximum` state **99%** of steady decode and the generation thread runs on Super cores only (clock control has 0% left in production). And Intuit dominates or ties the bundled drafter on every prompt (`NOTES.md:831-836`), leaving no gain for a bandit over the two existing checkpoints.

---

## 4. Ranked Summary & Execution Roadmap

| Rank | Idea | Expected gain (%) | Confidence | Exactness | Test cost | Effort | Generality |
|---:|---|---:|---|---|---|---|---|
| 1 | **Per-cycle confidence-scheduled verify width** ($k \in \{1..4\}$, DSpark/SVIP/AdaEDL) | **+2.5 to +6.0%** *(net of sync)* | Medium-High | Distribution-exact | 0.25–0.5 day | Medium (2–3d) | High |
| 2 | **Context-augmented draft vocab shortlist** (FR-Spec `32k` + prompt union on `head4`/`fold8`) | **+1.8 to +2.8%** *(+enables #1)* | High | Distribution-exact | 0.5 day | Low–Med (1–2d) | Very High |
| 3 | **Wire up precompiled `omlx_sdpa_decode`** (`ml-explore/mlx#4294`, GQA+row KV sharing + Ultra adaptive blocks) | **+1.5 to +3.0%** *(+2.5–4.5% at 11k)* | Medium-High | Within numeric noise | 0.1 day (<1 hr) | Trivial (0.25d) | Very High |
| 4 | **Entropy-gated suffix-tree `q_mix` (3 rows) + uncapped DSpark Layer-1 ring** | **+1.5 to +3.0%** *(+3–6% at 11k)* | Medium | Distribution-exact | 0.5 day | Medium (2–3d) | Very High |
| 5 | **Load-time co-located, cache-line-tiled NVFP4 `(w, s8)` repacking** (`K2E` / `K1`) | **+2.0 to +4.0%** *(bimodal)* | Medium | Bit-identical / noise | 0.5–1 day | Medium (2–4d) | High |
| 6 | **M5 Metal 4 NAX (`nax_skinny_qmm` / `matmul2d`)** on DSpark 8-row MLP & wide copy verify (`M=8..16`) | **+1.5 to +2.5%** *(+3–4% if `M=3` wins)* | Med-High (M≥8) / Low (M=3) | Dist-exact (draft) / noise (verify) | 0.5 day | Low (1d) / Med (3d) | High |
| 7 | **DSpark dead-row pruning** (Layer-2 bit-identical `8→2`; test `block=3..4`) | **+0.6%** (L2) / **+1.5%** (all 3) | High (L2) / Med (all 3) | Bit-identical (L2) / Dist-exact | 0.25 day | Low (0.5d) | Med–High |
| 8 | **Pass-invariant loop-controller hoisting** (`bank` → batched `loop_message` + `Wd[:,1]`) | **+1.0 to +2.0%** | Medium | Bit-identical | 0.5 day | Low–Med (1–2d) | Low–Med |
| 9 | **Native C++ visit `Primitive` + Metal 4 (`MTL4`) resource-scoped barriers** | **+1.0 to +3.5%** *(bimodal)* | Low–Medium | Bit-identical | 0.5 day | High (5–8d) | Very High |

### Recommended Execution Order
1. **Afternoon triage (Phase 1 — #3, #2, #1):**
   - Test **`omlx_sdpa_decode` (#3)** first (`< 1 hr`, already compiled inside oMLX, 3-line swap in `vattn.py`/`attnfuse.py`, test `full`-only vs `both` at `ctx=1024` and `ctx=11000`).
   - In parallel, run the offline checks for **FR-Spec (#2)** (shortlist coverage on `INKLING_COPY_DUMP` + sliced `draft_bench.py`) and **Confidence Scheduling (#1)** ($k \in \{1,2\}$ on existing E9 captures, then one `KMAX=4` side-server capture).
   - **Why #1 + #2 first:** They compound super-linearly. FR-Spec shrinks `head4 + fold8` into the 96 MB SLC (`0.48 → ~0.10 ms`), yielding an immediate high-confidence `+2%` *and* cutting `predraft` total time from `1.06 → ~0.68 ms` (nearly hiding the `k`-read sync behind the `0.60 ms` post-sync host window) while making positions `d3, d4` 5× cheaper. Together, #1 + #2 + #3 are the cleanest path to **+6–11%** (`~168–175 tok/s` mean) without training or altering target numerics.
2. **Phase 2 (#4, #5, #6/#7):**
   - Test **#4a (`q_mix`) + #4b (uncapped Layer 1)** to close the `11k context` gap (currently trailing `code` by nearly 40 tok/s).
   - Run the **`K2E` load-time repacking prototype (#5)** and the **`nax_skinny_qmm` `M=8` / Layer-2 pruning tests (#6, #7)** (noting #6a and #7b partially overlap; pick whichever wins cleanly on `draft_bench.py`).
3. **Phase 3 (#8, #9):**
   - Run the standalone `/tmp` Obj-C++ **Metal 4 barrier microbenchmark (#9)** only after Phases 1–2; if targeted/`MTL4` barriers beat `MTLBarrierScopeBuffers` by $\ge 0.5\text{ us/dispatch}$ (or once GPU verify time drops below `~9 ms` and the `7.7 ms` host CPU becomes the limit), invest in the native C++ visit `Primitive`.
