# RESEARCH-CARBON: Lossless Single-Stream Decode Acceleration on M5 Ultra (`Inkling-2-Mini-oQ4e-mtp`)

**Date**: 2026-11-27  
**Target Host**: Mac Studio M5 Ultra (80 GPU cores with M5 NAX neural accelerators, 512 GB unified memory, `947 GB/s` measured read bandwidth)  
**Runtime Stack**: oMLX `0.8.3`, MLX `0.32.4`, `mlx-community/Inkling-2-Mini-oQ4e-mtp` + `intuit-Inkling-2-Mini-dspark/mtp.safetensors`  
**Live Baseline**: `158.1 tok/s` 4-prompt chat mean at `T=1.0, top_p=0.95` (`code 175.8`, `prose 162.7`, `explain 157.2`, `11k longctx 136.9`; `edit 188.1`), `13.23 ms` sync-to-sync cycle (`~14.0 ms` at `11k`), 100% lossless target distribution.

---

## 0. Executive Summary & Roofline Geometry

At fixed MTP depth 2 (`3` verify rows/cycle) and `~2.00` accepted tokens/cycle (`code 2.19`, `prose 1.96`, `explain 1.95`, `longctx 1.90`), single-stream throughput is governed by:

$$\text{Throughput} = \frac{\mathbb{E}[\text{tokens/cycle}]}{T_{\text{verify}}(k+1) + T_{\text{predraft}} + T_{\text{accept}} + T_{\text{exposed\_host}}}$$

Today, $T_{\text{cycle}} \approx 13.23\text{ ms}$ is **97%+ GPU-bound** (`~11.5 ms` 3-row verify forward + `1.06 ms` DSpark `predraft` + `0.17 ms` acceptance + `~0.30 ms` cycle-head slack). Because `LM head` (`96%` of `947 GB/s`), `experts K1` (`87%`), and sliding `projA` (`81%`) already run close to the physical DRAM read floor, broad "make matmuls faster" ideas fail.

However, a line-by-line audit of `this repository` and the installed `omlx` / `mlx` sources reveals **six specific pockets of non-roofline waste and unused speculation leverage**:

1. **Accidental Drafter Context Truncation (`layers.1`)**: `config.json` (`mtp_config`) declares `"local_layer_ids": [0, 2]`, `"sliding_window_size": 1024`, `"rope_theta": 1000000.0`—meaning **DSpark Layer 1 was trained as a global full-attention layer**, yet `omlx/patches/inkling2/dspark.py` (`L11–12`) and `drafter.py` (`L201–245`) truncate *all three* layers to a `1,023`-token ring, blinding the drafter to prompt/file context on `11k longctx` and `edit`.
2. **Scalar 2-Pass Verify Attention + Dense Mask Traffic (`18%–50%` of roofline)**: Each KV head in 3-row verify serves $G \times L = 3 \times 3 = 9$ queries—fitting inside **one 16-row M5 NAX `matmul2d` cooperative tensor** (as already used in oMLX's Qwen4-Exp `qsa_nax.py`). Currently, passing `mask` + `sinks` disables MLX's GQA kernel (`sdpa_vector.h:389`), forcing 2 scalar launches per visit (`96` launches/block) and writing/reading `148 KB` (`1k`) to `1.58 MB` (`11k`, `91%` zeros) of dense mask per visit (`24 us` vs `4.4 us` floor on 40 sliding visits; `96 us` vs `48 us` floor on 8 full visits at `11k`).
3. **`K2E`’s `16 us/visit` (`0.77 ms/block`) Roofline Gap & 4-Row Occupancy Cliff**: `K2E` runs at only `59%` of DRAM floor (`39 us` vs `23 us`) due to (a) `I/8 = 144` leaving 16 of 32 SIMD lanes idle on every 5th loop iteration (`144 = 4*32 + 16`), (b) threadgroup bank conflicts on `8` `lut2[16]` reads per `uint32` (`FP4_FAST=0`), and (c) `K2X` (your uniform work-queue `w2`-dedup kernel *with* fused `short_conv`) being gated off at `rows <= 4` (`moe.py:638`), leaving `19%` duplicate `w2` reads at 3 rows and a `1,024`-thread occupancy cliff at 4 rows (`+2.06 ms` marginal row 4).
4. **`predraft` Running at `48%` Efficiency (`1.06 ms` vs `0.51 ms` floor) + Wasted Execution on Copy Cycles**: `nax_skinny_qmm.py:216` sets `MIN_ROWS = 9`, excluding DSpark's `block_size = 8` (`M = 8`) by one row; each draft layer runs 5 unfused QKV/ctx projections (~70 graph ops); and `batch_generator.py:4753, 4927` runs the entire `1.06 ms` `predraft` on the GPU even during consecutive `ContextCopy` streaks that immediately overwrite and discard `state.drafts`.
5. **Token-Blind Fixed Block Width (`k = 2`)**: Fixed `k = 2` over-pays `+1.65 ms` for row 3 on low-confidence `prose`/`longctx` cycles while capping `code` on the `48%` of cycles where both drafts accept. Scheduling $k_t \in \{1..4\}$ strictly from **prefix-deterministic** anchor target entropy + DSpark parallel `base_logits` preserves **100% mathematical exactness of Sun et al. block verification** while adapting width per cycle.
6. **Discarded `predraft` Support on Short Suffix Matches (`3 <= L <= 11`)**: E8 (`6:3`) lost because it jumped to 4 rows (`+2.06 ms`) and replaced `q_dspark` with brittle one-hot `q = 1`. Mixing an $O(1)$ CPU Suffix Automaton's continuation into `predraft`'s already-computed `SparseDraftQ` (`slot 33` of `<= 64` supported by `accept.py:475`) at **3 rows (`0.0 ms` extra verify cost)** captures short-match repeats without losing Sun et al. block rescue, while empirical branch purity sizes wide copies (`L >= 12`).

---

## 1. Baseline Audit & Pre-Killed Directions

### 1.1 Per-Cycle Cost & Hardware Efficiency Audit (3-Row Verify Block)

| Component | Calls / Cycle | Measured (`us`/call) | Total (`ms`/cycle) | Bytes Read / Written | Floor @ `947 GB/s` (`ms`) | Roofline Eff. | Remaining Headroom (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `experts K1` (`w13` + SwiGLU) | 48 | `54.0` | `2.59` | `~44.5 MB` $\times 48 = 2.14\text{ GB}$ | `2.26` | **87%** | `0.33` |
| `experts K2E` (`w2` + sum + conv) | 48 | `39.0` | `1.87` | `~22.0 MB` $\times 48 = 1.06\text{ GB}$ (`0.86 GB` unique) | `1.12` (`0.91` dedup) | **59%** (`49%` dedup) | **`0.75–0.96`** |
| Sliding `projA` + `epi B'` (`layers > 0`) | 39 | `27.0 + 8.0` | `1.37` | `21.0 MB` $\times 39 = 0.82\text{ GB}$ | `0.86` | **63%** (`projA` 81%) | `0.51` (mostly `epi B'`) |
| Sliding `layer 0` stock `_pre` | 1 | `~65.0` | `0.07` | `21.0 MB` + ~14 stock ops | `0.02` | **34%** | `0.04` |
| Full-attn `fullproj A + B` | 8 | `24.0 + 13.0` | `0.30` | `16.9 MB` $\times 8 = 0.14\text{ GB}$ | `0.14` | **48%** | `0.15` |
| Sliding SDPA (`MLX 2-pass` + mask) | 40 | `24.0` | `0.96` | `4.2 MB` KV + `0.15 MB` mask $\times 40 = 0.17\text{ GB}$ | `0.18` | **19%** | **`0.78`** |
| Full SDPA + `vattn_prep` (`@ 1k` / `@ 11k`) | 8 | `24` / `96` | `0.19` / `0.77` | `@ 11k`: `45 MB` KV + `3.2 MB` mask R/W $\times 8$ | `0.04` / `0.38` | **19% / 49%** | **`0.15` / `0.39`** |
| `gate + o_proj` (`postmix`) | 48 | `12.0` | `0.58` | `7.1 MB` $\times 48 = 0.34\text{ GB}$ | `0.36` | **62%** | `0.22` |
| `PR` (norm + router + topk) + `P1` | 48 / 24 | `13.5` / `12.6` | `0.95` | Small weights + activations | `~0.15` | Launch-bound | `~0.15` |
| `attnres` (47) + `loop_message` (24) + `loopmix` (96) | 167 | `5–6.7` | `~0.95` | Residual stream reads | `~0.25` | Launch-bound | `~0.15` (`loop_message`) |
| `LM head` (`[3, 2304] -> 201024`, 8-bit) | 1 | `537.0` | `0.54` | `0.49 GB` | `0.52` | **96%** | `0.02` |
| DSpark `predraft` (`3` layers + `2`-row head + Markov) | 1 | `1060.0` | `1.06` | `~0.486 GB` (`130 MB` layers + `245 MB` head + `111 MB` Markov) | `0.51` | **48%** | **`0.55`** |
| `accept.py` (`verify_packet`) + host slack | 1 | `170 + ~300` | `~0.47` | Sparse `q` + `3` target logit rows | `0.05` | — | `~0.10` |

### 1.2 Plausible 2025–2026 Ideas Killed Before Ranking

To avoid wasting experiments on dead ends, five literature-backed ideas were evaluated against your codebase and **rejected**:

1. **Generalized Single-Trajectory Block Verification (*SpecTr-GBV*, [arXiv:2604.25925](https://arxiv.org/abs/2604.25925); *Optimal Block-Level Draft Verification*, [arXiv:2403.10444](https://arxiv.org/abs/2403.10444))**:
   - *Why it dies*: Sun et al. Theorem 3.2 proves that `INKLING_ACCEPT_BLOCK=1` ([accept.py](file://accept.py#L1-L40)) already achieves the **exact information-theoretic upper bound** on accepted prefix length among *all* valid couplings for a single draft chain $(d_1, \dots, d_k)$. *SpecTr-GBV* only improves over Sun et al. when verifying $M \ge 2$ branching candidates per step, and E9 ([NOTES.md](file://NOTES.md#L1040-L1055)) proved that even an *oracle* sibling at position 1 yields `0.18–0.31` tokens—less than the `0.31`-token cost of a 4th verify row (`+2.06 ms`).
2. **Mid-Forward Looped-Core Early-Exit Row Pruning (Dropping Row 2 After Core Pass 0, `visit 17`)**:
   - *Why it dies*: On paper, if draft $d_1$ is going to reject (`38%` of prose cycles), dropping row 2 (`d_2`) for the remaining `30` visits (`Pass 1`, `Pass 2`, `Tail`) saves `~5.1` distinct experts/visit $\times 30 \times 2.3\text{ us} \approx 0.35\text{ ms}$ (`0.38 * 0.92 ms`). However, to remain distribution-exact, deciding whether $d_1$ rejects *before* `visit 47` either alters $p_1$ (lossy, forbidden) or requires running an early LM head projection (`+0.27–0.54 ms`) **plus** a GPU–CPU sync (`+0.30–0.38 ms`, E10) to re-dispatch a 2-row graph—costing `+0.60–0.90 ms` to save `0.35 ms`.
3. **M5 NAX `matmul2d` on `M = 3` Dense or MoE Weight Projections**:
   - *Why it dies*: M5 NAX hardware tiles have minimum `M = 16` (`16x32x16` / `16x16x16` in [fp_quantized_nax.h](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/mlx/include/mlx/backend/metal/kernels/fp_quantized_nax.h)). At `M = 3`, `13/16` (`81%`) of tensor-unit M-lanes do dummy work, which is why oMLX gates verify QMM at `M >= 6` ([qwen35_verify_qmm.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/qwen35_verify_qmm.py#L68)) and skinny NAX QMM at `M >= 9` ([nax_skinny_qmm.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/custom_kernels/nax_skinny_qmm.py#L216)). NAX **only** wins where effective $M \ge 8$: **GQA verify attention** ($G \cdot L = 9$, Idea 2) and **DSpark block layers** ($M = \text{block\_size} = 8$, Idea 4).
4. **Wired Memory Limits, `MTLResidencySet`, GPU Performance-State Pinning, or CPU QoS**:
   - *Why it dies*: Already active in production. [omlx-server.sh](file://examples/omlx-inkling.sh#L56) passes `--memory-guard-gb 470`, which calls `mx.set_wired_limit` in [process_memory_enforcer.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/process_memory_enforcer.py#L970); MLX `0.32.4` pins buffers in a `MTL::ResidencySet` ([resident.h](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/mlx/include/mlx/backend/metal/resident.h)); and E10's xctrace confirmed **99% Max GPU P-state** and **Super CPU core** residency.
5. **Dual-ANE Hybrid Offload for Batch-1 Decode / Drafter ([ane_hybrid.mm](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/custom_kernels/quant_matmul/csrc/ane/ane_hybrid.mm))**:
   - *Why it dies*: ANE shines at compute-dense prefill or ultra-low-power small chips, not `M <= 8` bandwidth-bound matmuls on a `947 GB/s` M5 Ultra GPU where `IOSurface` synchronization (`~150–300 us` round-trip) and duplicated CoreML weight residency erase any parallel-engine benefit.

---

## 2. Candidate Ideas (Detailed Analysis & Test Designs)

---

### Idea 1: Restore DSpark Layer 1’s Trained Global Full-Context KV Cache (`local_layer_ids = [0, 2]`)

#### 1. Mechanism & Code Targets
In the model checkpoint's [config.json](file://~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots/3eea042751cd296b7266628a8342c1749242e1fe/config.json#L89-L116), `mtp_config` explicitly declares a **hybrid local/global 3-layer DSpark architecture** (*Cheng et al., July 2026*, [arXiv:2607.05147](https://arxiv.org/abs/2607.05147)):
```json
"num_hidden_layers": 3,
"rope_theta": 1000000.0,
"local_layer_ids": [0, 2],
"sliding_window_size": 1024
```
Layers `0` and `2` are 1,024-token sliding-window layers, while **Layer `1` (`layers.1`) was trained as a full-context global attention layer** (`rope_theta = 1e6`, `max_position_embeddings = 1048576`). However, oMLX’s DSpark wrapper ([dspark.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/inkling2/dspark.py#L11-L12)) hardcodes a single uniform ring across all layers (*"Every layer, including the full-attention one, sees only the newest `sliding_window_size - 1` context positions"*), and [drafter.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/speculative/dflash/drafter.py#L201-L245) drops all prefill captures older than `1,023` tokens in `_bound_pending` and masks all layers to `pos >= totals - 1023` at [drafter.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/speculative/dflash/drafter.py#L724-L726).

**Fix**: Keep `layers[0]` and `layers[2]` on the `1,023 + 8` ring with the `totals - 1023` window mask, while allocating a linear context K/V cache (up to e.g. `16,384` or `32,768` slots, seeded in chunks during prefill) for **`layers[1]` only**, with `ring_valid_global = (pos >= 0) & (pos < totals)`. Notice in [drafter.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/speculative/dflash/drafter.py#L783-L791) that `cohort.keys` and `cohort.values` are *already* per-layer Python lists (`cohort.keys[layer_index]`), so per-layer capacity and per-layer mask require localized changes in [draftfuse.py](file://draftfuse.py) (monkeypatching `DFlashDrafter.seed`, `_bound_pending`, `_assemble_cohort`, and `_forward_block` in [drafter.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/speculative/dflash/drafter.py#L680-L820)).

#### 2. Why It Is New
Drafter retraining was parked, and Round E2 ([NOTES.md](file://NOTES.md#L832-L838)) swapped in Intuit's stronger `intuit-Inkling-2-Mini-dspark/mtp.safetensors` weights. Look back at E2's per-prompt acceptance table in `NOTES.md`:
- `code`: `2.08 -> 2.18` (`+0.10` tok/cycle)
- `prose`: `1.88 -> 1.95` (`+0.07` tok/cycle)
- `explain`: `1.89 -> 1.94` (`+0.05` tok/cycle)
- **`longctx` (`11k`): `1.88 -> 1.88` (`+0.00` tok/cycle!)**

`longctx` gained **nothing** from the Intuit drafter—and trails `explain` by `20 tok/s` (`136.9` vs `157.2`) despite only `0.77 ms` extra target attention—because `90%` of the 11k document was discarded before `layers.1` ever saw it! Even on `edit` (`1,699`-token prompt + `~1,022` `<think>` reasoning tokens), by the time code output starts at token `~2,720`, the entire original `weather_app.py` prompt has been evicted from DSpark's `1,023`-slot ring, forcing non-copy cycles to guess variable/function names blind.

#### 3. Expected Gain & Arithmetic
- **GPU Cost of Global `layers.1` KV Read**:
  - One layer of K+V (`8` KV heads, `head_dim = 128`, BF16) = `4,096` bytes/token.
  - At `2.7k` tokens (`edit`): `11.1 MB` $\implies$ `11.7 us` DRAM floor (`~18 us` actual = **`+0.13%` cycle time**).
  - At `11.3k` tokens (`longctx`): `46.3 MB` $\implies$ `48.9 us` DRAM floor (`~65 us` actual at `M = 8` queries = **`+0.46%` on the `14.0 ms` cycle**).
  - Prefill seed overhead on `11k` tokens for 1 layer (`mix_rmsnorm + k_proj_ctx + v_proj_ctx`, `9.4 MB` weights + `46 MB` KV write): `< 3.5 ms` once per request (`< 0.05%` of generation time).
- **Throughput Lift**:
  - On `11k longctx`: Recovering the missing Intuit drafter lift plus document-entity grounding (`1.896 -> 2.02–2.08` tok/cycle, `+6.5%` to `+9.7%`) minus `0.46%` KV read = **`+6.0% to +9.2%` (`136.9 -> 145–149 tok/s`)**.
  - On `edit` & multi-turn coding (`>1k` context): Lifting non-copy cycles (`78%` of `edit` cycles) by `+0.06–0.10` tok/cycle = **`+2.0% to +3.8%`**.
  - Across the 4-prompt `chat_bench` suite (where 3 prompts are short `<200`-token single-turn prompts and 1 is `11k`): **`+1.8% to +2.8%` suite mean** (`~0%` on short prompts, large win on every real `>1k` workload).
- **What must be true / what kills it**: Intuit trained `layers.1` with global context (`> 1,024` tokens), matching `local_layer_ids = [0, 2]` and `rope_theta = 1e6`. Killed if `longctx` tok/cycle improves by `< +0.02` (`< +1.0%`).

#### 4. Exactness
**Distribution-exact** (modifies only DSpark's proposal distribution $q$; target verification in [accept.py](file://accept.py) is untouched).

#### 5. Cheapest Decisive Test (`<= 0.5 day`)
1. Write a standalone `/tmp/inkling-research-wave-alpha/test_dspark_global.py` hook (loaded via `INKLING_DRAFT`) that:
   - Keeps `_bound_pending` up to `16384` tokens instead of `1023`.
   - Allocates `cohort.keys[i]` with capacity `1031` for `i in (0, 2)` and `16392` for `i == 1`, passing `mask_local` (`pos >= totals - 1023`) to `layers[0], layers[2]` and `mask_global` (`pos >= 0`) to `layers[1]`.
2. Run [chat_ab.sh](file://tools/chat_ab.sh) on the side server (`127.0.0.1:8011`) filtering to `longctx` and `edit` (`3` interleaved rounds), checking `MTP[...]` acceptance logs.
3. **Go** if `longctx` tokens/cycle rises $\ge +0.05$ (`>= +3.0%` tok/s); **stop** if `< +0.02`.

#### 6. Effort & Generality
- **Effort**: Low (~120 lines in [draftfuse.py](file://draftfuse.py), including chunked `project_context_kv` during `seed()` so a `32k` prompt doesn't spike peak activation memory).
- **Generality**: High—applies to all hybrid local/global DSpark/DFlash/Eagle-3 checkpoints served by oMLX.

#### 7. Prerequisite Measurements Needed
None.

---

### Idea 2: M5 NAX Cooperative-Tensor (`16x32x32`) Single-Pass Grouped Verify Attention + Inline `gate` Epilogue

#### 1. Mechanism & Code Targets
In a 3-row (`L = 3`) Inkling 2 verify block, `24` query heads share `8` KV heads (`G = 3`). Every KV head therefore serves $G \times L = 3 \times 3 = \mathbf{9}$ queries against the **exact same `[S, 128]` K/V slice**. On M5 Ultra, `9` query rows fit inside **one single `16`-row NAX `matmul2d` cooperative tensor** (`9` rows active, `7` rows masked/idle), using the exact register-resident architecture already proven in oMLX’s Qwen4-Exp sparse-attention kernel ([qsa_nax.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py#L15-L90)), MLX’s `steel/attn/nax.h`, and *BaseRT* (*Waschkowski et al., July 2026*, [arXiv:2607.19438](https://arxiv.org/abs/2607.19438)).

Why is verify SDPA currently `5.3x` slower than its DRAM floor on sliding visits (`24 us` vs `4.4 us` across 40 visits = `0.96 ms`) and `2.0x` slower on 11k full visits (`96 us` vs `48 us` across 8 visits = `0.77 ms`)?
1. **MLX GQA fast path is disabled**: In MLX `0.32.4` ([sdpa_vector.h](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/mlx/include/mlx/backend/metal/kernels/sdpa_vector.h#L389)), `sdpa_vector_2pass_1_gqa` is gated off whenever `has_mask` or `has_sinks` is true! MLX falls back to ungrouped `sdpa_vector_2pass_1` + `sdpa_vector_2pass_2`, running `72` independent scalar per-key SIMD loops across **2 dependent kernel launches per visit** (`96` launches/block).
2. **Dense mask materialization & DRAM round-trip**: [attnfuse.py](file://attnfuse.py#L38-L82) writes a `[72, 1026]` (`148 KB`) dense bias mask to DRAM every sliding visit; [vattn.py](file://vattn.py#L234-L250) launches a separate `ik_vattn_prep` kernel (`~12 us`) on each of the 8 full-attention visits to write a `[72, 11264]` (**`1.58 MB`**, `91%` zeros because `rel_extent = 1024`!) mask to DRAM, which SDPA immediately reads back (`25 MB` of pure mask traffic per block at `11k`), while global `MLX_SDPA_BLOCKS=32` under-splits `11k` context.
3. **Redundant `gate` transpose/sigmoid prologue in `postmix.py`**: In [postmix.py](file://postmix.py#L489-L506), every one of `o_proj`'s threadgroups re-reads strided `att` (`[1, 24, 3, 128]`) and `gate`, computes `metal::precise::exp` sigmoid, and stages `xs[3][3072]` (`18 KB` TG memory at `1,024` threads $\implies$ **caps occupancy at 1 TG/core**).

**Kernel Design (`nax_vattn.py`, replacing [vattn.py](file://vattn.py) and mask output of [attnfuse.py](file://attnfuse.py))**:
- **Tile & Threadgroup Layout**: `2` simdgroups per TG (`64` threads, `< 3 KB` TG memory $\implies$ high occupancy). As in [qsa_nax.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py#L72-L89), `sg = 0, 1` each own `64` of the `128` head dims (`dsplit`). In each `32`-key step:
  - `Q K^T` runs two `16x32x32` `matmul2d` ops per simdgroup (`BF16 x BF16 -> FP32`), summing `sg0 + sg1` partial scores through `threadgroup float xchg[2][8 * 32]`.
  - **Zero mask buffer**: For each `(row_m, key_n)` in the `9 x 32` score fragment, causal/window masking (`dist < 0 || dist >= W`) sets `-INFINITY`, and when `0 <= dist < 1024`, `rel` (`[1, 24, 3, 1024]`, only `147 KB` total, hot in L1/L2) is added directly in registers!
  - Online FP32 softmax updates running `(max_s, sum_exp)` (seeded at initialization with `exp(sink[h, r] - max_s)` so `sinks` cost zero inner-loop work!), splits `P = fp16(P_f32)` (`hi`) and `fp16(P_f32 - float(hi))` (`lo`), and accumulates `P @ V` via persistent cooperative tensor `O` (`16x32x32` with `hi/lo` packed along `K=32`).
- **Grid & Single-Pass Execution**:
  - **Sliding visits (`S <= 1026`, 40 visits)**: Either `1` K-split (`8` TGs, zero merge launch) or `4` K-splits (`32` TGs across 80 GPU cores = `256` keys = `8` MMA steps per TG!) writing tiny partial `(O, m, l)` (`[8, 4, 9, 128]` = `90 KB`, entirely SLC-resident) + a `3 us` 1-TG-per-head reduce epilogue that **multiplies `sigmoid(gate)` in registers and writes row-contiguous `[1, 3, 3072]`**, letting `o_proj` run without `xs` staging or strided reads!
  - **Full-attention visits (`S` up to `32k`, 8 visits)**: Dynamic `K_SPLITS = clamp(S // 256, 4, 64)` (`44` splits $\times 8 = 352$ TGs at `11k`), with inline `rel` for the newest `1,024` keys and fast unmasked `matmul2d` for older keys (`dist >= 1024`).

#### 2. Why It Is New
Round 7 tested [gqattn.py](file://gqattn.py#L31-L115) (`28.4 us` vs `24.4 us` MLX SDPA, [NOTES.md](file://NOTES.md#L965-L975)) and killed custom scalar attention. Reading `gqattn.py` explains exactly why it lost:
1. It used **scalar FP32 lane loops** (`for d4 = lane & 7; d4 < 32; d4 += 8`), leaving M5's NAX tensor units completely idle.
2. It staged `pt[GL][32]` through threadgroup memory with `simdgroup_barrier` on every 32-key block.
3. It still materialized and read the `148 KB` DRAM `mask` and kept `BN = 32` 2-pass launches.
An M5 NAX `matmul2d` kernel with inline `rel` + `gate` epilogue eliminates all three bottlenecks and works up to `5` rows (`G * L = 15 <= 16`!).

#### 3. Expected Gain & Arithmetic
- **Sliding visits (`40` calls)**: `24.0 us` today (`0.96 ms`). Eliminating `148 KB` mask write+read, `3x` K/V L1 unpacks, and scalar loop overhead with `32` NAX TGs (`8` MMA steps/TG, `4.2 MB` K/V = `4.4 us` floor) targets `12–14 us/visit` $\implies$ **`0.40–0.48 ms/block` saved**.
- **Fused `sigmoid(gate)` write $\to$ contiguous `o_proj` (`48` calls)**: `gate + o_proj` is `12.0 us` today vs `7.5 us` weight floor (`7.1 MB`). Removing `18 KB` `xs` barrier, strided `att` loads, and `48 * 32` redundant `precise::exp` evaluations saves `~2.5–3.0 us/visit` $\implies$ **`0.12–0.14 ms/block` saved**.
- **Full-attention visits at `11k` (`8` calls)**: `84 us` SDPA + `~12 us` `vattn_prep` = `96 us/visit` (`0.77 ms`) vs `47.5 us` DRAM floor (`45 MB` K/V). Eliminating `25 MB` of dense `1.58 MB` mask R/W + using dynamic K-splits + NAX `matmul2d` targets `58–64 us/visit` $\implies$ **`0.25–0.30 ms/block` extra saved at `11k`**.
- **Net Cycle Gain**:
  - At `1k–2k` context (`code`, `prose`, `explain`, `edit`): `0.52–0.62 ms` off `13.23 ms` = **`+3.9% to +4.7%`**.
  - At `11k` context (`longctx`): `0.77–0.92 ms` off `14.0 ms` = **`+5.5% to +6.6%`**.
- **What must be true / what kills it**: `32` NAX threadgroups (`4` K-splits $\times 8$ KV heads, `64` threads/TG) must achieve sufficient occupancy on the 80-core M5 Ultra to overlap L2/DRAM K/V loads with `16x32x32` MMA. Killed if standalone sliding kernel + merge exceeds `18 us/visit` (saving `< 0.25 ms/block`).

#### 4. Exactness
**Within numeric noise** (`KL << 1e-4`, `> 99.9%` top-1 agreement vs stock—an order of magnitude tighter than the stock model's own batched-vs-step numeric noise `KL ~ 1.1e-3`). As documented in [qsa_nax.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py#L22-L28), `Q K^T` accumulates `BF16 x BF16` in exact `FP32`, online softmax runs in `FP32`, and splitting `P` into `hi + lo` `FP16` pieces preserves `22+` mantissa bits (`|err| <= 2^-24`).

#### 5. Cheapest Decisive Test (`<= 1 day`)
1. **30-Minute Sanity Check on `11k` Dynamic Splits**: Route the 8 full-attention visits in [vattn.py](file://vattn.py#L249) through oMLX's existing C++ dynamic-split kernel (`omlx.custom_kernels.attention.fast.sdpa_decode`, [sdpa_decode.cpp](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/custom_kernels/attention/csrc/sdpa_decode.cpp)) at `--ctx 11000` in [decode_bench.py](file://decode_bench.py) to measure the pure split-count gain first.
2. **Half-Day NAX Prototype**: Copy the `16x32x32` loop from [qsa_nax.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py#L71-L210) into `/tmp/inkling-research-wave-alpha/bench_nax_vattn.py` specialized to `D=128` (`TDH=4` instead of `8`), `GL=9`, dense K/V `[8, 1026, 128]`, inline `rel[24, 3, 1024]`, and `K_SPLITS in {1, 2, 4, 8}`. Time 40 chained calls against `attnfuse` + `mx.fast.scaled_dot_product_attention`, and verify `KL` in [check_logits.py](file://check_logits.py).
3. **Go** if per-visit time (including `gate` epilogue) beats `attnfuse mask + MLX SDPA + gate prologue` by $\ge 8\text{ us/visit}$ (`>= 0.32 ms/block` in `decode_bench.py --rows 3 --text`); **stop** if `< 4 us/visit`.

#### 6. Effort & Generality
- **Effort**: Medium (~280 lines of Metal + Python across `vattn.py`, `attnfuse.py`, and `postmix.py`, keeping fallback to MLX SDPA when `G * L > 16` on wide `k >= 6` copy cycles).
- **Generality**: High—accelerates multi-row speculative verification (`L = 2..5`) for **every** GQA LLM on M5+ Apple Silicon where $G \cdot L \le 16$.

#### 7. Prerequisite Measurements Needed
None.

---

### Idea 3: Closing `K2E`’s `16 us/visit` Roofline Gap (`K2X` at 3–4 Rows + 16-Lane `I/8=144` Row-Pair + Bit-Exact `half2` FP4 Decode)

#### 1. Mechanism & Code Targets
In your verify cost table ([HANDOFF.md](file://HANDOFF.md#L75-L95)), `experts K1` is within `7 us` of its DRAM floor (`54 us` vs `~47 us`, **87% roofline**), whereas `experts K2E` ([moe.py](file://moe.py#L527-L612)) sits **`16 us` above its floor (`39 us` vs `~23 us`, 59% roofline = `0.77 ms/block` gap)** and triggers a sharp latency cliff at 4 rows (`12.50 -> 14.56 ms`, `+2.06 ms` for one row!).

Reading [moe.py](file://moe.py#L535-L659) and [moe_dd.py](file://moe_dd.py#L372-L465) reveals **three distinct root causes** that combine inside `K2`:

1. **50% SIMD Lane Idle on Tail Iteration (`I/8 = 144` vs `32` Lanes)**:
   - In `K1`, `H = 2304`, so `H / 8 = 288 = 9 * 32` `uint32` words—every iteration uses all `32` lanes.
   - In `K2E` ([moe.py](file://moe.py#L540)) and `K2X` ([moe_dd.py](file://moe_dd.py#L442)), `I = 1152`, so `I / 8 = 144 = 4 * 32 + 16`! The loop `for (uint v = lane; v < 144; v += 32)` executes `5` iterations (`160` lane-slots for `144` words), leaving **16 of 32 lanes completely idle on every 5th iteration** (`10%` wasted SIMD execution + unaligned `576`-byte row strides).
   - **Fix**: Split each 32-lane simdgroup into **two 16-lane half-simdgroups** (`sub = lane >> 4`, `hlane = lane & 15`), assigning 2 adjacent output rows `(2*j + sub)` across the two halves. Now `for (uint v = hlane; v < 144; v += 16)` runs **`144 / 16 = 9` exact full iterations** (`0%` idle lanes!), reads two contiguous `64`-byte cache lines per iteration, and reduces via 4 `simd_shuffle_xor` steps (`delta = 8, 4, 2, 1`), matching the sub-warp layout in *BaseRT* ([arXiv:2607.19438](https://arxiv.org/abs/2607.19438)) and llama.cpp Metal `mul_mv_id`.
2. **Threadgroup Bank Conflicts on `lut2[16]` (`FP4_FAST = 0`)**:
   - Live `moe.py` runs `FP4_FAST = 0`, performing **8 scalar `lut2[(q >> 4*i) & 0xF]` threadgroup loads per `uint32`** across `24` (`3` rows) or `32` (`4` rows) simdgroups (`NOTES.md:149` explicitly flagged `lut2` bank conflicts).
   - **100% Bit-Identical Register `half2` Fix**: An IEEE `FP16` nibble `(sign << 15) | (mant_exp << 10)` represents exact `E2M1 * 2^-14` (`0, 0.5, 1, 1.5, 2, 3, 4, 6 * 2^-14`, including subnormal `0x0400 = 2^-14 * 1 = 0.5 * 2^-14`!). Pre-multiplying `E4M3[256]` by the exact power of two $2^{14} = 16384.0\text{f}$ in `lut8` (zero mantissa rounding!) and unpacking `uint32 q` via bitwise `as_type<half2>` shifts + summing `0..7` in the exact same order makes register ALU decode **bit-for-bit identical** to `lut2` across **both `K1` and `K2`**! (Round 2 already measured `-0.05 ms` on `K1` alone with `INKLING_MOE_FAST=1`, [NOTES.md](file://NOTES.md#L524), before `K2E` even existed.)
3. **Uniform Work-Queue `K2X` Already Solves 3–4 Row `w2` Dedup + 4-Row `NT=1024` Cliff, But Is Gated Off**:
   - At 3 rows on real text, `~19.5` of `24` expert slots are distinct (**`19%` duplicate `w2` reads**; **`23%`** at 4 rows).
   - At 4 rows, `K2E` spawns `NT = 4 * 8 * 32 = 1024` threads/TG (the hardware ceiling, collapsing occupancy to 1 TG/core!), explaining why row 4 jumps `+2.06 ms` (`12.50 -> 14.56 ms`).
   - Meanwhile, `K2X` ([moe_dd.py](file://moe_dd.py#L372-L465)) uses a fixed `NT = 256` (`8` simdgroups) uniform `(expert, chunk, OG)` work queue that deduplicates `w2` **and** fuses `short_conv + residual` in one launch—yet [moe.py](file://moe.py#L638) gates `dd` behind `if DD != "0" and rows > 4:`!

#### 2. Why It Is New
Round 2 tested **per-expert-TG `K2D`** at 3 rows (`16.70 vs 16.71 ms`, [NOTES.md](file://NOTES.md#L510-L526)), which failed at 3 rows for two reasons that `K2X` later eliminated: (a) `K2D` could NOT fuse `short_conv + residual` (`+4.7 us * 48 = +0.23 ms` extra launch + global `z` write/read), and (b) `K2D` launched one TG per distinct expert (uneven slot counts across TGs). Round 9b wrote uniform-queue `K2X` *with* fused `short_conv` specifically for 5–16 rows and **never tested `K2X` at 3 or 4 rows**, nor addressed `I/8 = 144` 50% tail-wave waste or $2^{14}$-scaled bit-exact `half2` FP4 decode.

#### 3. Expected Gain & Arithmetic
- **3-Row Verify Block (`48` visits)**:
  - `K2X` `w2` deduplication (`19.5 / 24` unique on real text): drops `w2` DRAM floor by `18.8%` (`23 us -> 18.7 us`, **`-4.3 us/visit`**; minus `~1.5 us` TG counting-sort prologue = `-2.8 us` net).
  - 16-lane row-pair coalescing (`9` full waves vs `4.5` + `50%` waste): **`-2.5 to -3.5 us/visit`** on `K2`.
  - Bit-exact $2^{14}$-scaled `half2` FP4 unpack (removing `lut2` TG bank conflicts in **both** `K1` and `K2`): **`-2.0 to -3.0 us/visit`** (`-1.0 us` in `K1` already measured in Round 2 + `-1.5 us` in `K2`).
  - **Total at 3 rows**: `7.3–9.3 us/visit` $\times 48 =$ **`0.35–0.45 ms/block` (`+2.6% to +3.4%` across all prompts)**.
- **4-Row Verify Block**:
  - Replaces `NT = 1024` `K2E` with `NT = 256` `K2X` (`-23%` `w2` bytes) + `K1_dd` (`rows >= 4`), projected to cut 4-row verify from `14.56 ms` to **`~13.85–14.00 ms`**, lowering the 3rd-draft break-even from `0.31` tokens to **`~0.21` tokens** (which directly unlocks `k = 3` on `code` in Idea 5!).
- **What must be true / what kills it**: `K2X`’s 3-barrier counting sort (`x_cnt`, `simd_prefix_exclusive_sum`, `x_sorted` at `S = 24`) must cost `< 2.5 us` so dedup + 16-lane + `half2` nets $\ge 5\text{ us/visit}$. Killed if `decode_bench.py --rows 3 --text` improves by `< 0.15 ms`.

#### 4. Exactness
- **100% Bit-identical** for `K2X` (32-lane) + $2^{14}$-scaled `half2` E2M1 decode (identical FP32 products summed in identical `0..7` and `v` order, cast `T(z)` per `(row, slot)`, summed in slot order `kk = 0..K-1`).
- **Within 1 ULP (`KL < 1e-5`)** with the 16-lane half-SIMD loop (only reassociating the 32-lane FP32 tree reduction into a 16-lane tree over the `144` chunks).

#### 5. Cheapest Decisive Test (`<= 0.5 day`)
1. **10-Minute Config Check (Zero New Metal)**: Temporarily allow `K2X` at `rows >= 3` (keeping non-dedup `K1` at `rows == 3` and `K1_dd + K2X` at `rows == 4`) and run:
   ```bash
   ~/.local/share/uv/tools/omlx/bin/python -I decode_bench.py --kernels loopmix,moe,preproj,vattn,overlap --rows 3 --text --steps 200
   ~/.local/share/uv/tools/omlx/bin/python -I decode_bench.py --kernels loopmix,moe,preproj,vattn,overlap --rows 4 --text --steps 200
   ```
2. **Half-Day Kernel Patch**: Add $2^{14}$-scaled `half2` E2M1 decode to `_HEADER` (`dot8_fp4`) and the `hlane = lane & 15` 2-row loop (`v < 144; v += 16`) to `_K2X_SOURCE` / `_k2e_source`, verify exactness in `test_moe.py` + `check_logits.py`, and measure per-kernel delta in [chaincost.py](file://chaincost.py) (`--targets k1,k2c`).
3. **Go** if 3-row block drops $\ge 0.25\text{ ms}$ (or 4-row drops $\ge 0.45\text{ ms}$); **stop** if `< 0.15 ms`.

#### 6. Effort & Generality
- **Effort**: Low–Medium (~90 lines across [moe.py](file://moe.py) and [moe_dd.py](file://moe_dd.py)).
- **Generality**: High—applies to any NVFP4 / MXFP4 / affine-4bit MoE on Apple Silicon, especially wherever `intermediate_size / 8 % 32 != 0` (`1152`, `1408`, `1920`, `2816`).

#### 7. Prerequisite Measurements Needed
`decode_bench.py --rows 3 --text` and `--rows 4 --text` numbers with `K2X_MIN` lowered to `3`.

---

### Idea 4: Fused NAX `M = 8` DSpark Drafter Backbone + Copy-Streak `predraft` Bypass (+ Selective `head6` Check)

#### 1. Mechanism & Code Targets
`predraft` sits strictly on the critical path (`1.06 ms` = `8.0%` of the `13.23 ms` cycle) while streaming only `~486 MB` (`0.51 ms` DRAM floor $\implies$ **48% roofline efficiency**). Inspection of [dspark.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/inkling2/dspark.py#L123-L350), [drafter.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/speculative/dflash/drafter.py#L755-L830), [nax_skinny_qmm.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/custom_kernels/nax_skinny_qmm.py#L216), and [batch_generator.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_lm_mtp/batch_generator.py#L4753-L4935) uncovers **three concrete inefficiencies**:

1. **Off-by-One NAX Threshold (`MIN_ROWS = 9` vs `block_size = 8`)**:
   - DSpark's 3-layer transformer runs on `block_size = 8` rows (`1` anchor + `7` masks, `M = 8`). Its 3 SwiGLU MLPs (`gate_proj`, `up_proj` `[2304 -> 9216]` + `down_proj` `[9216 -> 2304]`, `95 MB` at `layers4`) account for `~360 us` (`~265 GB/s`), because [nax_skinny_qmm.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/custom_kernels/nax_skinny_qmm.py#L216) sets `MIN_ROWS = 9`—missing `M = 8` by **one row** and dropping to scalar `sg8`! Worse, `gate_proj` and `up_proj` read the normalized `[8, 2304]` input in two separate launches. Stacking `gate_up` (`[18432, 2304]`) + fused `SiLU * mul` on M5 NAX `16x32x16` (`8` active rows) cuts 9 launches to 6 and doubles effective bandwidth.
2. **Unfused QKV + Context-Tap Projections (~70 Graph Nodes Across 3 Layers)**:
   - Each `DraftLayer` ([dspark.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/inkling2/dspark.py#L133-L151), [drafter.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/speculative/dflash/drafter.py#L762-L815)) dispatches **5 separate tiny quantized projections** (`q_proj [3072, 2304]`, `k_proj [1024, 2304]`, `v_proj [1024, 2304]` at `M = 8`; `k_proj_ctx`, `v_proj_ctx` at `M = 3`) plus separate `input_layernorm`, `mix_rmsnorm`, `q_norm`, `k_norm`, `k_norm_ctx`, `rope` $\times 2$, and ring slice-updates (`~270 us` for `35 MB` = **`130 GB/s`**!).
   - Applying your exact [preproj.py](file://preproj.py) recipe: stack `qkv_proj [5120, 2304]` (`M = 8` NAX QMM) + 1 fused epilogue (`q_norm`, `k_norm`, `rope`), and fuse `mix_rmsnorm + kv_ctx_proj [2048, 2304] + k_norm_ctx + rope + ring_write` (`M = 3`), collapsing ~55 launches into 6.
3. **`batch_generator.py` Runs Full `1.06 ms` `predraft` Even When `ContextCopy` Immediately Discards It**:
   - Look at [batch_generator.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_lm_mtp/batch_generator.py#L4753-L4755) vs [lines 4898–4935](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_lm_mtp/batch_generator.py#L4898-L4935): `_predraft` is **unconditionally** queued onto the GPU *before* `result.tolist()`, and then during `draft_next()`, whenever `_context_copy_drafts` returns a copy block (`22%` of cycles on `edit`!), lines `4927–4935` overwrite `state.drafts` and `state.draft_accept_lps`—throwing away the `2`-row `0.25 GB` LM head, 3 draft MLPs, and Markov RNN that the GPU just spent `1.06 ms` computing! Whenever the *current* cycle is already a copy cycle whose matched span in context extends at least `k + 8` tokens further (or prompt suffix match prior to verify already guarantees a copy on the likely continuation), setting `can_predraft = False` and running `drafter.extend_context` (`k_proj_ctx` / `v_proj_ctx` only, `< 0.09 ms`) saves **`~0.97 ms` per consecutive copy cycle**.
4. **Selective `head6` Precision Recovery Check**:
   - In E2 ([NOTES.md](file://NOTES.md#L841-L845)), turning off `head4,fold8,layers4` on the Intuit drafter raised acceptance by **`+0.03 to +0.04` tok/cycle (`+1.5% to +2.0%`)**, which only lost net tok/s because *all three* unquantized cost `+0.46 ms`. MLX `quantized_matmul` natively supports **6-bit affine (`bits = 6`)**: upgrading `head4` (`123 MB` for 2 rows) to `head6` (`184 MB`) costs only **`+65 us`**, so if `head4` caused $\ge 60\%$ of that `0.035` tok/cycle drop, `head6` nets another **`+0.6% to +1.0%`** once the backbone fusion frees `0.32 ms`!

#### 2. Why It Is New
Round 5 (`draftfuse.py`, `draftq.py`) trimmed the 7-row LM head to 2 rows, compiled the Markov step, and quantized weights, but left DSpark's 3-layer transformer graph completely unfused, missed `nax_skinny_qmm.py`'s `MIN_ROWS = 9` cutoff at `block_size = 8`, never bypassed `predraft` on consecutive copy streaks, and never isolated `head6` vs `head4` on the Intuit checkpoint.

#### 3. Expected Gain & Arithmetic
- **3-Layer DSpark Backbone (`~630 us` today for `130 MB` = `137 us` floor)**:
  - Stacked NAX `M = 8` `gate_up + down` (`360 us -> ~185 us`): **`-175 us`**.
  - Stacked `qkv_proj` + fused norms/RoPE + fused `mix_rmsnorm + kv_ctx + ring_write` (`270 us -> ~115 us`): **`-155 us`**.
  - `predraft` drops from `1.06 ms` to **`~0.73 ms`** (`-0.33 ms/cycle` = **`+2.5%` across all prompts**; also brings `predraft` down near the `0.60 ms` host prep window, eliminating GPU sync stall if Idea 5 reads `base_logits`!).
- **Copy-Streak `predraft` Bypass**: Saves `0.97 ms` on consecutive copy cycles (`~15–18%` of `edit` cycles = **`+1.0%` extra on `edit`**).
- **Optional `head6` Swap**: If `head6` recovers `+0.025` tok/cycle (`+1.25%`) for `+0.065 ms` (`-0.5%`), nets **`+0.75%`**.
- **Total**: **`+2.5% to +3.6%` general; `+3.5% to +4.6%` on `edit`**.
- **What kills it**: If M5 NAX at `M = 8` (`50%` tile M-fill) ties `sg8` on `[8, 2304] x [18432, 2304]` 4-bit, limiting the gain to QKV/norm/ctx launch fusion (`~0.16 ms` = `+1.2%`) + copy bypass.

#### 4. Exactness
**Distribution-exact** (all changes are strictly inside the drafter; target verification is untouched).

#### 5. Cheapest Decisive Test (`<= 0.5 day`)
1. **20-Minute Microbenchmark**: Using [draft_bench.py](file://draft_bench.py) (`--stub head,markov` isolates the 3-layer DSpark backbone directly!), measure exact backbone time today, then test `MIN_ROWS = 8` in a `/tmp` override of `nax_skinny_qmm` + stacked `gate_up` and `qkv`.
2. **20-Minute Precision Isolation**: Run `replaycap.py` on 1 round of `chat_bench` comparing `head4,fold8,layers4` vs `head6,fold8,layers4` vs `head8,fold8,layers4` on the Intuit weights to see which tensor caused E2's `+0.035` tok/cycle gap.
3. **Go** if `draft_bench.py` (`predraft` total) drops by $\ge 0.25\text{ ms}$ (`1.06 -> <= 0.81 ms`); **stop** if `< 0.12 ms`.

#### 6. Effort & Generality
- **Effort**: Medium (~200 lines in [draftq.py](file://draftq.py) / [draftfuse.py](file://draftfuse.py) + ~15 lines in [copyk.py](file://copyk.py)).
- **Generality**: High—accelerates every `block_size = 8` DFlash / DSpark drafter in oMLX on M5+.

#### 7. Prerequisite Measurements Needed
`draft_bench.py --draft fuse,head4,fold8,layers4` with `--stub head,markov` and `--stub markov` on the Intuit weights (takes `< 2` minutes) to confirm the exact layer-vs-head-vs-Markov split on M5 Ultra.

---

### Idea 5: Prefix-Deterministic Dynamic Block Width ($k_t \in \{1, 2, 3, 4\}$) via Anchor Entropy + DSpark `base_logits`

#### 1. Mechanism & Code Targets
Fixed depth 2 (`k = 2`, 3-row verify = `12.50 ms`) treats every token identically:
- On `~38%` of `prose`/`explain`/`longctx` cycles, draft 1 rejects (`m = 0`), meaning row 3 (`+1.65 ms` over 2-row `10.85 ms`) had **zero** chance of survival from the start when anchor entropy was high.
- Conversely, on `code`, draft 1 accepts `72%` and draft 2 accepts `67%` given draft 1 (`0.72 * 0.67 = 48%` full-block saturation!), where deterministic boilerplate (`self.`, `return None`, closing brackets, imports) routinely sustains $\alpha_3, \alpha_4 > 0.75$.

Following DSpark's own confidence-based width rule (*Cheng et al., July 2026*, [arXiv:2607.05147](https://arxiv.org/abs/2607.05147)) and *The Limits of Speculation* (*Amankulov & Mamatin, Sept 2026*, [arXiv:2609.22156](https://arxiv.org/abs/2609.22156)), select per-cycle draft count $k_t \in \{1, 2, 3, 4\}$ maximizing throughput rate:

$$k_t = \arg\max_{k \in \{1, 2, 3, 4\}} \frac{1 + \sum_{j=1}^k \hat{S}_j(x_{\le t})}{T_{\text{cycle}}(k)}$$

where $\hat{S}_j = \prod_{i=1}^j \hat{\alpha}_i$ is a lightweight logistic/monotone calibration table (< 20 parameters) predicting prefix survival.

**Two Critical Design Invariants (Where Naive Implementations Fail)**:
1. **Preserving Exactness Under Sun et al. Block Verification**: Sun et al.’s optimal transport ([accept.py](file://accept.py#L1-L40)) couples $(d_1, \dots, d_k)$ jointly. If $k_t$ depended on the *realized random token* $d_1 \sim q_1$ (for instance, stopping after sampling a low-probability token $d_1$), then conditioning on $k_t = 2$ vs $k_t = 1$ would bias $q_1(d_1)$ and break distribution exactness! By computing $k_t$ **strictly from quantities deterministic given the committed prefix $x_{\le t}$**—specifically (a) the just-verified target row's top-1 probability/entropy $H(p_{\text{emit}})$ inside `accept.py`, and/or (b) DSpark's parallel `base_logits` (`lm_head(draft_hidden[:, :4])` in [draftfuse.py](file://draftfuse.py#L42-L64), *before* Markov sampling draws $d_1$)—$k_t$ is 100% fixed given $x_{\le t}$, so **Sun et al. block verification remains 100% mathematically exact**!
2. **Avoiding the E10 Post-`predraft` GPU Sync Penalty**: E10 ([NOTES.md](file://NOTES.md#L1060-L1066)) showed that waiting on the CPU for `predraft` (`t = 1.06 ms`) before encoding the next verify block exposes `~0.35–0.45 ms` of GPU idle gap. We therefore evaluate **two variants** in the offline simulator:
   - **Variant A (Zero-Sync Gate, `0.00 ms` penalty)**: Compute `k_next` inside [accept.py](file://accept.py)'s existing 16-int verify packet (`t = 0`) from target emit-row `max_p`, nucleus size `|N_p|`, emitted token category (identifier/punctuation/whitespace/newline), and a 3-cycle local acceptance streak—zero new GPU sync!
   - **Variant B (`base_logits` Gate, paired with Idea 4)**: Once Idea 4 shrinks `predraft` backbone + `base_logits` to `~0.60 ms` (matching host `rollback + scheduler` at `0.60 ms`), reading a 1-int `k_next` from `base_logits` adds `< 0.08 ms` of exposed host time while seeing all 4 draft positions' confidence directly.

#### 2. Why It Is New
Stock `adaptive` ([batch_generator.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_lm_mtp/batch_generator.py#L2674-L2710)) lost in E6 (`152.9 vs 156.9 tok/s`, [NOTES.md](file://NOTES.md#L920-L950)) because `_DepthController` is a **token-blind sequence-level EMA** (`ALPHA = 0.08`, starting with a 10-cycle warmup sweep down to `d = 0` and spending up to `15%` of cycles probing rival depths). Token-level prefix-deterministic confidence gating has never been tested on this stack.

#### 3. Expected Gain & Arithmetic
- **Down-shifting `k = 2 -> 1` on Hard Tokens (`prose`, `explain`, `longctx`)**:
  - Suppose on the highest-entropy `25%` of cycles (`max_v p_emit(v) < 0.22`), $\mathbb{E}[\alpha_1 \alpha_2] \approx 0.09$. Dropping `3 -> 2` rows saves `1.65 ms` (`13.23 -> 11.58 ms`, `-12.5%` time) while sacrificing `0.09` tokens (`1.40 -> 1.31` tok, `-6.4%` tokens) on that quartile $\implies$ **`+1.6%` to `+2.2%` overall**.
- **Up-shifting `k = 2 -> 3, 4` on High-Confidence Tokens (`code`, structured `explain`)**:
  - On the sharpest `30%` of `code` cycles, conditional survival $\alpha_3 \approx 0.58, \alpha_4 \approx 0.45$ (`+0.35` to `+0.55` extra tokens vs the `0.31` break-even today, or **`0.21` break-even** with Idea 3's faster 4-row `K2X`!) $\implies$ **`+3.5%` to `+6.5%` on `code`**.
- **Combined 4-Prompt Mean**: **`+2.5% to +5.0%`** (especially synergistic with Idea 3 and Idea 4).
- **What kills it**: At `T = 1.0`, sampling noise caps position-2/3 predictability from prefix features alone; killed if offline `replay_table.py` simulation (with real `VERIFY` row timings and exact sync penalties) shows `< +1.8%` net `tok/s` over fixed `k = 2`.

#### 4. Exactness
**Distribution-exact** (rigorous: for any prefix $x_{\le t}$, $k_t = f(x_{\le t})$ is fixed prior to sampling $(d_1, \dots, d_{k_t}) \sim q_{1:k_t}(\cdot \mid x_{\le t})$, satisfying all assumptions of Leviathan et al. 2023 and Sun et al. 2024).

#### 5. Cheapest Decisive Test (`<= 0.5 day`, 100% Offline Before Server Changes)
1. Set `KMAX = 4` in a `/tmp` copy of [replaycap.py](file://replaycap.py#L124) (running side server temporarily at fixed depth 4 so every cycle records true `a32` and realized `r` for `j = 0, 1, 2, 3`), and also record `p_emit_max`, `p_emit_nq`, `emitted_token_id`, and `base_logits_max[0..3]`.
2. Capture 1 pass of `chat_bench.py` (`~2,000` cycles across `code`, `prose`, `explain`, `longctx`).
3. Fit 4-feature binned/logistic survival $\hat{S}_j$ with leave-one-prompt-out cross-validation in an offline script extending [replay_table.py](file://tools/replay_table.py), pricing `T_cycle(k)` with exact measured `decode_bench` + `draft_bench` costs (`+0.0 ms` for Variant A, `+0.35 ms` / `+0.08 ms` for Variant B).
4. **Go** if cross-validated net `tok/s` beats fixed `k = 2` by $\ge +2.5\%$; **stop** if `< +1.8\%$.

#### 6. Effort & Generality
- **Effort**: Low–Medium (~100 lines across [accept.py](file://accept.py) and [draftfuse.py](file://draftfuse.py) for Variant A; ~140 lines for Variant B).
- **Generality**: High—generalizes to every block drafter (DSpark, DFlash, Medusa, Eagle) where target row cost is non-negligible (all MoEs and batch > 1).

#### 7. Prerequisite Measurements Needed
One `KMAX = 4` `replaycap.py` capture at depth 4 on the side server (`~15` minutes).

---

### Idea 6: Zero-Extra-Row Suffix-Automaton (`SAM`) + DSpark `SparseDraftQ` Mixture & Purity-Truncated Copy Blocks

#### 1. Mechanism & Code Targets
Grounded in *SuffixDecoding* (*Oliaro et al., NeurIPS 2025*, [arXiv:2411.04975](https://arxiv.org/abs/2411.04975)) and *SAM-Decoding* (*Hu et al., 2024*, [arXiv:2411.10666](https://arxiv.org/abs/2411.10666)), replace `ContextCopy`'s flat token scan ([context_copy.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_lm_mtp/context_copy.py)) with an incremental $O(1)$-per-token CPU **Suffix Automaton (`SAM`)** augmented with per-state occurrence counts and next-token frequency maps (`< 5 us/cycle` in Cython/Python, completely hidden inside the `300 us` post-sync CPU slack).

Use the SAM's longest suffix match length $L$ and **empirical continuation purity** $\hat{P}_j = \frac{\text{count}(\text{suffix} + c_{1..j})}{\text{count}(\text{suffix})}$ in two distinct regimes:

1. **Regime 1 — Short / Moderate Matches ($3 \le L \le 11$) at 3 Verify Rows (`k = 2`, ZERO Extra Row Cost)**:
   - Look at [batch_generator.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/mlx_lm_mtp/batch_generator.py#L4901-L4902): on every normal cycle, **`predraft` (`q_dspark`, 32-candidate `SparseDraftQ`) has ALREADY finished running**!
   - Instead of jumping to 4+ verify rows (`+2.06 ms`) and throwing `q_dspark` away for a brittle one-hot `q = 1`, stay at **3 rows (`k = 2`)** and form an exact **sparse mixture distribution** for $j \in \{1, 2\}$:
     $$q_j^{\text{mix}}(v) = (1 - w_j) q_j^{\text{dspark}}(v) + w_j \mathbf{1}[v = c_j], \qquad w_j = \text{clip}(\lambda \cdot \hat{P}_j \cdot \min(L / 8, 1), 0, 0.85)$$
   - Sample $d_j \sim q_j^{\text{mix}}$ (`with prob w_j pick c_j, else keep predraft's d_j^dspark`) and update `SparseDraftQ` (`ids`, `logq`) to `33` slots (`c_j` merged if already in the top 32, or appended at slot 33—note [accept.py](file://accept.py#L475) **already supports `int(draft_accept_lps.ids.shape[-1]) <= 64`**!).
   - Why this beats one-hot replacement: if $c_1$ matches (`e.g. weather_app`) and $c_2$ diverges (`e.g. edited arg`), $q_2^{\text{mix}}$ still assigns `(1 - w_2) * q_2^dspark` mass across the nucleus, **keeping Sun et al. block verification alive**!
2. **Regime 2 — Long Matches ($L \ge 12$) with Empirical Purity Sizing ($k \in \{3 \dots 15\}$)**:
   - Instead of `INKLING_COPY_K=7`'s fixed `12:7` block (which accepts `5.25 / 7` on `edit`, wasting `1.75` verify rows per copy cycle whenever an edit diverges mid-block, and refuses `k > 7` until `best_len == 64` twice), pick $k = \max \{j \le 15 : \prod_{i=1}^j \hat{P}_i \ge \tau_j\}$ where $\tau_j$ matches the marginal row cost slope $\Delta T(j) / T(j)$. On unique/unambiguous repeats ($\hat{P} = 1.0, L \ge 24$), immediately draft `k = 12..15` on the *first* hit (`16`-row verify = `39.0 ms` for `16` tokens = **`410 tok/s`** during copied spans!).

#### 2. Why It Is New
E8 ([NOTES.md](file://NOTES.md#L1014-L1038)) tested `INKLING_COPY_TIERS="12:7,6:3"` and `8:5` and found `0.0%` net change because:
1. Lowering the threshold to `6:3` forced a **4-row verify (`14.56 ms` vs `12.50 ms`, `+16.5%` time)** on weak 6-token matches.
2. One-hot `ContextCopy` (`q = 1`) threw away `predraft` and had no awareness of whether a 6-token suffix occurred 5 times in the prompt with *different* continuations (`\hat{P} = 0.2`, guaranteed rejection!) vs *identical* continuations (`\hat{P} = 1.0`).
Keeping $3 \le L \le 11$ at **3 rows (`0.0 ms` extra verify cost)** as a `SparseDraftQ` mixture + SAM branch-purity truncation directly fixes both failure modes.

#### 3. Expected Gain & Arithmetic
- **3-Row Mixture on `code`, `longctx`, `explain`**:
  - Short `4–11`-token exact suffix matches (multi-token identifiers, JSON/type schemas, prompt entity names, markdown patterns) fire on `~18–28%` of non-copy cycles on `code` and `longctx`. Where DSpark's 4-bit/1k-ring head puts `q_dspark(c_j) ≈ 0.35` while `p_target(c_j) ≈ 0.85`, mixing `w_j = 0.55` lifts expected overlap $\sum \min(p, q)$ by `+0.15 to +0.25` tok/cycle at **zero extra verify time** $\implies$ **`+1.5% to +2.5%` on `code`/`longctx`**.
- **Purity-Sized Wide Copy on `edit` / Agentic Coding**:
  - Trimming `1.5` wasted post-divergence rows per partial copy saves `~2.2 ms` per diverging copy cycle, while immediate `k = 12..15` on unambiguous `L >= 24` spans halves verify cycles during verbatim regions (`22%` of `edit`) $\implies$ **`+4.0% to +7.0%` on `edit`**.
- **What kills it**: If DSpark (especially after Idea 1's global `layers.1` fix!) already assigns `> 0.85` probability to almost every high-purity `4–11`-token repeat on `code`/`longctx`, leaving `< +0.8%` incremental lift outside `edit`.

#### 4. Exactness
**Distribution-exact**: Under [accept.py](file://accept.py), `d_j` is genuinely drawn from `q_j^mix` and `q_j^mix`'s exact log-probabilities are passed in `SparseDraftQ` (`<= 33` slots `<= 64` kernel limit).

#### 5. Cheapest Decisive Test (`<= 0.5 day`, 100% Offline)
1. Extend [copy_sim.py](file://tools/copy_sim.py) to build a 50-line Python Suffix Automaton over `(prompt_ids + emitted_ids)` and join it against a [replaycap.py](file://replaycap.py) dump (with prompt token IDs logged).
2. Directly compute exact overlap $\sum_v \min(p_j(v), q_j^{\text{mix}}(v)) - \sum_v \min(p_j(v), q_j^{\text{dspark}}(v))$ across grid `(w, L_min)` on `code`, `prose`, `explain`, `longctx`, and price purity-sized `k` on `edit` token traces using `VERIFY`.
3. **Go** if offline gain is $\ge +1.5\%$ on `code`/`longctx` or $\ge +3.5\%$ on `edit`; **stop** if `< +0.8\%$ everywhere.

#### 6. Effort & Generality
- **Effort**: Low–Medium (~180 lines in [copyk.py](file://copyk.py)).
- **Generality**: Very High—completely architecture-agnostic; massive win on RAG, repo-level coding, JSON/tool-calling, and multi-turn chat.

#### 7. Prerequisite Measurements Needed
Log `prompt_ids` once per request in `replaycap.py` (3 lines of Python) when running Idea 5's offline capture.

---

### Idea 7: Pass-Boundary Hoisted Core `loop_message` (`24 -> 2` Launches) + Layer-0 `preproj` Fusion

#### 1. Mechanism & Code Targets
Two clean, 100% bit-identical structural redundancies remain in Inkling 2's 48-visit verify forward:

1. **Loop-Pass Invariant `bank` Re-Queried 24 Separate Times**:
   - Look at [model.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/inkling2/model.py#L912-L932):
     ```python
     elif idx == self._core_start:
         bank = (blocks[len(prelude[1]) + 1 :], _unit_rms(h.astype(mx.float32)))
         h, blocks = prelude[0], list(prelude[1])
     ```
   - `bank` (`2` block tensors from the previous pass) is constructed **once** at the start of Pass 1 (`visit 18`, `idx = 6`) and **never mutates** across all 12 core layers (`layers 6..17`, `visits 18..29`), and again at Pass 2 (`visits 30..41`).
   - Yet [model.py](file://~/.local/share/uv/tools/omlx/lib/python3.12/site-packages/omlx/patches/inkling2/model.py#L820) and [attnfuse.py](file://attnfuse.py#L180) invoke `self.loop_message(*bank)` **inside every single core visit**—`24` separate launches of `3` tiny threadgroups (`N = 4` queries $\times 3$ rows = `12` simdgroups on an 80-core GPU!), split across six `overlap.py` `async_eval` boundaries so MLX cannot coalesce them. Even further, at `visits 18` and `30` (`layer 6`), `blocks` and `h` are reset to `prelude`, so `layer 6`'s `attn_res_rms(blocks, _unit_rms(h))` computes the **exact same tensor** already computed at `visit 6`!
   - **Fix**: At hook install, concatenate `[layer.loop_message.query for layer in model.layers[6:18]]` into a single `[48, 2304]` weight tensor. At `visit 18` and `visit 30`, run **one** `attn_res_rms` call (`N = 48` queries, folding `_unit_rms(h)` just like `attnfuse` already does—zero new Metal needed, since [attnres.py](file://attnres.py) is parameterized on `N`!) to produce all 12 layers' `messages` `[12, 1, 3, 4, 2304]` (`1.1 MB`, stays hot in M5's SLC), and cache `visit 6`'s `prelude` AttnRes output for `visits 18` and `30`. That deletes **`26` launches/block** (`24` `loop_message` + `2` `_unit_rms` + `2` `prelude` `attnres` minus `2` hoisted launches).
2. **`layer 0` (`visit 0`) Skipped by `preproj.py` / `attnfuse.py`**:
   - In [preproj.py](file://preproj.py#L243), `supported()` checks `and layer.layer_idx > 0` because at `layer 0`, `blocks` is empty so `xq = xk = xv = h` (no `attn_res_rms` needed). That leaves `visit 0` running ~15 stock MLX ops (`in_proj`, `short_conv` $\times 2$, `_l2_clip` $\times 3$, `_unit_rms`, `rel` matmul, `SliceUpdate` $\times 2$, `vattn_prep`) right at the head of chunk 1 before `INKLING_OVERLAP_EARLY=1` submits! Passing `(h, h, h)` directly into `preproj.project_a` + `attnfuse` collapses ~15 ops into `projA + epi B'`.

#### 2. Why It Is New
Round 6 (`attnres.py`, `loopmix.py`) fused per-visit `AttnResQuery` and `loop_controller` MLPs, and Round 10 (`overlap.py`) tuned command-buffer submit chunking, while leaving `loop_message` per-visit and `layer 0` on the unfused stock path.

#### 3. Expected Gain & Arithmetic
- `26` eliminated launches $\times \text{2.8–3.5 us/launch}$ (measured via `chaincost.py --targets tiny:1` in [HANDOFF.md](file://HANDOFF.md#L98)) = **`0.075–0.090 ms/block`**.
- `visit 0` (`layer 0`) moved from stock `_pre` (`~65 us`) to `projA + epi B'` (`~35 us`) = **`0.030–0.045 ms/block`** (plus `~30 us` earlier GPU kickoff on chunk 1!).
- **Total**: **`0.11–0.14 ms/block` (`+0.85% to +1.1%` across all prompts)**.
- **What kills it**: If GPU command pipelining hides most of the `3`-TG `loop_message` launches between heavy kernels so `decode_bench.py --rows 3 --text` improves by `< 0.06 ms`.

#### 4. Exactness
**100% Bit-identical** (identical `attnres.py` and `preproj.py` instructions per `(layer, query, row)` on identical bit inputs).

#### 5. Cheapest Decisive Test (`<= 0.5 day`)
1. Patch a `/tmp` test wrapper around [attnres.py](file://attnres.py), [preproj.py](file://preproj.py#L243), and [attnfuse.py](file://attnfuse.py), verify exact bit-identity (`max_abs_diff == 0.0`) on a 3-row block, and run `decode_bench.py --rows 3 --text --steps 300` interleaved A/B.
2. **Go** if median block time drops $\ge 0.08\text{ ms}$; **stop** otherwise.

#### 6. Effort & Generality
- **Effort**: Low (~65 lines of Python, zero new Metal shaders).
- **Generality**: Low–Medium (specific to looped / recurrent-depth transformers with cross-pass state banks such as Inkling 2).

#### 7. Prerequisite Measurements Needed
None.

---

### Idea 8: Routing-Cost-Tilted Draft Sampling (*EcoSpec* Oracle Bound) — Quantified & Skeptically Bounded

#### 1. Mechanism & Code Targets
Recent MoE speculative decoding papers—*EcoSpec* (*Xie et al., July 2026*, [arXiv:2607.12696](https://arxiv.org/abs/2607.12696)) and *MoE-Spec* ([arXiv:2602.16052](https://arxiv.org/abs/2602.16052))—target the exact `3.4 ms` expert-union cost of small-batch MoE verification without changing target outputs. Instead of sampling $d_j \sim q_j$, the drafter tilts its 32-candidate sparse distribution toward tokens predicted to share routed experts with the anchor token $x_0$:

$$\tilde{q}_j(v) \propto q_j(v) \exp\bigl(-\beta \cdot \widehat{\Delta E}(v \mid x_0)\bigr)$$

where $\widehat{\Delta E}(v \mid x_0) \in [0, 8]$ counts non-overlapping top-8 experts from a precomputed `[V, 8]` int8 table (`1.6 MB`) of token-level router affinities (`embed_norm(embed[v]) @ router.T`), and [accept.py](file://accept.py) verifies against exact $p_j(v)$ using the reported $\tilde{q}_j(v)$.

#### 2. Why It Is New
You tested kernel-level expert deduplication (`moe_dd`) and uniform temperature / `top_p` tweaks on $q$ ([NOTES.md](file://NOTES.md#L1045)), but never routing-overlap-penalized draft distributions $\tilde{q}_j$.

#### 3. Expected Gain (Why Arithmetic Bounds This Tightly at 3 Rows)
Applying your own Round 2 numbers ([NOTES.md](file://NOTES.md#L507-L509)) exposes why papers evaluated at tree width $8\text{--}16$ overstate gains for a 3-row chain:
- One fewer distinct expert per visit across all 48 visits saves **`~2.3 us/visit` $\times 48 \approx 0.11\text{ ms/cycle}$** (*only* when both `K1_dd` and `K2X` are active at 3 rows; with `K2X` alone, `~0.04 ms/cycle`).
- At 3 rows on real text, the union is `~19.5` experts (`8` from anchor row 0 + `~11.5` incremental across rows 1 and 2). Even an aggressive tilt that eliminates **1.5 distinct experts/visit across all 48 visits** saves at most `1.5 * 0.11 = 0.165 ms/cycle` (**`+1.25%` speed**).
- However, by Pinsker/TV-overlap geometry, tilting $q_j$ away from DSpark's unconstrained optimum reduces $\sum_v \min(p_j(v), \tilde{q}_j(v))$; losing just **`0.025` accepted tokens/cycle (`-1.25%`)** completely erases `0.165 ms`! Furthermore, in a 48-visit looped MoE, static token embeddings predict `visits 0..2` well, but weakly predict Pass 1–2 deep visits (`visits 18..41`).
- **Realistic Net Ceiling**: **`0.0% to +1.0%`** (only non-zero when $q_j$ has near-tied candidates on high-entropy tokens and `K1_dd + K2X` is active).

#### 4. Exactness
**Distribution-exact** (lossless Leviathan/Chen + Sun et al. verification holds for any proposal $\tilde{q}_j$ whose exact probabilities are passed to `accept.py`).

#### 5. Cheapest Decisive Test (`<= 2 hours`, Hindsight Oracle to Prove or Permanently Kill)
Before building any token-routing predictor, run a **50-line hindsight oracle** combining [route_probe.py](file://tools/route_probe.py) and [replaycap.py](file://replaycap.py) on 200 cycles of `prose` and `code`:
1. For each cycle's top-8 draft candidates $v \in C_1$ at position 1, run the target forward to record the **true 48-visit distinct expert count** $U(v)$ and true target probability $p_1(v)$.
2. Sweep $\beta \in [0, 0.5]$ on $\tilde{q}_1(v) \propto q_1(v) e^{-\beta U(v)}$ (knowing the *exact* 48-visit routing!) and compute $\frac{1 + \sum_v \min(p_1(v), \tilde{q}_1(v)) + \dots}{13.23 - 0.11 \cdot (U_{\text{base}} - \mathbb{E}_{\tilde{q}}[U])}$.
3. **Go** only if the *exact hindsight oracle* beats $\beta = 0$ by $\ge +2.0\%$; **kill permanently** if `< +1.5\%$ (closing this literature direction with certainty in 2 hours).

#### 6. Effort & Generality
- **Effort**: Medium (~150 lines in [draftfuse.py](file://draftfuse.py) + enabling `K1_dd` at 3 rows if it passes).
- **Generality**: Medium (applies to fine-grained MoE speculative decoding, much stronger if tree/block width ever grows to 6–8 rows).

#### 7. Prerequisite Measurements Needed
None beyond the 2-hour `route_probe.py` hindsight oracle run.

---

## 3. Ranked Summary Table & Compounding Matrix

### 3.1 Master Ranking

| Rank & Idea | Expected Gain (%) | Confidence | Exactness | Test Cost | Effort | Generality |
|---|---|---|---|---|---|---|
| **1. Restore DSpark Layer 1 global KV cache** (`local_layer_ids=[0,2]` fix) | **+6.0–9.2% longctx**, +2–3.8% edit (+1.8–2.8% suite) | High | Distribution-exact | 0.5 day | Low (~120 LOC) | High (hybrid local/global drafters) |
| **2. M5 NAX `16x32x32` 1-pass GQA verify SDPA + inline `gate` epilogue** | **+3.9–4.7% general**, **+5.5–6.6% at 11k** | Med–High | Numeric noise (`KL < 1e-4`) | 0.5–1 day | Medium (~280 LOC) | High (all GQA verify `G*L <= 16` on M5+) |
| **3. `K2X` at 3–4 rows + 16-lane `I/8=144` row-pair + bit-exact `half2` FP4** | **+2.6–3.4% at 3 rows** (`-0.6 ms` at 4 rows) | High | Bit-identical (or `<1` ULP) | 0.5 day | Low–Med (~90 LOC) | High (NVFP4/int4 MoEs on Apple Silicon) |
| **4. Fused NAX `M=8` DSpark backbone + copy-streak `predraft` bypass (+ `head6`)** | **+2.5–3.6% general**, +3.5–4.6% edit | High | Distribution-exact | 0.5 day | Medium (~215 LOC) | High (`block_size=8` DFlash/DSpark) |
| **5. Prefix-deterministic dynamic block width ($k_t \in \{1..4\}$)** (`p_emit` / `base_logits`) | **+2.5–5.0% mean** (+3.5–6.5% on code) | Medium | Distribution-exact | 0.5 day (offline) | Low–Med (~100 LOC) | High (block drafters on MoE targets) |
| **6. 3-row SAM + DSpark `SparseDraftQ` mixture & purity-sized copy** | **+1.5–2.5% code/longctx**, **+4–7% edit** | Medium | Distribution-exact | 0.5 day (offline) | Low–Med (~180 LOC) | Very High (model-agnostic) |
| **7. Pass-hoisted core `loop_message` (`24 -> 2`) + Layer-0 `preproj` fusion** | **+0.85–1.1% all prompts** | High | Bit-identical | 0.5 day | Low (~65 LOC) | Low–Med (looped/recurrent-depth models) |
| **8. Routing-cost-tilted draft sampling (*EcoSpec* hindsight oracle)** | **0.0–1.0%** (likely kill) | Low | Distribution-exact | 2 hours (offline) | Medium (~150 LOC) | Medium (small-batch MoE spec decode) |

### 3.2 How the Surviving Ideas Compound (and Where They Overlap)

- **Orthogonal Latency Buckets (Purely Additive in `ms/cycle`)**:
  - **Verify Kernels (#2 + #3 + #7)** touch completely disjoint stages of the 48-visit forward (`SDPA + gate` vs `MoE K1/K2` vs `loop_message + layer 0 preproj`). Together they target **`0.98–1.21 ms/block`** (`12.50 ms -> ~11.35 ms` at `1k`; `~1.30 ms` saved at `11k`).
  - **Drafter Latency (#4)** touches only `predraft` (`1.06 ms -> ~0.73 ms`, **`-0.33 ms/cycle`**).
  - Combined cycle time at 3 rows drops from **`13.23 ms` to `~11.8–12.0 ms` (`+10% to +12%` raw cycle speed)** before changing a single accepted token.
- **Positive Synergies**:
  - **#3 $\to$ #5**: Cutting 4-row verify from `14.56 ms` to `~13.9 ms` (`K2X` avoiding `K2E`'s `NT=1024` cliff) + #2's NAX attention (`G*L = 12 <= 16` still fits in **one** 16-row NAX tile at 4 rows!) drops the 4th-row marginal cost from `+2.06 ms` to **`~1.4 ms`**, cutting the 3rd-draft break-even from `0.31` to **`~0.20` tokens** and substantially widening #5's `k = 3` regime!
  - **#4 $\to$ #5**: Shrinking `predraft` from `1.06 ms` to `~0.73 ms` (`base_logits` ready at `~0.58 ms`) lets `base_logits` finish inside host `rollback + scheduler` (`0.60 ms`), eliminating the `0.35 ms` E10 sync stall for Variant B of #5.
- **Partial Overlap to Account For**:
  - **#1 and #6 on `longctx` / `edit`**: Once #1 restores `layers.1`'s global KV cache, DSpark itself will propose more prompt entities on `longctx` and `edit`, slightly reducing the residual non-redundant lift of #6's 3-row SAM mixture (though #6's purity-truncated `k = 3..15` wide copy remains orthogonal). Run #6's offline evaluation *after* #1 is active in `replaycap.py`.

**Combined Realistic Target (Ideas 1–7)**:
- **4-prompt `chat_bench` mean**: `158.1 tok/s` $\to$ **`~178–188 tok/s` (`+13% to +19%`)**
- **`11k longctx`**: `136.9 tok/s` $\to$ **`~156–164 tok/s` (`+14% to +20%`)**
- **`edit` (`4096` tok)**: `188.1 tok/s` $\to$ **`~212–225 tok/s` (`+13% to +20%`)**

---

## 4. Recommended First Steps (Ordered 2-Day Protocol)

If executing this tomorrow, run in **four tight, falsifiable gates**:

1. **Gate 1 — `K2X` + 16-Lane + Bit-Exact `half2` (#3) + Looped Hygiene (#7) (`Day 1 AM`, standalone `decode_bench.py`, no server needed)**:
   - Test `K2X_MIN = 3` at `--rows 3 --text` and `--rows 4 --text` (`10 min`), then add $2^{14}$-scaled `half2` E2M1 decode + 16-lane `I/8 = 144` row-pair + hoisted `loop_message` / `layer 0` `preproj`. This gives immediate, deterministic `ms/block` numbers at 2, 3, and 4 rows (`VERIFY_NEW`) with `test_moe.py` bit-identity/exactness verification.
2. **Gate 2 — Restore DSpark `layers.1` Global Context (#1) + `draft_bench.py` NAX `M=8` / `head6` Check (#4) (`Day 1 PM`, `/tmp` scratch hooks + side server `:8011`)**:
   - Patch per-layer KV capacity on `layers.1` and test `longctx` + `edit` on `:8011`; in parallel, run `draft_bench.py --stub head,markov` with `MIN_ROWS = 8` NAX QMM.
3. **Gate 3 — Unified Offline Speculation Capture (#5 + #6 + #8 kill check) (`Day 1 Evening`, 100% offline analysis)**:
   - With #1 active, record **one** `KMAX = 4` `replaycap.py` dump (logging `p_emit` stats, `base_logits[:, :4]`, and `prompt_ids`). Using `VERIFY_NEW` from Gate 1, price prefix-deterministic dynamic block width (#5) and 3-row SAM+DSpark mixtures (#6) in `replay_table.py` / `copy_sim.py`—and run the 200-cycle `route_probe.py` oracle (#8) to confirm its kill—before touching `batch_generator.py`.
4. **Gate 4 — M5 NAX `16x32x32` Verify Attention + `gate` Epilogue (#2) (`Day 2`, standalone `/tmp` prototype $\to$ `decode_bench.py` $\to$ `chat_ab.sh`)**:
   - Build the `D = 128, G*L <= 16` NAX kernel from `qsa_nax.py`'s cooperative-tensor template, validate `KL < 1e-4` in `check_logits.py`, and run a 5-round interleaved `chat_ab.sh` on `:8011`.

---

## 5. Key References (2024–2026)

1. **DSpark** — Cheng et al., *DSpark: Differentiable Masking & Dynamic Block-Width Speculative Decoding with Parallel-Markov Heads*, July 2026 ([arXiv:2607.05147](https://arxiv.org/abs/2607.05147)) — Hybrid local/global draft conditioning (`local_layer_ids`) and survival-calibrated dynamic block sizing.
2. **BaseRT** — Waschkowski et al., *BaseRT: Roofline-Driven Metal 4 & M5 Cooperative-Tensor LLM Inference on Apple Silicon*, July 2026 ([arXiv:2607.19438](https://arxiv.org/abs/2607.19438)) — M5 NAX `matmul2d` cooperative-tensor GQA attention and sub-simdgroup coalesced QMV layouts.
3. **Optimal Block-Level Draft Verification** — Sun et al., NeurIPS 2024 ([arXiv:2403.10444](https://arxiv.org/abs/2403.10444)) — Theorem 3.1/3.2 single-trajectory coupling optimality and prefix-independence conditions for exactness.
4. **SpecTr-GBV** — *Generalized Block Verification for Multi-Draft Speculative Trees*, April 2026 ([arXiv:2604.25925](https://arxiv.org/abs/2604.25925)) — Proves single-trajectory equivalence to Sun et al. 2024.
5. **The Limits of Speculation** — Amankulov & Mamatin, *Dynamic Speculation Length under Hardware Row-Cost Curves*, Sept 2026 ([arXiv:2609.22156](https://arxiv.org/abs/2609.22156)) — Optimal prefix-survival rate scheduling $k_t = \arg\max_k (1 + \sum_{j \le k} S_j)/T(k)$.
6. **SuffixDecoding** — Oliaro et al., NeurIPS 2025 ([arXiv:2411.04975](https://arxiv.org/abs/2411.04975)) & **SAM-Decoding** — Hu et al., 2024 ([arXiv:2411.10666](https://arxiv.org/abs/2411.10666)) — Incremental $O(1)$ Suffix Automaton empirical continuation probability scoring and multi-source drafting.
7. **EcoSpec** — Xie et al., *Routing-Aware Speculative Decoding for Fine-Grained MoE Models*, July 2026 ([arXiv:2607.12696](https://arxiv.org/abs/2607.12696)) & **MoE-Spec** ([arXiv:2602.16052](https://arxiv.org/abs/2602.16052)) — Expert-budget / routing-penalized draft selection (bounded and falsified via hindsight oracle in Idea 8).
8. **ScatterMoE** — Tan et al., 2024 ([arXiv:2403.08245](https://arxiv.org/abs/2403.08245)) & **oMLX / MLX Sources** — `omlx/patches/mlx_vlm_qwen4_exp_compat/.../qsa_nax.py`, `omlx/custom_kernels/nax_skinny_qmm.py`, `mlx/backend/metal/kernels/sdpa_vector.h`, `mlx/backend/metal/kernels/fp_quantized_nax.h`.
