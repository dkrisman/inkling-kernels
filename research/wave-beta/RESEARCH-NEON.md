# Wave Beta Research Report — NEON

**Date:** 28 November 2026  
**Target:** Lossless single-stream decode of `mlx-community/Inkling-2-Mini-oQ4e-mtp` on Mac Studio M5 Ultra (512 GB unified memory, 80 GPU cores, macOS 27.2, oMLX 0.8.3, MLX 0.32.4).  
**Base commit:** `this repository` @ `ab68831` (untouched; all edits and tests ran in `neon-scratch/inkling-kernels`).  
**Deliverable patch:** [`neon-scratch/neon-wave-beta.patch`](file://~/src/inkling-research/wave-beta/neon-scratch/neon-wave-beta.patch) (dry-run verified with `git -C this repository apply --check`, 0 errors; all new paths env-gated).

---

## Ranked Proposals (Expected Gain per Day of Work)

| Rank | Idea | Expected / Measured Gain | Effort (days) | Fidelity Class | Confidence & Why |
|---|---|---|---:|---|---|
| **1** | **NEON Verify Stack (built & patched):** vectorized `gated_oproj` (`op_fast1024`) + bit-exact BF16 `router_weight` (`PR_BF16`) + post-gate `K2E_HALF=4` + Python `HOST_DIET` | **Measured `-2.49% ± 0.29%` ms/cycle** (`+2.10% ± 0.72%` live chat tok/s, `+2.55%` cycle-implied; block `-0.34 / -0.23 / -0.38 ms` at 2 / 3 / 4 rows) | **0.1** (patch ready) | **Bit-identical** (`HOST_DIET`, `PR_BF16`, 208/208 `depthgate`, `ROWS=8` fallback) + **within model noise** (`op_fast` + `K2E_HALF`: KL `8.89e-4` vs stock, below live's `1.4e-3`) | **Very high (Measured).** 8.6σ live cycle-time drop across 4 interleaved side-server rounds (8 runs/prompt/arm, 4/4 rounds won), `0` dense redraws, all unit/fidelity tests pass. |
| **2a** | **Depth-gate threshold retune for NEON's cheaper 4th row** (`HMAX=3.06, H3MAX=2.36`) | **+0.20% mean** (**+0.70% prose**) over live `(2.8, 1.7)` (5-fold CV on `cap-depth3-big`, 30,438 cycles) | **0.1** (env only) | **Exact in distribution** | **Medium-High.** 4/5 CV folds pick `(3.06, 2.36)` identically once NEON cuts `r4` by `-0.14 ms`; zero code risk. Small mean effect needs 4–8 rounds of `ab_host.sh` (prose-focused) to confirm live. |
| **2b** | **Prefix-prob + Online-EMA Depth Gate** (`H, qmax, pq0, pq1` + request EMA) | **+0.38% mean** (**+1.04% prose**) over live `(2.8, 1.7)` (5-fold CV on `cap-depth3-big`) | **0.5** | **Exact in distribution** (proved to `1.7e-16` under Sun et al. block verify) | **Medium-High.** Uses only legal sparse-$q$ prefix draws $q_0(d_0), q_1(d_1)$ (never $q_i(d_i)$); lifts $P_3$ $R^2$ from `0.294 -> 0.379` (`0.172 -> 0.204` on prose). Needs live A/B to separate from ~0.7% tok/s noise. |
| **3** | **Native C++ MLX Verify Layer Primitive / Compiled `attnfuse` (`Neon 9`)** | **+2.5% to +4.0%** (`-0.30 to -0.50 ms/cycle` live GPU idle recovery) | **2.5–3.5** | **Bit-identical** (same Metal kernels, fewer MLX graph nodes / C++ dispatch) | **High on mechanism, Medium on live gain.** Live Metal System Trace proves `608–838 us/cyc` (`4.54–6.56%`) GPU idle from host commit latency across 16 CBs/cycle; after NEON's `-0.53 ms` host cut, `5.51 ms` host forward CPU remains (`2.06 ms` MLX C++ graph build + `3.46 ms` Metal encoding). |
| **4** | **Wide-Grid 8-Bit `lm_head` + Fused Softcap/Vocab-Bias Tail** (Question C) | **+0.4% to +0.8%** (`-0.05 to -0.10 ms/cycle`) | **1.0** | **Within model numeric noise** (KL `< 1.4e-3`) | **Low-Medium.** `lm_head` (`201024 × 2304`, 492 MB, `0.46–0.49 ms`) exceeds SLC and already runs near ~1,000 GB/s DRAM bandwidth; ceiling is mainly fusing `_logit_tail` and avoiding MLX dispatch overhead. |
| *Parked* | **Drafter distillation / stronger DSpark checkpoint** *(training — parked by owner)* | **+10% to +25%** (closing gap from `1.96–2.43` toward `2.6–3.2` tok/cycle) | **5+** | **Exact in distribution** | **High.** With kernel micro-architecture near M5 Ultra's occupancy/bandwidth floor and only ~0.4–0.5 ms left in host idle, drafter acceptance is the only remaining >10% lever. Revisit if training budget opens. |

---

## Key Architectural Findings Governing Wave Beta

Before detailing each proposal, three empirical findings established during this wave narrow the design space sharply:

1. **The M5 Ultra Occupancy Law (validated across 5 kernel families).** On the 80-core M5 Ultra, small-to-medium weights (`K2E` duplicate experts, `router_weight` 1.18 MB, `loopmix` 1.77 MB, GQA `K/V`) hit in L2/SLC across concurrent threadgroups. **Every** kernel rewrite that shrinks grid/simdgroup parallelism to share weights across rows loses in the real serial verify chain:
   - `K2D` expert-dedup (`+0.22 to +1.37 ms`),
   - Split-K M5 NAX verify attention (`+0.70 to +0.87 ms` at 1k; `+0.18 to +0.22 ms` at 11k full-only),
   - `A2-oproj` small-grid (`+0.13 to +0.79 ms`),
   - row-shared `loopmix` (`+0.42 to +0.68 ms`),
   - row-shared `postmix.PR` (`+0.18 to +0.36 ms`).  
   Wins come only from **preserving full grid parallelism ($\ge 2{,}000$ simdgroups)** while **(a)** eliminating a dependent kernel launch + intermediate buffer (`op_fast1024`), **(b)** halving DRAM bytes without shrinking the grid (`PR_BF16`), or **(c)** removing SIMD tail waste (`K2E_HALF` at `rows >= 4`).

2. **450+ GB RAM Surplus Verdict.** Pre-dequantizing 4-bit/8-bit weights to BF16/FP8 loses strictly on DRAM bandwidth (2×–4× bytes vs ~650–1,060 GB/s sustained). Even zero-extra-byte repacks (`w2` co-located `blk128` 3.82 GB; `w13` `uint4`-paired gate+up 7.64 GB) tied or lost to raw contiguous rows due to extra address math and register pressure (`BRIEF.md` item 2). Extra RAM does not accelerate single-stream decode on Inkling-2-Mini.

3. **Full Block Accounting & Resolution of the 11k Long-Context `+1.07 ms` Mystery (Questions D & H).**
   - Unhooked verify block components measured cold/dup-dep (`neon-scratch/full_accounting.py`): `attn.output` (`48` calls) = **`0.77–0.79 ms`** (`16.1–16.4 us/call`), `epi2` (`39` calls) = **`0.18–0.23 ms`**, `sdpad_sl` (`39` calls) = **`0.62–0.70 ms`**, `sdpad_full` (`8` calls) = **`0.19–0.26 ms` at 1k / `0.56–0.78 ms` at 11k**, `layer0_pre` = `0.06 ms`, accounting for **94–96%** of the verify block.
   - **Long-context `+1.07 ms` explained (`trace-live/tr-live-{prose,longctx}.xml`, depth-2 median across 16 CBs/cycle):** `prose` GPU = `11,684 us` vs `longctx` GPU = `12,790 us` (`+1,106 us`). Pure-sliding CBs (CBs 5, 8, 11; 4 sliding visits each) grew `+53 / +52 / +47 us` (`~+12.5 us/visit` because `prose` has ~200 ctx vs `longctx`'s full 1,024 sliding window → **`~+450 us`** across 40 sliding visits). Full-attention CBs (8 CBs, each 3 sliding + 1 full) grew `+101 to +128 us` (mean `+116 us`; subtracting 3 sliding visits `~38 us` leaves **`+78 us/full-visit × 8 = +624 us`**), matching `360 MB` of 11k KV reads at ~680 GB/s DRAM floor + `vattn_prep`. **There is no 360 MB `KVCache` refcount-copy bug in the live server** (`KVCache.update_and_fetch` is in-place when unreferenced; an extra Python reference to `c.keys` would add `+0.64–0.74 ms`, confirmed in `full_accounting.py`).

---

## Idea 1: NEON Verify Stack (`op_fast1024` + `PR_BF16` + Post-Gate `K2E_HALF=4` + `HOST_DIET`)

### Mechanism
Four orthogonal, independently verified improvements stacked in [`neon-scratch/neon-wave-beta.patch`](file://~/src/inkling-research/wave-beta/neon-scratch/neon-wave-beta.patch), all opt-in via environment variables so default behavior is unchanged:

1. **Vectorized `gated_oproj` (`INKLING_POSTMIX_OPROJ=1`, `postmix.py`):** Replaces the two-kernel `attn.output` path (`compiled sigmoid+transpose` + `row_exact_qmv` `o_proj`, `0.77–0.79 ms` across 48 visits) with `_OP_FAST_SOURCE` (`TG=1024`, `NSG=32`, `72` TGs = `2,304` simdgroups, `1` output channel per simdgroup). Uses `bfloat4` vectorized `att` and `gate` loads into `threadgroup bfloat xs[L][IN]`, `as_type<uchar4>` 8-bit weight unpacking + `dot()` + `fma(sc, dd, bi * xs_sum)`, eliminating 48 compiled dispatches/block (`-0.13 ms` Metal encoding CPU) and saving `-0.20 to -0.29 ms` GPU time. Guarded by `L * HQ * D * 2 <= 32768` (`L <= 5`) so wide `copyk` blocks (`L = 8`) fall back bit-identically to stock `attn.output`, and `oproj_ok` verifies `n_heads % 4 == 0 and d_rel % 4 == 0` for 8-byte `bfloat4` alignment on all 24 layers.
2. **Bit-Exact BF16 Router Weights in `postmix.PR` (`INKLING_POSTMIX_PR_BF16=1`, `postmix.py`):** Verified all **24/24 layers'** FP32 `router_weight` tensors are **100.000% bit-exact BF16 (`max_err = 0.00e+00`)**. At install time `postmix.py` verifies `mx.array_equal(rw.astype(mx.bfloat16).astype(mx.float32), rw)` per layer and caches `_router_weight_bf16`, reading `bfloat4` (`float4(wr4[i])`) in `_pr` without changing grid size or FP32 accumulation order. Halves router DRAM reads (`56.6 -> 28.3 MB/block`), saving **`-0.05 to -0.07 ms`** with **100% bit-identical output**.
3. **Post-Gate `K2E_HALF=4` (`INKLING_MOE_K2E_HALF=4`, `moe.py`):** Existing `K2E_HALF` (16-lane rows instead of 32-lane) was `+0.03 to +0.06 ms` slower at `rows = 2, 3` but **`-0.13 to -0.15 ms` faster at `rows = 4`**. Compiling both `_k2e` and `_k2e_half` and dispatching `_k2e_half` only when `rows >= 4` AND `layer.layer_idx >= max(2, GATE_VISIT)` captures 46/48 visits (96%) of the 4th-row win while keeping pre-gate visits `0..1` on identical 32-lane reduction order across `rows = 2, 3, 4` — preserving **208/208 bit-identity** between narrowed and plain blocks in `test_depthgate.py`.
4. **Python Host Diet (`INKLING_HOST_DIET=1`, `attnfuse.py`, `preproj.py`, `overlap.py`):** Caches hot module refs, flat per-layer attribute tuples (`_af_fast`, `_pp_proj_fast`, `_pp_ai_fast`) eliminating ~1,400 `nn.Module.__getattr__` lookups/block, template lists, `cache_layout()`, `visit_caches()`, `_omlx_mtp_row_exact_verify`, a pre-resolved `Inkling2TextModel` schedule loop, and a fast `mtp_partial_rollback` (which delegates cleanly to `depthgate.rollback` whenever `depthgate._PENDING` is active). Cuts forward host CPU by **`-0.37 ms`** alone and **`-0.52 to -0.53 ms`** combined with `op_fast1024`, with **100% bit-identical output**.

### Measured Numbers

**A. Component Isolation (zero-drift 50-block snapshots, `neon-scratch/test_pr_bf16.py`, `task-390`, `task-449`):**
- `PR_BF16` alone: `11.59 -> 11.52 ms` (`-0.07 ms`, 3r), `13.05 -> 13.01 ms` (`-0.04 ms`, 4r), `10.29 -> 10.26 ms` (`-0.03 ms`, 2r), `bit_eq = True`.
- `op_fast1024` alone: `11.59 -> 11.36 ms` (`-0.23 ms`, 3r), `13.05 -> 12.88 ms` (`-0.17 ms`, 4r), `10.29 -> 10.00 ms` (`-0.29 ms`, 2r); beats old `postmix.oproj` (`-0.04 to -0.05 ms` additional) and every `A2-oproj` / `NAX-op` variant (`neon-scratch/test_oproj_v2.py`).
- `K2E_HALF=4` added at 4 rows: `12.79 -> 12.64 ms` (`-0.15 ms`, 4r); in `test_depthgate.py --time` (post-gate layers `>= 2`): `wide j=3` drops `12.84 -> 12.71 ms` (`-0.13 ms`).
- `HOST_DIET` + `op_fast1024` host CPU (`task-449`, 3r): `host_fw` drops **`6.03 -> 5.51 ms` (`-0.52 ms`)** (`py_build 2.44 -> 2.06 ms`, `async_eval 3.59 -> 3.46 ms`).

**B. Interleaved In-Model Verify Block A/B (`tools/inmodel_ab.sh`, 2 rounds per row width, [`neon-scratch/inmodel-ab-neon.txt`](file://~/src/inkling-research/wave-beta/neon-scratch/inmodel-ab-neon.txt)):**

| Rows | `live` (r1 / r2 / mean) | `neon` (r1 / r2 / mean) | Delta |
|---:|---:|---:|---:|
| **2** | 10.39 / 10.43 / **10.41 ms** | 10.08 / 10.06 / **10.07 ms** | **-0.34 ms (-3.27%)** |
| **3** | 11.67 / 11.62 / **11.65 ms** | 11.44 / 11.40 / **11.42 ms** | **-0.23 ms (-1.93%)** |
| **4** | 13.15 / 13.15 / **13.15 ms** | 12.78 / 12.76 / **12.77 ms** | **-0.38 ms (-2.89%)** |

*(4th-row marginal cost drops `1.50 -> 1.35 ms`, `-0.15 ms` / `-10%`.)*

**C. Live Interleaved Side-Server Chat A/B (4 rounds × 2 runs = 8 runs/prompt/arm; [`neon-scratch/ab-neon/analysis.txt`](file://~/src/inkling-research/wave-beta/neon-scratch/ab-neon/analysis.txt)):**
Command:
```bash
OUT=~/src/inkling-research/wave-beta/neon-scratch/ab-neon RUNS=2 \
  tools/ab_host.sh 4 "live:" \
  "neon:INKLING_HOST_DIET=1 INKLING_POSTMIX_OPROJ=1 INKLING_POSTMIX_PR_BF16=1 INKLING_MOE_K2E_HALF=4"
python -I tools/ab_analyze.py ~/src/inkling-research/wave-beta/neon-scratch/ab-neon live
```

| Prompt | `live` tok/s | `neon` tok/s | `live` ms/cyc | `neon` ms/cyc | `ms/cyc` Δ | `tok/s` Δ |
|---|---:|---:|---:|---:|---:|---:|
| `code` | 200.2 ± 2.1 | **201.2 ± 2.1** | 12.44 ± 0.06 | **12.01 ± 0.04** | **-3.4%** | +0.5% *(tok/cyc -3.0% noise)* |
| `prose` | 170.2 ± 1.8 | **174.2 ± 1.8** | 11.68 ± 0.05 | **11.43 ± 0.04** | **-2.2%** | **+2.4%** |
| `explain` | 169.8 ± 2.4 | **175.0 ± 1.2** | 11.77 ± 0.07 | **11.52 ± 0.05** | **-2.2%** | **+3.1%** |
| `longctx` | 155.0 ± 0.8 | **158.9 ± 1.4** | 12.65 ± 0.04 | **12.38 ± 0.05** | **-2.2%** | **+2.5%** |
| **Mean** | — | — | — | — | **-2.49% ± 0.29% (8.6σ)** | **+2.10% ± 0.72%** |

- `tok/cycle` change: `-0.44% ± 0.92%` (statistically zero); depth-gate shares identical (`30/44/27%` vs `30/45/26%` over 8,000 cycles; `dense redraws: 0`).
- Live `probe3` host `build` fell **`6.29 -> 5.76 ms` (`-0.53 ms`, `-8.4%`)** in all 4 rounds; NEON beat `live` on mean tok/s in **4/4 rounds** (`173.5->176.6`, `174.6->176.5`, `173.9->179.6`, `173.3->176.7`).
- *Why this succeeded where E14's old `gated_oproj` (`-0.10 ms`) stalled in chat:* `op_fast1024` + `PR_BF16` + `K2E_HALF=4` delivers `-0.23 to -0.38 ms` GPU reduction (2.5–3.8× larger) **paired** with `-0.53 ms` host CPU reduction (`HOST_DIET` + 48 fewer dispatches), so the GPU win is not eaten by host-late stalls.

### Fidelity & Regression Tests Passed
- `check_logits.py --kernels $LIVE_KERNELS` (256 steps vs stock): **top-1 agree 98.8%, mean KL `8.89e-04`** (better than live stack `1.4e-3` and stock prefill `1.31e-3`).
- `test_depthgate.py --time`: **208/208 arrays bit-identical** on both `4->2` and `4->3` narrowing, **PASS** (`plain 10.00 / 11.33 / 12.71 ms`; `gated 10.13 / 11.43 / 12.71 ms`).
- `neon-scratch/verify_neon_exact.py`: `HOST_DIET + PR_BF16` is **100% bit-identical (`0.000e+00`)** on `ROWS=2, 3, 4, 8`; full stack has `mean KL 2.5–3.3e-4` vs live on `ROWS=2, 3, 4` and **bit-identical (`0.000e+00`)** fallback on `ROWS=8` (`copyk`).
- `test_k2c.py`, `test_attnfuse.py`, `test_preproj.py`, `test_overlap.py` (`neon-scratch/regression_tests.txt`): all **PASS** (`0` non-identical logits in `test_k2c` & `test_attnfuse`; `140/140` bit-identical across `EVERY=1,4,8` in `test_overlap`).

### Test Plan & Kill Condition
Already tested end-to-end. Before merging into `this repository`, apply [`neon-wave-beta.patch`](file://~/src/inkling-research/wave-beta/neon-scratch/neon-wave-beta.patch) and run one `CB_ARGS="--prompts edit --max-tokens 4096"` A/B round to confirm copy-heavy edit prompts show the expected ~+2% speedup. **Kill condition:** any regression on `edit` prompts or `check_logits.py` KL > `1.4e-3`.

---

## Idea 2: Depth-Gate Retune (`3.06, 2.36`) & Prefix-Prob + Online-EMA Gate (Question G)

### Mechanism
Two staged, distribution-exact upgrades to `depthgate.py`:
- **2a (Zero-code threshold retune):** Because Idea 1 lowers the marginal 4th-row cost `r4` by `-0.14 to -0.15 ms` (`1.49 -> 1.35 ms`), keeping 3 drafts pays on more moderate-entropy cycles. Refitting the existing `sum` rule (`H0+H1 <= a`, `H0+H1+H2 <= b`) shifts `(2.80, 1.70)` to **`(3.06, 2.36)`**.
- **2b (Legal prefix-prob + online-EMA gate):** `depthgate.py` currently reads only $H_0, H_1, H_2$. Under Sun et al. block verification, deciding whether to verify draft $d_2$ may legally read **$q_0(d_0)$** (the draft probability of the *already-drawn* prefix token $d_0$), and deciding $d_3$ may legally read **$q_0(d_0)$ and $q_1(d_1)$** — never $q_i(d_i)$ of the token being decided — plus a per-request online EMA of past cycles' `(m, H0, min(1, r0))`. All inputs are already present in `SparseSteps` (`q._logq`, `q._ids`, `state.drafts`) with zero extra GPU passes. A small ridge-fitted linear predictor for $(\hat P_2, \hat P_3)$ chooses $j \in \{1, 2, 3\}$ maximizing $\hat{\text{tok}}(j) - \lambda \cdot \text{ms}(j)$.

### Numbers It Rests On
- **Formal exactness proof (`neon-scratch/check_pq_exact.py`, extending `tools/check_variable_depth.py`):** Exhaustive enumeration across 40 dense + 40 sparse random prefix-dependent $(p, q)$ tables gives **`max |P - target| = 1.1e-16 to 1.7e-16` (EXACT)** for both token-wise and Sun et al. block verification when reading prefix $q_0(d_0), q_1(d_1)$; negative control peeking at current $q_i(d_i)$ fails at **`8.0e-2 to 8.5e-2`**.
- **5-fold request-grouped CV on `cap-depth3-big` (30,438 cycles, 60 requests; `tools/gate_fit.py` & `neon-scratch/analyze_gate.py`, `task-522`, `task-559`):**
  - Under E21 costs: live `(2.8, 1.7)` = `+3.78%` (`prose +0.38%`); `sparse q + pq + EMA [d1..3]` = **`+4.08%`** (`+0.30%` mean, **`prose +1.30%`, `+0.92%`**).
  - Under **NEON costs** (`base - 0.32 ms, r4 - 0.14 ms`):
    - Live `(2.8, 1.7)` rises to **`+4.11%`** (`code +5.79, prose +0.60, explain +2.44, longctx +3.87, edit +7.84`).
    - **2a `sum` refit `(3.06, 2.36)`** (4/5 folds pick exact `3.06, 2.36`): **`+4.31%`** (`+0.20%` mean; `code +5.9, prose +1.3, explain +2.7, longctx +4.0, edit +7.7` — **prose +0.70%**).
    - **2b `sparse q + pq + EMA [d1..3]`**: **`+4.49%`** (`+0.38%` mean; `code +5.95, prose +1.64, explain +2.90, longctx +4.18, edit +7.79` — **prose +1.04%**; $R^2$ on $P_3$ jumps `0.294 -> 0.379`, prose `0.172 -> 0.204`).
    - Oracle `{1, 2, 3}` upper bound: `+11.48%` (prose `+9.21%`) — confirming that most of the remaining prose gap is inherent drafter-target mismatch, not unexploited entropy features.

### Test Plan
1. Test **2a** first (0 code): `OUT=~/src/inkling-research/wave-beta/ab-gate-retune2 RUNS=2 tools/ab_host.sh 6 "neon:..." "neon_retune:... INKLING_GATE_HMAX=3.06 INKLING_GATE_H3MAX=2.36"` (6 rounds to resolve prose ±0.5%).
2. Implement **2b** in `depthgate.py` (~60 lines: extract `pq0, pq1` from `q._logq` & `drafts` inside `_score_entry`, update per-request EMA in `cycle()`), verify with `test_depthgate.py` + `check_pq_exact.py`, then run 6-round `ab_host.sh` against **2a**.

### Kill Condition
Live 6-round `ab_host.sh` shows `< +0.2%` pooled tok/s gain or `< +0.5%` on `prose`, or `code` regresses `> 0.5%` from keeping 3rd drafts too aggressively.

---

## Idea 3: Native C++ MLX Verify Layer Primitive / Compiled `attnfuse` (`Neon 9`, Question E)

### Mechanism
Our live Metal System Trace (`neon-scratch/trace_live.sh`, `neon-scratch/dump_cycle.py`) and host decomposition (`neon-scratch/profile_host.py`, `task-156`, `task-449`) prove why host overhead is now the single largest remaining non-training bottleneck:

1. **Live GPU idle is 5.55% (`608–838 us/cycle`):**
   - `code`: `608 us/cyc` (**4.54%**), `prose`: `682 us/cyc` (**5.47%**), `explain`: `838 us/cyc` (**6.56%**), `longctx`: `705 us/cyc` (**5.21%**).
   - Over 80% of idle time is host-late gaps (`227–339 us/cyc` waiting for host commit + `277–362 us/cyc` Metal `commit->GPU start` latency across 16 CBs/cycle).
   - **Exact cycle timeline (`dump_cycle.py` cycle 10):** `predraft` GPU takes only **`977 us`**, while host post-sync (`sync + rollback 280 us + outside Python 350–480 us + visits 0–1 build ~450 us`) takes `~1,150 us`, causing a **~350 us head-of-cycle GPU drain** every cycle, plus a second drain after visit 2 (`EARLY=1,2`) when the gate reads entropies and host builds visits 3–4.
   - *(Note on E23's `1.7 ms` pipelined gap: `neon-scratch/true_gpu_and_accounting.py` proved `1.7 ms` was an artifact of unlinked `pipe(n)` overlapping adjacent blocks. The true serial-linked standalone host gap at 1k is `+0.23 ms` (2r), `+0.47 ms` (3r), `+0.13 ms` (4r); live server idle is larger (`0.61–0.84 ms`) because of post-sync rollback/outside Python + `depthgate` mid-forward read.)*
2. **Where the remaining `5.51 ms` host forward CPU sits after Idea 1 (`task-449`):**
   - **`2.06 ms` MLX C++ graph construction** (`attnfuse` runs eagerly outside `mx.compile`, creating ~470 MLX array/primitive nodes per forward, and `overlap.py` cannot reduce `EVERY=4` without increasing head-of-cycle latency: `E=6` `+0.05 ms`, `E=8` `+0.27 ms`).
   - **`3.46 ms` MLX Metal encoding** (`~10 us/dispatch × ~350 dispatches`, invariant to `async_eval` count — `14` vs `10` vs `8` `async_eval` calls gave `3.69 / 3.68 / 3.61 ms`).
3. **Architecture of `Neon 9`:** Move the sliding-visit loop (`preproj -> _epi -> sdpa_decode -> postmix -> moe`) into either **(a)** an MLX C++ extension (`mlx::core::Primitive` / C++ dispatch function calling the existing Metal pipeline states directly into one `MTLCommandBuffer` per 4–8 visits, bypassing Python and MLX graph construction/eval), or **(b)** making `attnfuse` traceable under `mx.compile` (removing in-place Python cache-list mutation by passing `(kb, vb, prm)` explicitly) plus a fused C++ encode path. Cutting host build + encode from `5.51 ms` to `< 1.5 ms` and post-sync outside+rollback from `0.70 ms` to `< 0.25 ms` allows visit 0 to commit **before** `predraft` (`977 us`) finishes on the GPU, eliminating both the head-of-cycle drain and mid-verify commit-to-start bubbles.

### Numbers It Rests On
- Live Metal traces: [`neon-scratch/trace-live/`](file://~/src/inkling-research/wave-beta/neon-scratch/trace-live) (`tr-live-{code,prose,explain,longctx}.{trace,xml,offset}` + `ev/`, parsed by `neon-scratch/dump_cycle.py`).
- Host CPU & overlap sweep: `neon-scratch/profile_host.py` (`task-156`), `neon-scratch/true_gpu_and_accounting.py` (`task-177`), `task-449` (`live 6.03 -> neon 5.51 ms`).
- **Expected gain estimate:** Recovering ~65–80% of the remaining ~450–600 us/cycle post-NEON GPU idle yields **`-0.30 to -0.50 ms/cycle` (`+2.5% to +4.0%`)** on top of Idea 1 (and also unlocks `Fable 7`-style drafter cuts once host post-sync drops below `977 us`).

### Test Plan
1. Prototype a C++ MLX extension (or `mx.compile`-clean sliding visit) for visits `0..5` first (the head-of-cycle critical path!) and measure host build via `INKLING_PROBE=3` + `trace_live.sh` / `dump_cycle.py`.
2. Confirm bit-identity via `test_attnfuse.py`, `test_depthgate.py`, and `check_logits.py`.
3. Validate live with 4-round `tools/ab_host.sh` and re-trace with `trace_live.sh` to verify GPU idle drops from `~5%` to `< 1.5%`.

### Kill Condition
If MLX's internal `CommandEncoder` synchronization or `sdpa_decode` dispatch prevents encoding visits `0..1` in `< 200 us` (so head-of-cycle still arrives after `predraft`'s `977 us`), or if a C++ extension cannot cleanly interoperate with oMLX's `MTLCommandBuffer` stream without an extra sync barrier.

---

## Idea 4: Wide-Grid 8-Bit `lm_head` + Fused Softcap/Vocab-Bias Tail (Question C)

### Mechanism
`lm_head` (`201,024 × 2,304`, 8-bit `gs=64`, `492.1 MB`) runs stock MLX `msg` QMM (`0.46–0.49 ms`) followed by a separate compiled `_logit_tail` kernel (`tanh(x / softcap) * softcap + vocab_bias`). Applying `op_fast1024`'s wide-grid, high-occupancy design (`TG=1024`, `32` output rows/TG → `6,282` TGs, `as_type<uchar4>` + `bfloat4` `xs[L][2304]` staged in TG memory = `18.4 KB` at `L=4`) with softcap + `row < unpadded_vocab_size ? v : -inf` fused into the epilogue removes `_logit_tail`'s full `201k × L` read/write round-trip (`3.2 MB` at `L=4`) and matches `op_fast1024`'s instruction efficiency.

### Numbers It Rests On
- `lm_head` dimensions and size verified in `neon-scratch/test_oproj_inmodel.py` (`(201024, 576)` uint32 = `492.1 MB`, 8-bit `gs=64`).
- `BRIEF.md` chaincost: `0.464 ms` (3r) / `0.489 ms` (4r). At `492.1 MB`, raw DRAM bandwidth (~1,000–1,060 GB/s on M5 Ultra) puts a hard physical floor at **`~0.46 ms`**, so unlike `o_proj` (7.5 MB, SLC/launch-heavy) the realistic ceiling is **`0.05–0.10 ms`** (fusing `_logit_tail` + eliminating `msg` overhead at 4 rows).
- Our NAX skinny QMM test on `lm_head` (`neon-scratch/test_proj_nax.py`) confirmed NAX does not beat stock `msg` at `L = 2..4`; any attempt must use the `op_fast1024` SIMT wide-grid layout.

### Test Plan
Benchmark standalone cold vs stock `lm_head + _logit_tail` on `L = 2, 3, 4` (with `vocab_size = 201024, unpadded = 200058`), check `check_logits.py`, then verify in-model with `ROWS=3` and `ROWS=4` `tools/inmodel_ab.sh 2`.

### Kill Condition
In-model `inmodel_ab.sh` gain `< 0.05 ms` at `ROWS=3` and `< 0.08 ms` at `ROWS=4`.

---

## Checked and Dropped (Do Not Repeat)

Every item below was implemented or analyzed on real data and decisively killed with measured numbers:

| Idea / Question | What Was Tested | Measured Result | Why It Lost (Root Cause) | Script / Log |
|---|---|---|---|---|
| **K2D single-kernel expert dedup** (Q. A) | 32-lane, 16-lane, 8-lane sub-SG (`K2D-s8`), `NSG=4..24`, `O=4..16`, `G=1..2`, with/without 3.82 GB co-located `w2+s8` (`blk64`/`blk128`) & `half2` FMA | Bit-exact (`max_diff=0`), but **`+0.22 to +1.37 ms`** at 3r (`11.75–12.90` vs `11.53 ms`) and **`+0.23 to +1.92 ms`** at 4r (`13.45–15.14` vs `13.22 ms`) | Shrinking TG/grid parallelism to deduplicate experts cuts occupancy on 80 cores; duplicate experts in live `K2E` already hit L2/SLC. | `neon-scratch/test_k2d.py`, `test_k2_fast.py`, `test_k1_k2_v2.py` |
| **K1G sub-simdgroup + `uint4`-paired gate+up** (Q. A) | 16-lane & 8-lane `K1G`, `7.64 GB` zero-overhead `uint4` gate+up repack, `TG=128/256/512`, `half2` (`* 16384.0h`) | Tied or **`+0.10 to +0.62 ms`** slower (`13.50–13.97` vs `13.35 ms` at 4r; `10.52–10.81` vs `10.42 ms` at 2r); `half2` also degraded exactness (`71%` eq) | Register/occupancy bottleneck on M5 Ultra; raw contiguous rows with 32-lane `K1G` already saturate the scheduler. | `neon-scratch/test_k1_k2_v2.py` |
| **Pre-dequantized BF16 weights (450 GB RAM)** (Q. A/C) | BF16 pre-dequantized `o_proj` (`15 MB` vs `7.5 MB` 8-bit) and analysis of 4-bit→BF16 experts (`4×` bytes) | Strictly slower on DRAM bandwidth (2× bytes at ~650–1,060 GB/s) | Bandwidth per layer rises 2×–4× faster than dequant ALU savings; extra RAM cannot trade for speed here. | `neon-scratch/test_proj_nax.py` |
| **Fable 5: Standard MLX matrix SDPA** `[1, 8, 9..12, 128]` (Q. B) | Reshaping `q` so MLX dispatches `steel_attention_nax` (with/without mask & concat), `ctx=1024` & `11000` | Unit-exact (`max_diff=1.2e-4`), but **`+5.35 ms`** at 1k (`17.32` vs `11.97 ms` at 3r; `+5.41 ms` at 4r) and **`+13.0 ms`** at 11k (`25.61` vs `12.59 ms` at 3r) | MLX `steel_attention_nax` is unsplit across keys, launching only **8 TGs on an 80-core GPU** (10% utilization). | `neon-scratch/test_fable5_attn.py` |
| **Carbon 2: Split-K M5 NAX `16×32×32` verify attention** (Q. B/H) | Custom `omlx_nax` Split-K (`sp=4..48`) with 0 B TG memory, 0 barriers in K-loop, coalesced `bfloat4` mask (sliding) and direct `rel`/`all_far` zero-mask (11k full, eliminating `vattn_prep` + 2.1 MB mask), plus inline `rq @ rel_proj_t` | Standalone parallel beat `sdpa_decode` (`0.825` vs `1.184 ms`), **but lost decisively in serial verify chain**: **`+0.70–0.87 ms`** at 1k (`12.38` vs `11.51 ms` at 3r, `13.71` vs `13.01 ms` at 4r), **`+0.18–0.22 ms`** at 11k full-only (`12.25` vs `12.04 ms` at 3r, `13.69` vs `13.51 ms` at 4r); inline `rq` lost **`+1.27 ms`** | Collapsing 9–12 queries into 1 NAX simdgroup slashes occupancy from `sdpa_decode`'s `29–77` SG/core to `2.4–4.8` SG/core; KV hits in SLC anyway. | `neon-scratch/test_nax_vattn.py`, `test_nax_inmodel.py`, `test_nax_clean.py` |
| **`gqattn.py` at 11k context** (Q. H) | Existing grouped attention kernel tested at `ctx=11000`, `rows=3, 4` | Tied at 3r (`1.051` vs `1.051 ms`), **`+0.16 ms` worse** at 4r (`1.136` vs `0.974 ms`) | Same occupancy loss vs `sdpa_decode_2pass`. | `neon-scratch/test_nax_vattn.py` |
| **M5 NAX skinny QMM & `A2-288` on `in_proj` / `o_proj`** (Q. C/D) | NAX `16×16×32` (`S=4,8,12`) & `A2-oproj-192/384` (`RPT=8,12,24,32`) & `A2-288` / `uchar4` on `in_proj` | All lost to `op_fast1024` (`o_proj`: `11.43–12.09` vs `11.29 ms` at 3r) and live `projA2` (`in_proj`: `11.54–11.65` vs `11.51 ms`) | Too few simdgroups per core (`144–288` TGs) vs `op_fast1024`'s `2,304` simdgroups; `in_proj` already saturated. | `neon-scratch/test_proj_nax.py`, `test_oproj_inmodel.py`, `test_oproj_v2.py` |
| **Row-shared `loopmix` & row-shared `postmix.PR`** (Q. D) | Sharing `loop_down`/`loop_gain_forget` (`lm_rs`) and `router_weight` (`pr_rs`) across rows `L=2..4` | `lm_rs` bit-exact (`KL=0`) but **`+0.42 to +0.68 ms`** slower (`11.94` vs `11.52 ms` at 3r, `13.60` vs `13.00 ms` at 4r); `pr_rs` **`+0.18 to +0.27 ms`** slower (`11.70` vs `11.52 ms` at 3r) | Shrinking grid by `L×` reduces parallelism; weights (`1.18–1.77 MB`) already hit L2/SLC across parallel row TGs. | `neon-scratch/test_rowshare_kernels.py` |
| **Tuning `INKLING_OVERLAP_EVERY` to 6 or 8** (Q. E) | `E=6, 8, 12, 16, 24, 99` with/without `EARLY=1,2` (and combined with `HOST_DIET`) | `E=6` `+0.05 ms`, `E=8` `+0.27 ms` slower than `E=4, early=1,2`; `async_eval` CPU stayed flat (`3.69 / 3.68 / 3.61 ms`) | Metal encoding CPU scales with total op count, not `async_eval` call count; larger batches only delay GPU start. | `neon-scratch/profile_host.py`, `task-449` |
| **Depth-0 gate (`d = 0`, 1-row verify)** (Q. G) | Adding `d=0` to linear utility gate on `cap-depth3-big` across `s0 = 0.70, 1.00, 1.25 ms` | **`+0.00% to +0.03%`** over `d in {1,2,3}` (`+4.48%` vs `+4.49%`; even at `s0=1.25 ms`, `+4.51%`, triggers on only 3–4% of cycles) | Even at `H0 > 2.5` nats on prose, `E[P1] = 0.30` (still > break-even `~0.16` for 1 extra row). | `neon-scratch/analyze_gate.py` |
| **Fable 3: Proposer agreement as gate signal** (Q. F) | Suffix-match (`L >= 3`) agreement with DSpark on `cap-sfx` (26,188 cycles) | `< +0.05%` gain: among high-entropy narrowed cycles (`H0+H1 > 2.8`), suffix agrees on only `0.23–0.93%` of cycles, and `E[P2]` there is only `0.11–0.29` (still below keep-d2 break-even!) | When DSpark is uncertain (`H > 2.8`), rare suffix matches are usually false positives, not high-acceptance tokens. | `neon-scratch/price_proposer_agree.py` |
| **Astra 4 / Carbon 8: Expert-overlap-tilted 2nd drafts** (Q. F) | Exact 48-visit real-model router oracle across 16 verify states × top-8 candidates (`128` full forwards, priced at `2.6 us/expert`) | **Oracle optimal tilt gain = `+0.0000%` (nonzero on `0/16` states)**! Mean oracle spread (`mean - min`) = `34.0` experts = **`88.3 us`** (`max - min = 202.5 us`) vs **`5,318 us/token`** acceptance break-even (**26× below break-even**); forcing min-expert token hurts `-25.2%`; visit-0 overlap correlates with 48-visit overlap at only `r = +0.222` | Token acceptance is worth `~5.3 ms/token`, whereas expert overlap across top-8 candidates moves cycle time by `< 0.09 ms` even with an unimplementable 48-visit oracle. | [`neon-scratch/bound_expert_tilt.py`](file://~/src/inkling-research/wave-beta/neon-scratch/bound_expert_tilt.py), [`bound_expert_tilt.txt`](file://~/src/inkling-research/wave-beta/neon-scratch/bound_expert_tilt.txt) |
| **Fable 7: Shorter DSpark draft block (`block_size 8 -> 4`)** (Q. F) | Live `draftq+shortlist` 3-draft `predraft` timing + identical-state distribution shift on 20 fixed states | Saves only **`0.162 ms`** standalone (`2.489 -> 2.327 ms`; `~0 ms` in live server while `predraft` 977 us is hidden behind ~1,150 us post-sync host), while severely perturbing pos 1–2 calibration (**`pos 1 TV=0.334, top-1 75%`; `pos 2 TV=0.598, top-1 40%`**) | `draftfuse` already slices the LM head & Markov head to 3 tokens; shrinking the bidirectional 8-token self-attention block breaks positions 1–2 without retraining. | [`neon-scratch/bench_fable7.py`](file://~/src/inkling-research/wave-beta/neon-scratch/bench_fable7.py), [`bench_fable7.txt`](file://~/src/inkling-research/wave-beta/neon-scratch/bench_fable7.txt) |
| **Carbon 1: Long context for DSpark global layer (`dsparkctx.py`)** (Q. F/H) | Checked `NOTES.md:122, 1115` | Already tested & killed in E11 (`-0.2% ± 1.8` tok/cycle) | Trained DSpark drafter does not attend usefully past its sliding context window. | `NOTES.md` (E11) |
| **11k `KVCache` refcount-copy bug hypothesis** (Q. H) | Per-CB GPU duration diff (`trace-live/tr-live-{prose,longctx}.xml`) + in-place `KVCache` benchmark | Live server does **not** copy 360 MB (`+1,106 us` = `+450 us` sliding window fill + `+624 us` reading 360 MB KV across 8 full visits) | No host/refcount leak exists; 11k penalty is physical DRAM bandwidth (~680 GB/s floor). | `neon-scratch/trace-live/`, `task-212` |
