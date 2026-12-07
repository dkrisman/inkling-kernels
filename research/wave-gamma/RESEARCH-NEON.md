NEON — Questions B (the fourth verify row) and D (the expert kernels), plus a cross-kernel fast-math finding (E).

**Date:** 1 December 2026  
**Target:** Lossless decode of `mlx-community/Inkling-2-Mini-oQ4e-mtp` on Mac Studio M5 Ultra (512 GB, 80 GPU cores, macOS 27.2, oMLX 0.8.3, MLX 0.32.4).  
**Base commit:** `this repository` @ `88e30cf` (untouched; all edits and runs in `~/src/inkling-research/wave-gamma/neon-scratch/`).  
**Deliverable patch:** [`neon-scratch/neon-wave-gamma.patch`](file://~/src/inkling-research/wave-gamma/neon-scratch/neon-wave-gamma.patch) (`git -C this repository apply --check` passed with 0 errors; all switches default OFF).

---

## Ranked Proposals (Expected Gain per Day of Work)

| Rank | Idea | Expected / Measured Gain | Effort (days) | Fidelity Class | Confidence & Basis |
|---:|---|---|---:|---|---|
| **1** | **NEON Bit-Exact Verify Stack (`neon_exact`, built & patched):** parallelized row-shared `epi2` (`INKLING_ATTNFUSE_EPI2_SP=4 INKLING_ATTNFUSE_EPI2_TG=256`) + `K1G-v2` (`INKLING_MOE_K1G_V2=1`: `simd_ballot`, direct FP32 scale bit-trick, 19-op decode, inlined `nr==1` fast path, adaptive `TG=64/128`) + `K2EH-v3` (`INKLING_MOE_K2E_V3=1`: LUT/barrier-free 16-lane `K2EH` at `ROWS>=4`) | **Measured `-1.20% ± 0.13%` ms/cycle** (`-0.139 ± 0.015 ms`, **9.3σ**, `ab_adjust`; live chat **`+1.56% ± 0.84%` tok/s**, `180.4 -> 183.2`; fresh-process blocks **`-0.127 / -0.170 / -0.230 ms`** at `ROWS=2 / 3 / 4`; gated `j=3` **`-0.26 ms`**) | **0.1** (patch ready) | **Bit-identical** to production (`test_env.py`: `0` non-identical rows across `ROWS=2,3,4`, `KL 0.00e+00`; `test_depthgate.py` `208/208`; `test_k1n/k2c/attnfuse` all PASS bit-identical) | **Very high (Measured).** Won 4/4 rotated side-server rounds (`ab-neon-gamma`, 96 requests) and 3/3 fresh-process `inmodel_ab` rounds at every row width (`inmodel_ab1.txt`). Zero fidelity decision needed. |
| **2** | **Hardware-SFU Fast-Math SwiGLU + Loop/Gate Transcendentals (`neon_fm_all` on top of Idea 1, built & patched):** replace `metal::precise::exp`/`tanh` with `metal::fast::` in `K1G` SwiGLU (`INKLING_MOE_K1G_FASTMATH=1`), `loopmix` up (`INKLING_LOOPMIX_FASTMATH=1`), and `op_fast1024` (`INKLING_OPROJ_FASTMATH=1`) | **Measured incremental `-0.88% ± 0.13%` ms/cycle** (`-0.101 ms`, **6.7σ**); **combined with Idea 1: `-2.08% ± 0.13%` ms/cycle** (`-0.240 ± 0.015 ms`, **16.0σ**, `ab_adjust`; live chat **`+2.27% ± 0.73%` tok/s**, `180.4 -> 184.6`, every prompt up; fresh-process blocks **`-0.183 / -0.217 / -0.337 ms`** for `K1G` alone, **`-0.27 / -0.39 ms`** all three; gated `j=3` **`-0.42 ms`**, 4th row **`-0.18 ms` / `-15.4%`**) | **0.1** (patch ready) | **Within model numeric noise** — *requires owner decision like `head2` / `loopmix_ups`.* `check_logits.py` vs stock: `KL 1.46e-03` (identical to live `1.46e-03`, top-1 `99.2%` `neon_fm` / `98.8%` `neon_fm_all`); multi-row `test_env.py` vs live: `KL 0.52–1.56e-03` (`neon_fm`) / `0.76–2.71e-03` (`neon_fm_all`, `100.0%` top-1 across 180 rows); `test_depthgate` `208/208` PASS; `test_batch` PASS (`1.49e-02`). | **Very high (Measured).** Won 4/4 rotated side-server rounds (`ab-neon-gamma`), all 4 prompts faster (`code +3.9%`, `prose +1.6%`, `explain +2.1%`, `longctx +1.5%`). Cleanly env-gated so `K1G_FASTMATH` alone (`-0.107 ms` at R4, lower KL) or all three can be toggled independently. |
| **3** | **Depth-Gate `H3MAX` Retune (`2.23 -> 2.50`) for the Cheaper 4th Row** (Questions B/C interaction; zero code) | **Estimated `+0.10%` (`neon_exact`) to `+0.23%` (`neon_fm_all`)** held-out gate gain over live E25 costs (`+4.37% -> +4.47% / +4.60%` vs fixed depth 2, 5-fold CV on `cap-depth3-e25b`), mostly already captured at live `(2.78, 2.23)` (retune itself is `< +0.08%`, below chat A/B resolution unless paired with a stronger drafter) | **0.1** (env only) | **Exact in distribution** | **Medium (Estimated offline).** `gate_fit.py` picks `(2.78, 2.50)` in 5/5 folds under both `neon_exact` and `neon_fm_all` costs, confirming E21: most of the 4th-row speedup pays automatically at the existing thresholds. Revisit only if paired with Question C drafter gains. |

---

## Hardware Floor Accounting for Questions B and D (Why Most Other Expert Rewrites Hit a Wall)

Before detailing each proposal, one calculation frames the remaining headroom in `K1G` and `K2E`/`K2EH` (`chaincost-e34.txt`, 48 visits/block, 44 NVFP4 + 4 affine, `H=2304`, `I=1152`):

- **Unique expert bytes per distinct expert:** `w13` = `2.654 MB` codes + `0.332 MB` NVFP4 scales = **`2.986 MB`**; `w2` = `1.327 MB` + `0.166 MB` = **`1.493 MB`** (total `4.479 MB/expert`).
- **DRAM floor at ~1,000 GB/s vs measured cold cost (`chaincost-e34.txt`):**
  - **`ROWS=3` (`~15.5` distinct experts/visit):** `w13` floor `46.3 us` (`2.22 ms`) vs live `K1G` `55.0 us` cold / `43.5 us` warm (`2.64 ms`); `w2` floor `23.1 us` (`1.11 ms`) vs live `K2E` `37.0 us` cold / `30.2 us` warm (`1.78 ms`).
  - **`ROWS=4` (`~19.5` distinct experts/visit):** `w13` floor `58.2 us` (`2.79 ms`) vs live `K1G` `70.8 us` cold / `56.2 us` warm (`3.40 ms`); `w2` floor `29.1 us` (`1.40 ms`) vs live `K2EH` `44.5 us` cold / `33.4 us` warm (`2.14 ms`).
- **Key architectural takeaway:** Because warm compute (`56.2 us` in `K1G`, `33.4 us` in `K2EH`) is still close to the cold DRAM floor, **cutting instruction/register/barrier/SFU overhead without adding weight bytes or shrinking the grid** directly converts into cold wall-clock savings — which is exactly what Ideas 1 and 2 exploit. Conversely, our probes proved that:
  1. The 39% dead `leader != rk` threadgroups in `K1G` cost `< 0.05 ms` (ruling out native indirect-dispatch compaction),
  2. Splitting `K2` into barrier-free `K2F_half + KS` cannot beat fused `K2EH-v3` (the `~0.27 ms` `KS` launch eats the `-39%` dedup savings), and
  3. FP16 `half2` inner dots lose to bit-exact FP32 because `bfloat -> half` conversion + `* 16384.0h` costs more than Apple M5's FP32 FMA (`bfloat -> float` is a zero-cost bit shift).

---

## Idea 1: NEON Bit-Exact Verify Stack (`epi2_sp4` + `K1G-v2` + `K2EH-v3`)

### Mechanism
Three orthogonal, **100% bit-identical** kernel upgrades in [`neon-scratch/neon-wave-gamma.patch`](file://~/src/inkling-research/wave-gamma/neon-scratch/neon-wave-gamma.patch) (all default OFF):

1. **Parallelized, Row-Shared `epi2` (`INKLING_ATTNFUSE_EPI2_SP=4 INKLING_ATTNFUSE_EPI2_TG=256`, `attnfuse.py`):**
   - Live `attnfuse._epi` (40 sliding visits/block; `0.54 ms` at 3 rows, `0.65 ms` at 4 rows in `chaincost-e34.txt`) launches only **`24` threadgroups** for `seg == 3` (`rq @ rel_proj` mask generation) on an **80-core** GPU — leaving 56 cores idle — and loops `for (l = 0..L-1)` outside `j`, reading `rel_proj` (`32 KB`) **`L` times** (4× at 4 rows).
   - `_epi_sp` splits `seg == 3` across `SPLITS = 4` threadgroups per head (`40` Q/K/V TGs + `96` R TGs = **`136` TGs**, saturating all 80 cores) and walks **distance-major** (`dist = sp * TG + tid`, `0..min(R, S)` — at most 1 iteration per thread for `R = 1024`), reading `rel_proj[i * R + dist]` **once** for all `L` rows simultaneously (`float a[L]`) and writing `mask[(unit * L + l) * S + (S - L + l - dist)] = bfloat(a[l])`, with exact boundary loops for `dist < 0` (`-INFINITY`) and `dist >= R` (`S > R`). Exact same `i = 0..15` dot product and rounding: **bit-identical**.
2. **`K1G-v2` (`INKLING_MOE_K1G_V2=1`, `moe.py`):**
   - Replaces `4 × simd_min` + `uint slot[ROWS]` with a single **`simd_ballot(hit)`** + `uint mask` (`if (ctz(mask) != rk) return;`, freeing 3 VGPRs and speeding up the 39% exiting TGs).
   - Replaces `as_type<half>(ushort((uint(b) << 7) + 0x2000u))` + `(ag * 16384.0f) * sgv` with a **direct FP32 `scale * 16384` bit-trick** `as_type<float>((uint(b) << 20) + 0x43000000u)` (exact because `16384 = 2^14`, eliminating `ushort` + `half->float` cast + `2` multiplies per active row per `v`).
   - Replaces the 26-op shift-and-mask FP4 decode with a **19-op direct masked-shift decode** (`dec_fp4_19` / `dec_pair`, `-27%` integer decode ALU).
   - Adds an **inlined single-row fast path** (`if ((mask & (mask - 1u)) == 0u)` — zero `uint32_t hg[4], hu[4]` register array, zero `q` loop, single `simd_sum`), which covers **>55% of all distinct experts and 100% of the new experts added by the 4th verify row**.
   - Uses **adaptive threadgroup sizing** (`TG = 64` at `ROWS >= 4`, `TG = 128` at `ROWS <= 3`, vs `256` live; 2–4× finer scheduling across 80 cores; zero TG memory/barriers, so row-count invariant and **bit-identical**). Guarded by `k == 8 and rows * k <= 32` for batch safety.
3. **`K2EH-v3` (`INKLING_MOE_K2E_V3=1`, `moe.py`):**
   - Replaces the post-gate 16-lane `_k2e_half` (`ROWS >= 4`, 46/48 visits) with `_k2e_half_v3`: eliminates the `lut8[256]`/`lut2[16]` fill and initial 1,024-thread `threadgroup_barrier`, applies `sc_fp32_16384`, inlines `dec_pair` with shared `xp` loads across `G = 2` rows (zero `h[4]` register array at 1,024 threads), and hoists `s8` pointers out of the 9-step `v` loop. Keeps live `_k2e` for `ROWS <= 3` (where `lut8` at 768 threads beat plain FP32 scale; see Dropped table). **Bit-identical** to `_k2e_half`.

### Measured Numbers
1. **Fresh-process interleaved `inmodel_ab` (3 rounds × 300 real-text blocks per arm/width; `neon-scratch/run_inmodel_ab.sh` -> `neon-scratch/inmodel_ab1.txt`):**
   - `ROWS=2`: `live` `9.96 / 9.95 / 9.95` (**`9.953 ms`**) vs `neon_exact` `9.83 / 9.83 / 9.82` (**`9.827 ms`**, **`-0.127 ms` / `-1.27%`**, 3/3 rounds).
   - `ROWS=3`: `live` `11.27 / 11.29 / 11.30` (**`11.287 ms`**) vs `neon_exact` `11.12 / 11.12 / 11.11` (**`11.117 ms`**, **`-0.170 ms` / `-1.51%`**, 3/3 rounds).
   - `ROWS=4`: `live` `12.57 / 12.58 / 12.61` (**`12.587 ms`**) vs `neon_exact` `12.35 / 12.35 / 12.37` (**`12.357 ms`**, **`-0.230 ms` / `-1.83%`**, 3/3 rounds; 4th-row marginal `R4 - R3` drops `1.300 -> 1.240 ms`).
   - **Component isolation (`inmodel_ab1.txt` Part B, 2 rounds, R3 / R4):** `epi2_sp4` **`-0.085 / -0.115 ms`** (`11.315->11.230`, `12.655->12.540`); `k1g_v2` **`-0.070 / -0.130 ms`** (`11.315->11.245`, `12.655->12.525`); `k2e_v3` **`0.00 / -0.035 ms`** (`12.655->12.620`).
2. **Gated block timing (`test_depthgate.py --time`, `neon-scratch/fidelity1.txt`):**
   - `wide j=3`: `12.40 -> 12.14 ms` (**`-0.26 ms`**); `gated j=2`: `11.23 -> 11.09 ms` (**`-0.14 ms`**); `gated j=1`: `10.00 -> 9.90 ms` (**`-0.10 ms`**).
3. **Live 4-round rotated side-server chat A/B (`ab_host.sh 4`, `RUNS=2`, `ROTATE=1`, 8 runs/prompt/arm = 96 total requests; `neon-scratch/ab-neon-gamma/`, analyzed in `ab-neon-gamma-analyze.txt` & `ab-neon-gamma-adjust.txt`):**
   - **`ab_adjust` ms/cycle:** **`-0.139 ± 0.015 ms/cycle` (`-1.20% ± 0.13%`, 9.3σ)** (unadjusted `-0.121 ms`, `-1.03% ± 0.26%`).
   - **`ab_analyze` tok/s:** **`+1.56% ± 0.84%`** (`180.4 -> 183.2` mean; `code 206.9 -> 211.3 (+2.1%)`, `prose 178.4 -> 177.5 (-0.5%, tok/cyc -2.1% noise, ms/cyc -1.6%)`, `explain 176.3 -> 180.9 (+2.6%)`, `longctx 159.8 -> 163.0 (+2.0%)`; won **4/4 rounds**: `179.1->182.2`, `180.6->185.4`, `179.9->181.4`, `181.8->183.6`).
   - `tok/cycle`: `+0.53% ± 1.01%` (noise); gate mix identical (`35/36/30%` vs `34/36/29%`).

### Tests Run & Fidelity Verification (`neon-scratch/fidelity1.txt`, `fidelity2.txt`)
- `test_env.py "" "$NEON_EXACT" 1024 10` at `ROWS=2, 3, 4`: **`0` non-identical rows across all 20 / 30 / 40 verify rows (`KL 0.00e+00`, `100.0%` top-1)**.
- `test_depthgate.py --time`: **208/208 arrays bit-identical** on both `4->2` and `4->3` narrowing (**PASS**).
- `test_attnfuse.py`: `1560` fast calls, `0` non-identical logits, `max diff 0.000e+00`, `80` window views exact (**PASS**).
- `test_k2c.py`: unit bit-identical, `120` verify rows `0` non-identical (**PASS**).
- `test_k1n.py`: all 5 layers (NVFP4 0/7/13 + Affine 20/23), `rows=1,3,4,8`, natural & shared routing all `:=` (**PASS**).
- `check_logits.py --kernels $LIVE_KERNELS` (256 steps vs stock): **`99.2%` top-1, `KL mean 1.46e-03, max 5.60e-02`** (byte-for-byte identical to `live`).
- `test_batch.py`: `worst KL 6.75e-02, top-1 36/36` — identical to `live` (`6.75e-02, 36/36`, a pre-existing baseline effect of `INKLING_LOOPMIX_UPS=4`).

### What Would Kill It
Nothing — it is **100% bit-identical** to production, measured at **9.3σ** on live side-server `ms/cycle`, and every switch defaults to OFF. The replicator need only apply `neon-wave-gamma.patch`, re-run `inmodel_ab.sh` + `ab_host.sh` (plus `edit` and `codesuite` if desired), and confirm no edit regression (wide `ROWS=8` `copyk` uses `moe_dd`, untouched by `K1G-v2`/`K2EH-v3`, and benefits from `epi2_sp4`).

---

## Idea 2: Hardware-SFU Fast-Math Transcendentals (`K1G` SwiGLU + `loopmix` + `oproj`)

### Mechanism
E18's probe priced `K1`'s SwiGLU tail at `4.9 us/call` (`0.235 ms/block` at 4 rows). Inspection showed three hot kernels execute millions of software-emulated `metal::precise::exp` / `metal::precise::tanh` calls and FP32 divisions per verify block before immediately rounding to BF16 (or mixing residuals):
1. **`K1G` SwiGLU tail (`INKLING_MOE_K1G_FASTMATH=1`, `moe.py`):** replaces `metal::precise::exp(-gb)`, `metal::precise::tanh(gb / gcap)`, `metal::precise::tanh(ub / ucap)` with `metal::fast::exp(-gb)`, `metal::fast::tanh(gb * (1.0f / gcap))`, `metal::fast::tanh(ub * (1.0f / ucap))` (Apple GPU hardware SFU, eliminating 2 divisions + software range reduction on `3.54M` `tanh` + `1.77M` `exp` calls/block at 4 rows, immediately followed by BF16 rounding `T(o)`).
2. **`loopmix` up kernel (`INKLING_LOOPMIX_FASTMATH=1`, `loopmix.py`):** replaces `metal::precise::tanh(f/g)` in `_ups_kernel` with `metal::fast::tanh` (48 visits/block).
3. **`op_fast1024` gate (`INKLING_OPROJ_FASTMATH=1`, `postmix.py`):** replaces `metal::precise::exp(abs(gv))` with `metal::fast::exp` (48 visits/block, immediately followed by `bfloat4(av * sgv)`).

### Measured Numbers
1. **Fresh-process `inmodel_ab` (`neon-scratch/inmodel_ab1.txt` & `fidelity1.txt`):**
   - `K1G_FASTMATH=1` alone on top of `neon_exact`: `ROWS=2` **`-0.057 ms`** (`9.827 -> 9.770`, total `-0.183 ms`), `ROWS=3` **`-0.047 ms`** (`11.117 -> 11.070`, total `-0.217 ms`), `ROWS=4` **`-0.107 ms`** (`12.357 -> 12.250`, total **`-0.337 ms` / `-2.68%`**).
   - Adding `LOOPMIX_FASTMATH=1` + `OPROJ_FASTMATH=1` (`neon_fm_all`, `fidelity1.txt`, 2 rounds): further **`-0.050 ms`** at `ROWS=3` (`11.065 -> 11.015 ms`, total **`-0.27 ms` / `-2.4%`**) and **`-0.040 ms`** at `ROWS=4` (`12.240 -> 12.200 ms`, total **`-0.39 ms` / `-3.1%`**).
2. **Gated block timing (`test_depthgate.py --time`, `neon-scratch/fm_fidelity.txt`):**
   - `wide j=3`: `12.40 -> 11.98 ms` (**`-0.42 ms`**); `gated j=2`: `11.23 -> 10.99 ms` (**`-0.24 ms`**); `gated j=1`: `10.00 -> 9.80 ms` (**`-0.20 ms`**).
   - **4th-row marginal cost (`wide j=3 - gated j=2`) drops from `1.17 -> 0.99 ms` (`-0.18 ms`, `-15.4%`)!**
3. **Live 4-round rotated side-server chat A/B (`neon-scratch/ab-neon-gamma/`, `ab-neon-gamma-analyze.txt`, `ab-neon-gamma-adjust.txt`):**
   - **`ab_adjust` ms/cycle:** **`-0.240 ± 0.015 ms/cycle` (`-2.08% ± 0.13%`, 16.0σ vs `live`; `-0.101 ms` / `-0.88%`, 6.7σ over `neon_exact`)** (unadjusted `-0.196 ms`, `-1.68% ± 0.37%`).
   - **`ab_analyze` tok/s:** **`+2.27% ± 0.73%`** (`180.4 -> 184.6` mean; `code 206.9 -> 214.9 (+3.9%)`, `prose 178.4 -> 181.3 (+1.6%)`, `explain 176.3 -> 180.1 (+2.1%)`, `longctx 159.8 -> 162.1 (+1.5%)`; won **4/4 rounds**: `179.1->187.8`, `180.6->184.2`, `179.9->181.9`, `181.8->184.6`).
   - `tok/cycle`: `+0.57% ± 0.96%` (noise); gate mix identical (`34/36/30%` vs `34/36/29%`).

### Fidelity & Owner Decision (`neon-scratch/fidelity2.txt`, `fm_fidelity.txt`)
**Not bit-identical** (1-ULP FP32 differences in `fast::tanh`/`exp` flip rare BF16 boundary values, which cascade through MoE routing exactly like `preproj_A2` and `loopmix_ups`):
- `check_logits.py` vs stock (256 steps): `neon_fm` `99.2%` top-1, `KL 1.46e-03` (same as live `1.46e-03`); `neon_fm_all` `98.8%` top-1, **`KL 1.46e-03`** (`max 5.77e-02` vs live `5.60e-02`).
- Multi-row `test_env.py` vs live (20 verify blocks = 40 / 60 / 80 rows):
  - `neon_fm` (`K1G` only): `R2 KL 5.19e-04 (100% top-1)`, `R3 KL 1.56e-03 (100% top-1)`, `R4 KL 5.23e-04 (95.0% top-1)`.
  - `neon_fm_all` (all 3): `R2 KL 7.56e-04 (100% top-1)`, `R3 KL 2.71e-03 (100% top-1)`, `R4 KL 1.10e-03 (100% top-1)` — **180/180 (`100.0%`) top-1 agreement across all verify widths**.
- `test_depthgate.py --time`: **208/208 arrays bit-identical** on both `neon_fm` and `neon_fm_all` (**PASS**).
- `test_batch.py`: `neon_fm` **PASS** (`3.35e-02`, `35/36`); `neon_fm_all` **PASS** (`1.49e-02`, `35/36`).

### What Would Kill It
Owner preference for strict bit-identity beyond `head2` / `loopmix_ups`, or a multilingual `check_logits.py` regression (not yet run across the 8 languages of E39; the replicator should run `check_logits.py --prompt --seq-text` on `research/fidelity/langs.json` before turning on `*_FASTMATH=1`). Because every fast-math switch is independent of `neon_exact`, Idea 1 ships cleanly even if Idea 2 is declined.

---

## Idea 3: Depth-Gate Threshold Check Under Lower 4th-Row Cost (Questions B/C)

- **Mechanism:** Idea 1 cuts `r4` by `-0.06 ms` (`neon_exact`) and Ideas 1+2 by `-0.12 to -0.18 ms` (`neon_fm_all`). Offline pricing (`tools/gate_fit.py ~/src/inkling-research/cap-depth3-e25b --costs ... --check 2.78,2.23`, CPU) shows `lpq` held-out gain over fixed depth 2 rising from `+4.37%` (E25) to `+4.47%` (`neon_exact`) and `+4.60%` (`neon_fm_all`), with 5/5 folds picking `(2.78, 2.50)` vs live `(2.78, 2.23)`.
- **Verdict:** As in E21, the optimum is flat — most of the gain is already realized at live `(2.78, 2.23)` (the retune alone is `< +0.08%`, below chat A/B resolution). **Do not retune in isolation**; keep this ready only if paired with a stronger drafter (Question C), where the `-0.18 ms` cheaper 4th row directly increases the headroom for higher draft confidence (`+0.4%` per `0.1 ms` in E34 -> `~+0.5–0.7%` additional synergy when a drafter pushes more cycles to depth 3).

---

## Checked and Dropped (Do Not Repeat)

Every candidate below was implemented and measured on real 1024-ctx text verify blocks (`ROWS=2, 3, 4`) against zero-drift `live` baselines (`neon-scratch/sweep1.txt`–`sweep4.txt`, `inmodel_ab1.txt`):

| Idea | What Was Tested | Measured Result (vs local `live` baseline) | Why It Lost / Root Cause | Script / Log |
|---|---|---|---|---|
| **Compacting `K1G`'s 39% dead TGs (native indirect dispatch)** | `k1g_deadprobe_1.4x`: padded `K1G` grid by `+40%` extra TGs running the exact `inds + 4×simd_min` exit path | **`+0.01 to +0.06 ms`** at R4/R3 (`12.373` vs `12.369`, `11.149` vs `11.088`, BIT-EQ) | Apple GPU's TG dispatcher drains early-exit TGs nearly for free; ceiling `< 0.05 ms` cannot pay for native indirect dispatch. | `sweep_all.py`, `sweep1.txt` |
| **`K1G` split gate/up across even/odd simdgroups (`k1g_splitgu`)** | Halved live VGPRs per thread (`c[4]+h[4]` instead of `cg[4]+cu[4]+hg[4]+hu[4]`) with 1 TG barrier at the end | **`+0.237 ms` (R3), `+0.328 ms` (R4)** (`11.310 / 12.688` vs `11.073 / 12.360`, BIT-EQ) | `K1G` is not VGPR-starved from pairing gate+up; doubling `x` loads + adding a barrier + 2× grid overhead strictly loses. | `sweep_all.py`, `sweep1.txt` |
| **`K1G` `j`-outer + `vg * sgv` (`k1_jout`)** | Flipped `j=0..3` outside `q=0..ROWS-1` to eliminate `hg[4]/hu[4]` in `nr>=2` and share `half2->float2` converts | **`+0.094 to +0.466 ms` (R3), `+0.234 to +0.870 ms` (R4)** (`KL 1.8e-5`) | Destroys `xp` spatial locality inside `j` (re-computing `q` pointers 4× per `v`) and slows `nr>=2` dramatically. | `sweep3.py`, `sweep3.txt` |
| **`K1G` `bfloat4` vectorized `x` loads (`k1g_v2v_bf4`, `k1_h2v`)** | Replaced scalar `xp[j], xp[j+4]` with `bfloat4` `xp4[0], xp4[1]` -> `float4 x0, x1` | **`+0.015 to +0.03 ms` slower** than scalar `xp` (`12.379` vs `12.364`, BIT-EQ) | Holding `float4 x0, x1` (8 live regs) hurts VGPR occupancy more than coalescing 8 L1-hot `bfloat` loads helps. | `sweep_all.py`, `sweep1.txt`, `sweep2.txt` |
| **`K1G` `TG=32` and explicit `nr==2` branch** | `k1_nr1_tg32` (`1` SG/TG) and `k1_nr12_tg128` (separate `nr==2` path) | `TG=32` **`+0.105 ms`** slower than `TG=64` (`12.342` vs `12.237`); `nr==2` **`+0.010 to +0.079 ms`** slower than `nr==1`-only | `TG=32` adds 2× TG dispatch overhead; adding a third `nr==2` code path bloats instruction/register footprint. | `sweep2.py`, `sweep2.txt` |
| **FP16 `half2` inner dots in `K1G`, `K2E`, `K2F`** | Verified `E2M1 half2 * 16384.0h` exact (`max_err=0.0`) on M5 Ultra, then ran `fma(half2, half2, half2)` inner dots with FP32 outer sum | `K1G` **`+0.05 to +0.075 ms`** slower than bit-exact `k1_nr1_tg64` (`12.286–12.312` vs `12.237`); `K2E` **`+0.04 to +0.10 ms`** slower (`12.394–12.442` vs `12.340`), plus `KL 1.2e-3` | `bfloat -> half` conversion + `* 16384.0h` costs more than Apple M5's FP32 FMA (`bfloat -> float` is a free bit-shift). | `sweep2.py`, `sweep2.txt` |
| **16-lane barrier-free dedup `K2F_half` + `KS` (`G=1,2,4`, `OB=2,4,8`, `KS_OB=8,32`, barrier-free `KS_fast`)** | Tested full matrix of `K2F_half` (`simd_ballot`, 9 exact 16-lane steps, NVFP4+Affine) + `KS` & `KS_fast` | Best (`k2f_h2_ks8`): **`+0.091 ms` (R4), `+0.131 ms` (R3)** (`12.451 / 11.203`); `G=1` `+0.22 ms`, `OB=8` `+0.25 ms`, `G=4` `+0.56 ms`, `KS_fast` `+0.15 ms` worse than `moe_dd._ks` | Even though `K2F_half(G=2)` itself saves ~0.18–0.22 ms from `-39%` dedup, the extra dependent `KS` launch (`~0.27 ms`) eats the entire win. Fused `K2E`/`K2EH` wins. | `sweep_all.py`, `sweep2.py`, `sweep1.txt`, `sweep2.txt` |
| **`K2E` plain FP32 scale at `ROWS<=3` (32-lane), `K2E` `HALF=1`, `K2E` `O=4/G=1`, `K2E` `G=4`, `K2E` 1-barrier warp-0 tail** | Tested dropping `lut8` on 32-lane `K2E` (R3), forcing 16-lane on all rows (`HALF=1`), `O=4 G=1` (576 TGs), `G=4`, and 1-barrier warp-0 conv tail | 32-lane plain **`+0.02 to +0.07 ms`** at R3; `O=4 G=1` **`+0.23 ms`** at R4; `G=4` **`+0.07 ms`** vs `G=2`; 1-barrier warp-0 **`+0.053 ms`** vs 2-barrier (`12.416` vs `12.363`) | At `ROWS=3` (`768` threads, 5 steps), `lut8` beats FP32 shift; at `ROWS=4` (`1024` threads, 9 steps), dropping `lut8` + initial barrier wins (`-0.035 to -0.064 ms`, `K2EH-v3`). Warp-0 looping 2× over 56 conv items loses to 56 parallel threads. | `sweep_all.py`, `sweep3.py`, `sweep4.py`, `sweep1.txt`–`sweep4.txt` |
| **`oproj` TG sweep (`TG=384,512,768`) & low-VGPR / bank-conflict-free `oproj-v2`** | Tested smaller TGs (144–192 TGs filling 80 cores) and `u`-outer (`22` vs `46` regs) + bank-conflict-free `xs_lo/xs_hi` layout | `TG=384/512/768`: **`+0.095 to +0.200 ms`** worse; `oproj_u_only`, `oproj_bcf_only`, `oproj_u_bcf`: **`+0.00 to +0.03 ms`** (flat, BIT-EQ) | Smaller TGs duplicate the 24 KB `att`/`gate` prologue across 2–3× more TGs; `op_fast1024` is already at its DRAM/L2 floor (~0.42–0.64 ms) and is not VGPR- or TG-bank-conflict-bound. | `sweep_all.py`, `sweep3.py`, `sweep1.txt`, `sweep3.txt` |
| **`epi2` `sp16_tg64`, `bfloat4` (4 dists/thread), and `sp8_tg128` vs `sp4_tg256`** | Tested `sp16_tg64` (384 seg-3 TGs), `bfloat4` `relp` loads (`sp4_tg64`, `sp2_tg128`), and `sp8_tg128` vs `sp4_tg256` | `epi2_bf4`: **`+0.04 to +0.11 ms`** worse; `sp16_tg64`: `-0.038 ms` (half of `sp4_tg256`); in fresh-process `inmodel_ab1.txt`, `sp4_tg256` beat `sp8_tg128` by **`-0.02 to -0.04 ms`** at R2 and R4 (`9.827/11.117/12.357` vs `9.857/11.127/12.377`) | `sp4_tg256` (`136` TGs = `96` seg-3 TGs, 1 `dist`/thread, `TG=256` keeping Q/K/V single-pass) hits the exact sweet spot on 80 cores. | `sweep1.txt`, `sweep2.txt`, `inmodel_ab1.txt` |

---

## Scratch Artifacts Index (`~/src/inkling-research/wave-gamma/neon-scratch/`)

- [`neon-wave-gamma.patch`](file://~/src/inkling-research/wave-gamma/neon-scratch/neon-wave-gamma.patch) — Clean verified `git diff` against `88e30cf` (`attnfuse.py`, `moe.py`, `loopmix.py`, `postmix.py`; all switches default OFF; `git apply --check` clean).
- `inkling-kernels/` — Local clone of `88e30cf` with the patch applied.
- `sweep_all.py` / `sweep1.txt`, `sweep2.py` / `sweep2.txt`, `sweep3.py` / `sweep3.txt`, `sweep4.py` / `sweep4.txt` — Same-process zero-drift screening & exactness sweeps across all 45+ variants.
- `run_inmodel_ab.sh` / `inmodel_ab1.txt` — 3-round fresh-process interleaved `inmodel_ab` (`ROWS=2, 3, 4`) + 2-round component isolation.
- `run_fidelity_and_fm.sh` / `fidelity1.txt`, `run_fidelity2.sh` / `fidelity2.txt`, `run_fm_fidelity.sh` / `fm_fidelity.txt` — Full exactness, `test_env.py`, `test_depthgate.py --time`, `test_k1n.py`, `test_k2c.py`, `test_attnfuse.py`, `test_batch.py`, and `check_logits.py` outputs.
- `ab-neon-gamma/` (`ab-neon-gamma-run.txt`, `ab-neon-gamma-analyze.txt`, `ab-neon-gamma-adjust.txt`) — 4-round rotated live side-server chat A/B (`live` vs `neon_exact` vs `neon_fm_all`, 96 requests).
