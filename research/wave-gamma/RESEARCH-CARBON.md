CARBON — Questions **C** (drafter quality, with the depth gate in the loop) and **E** (verify/cycle structure, MLX/oMLX upgrade cost, and Inkling 2 Small).

---

## Ranked Summary Table (by Expected Gain / Day)

All changes against `this repository` commit `88e30cf` are delivered in `~/src/inkling-research/wave-gamma/carbon-scratch/carbon-wave-gamma.patch` (all new switches default-off; verified clean with `git -C this repository apply --check`).

| Rank | Idea | Q | Expected Gain | Effort (days) | Gain / Day | Fidelity Class | Confidence & Basis |
|---:|---|---|---|---:|---|---|---|
| **1** | **5-Row Verify Cliff Elimination (`15.51 -> 14.44 ms`) + Streak-EMA 4-Draft Prefix Gate (`INKLING_GATE=full4`) + Prompt-Length Trunk Routing (`INKLING_DSPARK_LONG_WEIGHTS`)** | C + E | **`+6.60% ± 2.99%` `edit`** (4,096 tok; pure DSpark `tok/cycle` **`+12.40%`**), **`+0.83% ± 1.20%` `codesuite`**, **`+0.69% ± 0.81%` 4-prompt `chat`** (`code +0.9%..+1.3%`, `explain +2.5%`, `prose -0.2%`) | **0.25 d** (built & tested) | High (`+26%/d` edit, `+3.3%/d` code) | **Same as live (`E26`)**: prefix-exact gate (`158/158` bit-identical narrowing) + certified 2-stage head at 5 rows (`0` rescored bit diffs, `K-cert` PASS) | **High — Measured** in-model (`run_5row_true_ab.sh`, `task-453`) and in 3 rotated side-server A/Bs (`ab-carbon-v2-{edit,chat4,codesuite}`, 140 requests) |
| **2** | **Markov-Frozen Grafted Trunk (`r4Lay_intMkv`) + Per-Request Trunk Routing (`>= 1,024` prompt tokens, `+0.13 GB` RAM)** (standalone, no 5-row verify change) | C | **`+4.1–5.0%` `edit`**, **`+1.54%` (live th) / `+1.74%` (refit) `Longctx_54`**, **`0.00%` short-chat change** (`< 1,024` prompt tok untouched) | **0.10 d** (built & tested) | High (`+15%/d` longctx, `+43%/d` edit) | **Exact** (target distribution untouched; `0` shortlist rebuilds) | **High — Measured** on `13,152` anchors (`eval_variants.npz`), `7` `ab-distill-*` folders (`+4.30% ± 1.2%` pure DSpark `tpc` on `edit`), and live in `ab-carbon-v2-edit` |
| **3** | **Porting DSpark + Verify Kernels to `Inkling-2-Small-oQ4e` (`341.5 GB` cached on disk)** | E | **`+11–15%` from DSpark stack alone** (`4.35 -> 0.95 GB` drafter reads), **`~1.45–1.65x` full decode stack** (`~65–75 tok/s` MTP) | **1.50 d** | Medium-High (`~35%/d` on Small) | **Exact** (or certified `head2`, same as Mini) | **Medium-High — Audited on disk + Estimated** from Small `config.json` & safetensors sizes (`338.06 GB + 3.42 GB` 5-layer DSpark drafter, correcting `E39`) |
| **4** | **Targeted English Post-`</think>` Code & Long-Context Distillation (`Markov`-frozen, QAT, `K=4`)** | C | **`+1.88%` (`K=3`) / `+2.14%` (`K=4`) `Longctx_54`** offline (**measured**); **`+1.5–2.5%` extra on `edit`/`codesuite`** with an all-English 2k–8k code corpus (**estimated**) | **1.50 d** | Medium (`~1.3%/d`) | **Exact** (proposals only) | **Medium — Diagnosed & Partially Measured**: 1,600-step run (`train-cal-en`) measured on `13,152` anchors + live `longctx` A/B (`-2.94%` `ms/cycle`, `+0.42%` `tok/s`) |
| **5** | **Upgrading MLX (`0.32.4`) / oMLX (`0.8.3`)** | E | **`~0%` decode gain** (maintenance/compatibility cost audit) | **1.5–2.5 d** per oMLX minor bump | `0%/d` (defer until needed) | N/A | **High — Audited** across `88` modules (`92` `metal_kernel`s, `95` monkeypatch sites, `12` private `omlx`/`mlx_lm` modules, `nanobind==3.1.0` `NB_DOMAIN mlx` pin) |

---

## Forensic Resolution of Question C: Why `E32`/`E33` Shrank from `+1.9%` Teacher-Forced to `-0.8%` Live

Before building or training anything, we audited `prompts-final.json`, all four depth-3 replay captures (`cap-depth3-e25b`, `cap-hid`, `cap-depth3-tv`, `cap-depth3-r4`), all seven `ab-distill-*` A/B folders, and `13,152` held-out anchors across `274` sequences (`carbon-scratch/{forensics_c.py,analyze_captures.py,analyze_ab_distill.py,gpu_eval_drafters.py,cpu_analyze_variants.py}`). Four measured mechanisms completely explain the `E32`/`E33` shrink:

1. **77.4% Foreign-Language Dilution in `prompts-final.json` (Measured, `forensics_c.out`)**:
   - Command: `~/.local/share/uv/tools/omlx/bin/python ~/src/inkling-research/wave-gamma/carbon-scratch/forensics_c.py`
   - Out of `2,305` prompts in `~/src/inkling-research/distill/prompts-final.json`, **only `520 / 2,305` (`22.6%`) are English** (`train`: `430 / 1,920 = 22.4%`, `heldout`: `90 / 385 = 23.4%`; the remaining `77.4%` span 16 non-English languages plus multilingual `longctx`).
   - On `eval_variants.npz` (`13,152` anchors, `cpu_analyze_variants.out`), `r4_tv_qat` (`train-r4/step-24000`) improved importance-weighted depth-3 `tok/cycle` (`1 + P1 + P2 + P3`) by **`+1.69%` on Foreign** and **`+2.69%` on `Longctx_54`**, versus **only `+0.25%` on `English_180`** (`r3_tv`: **`+1.48%` Foreign** vs **`+0.06%` `English_180`**, `+0.00%` on `En_Think`, `-0.12%` on `En_Prose`).
   - On matched-mix 100%-English live depth-3 captures (`cap-hid` Intuit vs `cap-depth3-r4` Round-2, `69` requests / `~30.4k` cycles each, `analyze_captures.out`), fixed-depth-3 4-prompt chat `tok/cycle` actually moved **`2.2357 -> 2.2321` (`-0.16%`)**, and absolute `gate_fit` modeled throughput moved **`180.92 -> 179.38 tok/s` (`-0.85%` offline vs `-0.80% ± 0.67%` live A/B; `code` `-0.59%` offline vs `-0.64% ± 0.67%` live)**. This was previously masked because `gate_fit.py` reports `% vs each capture's own fixed-depth-2 baseline` (`+4.37%` vs `+4.32%`) rather than absolute `tok/s` across captures.

2. **Pure TV Loss (`1 - sum min(p, q)`) Collapses Entropy and Degrades Survival Correlation `corr(s, P)` (Measured, `forensics_c.out`)**:
   - Because $\partial (\sum_v \min(p_v, q_v))/\partial q_v = \mathbf{1}[q_v < p_v]$ imposes **zero penalty** for placing excess mass $q_v \gg p_v$ onto modal tokens at uncertain positions, pure `--loss tv` slashed live drafter entropies `H0 / H1 / H2` by **15–29%** (e.g., `prose`: `1.040 / 1.280 / 1.468 -> 0.872 / 0.974 / 1.093` nats) and doubled overconfidence $\mathbb{E}[q_{\max}] - \mathbb{E}[a]$ (`prose`: `+0.043 / +0.093 / +0.116 -> +0.093 / +0.157 / +0.198`).
   - Crucially, this was **not** a monotone shift fixable by threshold refitting: Pearson correlation `corr(s3, P3)` between the prefix score $s_3 = u_0 + u_1 + H_2$ and 3rd-draft survival $P_3$ dropped from **`0.469 -> 0.390` on `prose`** ($R^2$: **`0.220 -> 0.152`, `-31%`**) and **`0.482 -> 0.445` on `explain`** ($R^2$: **`0.232 -> 0.198`, `-15%`**). In live A/Bs (`ab-distill-r4`), even refit thresholds `(2.35, 1.90)` shifted gated depth shares from `34 / 37 / 29%` to `25 / 40 / 35%`, costing `+0.83%` to `+1.39%` `ms/cycle`.

3. **Surgical Layer-vs-Markov Ablation Isolates Overconfidence to `markov_head` (Measured, `cpu_analyze_variants.out`)**:
   - Evaluating grafted checkpoints across `13,152` anchors (`gpu_eval_drafters.py`):
     - `intLay_r4Mkv` (Intuit 3-layer transformer + `r4` Markov RNN head): **`+0.01%` `iw_d3` (`-0.04%` English), `-0.23%` gated `tok/s`** — `r4`'s Markov head contributed zero acceptance and most of the calibration damage.
     - `r4Lay_intMkv` (`r4` 3-layer transformer + Intuit's calibrated Markov head): **`+0.90%` `iw_d3`** (beating full `r4`'s `+0.86%`), **`+2.75%` `iw_d3` / `+1.54%` (live th) / `+1.74%` (refit) gated `tok/s` on `Longctx_54`**, and **`+0.43%` `iw_d3` on `En_Code`**.

4. **The `+4.1% / +5.0% / +2.6%` Live `edit` Gain Is Real DSpark Acceptance, Not Copy Luck (Measured, `analyze_ab_distill.py`)**:
   - Separating `accept=ds_acc/ds_dr` from `copy=ca/cd in cc` across all three live `edit` A/Bs (`ab-distill-tv-edit`, `ab-distill-tvfit-edit`, `ab-distill-r4fit-edit`, `16` paired 4,096-token runs per arm): pure DSpark `tok/cycle` rose **`+4.19%`** (`2.582 -> 2.691`), **`+4.13%`** (`2.639 -> 2.748`), and **`+4.43%`** (`2.566 -> 2.680`), pooled **`+4.30% ± 1.2%` ($z = 3.5$)**; `longctx` pure DSpark `tok/cycle` also rose `+2.01% / +1.35% / +1.04%`.
   - Why: `1,024`-token `chat_bench` runs at default `reasoning_effort=0.9` spend most of their budget in short-context `<|content_thinking|>` English prose where Intuit is already saturated, whereas `edit` (`1,699` prompt + `4,096` completion tokens) and `longctx` (`11,026` prompt tokens) exercise the drafter's global context attention (`layers[2]`) over rich in-window code/document context.

---

## Idea 1 (Q: C + E) — Eliminating the 5-Row Verify Cliff + Streak-EMA 4-Draft Prefix Gate (`full4`) + Prompt-Length Trunk Routing

### Mechanism
1. **Why 5-Row Verify Had a `+3.05 ms` Cliff (`12.46 -> 15.51 ms`) and How We Cut `-1.07 ms` (`-> 14.44 ms`, `-6.9%`)**:
   - Inspecting the full 5-row verify path uncovered **four separate `<= 4`-row cliffs** firing simultaneously at `rows = 5` (`1.74 GB` of redundant weight reads + `96` extra dispatches):
     1. **`row_exact_qmv._ROW_VALUES_BUDGET = 32`** (`omlx/patches/row_exact_qmv.py:46,474-485`): for 8-bit `lm_head` (`values_per_thread = 8`), `limit = 32 // 8 = 4`; at prime `rows = 5`, `row_exact_qmv` pads `5` rows to `8` (`4 + 4`) and **reads all `0.49 GB` of `lm_head` twice**, while `head2.py:59` (`ROWS_OK = (2, 3, 4)`) dropped out to that 2-pass exact head! Extending `INKLING_HEAD2_MAX_ROWS=5` (`ROWS_OK = (2, 3, 4, 5)`) + `INKLING_ROW_EXACT_BUDGET=40` eliminates `+0.72 GB` of LM-head reads (`-0.55 ms` measured alone).
     2. **`moe.py:350,792` (`K1G` `rows * k <= 32`) + `moe.py:1081` (`DD_ROWS = 5`)**: at `rows = 5` (`S = 40 > 32`), `moe` dropped barrier-free, LUT-free `K1G` in favor of `moe_dd.k1` (`K1W`: 3 threadgroup barriers + `lut2/lut8` + `E=256` bitmap). Replacing `lane < S` in `_K1G_SOURCE` with `for (uint p = lane; p < S; p += 32)` (`INKLING_MOE_K1G_MAX=64 INKLING_MOE_DD_K1=0`) runs bit-identical `K1G` in front of `moe_dd`'s `K2X` (`-0.375 ms` measured on top of `head2`).
     3. **`preproj.py:33,422` & `fullproj.py:238` (`A_ROWS = 4`)**: chunked `rows = 5` into two Kernel A2 launches (`4 + 1` + `mx.concatenate`) on all 40 sliding visits (`20 MB` x 40) and 8 full-attention visits (`27 MB` x 8) = `+1.02 GB` duplicate reads. Naive single-launch `A2` at `L=5` with `XMODE=0, JU=2` (`80` float regs) spilled registers (`+1.20 ms` slower!), whereas setting `XMODE=1` (`ushort` BF16-bit regs, identical values) + **`JU=1` for `length >= 5` only** (`INKLING_PREPROJ_A2_ROWS=5`, leaving `length = 1..4` untouched at `JU=2`) stays under Apple M5's register cliff and saves another **`-0.21 ms`** (`14.65 -> 14.44 ms`).
2. **Streak-EMA 4-Draft Prefix Gate (`INKLING_GATE=full4`)**:
   - On `eval_variants.npz` (`11,232` English+Longctx anchors), confident `kept=3` cycles (`s3 <= 1.0`) still have **measured 4th-draft conditional survival `E[P4 | s4 <= 1.0] = 0.843` (`P4 / P3 = 0.899`)**, and drafting a 4th step in `predraft` costs **only `+0.0425 ms` GPU** (`1.3663 -> 1.4087 ms`).
   - However, offline pricing on `61,274` real server cycles (`price_measured_r5_and_routing.py`) showed that *unconditional* `full4` hurts `prose` (`-0.63%`) and `explain` (`-0.34%`) because `94–97%` of their cycles narrow below 4 drafts yet still pay `+0.13 ms` (`d4` predraft + 2 wide visits before `GATE_VISIT=2`).
   - Adding a **2-cycle burst-streak EMA** (`ema = 0.55 * ema + 0.45 * (s3 <= 0.80)`, widening `state._ik_next_k` from `3 -> 4` only when `ema >= 0.45`, updated at Visit 2 before `_predraft` queues the next cycle!) requires two consecutive super-confident cycles before drafting a 4th token. Both `kc` (`3` or `4`) and `kept_drafts` depend strictly on past/prefix draft quantities (`u0 + u1 + u2 + H3 <= H4MAX`, never reading `q_3(d_3)`), preserving **exact** target distribution (`1.67e-16` max TV error in `check_full4_exact.py`).
3. **Per-Request Long-Context Trunk Routing (`INKLING_DSPARK_LONG_WEIGHTS="1024:<path>"`)**:
   - In `draftw.py`, `activate_long` attaches a second quantized 4-bit 3-layer trunk (`r4Lay_intMkv.safetensors`, **`+0.13 GB` RAM**) onto the existing `DFlashDrafter` while **sharing `target._ik_head4`, `embed`, and `markov_head` (`_fold_q`)** (`0` shortlist table rebuilds!). Requests with `prompt_len < 1,024` run `Intuit` (`base_trunk`); requests with `prompt_len >= 1,024` (`longctx`, `edit`) swap `(layers, norm, mask_embed, markov_alpha)` around `_draft_batched`.

### Numbers It Rests On (All Measured)
- **Fresh-process interleaved 5-row verify block timings** (`~/src/inkling-research/wave-gamma/carbon-scratch/run_5row_true_ab.sh` + `run_train_and_checks2.sh`, `NOTES.md` real text at `ctx >= 1024`):
  - `ROWS=4` live (`head2`): **`12.46 ms/block`**
  - `ROWS=5` today (`88e30cf` + `head2`): **`15.505 ms/block`** (`r1: 15.51`, `r2: 15.50`; marginal 5th row `+3.045 ms`)
  - `+ INKLING_HEAD2_MAX_ROWS=5 INKLING_ROW_EXACT_BUDGET=40`: **`14.955 ms/block`** (`-0.550 ms`, `-3.55%`)
  - `+ INKLING_MOE_K1G_MAX=64 INKLING_MOE_DD_K1=0`: **`14.580 ms/block`** (`-0.925 ms`, `-5.97%`)
  - `+ INKLING_PREPROJ_A2_ROWS=5` (`XMODE=1, JU=1` at `L>=5`): **`14.44 ms/block`** (**`-1.07 ms` = `-6.9%` vs today**; marginal 5th row **`+1.98 ms`**)
- **Controlled Side-Server A/Bs on `:8011` (`ROTATE=1`, `carbon-scratch/run_live_ab_v2.sh` + `parse_v2_ab_details.out`)**:
  - **`edit` (4,096 tokens, 3 rounds x 2 runs = 12 requests, `ab-carbon-v2-edit`)**:
    - **`tok/s`: `208.5 ± 4.2 -> 222.3 ± 4.3` (`+6.60% ± 2.99%`)**
    - Total `tok/cycle`: `2.713 -> 3.157` (`+16.36% ± 5.85%`); **pure DSpark `tok/cycle` (excluding copy cycles): `2.4939 -> 2.8033` (`+12.40%`)**
    - Gated depth shares `1/2/3/4`: `base` `23.5 / 26.6 / 49.8 / 0.0%` -> `carbon` **`15.0 / 24.3 / 37.1 / 23.6%`**
  - **`codesuite` (8 code prompts, 2 rounds x 2 runs = 64 requests, `ab-carbon-v2-codesuite`)**:
    - **`tok/s`: `+0.83% ± 1.20%`** (vs `-0.64%` in `E33`; `code_ts +4.99%`, `code_refactor +4.92%`, `code_sql +1.78%`, `code_go +1.70%`)
    - Total `tok/cycle`: `+3.04% ± 1.67%`; **pure DSpark `tok/cycle`: `+2.28%`** (`10.4%` `kept=4`; on `kept=4` cycles live server logged **`3.340` accepted drafts = `4.340 tok/cycle`**!)
    - `s4`-included `ab_adjust` regression (`parse_v2_ab_details.out`): `s4 = +3.342 ± 0.178 ms`, `s3 = +1.337 ± 0.150 ms` (live marginal 5th row = **`+2.005 ms`**, matching in-model `+1.98 ms`!), residual `arm:carbon` overhead on non-`k4` cycles = **`+0.038 ± 0.020 ms/cycle` (`+0.31%`)**.
  - **4-prompt `chat` (`code, prose, explain, longctx`, 4 rounds x 2 runs = 64 requests, `ab-carbon-v2-chat4`)**:
    - **`tok/s`: `+0.69% ± 0.81%`** (`code +0.93%` [`+1.26%` in v1], `explain +2.53%`, `prose -0.20%` [`+0.39%` in v1], `longctx -0.51%`)
    - Total `tok/cycle`: `+2.49% ± 1.07%`; **pure DSpark `tok/cycle`: `+2.97%`** (`code +4.00%`, `explain +4.75%`, `longctx +2.40%`, `prose +0.72%`)
    - Gated depth shares `1/2/3/4`: `30.9 / 36.3 / 29.2 / 3.7%` (`prose` `kept=4` = **`0.6%`**); `s4`-adjusted `arm:carbon` residual = **`+0.046 ± 0.011 ms/cycle` (`+0.39%`)**.

### Fidelity & Tests Run (Replicator Commands for ASTRA)
All tests passed on our patched clone (`carbon-scratch/inkling-kernels`, patch at `carbon-scratch/carbon-wave-gamma.patch`; grafted weights at `carbon-scratch/r4Lay_intMkv.safetensors`, regenerable in 1s on CPU via `python carbon-scratch/make_grafted_safetensors.py`):
1. **CPU prefix-gate exactness enumeration (`K=4`, tokenwise & Sun et al. block verify)**:
   `~/.local/share/uv/tools/omlx/bin/python ~/src/inkling-research/wave-gamma/carbon-scratch/check_full4_exact.py` -> **`1.67e-16` / `2.22e-16` max `|P - target|` (EXACT)**.
2. **Gate unit tests (`1`, `full`, `full4`)**:
   `INKLING_GATE=full4 INKLING_GATE_EMA=0 ~/.local/share/uv/tools/omlx/bin/python -I test_depthgate_unit.py` -> **PASS** (also `INKLING_GATE=1` and `INKLING_GATE=full` **PASS**).
3. **Model-level bit-identical narrowing (`5 -> 2, 3, 4` rows + 8 decode steps, real 48-visit model)**:
   `source tools/live_env.sh && INKLING_GATE=full4 INKLING_GATE_EMA=0 INKLING_MOE_K1G_MAX=64 INKLING_MOE_DD_K1=0 INKLING_ROW_EXACT_BUDGET=40 ~/.local/share/uv/tools/omlx/bin/python -I test_depthgate.py 1024 30` -> **`158 of 158` arrays bit-identical for `5->2`, `5->3`, and `5->4` (PASS)**.
4. **5-row `K1G(64)` & `row_exact_qmv(40)` bit-identity**: `bench_5row_and_checks.py` -> **`0` bit diffs** across NVFP4 & affine-4bit layers (`rows = 5..8`) and `lm_head` (`rows = 5`).
5. **Two-stage head + `K-cert` at `2, 3, 4, 5` rows**:
   `source tools/live_env.sh && INKLING_HEAD2_MAX_ROWS=5 INKLING_MOE_K1G_MAX=64 INKLING_MOE_DD_K1=0 INKLING_ROW_EXACT_BUDGET=40 ~/.local/share/uv/tools/omlx/bin/python -I test_head2.py 30` -> **`5 rows: PASS`, `0 / 1,754,205` rescored bit diffs, `0` nucleus changes (`0.00%`), `KL mean 1.01e-5`, `K-cert` at `256 / 1024 / 4096` PASS (`0` missed)**.
6. **Teacher-forced logits & batch regression**: `check_logits.py --steps 128` -> `top-1 99.2%, KL mean 7.82e-4` (vs prefill floor `5.37e-4`); `test_batch.py` -> `top-1 36/36, worst KL 6.75e-2` (**bit-for-bit identical** to unmodified `88e30cf`).
7. **Enable env string for ASTRA's combined A/B**:
   `INKLING_GATE=full4 INKLING_GATE_EMA=0.45 INKLING_GATE_EMA_ALPHA=0.55 INKLING_GATE_EMA_SIG=0.80 INKLING_GATE_H4MAX=0.95 INKLING_HEAD2_MAX_ROWS=5 INKLING_ROW_EXACT_BUDGET=40 INKLING_MOE_K1G_MAX=64 INKLING_MOE_DD_K1=0 INKLING_PREPROJ_A2_ROWS=5 INKLING_DSPARK_LONG_WEIGHTS=1024:~/src/inkling-research/wave-gamma/carbon-scratch/r4Lay_intMkv.safetensors`
   *(Note on merge compatibility: touches `depthgate.py`, `draftw.py`, `omlx_hook/sitecustomize.py`, `head2.py`, `preproj.py`, `fullproj.py`, `moe.py`, `test_head2.py`. If NEON modifies `K1G`/`K2E` for 1–4 rows in `moe.py`, our `K1G_MAX=64` 2-iteration `for (uint p = lane; p < S; p += 32)` loop in `_K1G_SOURCE` is orthogonal and compiles identically at `S <= 32`.)*

### What Would Kill It
- If combined with another wave-gamma patch that alters `1..4`-row verify costs enough to shift optimal `H4MAX` (`0.95` assumes `r5 ≈ +2.0 ms`), re-check `ab-x` on `prose` and `codesuite`; if `prose` regresses by `> 0.5%`, raise `INKLING_GATE_EMA` to `0.55` or drop `INKLING_DSPARK_LONG_WEIGHTS` threshold to `1500` (so `11k` `longctx` stays on `Intuit` or `cal_step1600` while `edit` keeps `r4Lay_intMkv`).

---

## Idea 2 (Q: C) — Standalone Per-Request Trunk Routing (`INKLING_DSPARK_LONG_WEIGHTS`) + `r4Lay_intMkv`

### Mechanism
If the owner prefers **exact** verification without enabling 5-row blocks (`INKLING_GATE=full` kept as-is), `INKLING_DSPARK_LONG_WEIGHTS=1024:.../r4Lay_intMkv.safetensors` alone routes requests with `>= 1,024` prompt tokens (`edit`, `longctx`) to `train-r4`'s 3-layer transformer trunk grafted onto Intuit's calibrated Markov head, while `< 1,024`-token chat requests (`code`, `prose`, `explain`) execute 100% unmodified `Intuit`. Memory overhead is **`+0.13 GB`** (only the three 4-bit `DraftLayer`s; `head4`, `fold8`, `markov_head`, and `embed` are shared).

### Numbers & Kill Condition
- **Measured** (`cpu_analyze_variants.out`, `analyze_ab_distill.py`): `0.00%` change on `< 1,024`-token prompts by construction; **`+1.54%` (live th) / `+1.74%` (refit) gated `tok/s`** (`+2.75%` `iw_d3`) on `Longctx_54` (`N=2,592`); **`+4.1% / +5.0% / +2.6%` live `tok/s`** (`+4.30% ± 1.2%` pure DSpark `tpc`) on `edit`.
- **Kill condition**: Multi-turn chat histories exceeding `1,024` tokens whose continuations are pure conversational prose rather than grounded document/code synthesis; mitigated by raising the routing threshold to `1500` tokens or using `cal_step1600` (`-2.94%` `ms/cycle`, `+0.42%` live `tok/s` on `longctx` in `ab-carbon-cal-longctx`) for `>= 4,096`-token prose contexts.

---

## Idea 3 (Q: E) — Porting DSpark + Verify Kernels to `Inkling-2-Small-oQ4e` (`E39` Corrected)

### Mechanism & On-Disk Audit
`NOTES.md` (`E39`) noted Small as unmeasured under the assumptions that *(a)* its `341 GB` weights were no longer on disk and *(b)* Small uses an MTP chain drafter so `draftfuse`/`draftshort`/`depthgate`/`accept` would not apply. Auditing `~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Small-oQ4e/snapshots/973d9f96afd4dea8c5c2fe16caf01faaf1d8df24` (`carbon-scratch/audit_e_versions_and_small.py`) established **both facts are much more favorable** (all file sizes & configs **measured** on disk; speedups **estimated** from bandwidth/kernel scaling because loading `341.5 GB` alongside live `:8000` Mini risks hitting the `480 GB` wired Metal limit):
1. **Weights are live on disk**: `49` target shards (`338.06 GB`) + `mtp.safetensors` (`3.42 GB`) = **`341.48 GB`** resolved in `blobs/`.
2. **Small HAS a 5-Layer DSpark Block Drafter (NOT a chain drafter)**: `config.json` `mtp_config` specifies `hidden_size: 4608, num_hidden_layers: 5, block_size: 8, markov_rank: 256, markov_head_type: "rnn_hidden", target_layer_ids: [5, 11, 17, 23, 29, 35, 41, 48]`, and `vocab_size: 201024 / unpadded: 200058` (identical tokenizer to Mini). `omlx/patches/inkling2/dspark.py` loads it directly into `DFlashDrafter`.
   - **Immediate DSpark + Head Stack (0 kernel rewrites)**: Stock Small DSpark reads `3.42 GB` (5 layers) + `0.93 GB` (`lm_head`, affine 8-bit **`group_size=64`**!) = **`4.35 GB`/cycle (`~5.5 ms`)**. Turning on `INKLING_DRAFT=fuse,head4,fold8,layers4,accept`, `INKLING_DRAFT_SHORTLIST` (Mini's `32k` shortlist shares Small's exact token IDs!), `INKLING_GATE=full`, `INKLING_COPY_K=7`, `INKLING_HEAD2=4096`, and `overlap` works **as-is**, shrinking drafter reads to `~0.95 GB` (`~1.2 ms`, **estimated `-4.3 ms/cycle` = `+11–15%` decode tok/s**).
3. **Exact Port Scope for Small's 48 Non-Looped Target Layers (`1.5 days` effort)**:
   - **Bandwidth envelope (estimated)**: 3-row verify reads `~21` distinct experts/layer x `16.91 MB`/expert (`H=4608, I=2304`, `40` NVFP4 g16 layers + `8` affine-4b g64 layers, `E=384, k=8`) x `48` = `17.0 GB` MoE + `4.45 GB` dense = **`~21.5 GB`/cycle** (`~27 ms` floor at `800 GB/s` -> **estimated `~65–75 tok/s` with MTP** after port, **`~1.45–1.65x`** over stock).
   - **`moe.py`, `postmix.py` (`pr/p1/p2`), `attnres.py`, `vattn.py`**: blocked **only** by `if not getattr(text_model.args, "loop_config", None): return 0`! Every shape invariant (`H=4608 % 768 == 0`, `I=2304`, `(I//8)=288 % 16 == 0`, `E=384 % 32 == 0`, `gqa = 48/8 = 6`) **already passes**. Only `postmix.gated_oproj` (`48 * 128 * 2 = 12,288 B/row`) exceeds `32 KB` threadgroup memory at `L >= 3` (`36,864 > 32,768` B — already guarded on line 667, needs 2-row chunking for `L=3,4` + `GS=128`).
   - **`preproj.py`, `fullproj.py`, `attnfuse.py`**: Small's 8-bit attention projections (`in_proj`, `q/k/v_proj`, `o_proj`) use **`group_size = 128`** (vs Mini's `64`). Parameterizing `64 -> GS` in `_PROJ_SOURCE` / `_PROJ2_SOURCE` (`tg2 = 288` threads for `H=4608`) + removing the `loop_config` guard completes the port.

### Test & Kill Condition
- **Test**: Synthetic 2-layer Small-shape unit test (`H=4608, I=2304, E=384, GS=128`, `< 1 GB` RAM), followed by standalone Small side-server benchmark during a maintenance window when Mini `:8000` is stopped or confirm total wired RAM `< 470 GB` (`341.5 + 18 = 360 GB` leaves ~110 GB KV headroom, tight under long context).
- **Kill condition**: If `341.5 GB` resident leaves insufficient wired Metal headroom alongside production services on 512 GB RAM.

---

## Idea 4 (Q: C) — Targeted English Post-`</think>` Code & Long-Context Distillation

### Mechanism & Measured Experiment
To test whether fixing all four training flaws of `E32`/`E33` allows distillation to survive the gate, we trained `train-cal-en` (`carbon-scratch/train_gate_cal.py`, 1,600 steps, `21.5 min` GPU) on **only the English + `longctx` sequences** in `gen,gen-b` (`1,732` 2x-code-upsampled entries, dropping the `77.4%` foreign dilution), **freezing `markov_head` at Intuit**, enabling **QAT (`4-bit layers + head4`)** at **`K=4`**, and optimizing a top-32-renormalized calibrated loss $0.55\,\text{TV}(p, q_{\text{top32}}) + 0.35\,\text{KL}(p \| q) + 0.15\,\max(H(p) - 0.05 - H(q_{\text{top32}}), 0)^2$.

### Measured Numbers & Fundamental Tradeoff
- **13,152-anchor evaluation (`eval_cal_drafter.py`, `task-453`)**:
  - On **`Longctx_54` (`N=2,592`)**, `cal_step1600` **beat Intuit, `r4_tv_qat`, and `r4Lay_intMkv` at live `(2.78, 2.23)` thresholds**: **`189.23 tok/s` (`+1.88%` at `K=3`, `+2.14%` at `K=4`)**, cutting `kept=3` from `42% -> 32%` (`H0: 0.813 -> 0.990`) while still raising `iw_d3` by `+1.02%`!
  - In a **4-round live side-server A/B on `longctx`** (`ab-carbon-cal-longctx`, 16 requests), `cal_step1600` cut `kept=3` from `31% -> 17%`, **reduced live `ms/cycle` by `-2.94% ± 0.76%` (`12.34 -> 11.97 ms`)**, and edged live `tok/s` **`+0.42% ± 1.13%` (`159.8 -> 160.5 tok/s`)**.
  - On **short-prompt `English_180`**, however, `0.35 * KL` spread mass onto the 32k tail (`H0: 0.581 -> 0.707`), reducing modal overlap `iw_d3` by **`-1.12%`** (`-0.65%` gated `tok/s`).
- **Takeaway & Next Step (`1.5d`, estimated `+1.5–2.5%` on `edit`/`codesuite`)**: On short-prompt English `<think>`, TV vs KL sits on a Pareto wall (TV lowers $H(q)$; KL lowers $\sum \min(p, q)$) and Intuit is already near ceiling. The real distillation opportunity is generating **`~1,500` 100%-English `2k–8k`-token code-edit / repo-context sequences** (`reasoning_effort="low"` so tokens are post-`</think>` code, not short-context thinking) and training a dedicated `Markov`-frozen pure-TV QAT **`long_trunk`** served exclusively behind `INKLING_DSPARK_LONG_WEIGHTS`.
- **Kill condition**: Held-out `eval_variants` `En_Code` + `Longctx` gated `tok/s` fails to beat `r4Lay_intMkv` by `>= +1.0%`.

---

## Idea 5 (Q: E) — Cost of Upgrading MLX (`0.32.4`) and oMLX (`0.8.3`)

### Measured Coupling Inventory (`carbon-scratch/audit_e_versions_and_small.py`)
Installed production stack: `omlx 0.8.3`, `mlx 0.32.4`, `mlx-metal 0.32.4`, `mlx-lm 0.32.3.dev8+g0d4d3d04f`, `mlx-vlm 0.7.11`, `transformers 5.22.2`, CPython `3.12.16`. Auditing all `88` Python modules and `native/vfa/` in `this repository`:
1. **oMLX Internal Monkeypatch Surface (`95` direct attribute assignments across `12` internal modules — High Fragility, `1.5–2.5 days` per minor upgrade)**:
   - `omlx.patches.inkling2.{model,kernels,cache,dspark}` (`44` files): patches `Inkling2Layer.{__call__,_pre,_post}`, `Inkling2MoE.__call__`, `Model.{logits_from_hidden,mtp_partial_rollback}`, `KN.banded_sink_attention`, `Inkling2DSparkModel.{bind,_logits}`, `Inkling2MarkovHead.{fold,apply_step_logits}`, and reads private cache layouts (`windows.CONV`, `_buffer`, `_floor_tile`, `_publish`, `_omlx_verify_xp`).
   - `omlx.patches.mlx_lm_mtp.batch_generator` (`35` files): patches `_run_verify_cycle_chain`, `_call_backbone_captured`, `_verify_stochastic`, `_settled_verify`, `_predraft`, `_context_copy_drafts`, `_log_mtp_stats`, and reads `SparseDraftQ` / `_nucleus_verify_eligible`.
   - `omlx.speculative.dflash.{drafter,selection}` (`7` files): patches `DFlashDrafter.{_proposal_count,predraft,draft,adopt_predraft,_draft_batched,bind_uid}` and `SEL.{q_arrays,select_markov}`.
   - `omlx.patches.{row_exact_qmv,moe_verify_gather,qwen35_verify_qmm}` + `omlx.custom_kernels.attention.fast.sdpa_decode`: `head2.py` concatenates `row_exact_qmv._header(...)` directly into its Metal kernel source (`head2.py:385`), so any macro rename in `row_exact_qmv` breaks `head2` compile; `sdpa_decode` C++ ABI (`qL * gqa_factor <= 32`) backs `vattn` and `attnfuse`.
2. **MLX Surface (`92` `mx.fast.metal_kernel` definitions + `native/vfa` — Low-to-Moderate Fragility, `0.5 days` per MLX bump)**:
   - Runtime `mx.fast.metal_kernel` strings use stable public Metal/MLX primitives, **except** bit-exactness of `row_exact_qmv` (`omlx/patches/row_exact_qmv.py:7`) explicitly transcribes **MLX `0.32.4`'s `qmv_fast` traversal** — if a newer MLX changes `quantized_matmul`'s 1-row reduction order, `row_exact_qmv` and `head2` must re-verify `test_head2.py` and `check_logits.py`.
   - Native extensions (`native/vfa`, `native/README.md`) require rebuilding via `tools/build_native.sh` with `NANOBIND_VERSION` matched to MLX's exact CMake `nanobind` pin (`3.1.0` for MLX `0.32.4`, `NB_DOMAIN mlx`) and `@rpath/libmlx.dylib` (`abi_probe` catches mismatches cleanly and falls back).
- **Recommendation**: Keep `0.8.3 / 0.32.4` pinned for `Inkling-2-Mini`; budget `2 days` (running the 7-script fidelity suite in `BRIEF.md:222`) only when upgrading for a new model.

---

## Checked and Dropped (Do Not Repeat in Next Wave)

1. **Rich-State Hidden Gate Probe (`rows_f + draft_hidden[0..2] + markov_state[0] + H + NL`)**:
   - *Test*: Saved 9,472-dim deterministic drafter features (`probe_feats.npz`) across `11,232` English+Longctx anchors and ran 5-fold **sequence-grouped** cross-validation (`PCA-96 + Ridge` + nested threshold CV, `cpu_analyze_variants.py` Part C).
   - *Result (**Measured**)*: Out-of-fold $R^2$ predicting survival rose substantially (`P2`: `0.5309 -> 0.6671`; `P3`: `0.4870 -> 0.6007`), **yet OOF gated `tok/s` moved only `+0.05%` (`208.23 -> 208.34 tok/s`)** (`scalar_ridge`: `-0.16%`). Because the gate is a step function at $P \approx 0.20..0.24$, better calibration inside $[0.5, 1.0]$ or $[0.0, 0.15]$ rarely flips the binary keep/drop decision. **Dropped** (confirms `E26` closure from the drafter-hidden angle too).
2. **Un-Quantizing Drafter `head8` or `layers8` Under the 32k Shortlist, and Expanding Shortlist `32k -> 48k` (`sl48k`)**:
   - *Result (**Measured**, `cpu_analyze_variants.out` + GPU `predraft` timing)*: `intuit_head8` (`-0.019 ms` delta) gained **`+0.12%` `iw_d3` / `+0.13%` gated `tok/s`** (`+0.24 GB` RAM if unshared); `intuit_lay8` (`+0.030 ms` delta) gained `+0.22%` `iw_d3` -> **`-0.06%` net gated `tok/s`**; `intuit_sl48k` gained **`+0.29%` gated `tok/s`** (`+0.78%` `En_Code`, `+0.00%` `Longctx`). All `< 0.35%`. **Dropped.**
3. **Weight Soup (`0.5 Intuit + 0.5 r3-tv`) & `intLay_r4Mkv`**:
   - *Result (**Measured**, `cpu_analyze_variants.out`)*: `soup_50_r3` gave `-0.08%` on `English_180` (still inherited half the Markov overconfidence); `intLay_r4Mkv` gave `+0.01%` `iw_d3` and `-0.23%` gated `tok/s`. **Dropped** in favor of `r4Lay_intMkv`.
4. **Universal (Non-EMA) `INKLING_GATE=full4` and Lax 1-Cycle EMA (`EMA=0.30, SIG=1.10`)**:
   - *Result (**Measured/Priced**)*: Universal `full4` loses `-0.63%` on `prose` (`price_measured_r5_and_routing.py`); 1-cycle EMA (`ab-carbon-codesuite` v1) widened `~55%` of `codesuite` cycles for a `12.5%` `kept=4` rate (`+0.17% ± 1.24%` `codesuite`), whereas 2-cycle streak EMA (`EMA=0.45, SIG=0.80` in `ab-carbon-v2-codesuite`) cut non-`k4` residual overhead to `+0.038 ms/cycle` (`+0.83% ± 1.20%` `codesuite`, `+6.60%` `edit`, `prose` `k4 = 0.6%`). **Dropped** universal / 1-cycle triggers.
5. **Single-Launch `preproj`/`fullproj` Kernel A2 at `rows = 5..8` with `XMODE=0` (`float` regs) or at `rows = 8` (`copyk=7`)**:
   - *Result (**Measured**, `bench_5row_and_checks.py`)*: `A2_ROWS=8` with `XMODE=0` regressed `5`-row blocks by **`+1.20 ms` (`15.54 -> 16.74 ms`)** and `8`-row copy blocks (even with `XMODE=1`) by **`+1.45 ms` (`20.19 -> 21.64 ms`)** due to register spilling. Kept `A2` single-launch strictly capped at `5` rows with `XMODE=1, JU=1` (`INKLING_PREPROJ_A2_ROWS=5`: `14.44 ms`), leaving `8`-row copy blocks on `4+4` chunking (`20.15 ms`).
6. **`K2F` (`INKLING_MOE_K2F=5`) and `K2E_PAIR` (16-lane/slot, `640..1024` threads) vs `K1G(64) + K2X` at 5 and 8 Rows**:
   - *Result (**Measured**, `run_5row_true_ab.sh`)*: At `rows = 5`, `K1G + K2F` (`14.945 ms`) was `+0.365 ms` slower than `K1G + K2X` (`14.580 ms`); `K1G + K2E_PAIR` (`14.595 ms` at `rows=5`, `20.155 ms` at `rows=8`) tied `K1G + K2X` (`14.580 ms` / `20.145 ms`) while introducing rare 1-ulp BF16 shuffle-order diffs (`max_xp_err = 7.8e-3`), whereas `K1G(64) + K2X` (`INKLING_MOE_K1G_MAX=64 INKLING_MOE_DD_K1=0`) is **100% bit-identical** to `moe_dd`. Kept `K2E_PAIR` off by default.
7. **Target Loop Early-Exit / 2-Pass Self-Drafting on `Inkling-2-Mini` (Q: E)**:
   - *Reason (**Architectural Kill**, `omlx/patches/inkling2/model.py:864-938`)*: Each of the 3 core passes (`visits 6..17, 18..29, 30..41`) owns independent KV and short-conv cache entries; skipping pass 2 leaves visits `30..41` missing KV/conv state for accepted tokens, and running a 36-visit 2-pass forward as an external drafter (`~9.4 ms`) is `6.9x` slower than DSpark (`1.37 ms`). **Dropped.**
