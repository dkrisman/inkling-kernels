# Inkling 2 Mini custom kernels: notes

The experimental record behind this repository: every kernel, every A/B and every dead end, in the order
they happened. `README.md` has the current results, the install steps and how the pieces fit; this file is
the lab notebook.

**State on 5 Dec 2026** (oMLX 0.8.4, M5 Ultra; production check, prefill included): 1 request ~200 tok/s;
aggregate ~400, ~580 and ~735 tok/s at 8, 16 and 32 concurrent requests. "Next candidates" near the end has
where the time goes and what is open or closed.

How to read it:
- The sections before "Drafting and acceptance (round 8)" are the early kernel rounds on oMLX 0.8.3, before
  entries were numbered. From there, entries E1-E92 are numbered and (from E39) dated. E1-E48: drafter,
  acceptance, depth gate and the research waves on 0.8.3. E49: the port to oMLX 0.8.4. E52-E61: concurrent
  requests on lanes and shared forwards. E62-E90: oMLX's own batched MTP from 5 requests up, with this
  repository's kernels and drafter path. E91-E92: final profiles of the batched and single-request paths.
- "Production" is the author's own oMLX server, run with the launcher's settings (`examples/omlx-inkling.sh`);
  "live" means on in that configuration.
- Raw output cited by an entry is in `research/results/`. Paths under `~/src/inkling-research/` are the author's
  local scratch data (captures, raw logs) and aren't included.
- Files: tests (`test_*.py`) are in `tests/`; benches and probes (`moe_bench.py`, `check_logits.py`,
  `draft_bench.py`, `fable_bxr.py`, ...) in `tools/`; parked experiments (`persist.py`, `fastpath.py`,
  `moe_fused.py`, `moe_wide.py`, ...) in `experiments/`. Entries name files without the folder.
- Research waves alpha, beta and gamma were rounds of parallel AI research agents with code names (Fable,
  Carbon, Astra, Neon); their reports and patches are in `research/wave-*/` (`research/README.md`).

Original goal: close the gap between oMLX's Inkling 2 Mini decode on the M5 Ultra and EXO's claimed
210 tok/s. Model: `mlx-community/Inkling-2-Mini-oQ4e-mtp`, then on oMLX 0.8.3 and MLX 0.32.4.

**Production configuration is MTP fixed depth 2** (each decode step verifies a 3-row block).
Changes are judged there; wins that only show with MTP off are parked.

## Status at E26 (oMLX 0.8.3, historical)

| Real chat (`bench/chat_bench.py`) | Stock | Live kernels |
|---|---|---|
| MTP fixed depth 2 | 81.7 tok/s | **~180** (code ~200, prose ~178, 11k context ~158) |
| MTP off | 62.7 | 87.6 (before overlap) |

Live: `MLX_MAX_OPS_PER_BUFFER=1000` + `MLX_MAX_MB_PER_BUFFER=600` (E10; 4000 until E112) + `INKLING_ATTNFUSE_ATTN=omlx` + `INKLING_VATTN_ATTN=omlx` (E11) + `INKLING_MOE_FAST=1` + `INKLING_MOE_DD_FAST=1` (E12) + `INKLING_GATE=full` (E13) + `INKLING_DRAFT_SHORTLIST=data/draft-shortlist-32768.npy` (E16) + `INKLING_PREPROJ_A2=1` + `INKLING_MOE_K1N=1` (E18) + `INKLING_MOE_K1G=2` (E19) + `INKLING_FULLPROJ_A2=3` (E20) + `INKLING_POSTMIX_OPROJ=1` + `INKLING_POSTMIX_PR_BF16=1` + `INKLING_MOE_K2E_HALF=4` + `INKLING_HOST_DIET=1` + `INKLING_LAYER0_FUSE=1` + `INKLING_HEAD2=4096` (E25) + `INKLING_GATE_SCORE=lpq INKLING_GATE_HMAX=2.78 INKLING_GATE_H3MAX=2.23` (E26) + `INKLING_KERNELS=loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap` +
`INKLING_DRAFT=fuse,head4,fold8,layers4,accept` (set in the service script, now `examples/omlx-inkling.sh`), Mini pinned, MTP at fixed depth 2.

Fidelity of the live stack (`check_logits.py`, teacher-forced 256 steps vs stock): KL
9.4e-4–1.1e-3, 99.2–99.6% top-1 (with postmix and fullproj: 1.07e-3, 99.6%). The stock model's own batched-vs-step variation is KL 1.3e-3,
99.6% top-1, so the kernels stay inside the model's numeric noise.

## Ceiling

Bytes read per token (48 layer visits: 6 prelude, 12 core x 3, 6 tail):

| Part | GB/token |
|---|---|
| Routed experts (8 of 128 per visit, NVFP4 layers 0-19, affine-4 g64 layers 20-23) | 1.72 |
| Attention projections (8-bit affine) | 1.38 |
| LM head (8-bit) | 0.49 |
| Loop controllers (bf16 after conversion) | ~0.11 |
| **Total** | **~3.7** |

Measured read bandwidth is 947 GB/s, so the floor is ~3.9 ms/token (~256 tok/s) single-row.
200 tok/s without speculative decoding would need ~80% of roofline on every kernel; EXO credits
"adaptive drafting", so their number very likely includes it.

With MTP depth 2 a step verifies 3 rows. The rows pick their own experts, so a verify block
reads up to 24 distinct experts per visit instead of 8: expert bytes grow with the union of
the rows' choices, everything else is read once.

**Correction (E18, round 14).** For the verify block the bytes are not what binds. With cold
weights each weight-streaming kernel costs its warm compute plus a little (7-17 us), and all of
them run at ~2.5 T multiply-adds/s; a row is ~4.9 G multiply-adds per block, which is its ~2 ms.
A distinct expert costs 2.6 us per visit (4 MB, i.e. ~1.5 TB/s), so the "947 GB/s" figure is not a
ceiling for these reads. Per-kernel costs, warm and cold: "Where a verify block goes" in
HANDOFF.md and E18 below.

## Kernels

### Live

| Module | Replaces | Gain (standalone, ms/token) |
|---|---|---|
| `MLX_MAX_OPS_PER_BUFFER=200` | default 50-ish commits | 59 -> 70 tok/s (swept 50/100/200/400/800/1000/4000) |
| `loopmix.py` | loop controllers `_mix_messages` (~20 ops, four one-row FP32 matmuls) -> 2 kernels, BF16 transposed weights (exact copies) | 70 -> 81 tok/s |
| `moe.py` | routed experts (gather_qmm x2, scale gathers, casts, SwiGLU, weighted sum: ~13 dispatches) -> K1 (w13 + softcapped SwiGLU) + K2 (w2 + weighted sum); NVFP4 and affine-4 decoded in-kernel at the stock BF16 rounding points | 14.5 -> 13.3 |
| `preproj.py` | sliding-window attention input stage (norms, in_proj, k/v short convs, l2-clips, v unit-RMS, rel matmul) -> kernel A (RMSNorm + 8-bit qmv, 269 threadgroups of 32 rows) + kernel B (per-head epilogues) | 12.37 -> 11.49 |
| node diet | per-call `mx.contiguous`, same-dtype casts, reshapes in the wrappers | 3,933 -> 3,067 graph nodes, 11.5 -> 11.25 |
| `overlap.py` | submits the partial graph (`mx.async_eval(h)`) every 4 layer visits of a 1-4 row forward, so the GPU runs while Python builds the rest | 3-row verify block 17.6 -> 15.1 ms; 1-row 11.24 -> 10.73; **chat at MTP depth 2 +6%** |
| `draftfuse.py` + `draftq.py` (`INKLING_DRAFT=fuse,head4,fold8,layers4`) | DSpark drafter tail: logits only for the verified positions, compiled Markov step, sparse top-p draft sampling; 4-bit LM-head copy, 8-bit Markov fold, 4-bit draft layers | drafter GPU 1.95 -> 1.06 ms per cycle; **chat at MTP depth 2 +6%** |
| `draftfuse.activate_nucleus` (`INKLING_DRAFT=...,nucleus`) | dense stochastic verify (three 201k top-p sorts, vocab-wide residuals) in predraft cycles -> oMLX's own nucleus fast path (512 candidates per row; dense redraw on a miss) | acceptance GPU 0.53 -> 0.32 ms; misses 0.1-0.2% of cycles; **chat +2%** (superseded by `accept`) |
| `vattn.py` | row-exact verify attention (one decode SDPA + mask build per row) -> rows as heads: one layout kernel + one SDPA with per-row sinks | verify block 14.35 -> 13.99 ms (1k ctx), 15.44 -> 14.65 (11k), 17.38 -> 15.28 (22k); **chat +2%, 11k context +8%** |
| `postmix.py` + `attnres.py` | post-attention chain (short conv + residual, unit RMS, MLP residual mix, mlp_norm, casts, FP32 router matmul, top-k: ~8 dependent kernels) -> one kernel PR (16 threadgroups of 768 threads per row; last threadgroup does top-k); attention-input unit RMS folded into its mix; all residual mixes at 768 threads; loopmix down dot products split over 3 simdgroups | verify block 14.73 -> 13.63 ms; **chat +7.6%** (127.3 / 127.6 / 127.0 -> 136.7 / 137.8 / 136.5) |
| `fullproj.py` + preproj kernel A at 1024 threads x 64 rows | full-attention input stage (3 norms, q/k/v projections, dynamic convs, clips, tau, rel: ~20 dispatches) -> 2 kernels like preproj; preproj's projection kernel 256 x 32 rows -> 1024 x 64 rows per threadgroup | verify block 13.64 -> 13.05 ms; **chat +5.2%** (136.8 / 135.2 / 135.0 -> 141.9 / 141.9 / 144.3) |
| `attnfuse.py` | sliding visit: kernel B -> (window append's 2 SliceUpdates \|\| vattn layout kernel) -> SDPA becomes kernel B' -> SDPA: the epilogue writes q in rows-as-heads layout, the sinks, the additive mask (relative bias, causal, window) and the new keys/values straight into the window buffers; bit-identical | verify block 12.96 / 13.01 -> 12.87 / 12.89 ms; **chat +1.5%** (144.9 / 143.7 / 142.7 -> 144.5 / 146.5 / 146.7) |
| `moe.py` K2C | experts' K2 -> stock MLP short conv + residual: K2C does w2 + weighted sum, then the conv over the rows (threadgroup = rows x 2 simdgroups, each the K2 dot of one (row, channel)) and writes h and the FP32 padded window; bit-identical | verify block 12.86 / 12.85 -> 12.70 / 12.70 ms; **chat +1.8%** (145.8 / 143.8 / 145.7 -> 148.8 / 146.6 / 147.8) |
| `moe.py` K2E | K2C turned expert-major: threadgroup = rows x 8 slots for 8 output channels, each simdgroup runs its expert's 8 consecutive w2 rows two at a time (contiguous reads, shared activation loads); slot-order sum through threadgroup memory; bit-identical | verify block 12.66 -> 12.48-12.58 ms; **chat +2.1%** (145.2 / 147.0 / 147.2 -> 147.8 / 150.5 / 150.5) |
| `accept.py` (`INKLING_DRAFT=...,accept`) | stochastic verify (top-p cutoff, acceptance, residual and bonus draws) -> 4 kernels; ineligible cycles keep oMLX's path with the nucleus fast path | acceptance ~0.33 -> ~0.09 ms; **chat +0.7% over nucleus**; block verification in K4 (`INKLING_ACCEPT_BLOCK=1`, E9): +0.012 accepted drafts per cycle, exact |
| `draftw.py` (`INKLING_DSPARK_WEIGHTS`) | bundled DSpark drafter weights -> intuit/Inkling-2-Mini-dspark (Apache-2.0, same architecture: 54 tensors, names, shapes, dtypes) under the same model id; output distribution unchanged | tokens/cycle prose 1.85 -> 1.97, explain 1.89 -> 1.98; **chat +3.3%** (148.0 / 149.0 / 147.5 -> 152.7 / 153.2 / 153.4) |
| wide verify fast path (`INKLING_WIDE_ROWS=16`) + `copyk.py` (`INKLING_COPY_K=7`) | 5-16 row blocks fell off every fast path (MAX_ROWS = 4): overlap, postmix, K2C, preproj/fullproj/attnfuse (kernel A in 4-row chunks, kernels B/B' loop rows over simdgroups), vattn now take up to 16 rows; copy cycles then propose up to 7 copied tokens (8-row windows) | 5 / 8 / 16 rows 25.1 / 32.8 / 53.8 -> 18.2 / 23.2 / 42.3 ms; **edit task +6.7%** (176.3 -> 188.1); standard prompts unchanged (3 rows bit-identical) |
| `moe_dd.py` (`INKLING_MOE_DD=x`) | 5-16 row blocks: K1 deduplicated per distinct expert (decode once, apply to every routed row); w2 + sum + conv deduplicated in one launch (K2X; 32 channels per threadgroup at 5-8 rows, 16 above); bit-identical | 8 / 12 / 16 rows -3.4 / -9.1 / -9.5%; copy cycles 27.27 -> 26.66 ms; ~+0.3% on edits (below chat noise) |
| oMLX `sdpa_decode` for the verify attention (`INKLING_ATTNFUSE_ATTN=omlx`, `INKLING_VATTN_ATTN=omlx`; E11) | MLX SDPA in vattn / attnfuse -> oMLX's bundled decode SDPA (one K/V read per KV head for its 9 queries) | ms/cycle -1.9% |
| register FP4 decode (`INKLING_MOE_FAST=1`, `INKLING_MOE_DD_FAST=1`; E12) | threadgroup LUT decode in K1 / K2E -> FP16 bit tricks | ms/cycle -0.6% |
| `depthgate.py` (`INKLING_GATE=full`; E13) | fixed two drafts -> 3 proposed, block starts 4 rows wide and keeps 1-3 drafts after visit 2 by the drafts' entropies | chat +1.8% |
| `draftshort.py` (`INKLING_DRAFT_SHORTLIST=data/draft-shortlist-32768.npy`; E16) | drafter head, Markov fold and candidate kernels over 201k tokens -> 32k + the request's history | chat +2.5%, ms/cycle -2.2% |
| `preproj.py` kernel A2 (`INKLING_PREPROJ_A2=1`; E18) and `fullproj.py` (`INKLING_FULLPROJ_A2=3`; E20) | kernel A (activations re-staged per step) -> column-major: a thread owns 16 hidden channels and walks the weight rows | 4-row block -0.3 ms, 3-row -0.1 |
| `moe.py` K1N (`INKLING_MOE_K1N=1`; E18) | K1's scale LUT + threadgroup barrier -> FP16 bit decode of the scale bytes, gate / up words loaded together; affine layers too (E20) | -0.2 ms per block, bit-identical |
| `moe.py` K1G (`INKLING_MOE_K1G=2`; E19) | one decode per (row, slot) -> one per expert group, found inside each simdgroup | ms/cycle -1.06%, bit-identical |

- `moe` opts in only for looped checkpoints (Mini); not validated on Inkling 2 Small.
  Routing stays stock. Experts run at ~700-720 GB/s in isolation (floor 36 MB/visit, ~38 us).
- `preproj` is bit-exact for 1 row; verify rows <= 4 show occasional one-ulp BF16 differences.
- All live kernels compute rows independently ("row-exact" for MTP verify).
- `INKLING_DRAFT` changes only the proposals: acceptance reads each draft's actual distribution,
  so the output distribution stays exact (`test_draftfuse.py`, end to end through oMLX's
  `_verify_stochastic`). See "DSpark drafter" below.
- `overlap` changes only when work is submitted: bit-identical outputs (`test_overlap.py`,
  verify blocks with DSpark captures and decode steps). Opted in for looped checkpoints only.

### Parked (MTP-off-only win)

- **`fastpath.py`**: replaces `Inkling2TextModel.__call__` for batch 1, 1-4 rows, BF16. Each
  sliding visit runs as 6 kernels (10 on loop passes): PRE (residual mix + norms + in_proj),
  ATT (convs, clips, rel bias, split-K window attention), O (combine + gate + o_proj + conv),
  R (MLP mix + norm + router logits), K1 (top-k + w13 + SwiGLU), K2C (w2 + sum + conv +
  residual). 3,067 -> 1,188 graph nodes, 11.25 -> 10.80 ms standalone. Chat: **+4.5% MTP off,
  within noise at MTP depth 2**. Opt-in: `INKLING_KERNELS=loopmix,moe,preproj,fastpath`.

### Experimental, unsafe in the server

- **`persist.py`**: each visit (sliding and full attention) as one persistent kernel with grid
  barriers; 137 graph nodes/step, 10.19 ms standalone (98 tok/s). **Breaks under MTP in the
  server**: the 320 threadgroups are not all co-resident next to other GPU work, barriers run
  to the spin cap, and the kernel continues with stale data (wrong tokens, 0.2-2 tok/s).
  At `PS_NTG=160` it is safe but no faster than fastpath. Do not enable.

### Tried, no gain (kept in the repo, not enabled)

| Module / variant | Result |
|---|---|
| `attn.py` fused decode attention (2 dispatches) | correct; 15.75 vs 13.3 ms end to end |
| `postproj.py` gate + o_proj + conv + residual | exact; 11.62 -> 11.55 (noise) |
| `route.py` MLP norm + router + top-k (split over 16 TGs, top-k in K1) | exact (48/48 expert sets); no gain. Single-TG version slower |
| `attnres.py` unit-RMS folded into attention-residual mix | no gain at 256 threads; **live at 768 threads** with postmix |
| MoE vector loads `INKLING_MOE_V1/V2`, FP16 bit-trick decode `INKLING_MOE_FAST` | no change (single-row) |
| MoE activations staged in threadgroup memory, 16/8-byte weight loads | slower (99 vs 81 us/visit); reverted |
| `moe_wide.py` expert layouts (wide uint4 loads, dedup per distinct expert, more loads in flight, split rows, lean decode) | no in-chain gain at 3 rows; see "Expert kernels at the verify shape" |
| `moe_fused.py` dedup pair (K1D + K2D), one-kernel w13+w2, ticketed single launch, qmv-style K2 | equal to live on real-text verify blocks and in chat; see "Expert kernels, round 2" |
| `dsparkctx.py` long context for the drafter's global layer (E11) | tokens/cycle -0.2% ±1.8; the drafter does not use older context |
| K2E 16-lane rows `INKLING_MOE_K2E_HALF=1` (E12) | 3 rows equal, 4 rows -0.1 ms; not bit-identical |
| `loopmsg.py` loop messages once per pass (E17) | bit-identical, -0.002 ms per block |
| kernel A2 with half-precision products `INKLING_PREPROJ_A2_X=2|3` (E18) | not exact and no faster in the block (13.89 vs 13.73 ms) |
| K2E LUT-free scale decode `INKLING_MOE_K2E_PLAIN=1` (E18) | 0 / +0.05 ms |
| K2F + KS, barrier-free K2 dots with a separate sum / conv `INKLING_MOE_K2F=2` (E19) | bit-identical; even at 4 rows, +0.1 ms at 3 |
| K2E reading an 8-bit copy of the w2 codes `INKLING_MOE_K2E_W8=1` (E36, `test_k2e_w8.py`) | bit-identical; +0.8 / +1.1 / +1.0 ms per block at 2 / 3 / 4 rows |
| NVFP4 scales pre-decoded to FP16 for K1G and K2E `INKLING_MOE_SCH=1` (E37) | bit-identical; +0.45 ms per block at 3 and 4 rows |
| Loop down kernel's message half precomputed (Neon 8): per visit `INKLING_LOOPMIX_SPLITM=1`, once per pass with `loopmsg` `=2` (E37) | +0.18 ms per block; pass entry 0.00 at 3-4 rows, +0.08 at 2 |
| Full-attention loop visits' message mix skipped outright (timing probe `INKLING_FULLPROJ_PROBE=skipmix`, E38) | 0.00-0.02 ms per block at 3 and 4 rows: the bound for fusing it; it already overlaps the chain |
| not kept in the tree (described in E18 / E19): K1 with 16-byte loads of codes, scales and activations; K2 grouped inside K2E's threadgroup | slower (14.5 vs 13.47 ms; 13.5-13.8 vs 13.26) |

## Results history

Real chat, temperature 1.0, reasoning on (from k2 on another session's macOS VM loaded the GPU):

| | Stock | loopmix | + moe | + preproj | + node diet |
|---|---|---|---|---|---|
| MTP off | 62.7 | 71.5 | 73.8 | 86.2 | **87.6** |
| MTP adaptive max 2 | 81.0 | 89.6 | 93.4 | 102.1 | |
| MTP fixed 2 | 81.7 | | | 104.1 | **105.5** |

MTP re-tuned with the kernels: fixed 2 (104-105.5) > adaptive max 2 (100-102) > fixed 3
(101.8) > adaptive max 3 (98.9).

Big-kernel A/B (side oMLX on :8011, 4 prompts x 2 runs x 2 interleaved rounds, 1024 tokens):

| Path | MTP off | MTP fixed 2 | Accept (depth 2) |
|---|---|---|---|
| live (base) | 85.2 | 105.2 | 59.1% |
| + fastpath | 89.0 | 106.6 (noise) | 61.8% |
| + persist | 87.0 | broken | 52% |

Standalone (`decode_bench.py --async-eval`, ctx 1024):

| Path | 1-row ms/step | 3-row block, plain call | 3-row block, oMLX verify wrapper | Graph nodes |
|---|---|---|---|---|
| live | 11.25-11.35 | 20.40 ms | **16.6-17.6 ms** | 3,067 |
| + fastpath | 10.80 | 17.47 ms | **16.9-17.2 ms** | 1,188 |
| + persist | 10.19 | 18.15 ms | | 137 |

The "plain call" column (repeated tokens, `model(block)`) is not how the server verifies and
overstated fastpath's verify gain; see "Fastpath in the server's verify path".

## Where the time goes now

(Early rounds, MTP off; kept for the record. The current breakdown of the verify block is in
HANDOFF.md section 3 and E18-E22.)

- The server adds ~1.6 ms/token over the standalone loop (scheduler, streaming, detokenize).
- **CPU encoding is no longer the limit once the graph is small** (fastpath: build ~1 ms), but
  the GPU work per visit is still ~150-200 us against a ~85 us bandwidth floor.
- Per sliding visit in fastpath (in-chain cost, 1 row): PRE 27 us, ATT 14, O 20, R 10,
  **K1 43, K2C 30**; loop passes add controller kernels (~9-16 us each). Experts are the biggest
  block: ~70 us/visit against a ~40 us floor, w13 at ~520 GB/s and w2 at ~370 GB/s in the chain
  (the LUT decode reads threadgroup memory 8x per word).
- The server's verify cycle is ~18 ms (1.9 tokens/cycle), of which the 3-row verify forward is
  ~17 ms (2.2 ms of it graph build) and the DSpark drafter is negligible. Expert bytes grow with
  the rows' distinct experts (15-16 per visit): ~5.7 ms of the block vs ~3.2 ms for one row.
- A dependent dispatch costs 4-7 us; MLX encodes independent kernels concurrently, so what counts
  is the dependency chain length, not the dispatch count.
- Metal System Trace (live stack): GPU busy 88% (stock 75%).

## Lessons

- **Judge changes in the production configuration.** +10% standalone became +4.5% in chat with
  MTP off and noise at MTP depth 2: verify rows already amortize per-step overhead.
- **Only large op removals moved the step while MLX encoding was the co-bottleneck** (500-900
  ops/step); removing ~100-150 did not.
- **A model-free skeleton overstates the gain from fewer kernels** (promised 11.3 -> 5.8 ms;
  real 11.25 -> 10.2). Real phases are bound by their own latency and memory-level parallelism.
  Prototype one real phase before trusting a skeleton.
- **A pure streaming kernel gets clocked down** (DVFS, ~500 MHz, ~340 GB/s). Bandwidth probes need
  dequant-like ALU work.
- **Persistent kernels need the whole GPU.** Residency depends on threadgroup memory per core
  *and* on whatever else runs. A spin cap that continues turns a residency failure into silent
  wrong tokens; fail loudly or fall back.
- **Ablation**: stubbing `_mix_messages` makes loop passes 1-2 dead code (it reported ~8 ms; real
  saving 1.9 ms). Don't stub components whose outputs carry state across passes.
- **MLX arrays remember their stream.** oMLX reloads a model on a new thread when settings change;
  a module-level cached array then fails every generation ("There is no Stream(gpu, N) in current
  thread"). Build per-model constants at install, on the model's thread, and `mx.eval` them.
- `mx.fast.metal_kernel`:
  - small inputs go to the `constant` address space; use buffers of thousands of elements where
    `device` pointers are expected;
  - template arguments must be int, bool or dtype (put floats in the source as literals);
  - `header` goes in the constructor, not the call;
  - 31-buffer-argument limit, and each `x_shape`/`x_strides` reference adds a hidden buffer:
    pack constants into a blob;
  - compiled lambdas pass `weakref.proxy` objects: set attributes at install, not in a trace.
- **Cross-threadgroup data within one launch needs `coherent(device)` pointers** (or atomics);
  plain and `volatile` loads stay stale after fences and barriers.
- **Keep `simd_sum` and other simdgroup ops in uniform control flow.**
- **Verify rows are bit-exact only if no split size depends on the row count** (size splits from
  `MAX_ROWS`, not `L`).
- **Benchmarks**: check that an A/B actually ran each variant (grep each run's log for the
  kernels' "installed" lines; a stale side server on :8011 answered for every variant twice).
  Stop servers by the PID listening on the port (`lsof -t -iTCP:PORT -sTCP:LISTEN`; the process
  title is `omlx-server`, so `pkill -f` misses it). Don't edit kernel code while a server loads
  it. Give anything that can hang a timeout. Interleave A/B rounds while other GPU load exists.

## How it is wired into oMLX

`examples/omlx-inkling.sh` puts `omlx_hook/` on `PYTHONPATH` and sets `INKLING_KERNELS`.
`omlx_hook/sitecustomize.py` wraps `Inkling2TextModel.__call__` and installs the kernels on the
first forward, before the compiled layer stages trace. Nothing inside the oMLX install is
modified. Unset `INKLING_KERNELS` to go back to stock.

## Expert kernels at the verify shape (moe_bench.py, moe_wide.py)

Measured on real MTP-verify routing: `moe_bench.py` greedy-decodes a real prompt, replays it
as 3-token blocks and records every MoE visit's routing.

- **A 3-row block touches 15-16 distinct experts per visit, not 24** (consecutive tokens share
  ~1/3 of their experts): 67 MB of expert weights per visit vs 36 MB for one row.
- **Independent visits** (overlapping on the GPU, i.e. throughput): live kernels 46-47 us
  (1 row) / 98 us (3 rows); best experimental layout 44.6 / 92.6 us. K1 alone reads at ~865
  GB/s on its real bytes.
- **Serial visits (`--chain`, as in the model)**: live 66 us / 118 us per visit, of which K1
  39 / 73.6 us (~615 GB/s) and K2 ~27 / 45 us. **Every layout tried lands on the same plateau**
  (62-66 us / 116-130 us): wide loads, per-expert dedup (worse in chain: the owner of a shared
  expert does 2-3x the work and the slowest simdgroup sets the kernel time), 2-8 loads in flight
  per lane, all loads preissued (worse: register pressure kills occupancy), rows split over 3-9
  simdgroups, lean 8-code decode. A memory-only ablation (loads, no math) is as slow in chain.
- **Reference**: MLX's own dense 8-bit qmv, chained with uncached weights, reads 26.6 MB in
  37.8 us and 13.3 MB in 21 us (630-700 GB/s). So the live K1 is within ~10% of what a single
  chained kernel of that size gets on this GPU; the gap to 947 GB/s is per-kernel ramp-up and
  drain, not the kernel's inner loop. At 3 rows the cost simply tracks the distinct bytes.
- The only gain was K2 at 1 row (~23 vs 27 us, wide/split layouts), gone at 3 rows: an
  MTP-off-only win, parked. The experimental layouts are row-exact but not bit-identical to
  stock (summation order; ~1 BF16 ulp flips in the gate/up values), the live kernels are
  ~1e-7 from stock.
- Benchmark lessons: time **marginally** (1 vs 4 repeats per eval) or the per-eval overhead
  (~3 us/visit) hides differences; in chain mode repeats must continue one chain, or the copies
  overlap; dense references must cycle more weights than the system cache holds (6 x 25 MB
  cycled read at an impossible 1.2 TB/s).

## Fastpath in the server's verify path

Question: fastpath cut a standalone 3-row block from 20.4 to 17.5 ms, but chat at MTP depth 2
did not move. Does the verify call fall back to stock?

- **It runs.** fastpath's counters (logged every 2,000 forwards) on a side server with MTP
  fixed depth 2: 1,985 of 2,000 forwards were 3-row fast calls; the 6 fallbacks were prefill
  chunks over 4 rows.
- **The server's stock verify is already as fast.** `omlx_hook/cycle_probe.py`
  (`INKLING_PROBE=1`) times the verify forward with GPU syncs: 17.0 ms per cycle on the live
  stack, 17.2 ms with fastpath (graph build 2.2 ms in both). The DSpark drafter costs ~nothing.
- **Why the standalone number misled**: oMLX verifies through `_call_backbone_captured(...,
  n_confirmed=1)`, which arms its multi-row verify kernels (`_set_verify_qmm_armed`, exact/row-
  exact verify). A plain `model(block)` call skips them and pays ~3 ms more at 3 rows; fastpath
  only recovered that. Through the wrapper: live 16.6-17.6 ms, fastpath 16.9-17.2 ms.
  `decode_bench.py --rows N` now uses the wrapper and distinct tokens (`--plain` for the old way).
- Conclusion: fastpath stays parked (MTP-off only). Its graph-size advantage does not show
  because ~2.2 ms of the verify build is outside the layers and the cycle is GPU-bound.

## Host-side graph build in the MTP cycle (overlap.py)

oMLX's MTP cycle has one host sync: it must know how many drafts were accepted before it builds
the next verify forward, so graph building cannot overlap the previous cycle's GPU work. The
build is ~2.0-2.2 ms per 3-row verify (standalone and server alike), ~40 us per layer visit:
the layer call and its compiled stages ~19 us, `banded_sink_attention`/`_decode_attention`
~17 us, cache append/publish ~5 us. fastpath does not shrink it (its ~314 `metal_kernel` calls
cost ~3 us each, and some kernel sources are regenerated per call).

Instead of shrinking the build, `overlap.py` hides it: the text model calls `mx.async_eval(h)`
every N layer visits during short forwards, so the GPU starts on the first visits while Python
builds the rest. Standalone 3-row verify blocks: 17.61 ms (off), 15.06 (N=1), 15.01 (2), 15.08
(3), 15.09 (4), 15.29 (8), 15.48 (12), 15.63 (16), 16.36 (24); N=4 is the default. It also
helps pipelined 1-row decode (11.24 -> 10.73 ms). Chat, side server, 2 interleaved rounds of 8
runs at MTP fixed depth 2: 104.8 -> 110.5 and 104.9 -> 111.7 tok/s. Production after enabling:
111-114 tok/s (code 133-136).

## Where an MTP cycle goes now (with overlap)

Server cycle ~17.3 ms for ~1.9 tokens (MTP fixed depth 2, temperature 1.0, top_p 0.95):

| Part | ms | How measured |
|---|---|---|
| 3-row verify forward, GPU | ~14.1 | standalone, verify blocks pipelined (`pipe3`); synced 15.1 |
| DSpark drafter (`predraft`), GPU | ~2.2 | probe: 3.42 ms synced, of which 1.2 ms host build (hidden before the cycle's sync) |
| Gaps (first-chunk build, drain, post-sync host ~1 ms, overlapped with the drafter) | ~1 | |

3-row verify block by component (`ablate.py --rows 3`, cost = time saved by stubbing):
experts 4.8 ms, routing 0.9, attention 1.8, attention-residual mixes 0.9, LM head 0.5, short/dynamic
convs ~0, remainder (projections, norms, controllers) ~6. The loopmix stub (3.0) is overstated
(stubbing the controllers makes loop passes dead code).

Tried this round, none worth shipping:
- **MTP depth with overlap**: fixed 2 (112.6 / 113.5 tok/s) > adaptive max 3 (110.8 / 111.7) >
  fixed 3 (107.4 / 107.1). Kept fixed 2.
- **Disabled fusions re-tested with overlap at 3 rows** (CPU encode no longer co-limits): route
  15.25-15.29 ms, attnres 15.10, postproj 15.74 vs 15.12 base. No gain: the remaining time is
  not in the chains they shorten.
- **fastpath** at 3 rows is slower on the GPU (pipelined 15.50 vs 14.10 ms).
- **Row-exact qmv weight sharing** (`row_exact_qmv._SHARED_ROWS_MIN_TILES` lowered so all
  projections share one weight pass across verify rows): slower (15.3-15.4 vs 15.05-15.15 ms);
  oMLX's per-row threadgroups (cache-served repeats) are right for these sizes.
- **Lighter drafter** (`draftq.py`) and **draft sampling**: both conclusions here were wrong; see
  "DSpark drafter" below. head4 did nothing only because the head ran on all 7 rows, where the
  plain 4-bit `quantized_matmul` falls onto a slow kernel. And the draft's sampling filter does
  not have to match the target's: acceptance only needs the q it actually sampled from.

## DSpark drafter (draftfuse.py, live)

`draft_bench.py` runs oMLX's real drafter at the server's shape: seed from a prompt, then 3-row
verify with captures, `predraft(count=2)`, adopt; temp 1.0, top_p 0.95. Stock predraft: build
1.42 ms, synced 3.38 ms (server probe 3.42), so ~1.95 ms on the GPU. The build overlaps the verify,
so only the GPU time is on the cycle's critical path.

Priced by stubs (`--stub`), GPU: draft layers ~0.85 ms, LM head ~0.55, full-vocab top-p sampling
~0.33, Markov RNN steps + fold ~0.3.

Findings:
- A predraft evaluates only the 2 positions the depth controller verifies, but the head ran on
  all 7 mask positions. LM head micro-bench (`head_bench.py`, scratch): 8-bit armed 0.57 ms at
  7 rows, 0.50 at 2 rows; 4-bit 0.58 at 7 rows (slow small-M qmm) but 0.275 at 2 rows; 3-bit 0.236.
- 201024 is not a multiple of 128, so oMLX's `top_k_indices` falls back to a full argpartition.
  A 64-wide chunked top-k works.

`draftfuse.py` (`fuse`):
- Draft logits are computed for the first `count` positions in one head pass; later positions
  stay lazy, a second pass that is only evaluated if the controller asks for more.
- The Markov step runs as one `mx.compile` function with the same math and casts.
- Each position draws from its 64 best candidates with oMLX's `_sample_candidates_fused`
  (top-k 32, top-p, temperature) and reports a sparse q (`SparseDraftQ` subclass kept per
  position).
- Greedy drafts are identical to stock over 70 cycles (`draft_bench.py --temp 0 --dump`).
- `test_draftfuse.py` checks q against a reference built from the full logits, with draw
  frequencies, and end to end through `_verify_stochastic`: emitted-token TV matches direct-draw
  noise. A deliberately wrong q fails (TV 0.17 vs 0.07).

Standalone predraft GPU time:

| Variant | ms |
|---|---|
| stock | 1.95 |
| `fuse` | 1.52 |
| `+head4` | 1.32 |
| `+fold8` | 1.21 |
| `+layers4` | 1.06 |

Chat, interleaved side-server rounds of 4 runs, mean of 4 prompts:

| Variant | tok/s |
|---|---|
| stock drafter | 112.9 / 111.8 / 113.3 |
| `fuse` | 116.5 / 116.2 |
| `fuse,head4,fold8` | 116.8-118.7 (7 rounds) |
| `+layers4` | 118.0 / 123.0 / 120.0 / 119.4 / 118.8 |

Paired rounds put `layers4` at +1.4%. Production `prod-draftfuse`: 119.9 (code 138.8).

Tried, not kept: replacing the predraft's draft forward with compiled per-layer stages and fused
q/k/v and context k/v projections. Greedy drafts stayed identical, but GPU time was unchanged
(1.55 vs 1.55 ms); only host build dropped (~0.15 ms), and the verify already hides that. The
layers are dominated by the 8-row gated MLP (~120 us/layer at ~500 GB/s, sg8 kernel); the small
projections cost ~12-20 us each.

## Post-sync host work and the acceptance step

`cycle_probe.py` `INKLING_PROBE=3` timestamps the cycle without extra syncs (side server,
production config). Sync to sync ~16.5 ms:

| Window | ms |
|---|---|
| post-sync settle and finish | 0.25-0.4 |
| scheduler between cycles (emit, stream) | 0.3-0.5 |
| cycle setup | 0.13 |
| verify call | ~13 |
| verify return -> sync (acceptance graph, predraft build, GPU tail) | 2.3 |

- The verify call holds the host ~13 ms with overlap on (2.2 ms off; standalone
  `build_block.py`): MLX throttles `async_eval` submission, so the host runs at most a little
  ahead of the GPU. The GPU finishes 1.85 ms after the call returns, which covers the acceptance
  and predraft builds (~1.3 ms).
- Slack test (`INKLING_PROBE_DELAY_US` busy-waits right after the sync): +300 us costs +0.13 ms
  per cycle, +600 us +0.29. The post-sync host work is mostly hidden behind the drafter's GPU
  time; shrinking it would gain almost nothing. The cycle is GPU-bound.
- The acceptance step itself is GPU work on the critical path (it sits between the verify and
  the drafter). `accept_bench.py` (scratch): dense `_verify_stochastic` at k=2 costs 0.53 ms
  (target top-p on 3 rows 0.26, of which the sorts are 0.16); oMLX's nucleus path costs 0.32 ms.
  oMLX turns the nucleus path off in predraft cycles because a miss also spoils the queued
  predraft. Real misses are 0.1-0.2% of cycles, so `nucleus` turns it back on. Output stays
  exact: `_settled_verify` redraws densely on a miss. `test_draftfuse.py` covers this end to end,
  including a target whose nucleus always overflows.
- Chat A/B, 2 interleaved rounds: 119.3 / 119.2 -> 120.6 / 122.3 tok/s. Production
  `prod-nucleus`: 121.4 (code 141.3).

## Acceptance kernels (accept.py, live)

The stochastic verify of a cycle (k=2, 3 rows of 201k log-probs) as 5 dispatches:
1. A zero-filled 4096-bucket histogram (12-bit key of -lp).
2. K1: mass histogram, many threadgroups per row, simdgroup-aggregated threadgroup atomics.
   Tokens below lp = log((1-top_p)/V) - 1 go into one tail bucket: the cutoff provably can't fall
   there.
3. K2: every threadgroup finds the cutoff bucket (same deterministic scan) and lists that
   bucket's values per slice.
4. K3: exact cutoff among the listed values (strictly-likelier mass < top_p * total; ties kept),
   then per slice the kept mass and a Gumbel-max draw outside the draft's q support.
5. K4: one simdgroup per row for the q support (residual max(p - q, 0), p when empty), the
   acceptance test and oMLX's packet.

The seed comes from the host (no RNG op); the in-kernel RNG is a counter hash (triple32).
Overflow (cutoff bucket > 2048 values, or > 512 in one slice) reports exact=0 and oMLX's
_settled_verify redraws densely.

Getting there:
- First version 233 us, against 333 for the nucleus path.
- Dispatch count, not work, dominated (~10 us per dependent dispatch). Removing fills, global
  counters and RNG ops, plus the tail floor and a parallel K4, brought it to ~110 us chained
  (~85 net).
- One threadgroup streaming a 201k row from memory takes ~80 us, so every vocabulary pass is
  spread over 48 threadgroups per row.

`test_accept.py`:
- Cutoffs equal a float64 reference of oMLX's rule on 238 of 240 teacher-forced real rows (2
  overflowed); kept mass within 1e-4.
- End to end through `_verify_stochastic`/`_settled_verify`, emitted-token TV matches
  direct-draw noise, including a target that always overflows.
- A wrong top_p is detected.

Chat, 3 interleaved rounds: nucleus 122.3 / 122.3 / 121.9 vs accept 123.3 / 122.6 / 123.0;
0 overflows in 8000 server cycles. Production `prod-accept`: 122.8 (code 143.6).

## MTP levers re-tested with the cheaper cycle

- Accepted drafts per cycle are now logged by `accept.py` (every 2000 cycles): ~0.93-0.95 of 2
  (1.93-1.95 tokens per cycle).
- Draft temperature (`INKLING_DRAFT_TEMP_SCALE`) and draft top-p (`INKLING_DRAFT_TOP_P`),
  experiment-only knobs in draftfuse:
  - scale 1.0 / 0.8 / 0.6 / 0.4: 0.928 / 0.932 / 0.938 / 0.883 accepted per cycle;
    123.1 / 123.0 / 123.4 / 120.9 tok/s;
  - top-p 0.8: 0.936.
  - The drafter's own quality limits acceptance, not its sampling. Left at the target's values.
- Fixed depth 3: 2.15 tokens per cycle vs 1.95, but 120.9 / 123.0 vs 125.7 / 122.6 tok/s (wins
  code, loses prose and long context). Depth stays 2.

## Verify attention (vattn.py, live)

Verify block GPU time grows with context (14.4 ms at 1k, 15.5 at 11k, 17.4 at 22k): the 8
full-attention visits (layers 5, 11, 17, 23 counting loop passes) read the whole KV cache, and
oMLX's row-exact verify runs each row separately (mask build + SDPA per row).

Per visit, chained (`attn_bench.py`, scratch):
- Stock 3 rows: 116 us at 1k, 220 at 11k, 389 at 22k; one row costs 40 / 100 / 165.
- In the forward, stock attention costs ~45 us per visit (rows overlap).

Tried first, lost to MLX's SDPA vector kernel:
- Custom flash-decode kernels: lanes-split-dims 170 us, key-per-thread 211 us at 1k.
- oMLX's prefill flash kernel at 3 rows: 184 us at 1k, 1.7 ms at 11k.
- One SDPA for all rows plus a separate q.K^T log-sum-exp pass for the sinks: the LSE pass
  costs nearly as much as the attention.

Live, rows as heads (`verify_attention_sdpa`):
- One layout kernel (q reordered to 72 single-query heads, per-row sinks, additive mask with
  bias, causal limit and window), then one MLX SDPA.
- 46 us per visit at 1k, 119 at 11k (chained).
- `test_vattn.py`:
  - unit test: bit-identical on full attention, bf16 rounding on windows;
  - inside the real verify: per call, full-attention visits exactly equal (192 calls), sliding
    visits max relative error 6e-3 (960 calls, bf16 rounding);
  - verify logits KL 1.3e-3 vs the row-exact path, top-1 98.6%: the same scale as the other
    live kernels vs stock.
- Chat, 3 interleaved rounds: 123.6 / 125.6 / 124.7 -> 125.3 / 127.8 / 128.3; long context
  105.9 / 109.0 / 108.0 -> 116.1 / 116.7 / 117.6. Production `prod-vattn`: 127.2 (code 145.6,
  long context 117.4).

## GPU idle in the server cycle (host stalls)

Metal System Trace attached to a side server during chat (`xctrace record --attach`, export
`metal-gpu-intervals`; scratch `trace_side.sh`, `idle.py`): in steady decode the GPU is idle
**~2%** of the time, as ~0.3-0.5 ms gaps, about one per cycle on average but irregular (many
cycles have none). Inside the verify the command buffers run back to back; the gaps are host
stalls at random points (head of the cycle or mid-verify), not structural.

Tried, none shipped:
- **Earlier first submits** (`INKLING_OVERLAP_EARLY=1,2`: async_eval after visits 1 and 2 as
  well as every 4): idle 2.07% vs 2.05%.
- **Python GC** (`INKLING_PROBE_GC=1`): over ~2100 cycles 364 gen0 (~37 us), 33 gen1 (~320 us),
  3 gen2 (15-20 ms) collections, ~70 ms in all: about a tenth of the idle time.
- **Decode bursts** (`OMLX_DECODE_BURST_BUDGET_SINGLE_S=1.0` instead of 0.1): idle 2.22%, so
  the stalls do not come from the per-burst hand-off to the event loop.
- **GIL switch interval** (`INKLING_SWITCH_US`, default 5 ms): 200 us halved the gaps in one
  trace (1.55% idle), but chat, 3 interleaved rounds of 3 runs: base 127.5 / 128.6 / 129.4,
  200 us 124.7 / 126.9 / 129.6, 50 us 127.7 / 128.1 / 128.4. No gain.
- **Cache rollback** after rejected drafts (`mtp_partial_rollback`, probe3 `rollback`): 0.22 ms
  host on ~2/3 of cycles (~280 slice ops over 48 visits), mostly hidden behind the drafter's GPU
  time (slack test above); worth at most ~0.5%.

The host is close to the GPU, though: building and encoding a visit costs ~200 us of host time
against ~245-290 us on the GPU (probe3: verify call holds the host 12.9 ms of a 15.3 ms cycle).
Another ~15-20% off the verify GPU time would make the cycle host-bound; then fewer graph nodes
per visit (bigger compiled pieces) or native code for the cycle would start to pay.

## Expert kernels, round 2: dedup per distinct expert (moe_fused.py, not enabled)

**Result: no chat gain.** The dedup pair (`fused_experts_dd`) is 3% faster per verify block on
`decode_bench.py`'s synthetic token blocks, but equal to live on real text blocks
(`decode_bench.py --rows 3 --text`: live 14.74-14.78, dd 14.78-14.79, live K1 + K2D 14.69-14.72 ms)
and in chat (6 paired side-server rounds: +0.9 / +1.8 / +1.4 / +0.7 / -0.5 / -1.8 tok/s, mean
+0.3%; probe3 sync-to-sync 15.28 vs 15.29 ms). The hook does run in the server (a deliberately slow
variant adds 1.14 ms per cycle, as in the model). **Routing-dependent kernels must be judged on
real text blocks (`--text`)**; the synthetic ids (`i*7919 % 50000`) route differently from chat.

**Microbench clock trap.** `moe_bench.py --chain` and every expert-only loop run the GPU in the
"Medium" performance state (Metal System Trace, `gpu-performance-state-intervals`: 93% Medium,
1% Maximum), while the production server runs at Maximum (99%). Latency-bound kernels look worse
and rank differently at the lower clock: seven structurally different designs all landed at
115-125 us per 3-row visit (live 118) in the microbench, but differ by up to 1.7 ms per verify
block in the model. **Judge expert kernels inside the real verify forward** (`decode_bench.py
--rows 3` with `INKLING_MOE_IMPL=...`; scratch `inmodel.sh`), not in moe_bench.

What the microbench did show (synthetic routing, 3 rows, same 24 slots, 8..24 distinct experts):
live K1 costs 68 us with all rows on the same 8 experts vs 39 us for one row, and +25 us from 8
to 24 distinct experts. Shared experts cost per-row work (loads, decode, FMAs per (row, slot)),
not DRAM bytes; a loads-only dedup K1 tracks distinct bytes (44 -> 102 us).

3-row verify block on synthetic token blocks, oMLX verify wrapper, full live stack (ms/block,
2 interleaved rounds; these rankings did not hold on real text):

| Experts | ms |
|---|---|
| live pair (moe.py) | 14.36-14.42 |
| F: one kernel w13+SwiGLU+w2 per (row, slot, chunk), FP32 atomics | 15.50 |
| G: F with shared x loads across a simdgroup's units | 14.80 |
| D: F deduplicated per distinct expert | 16.05 |
| live K1 + K2Q (qmv-style, 4 outputs per lane group share act loads) | 14.30 |
| live K1 + K2D (dedup w2, 32 outputs per threadgroup) | 14.14-14.16 |
| live K1 (`INKLING_MOE_FAST=1` ALU decode) + K2D | 14.07-14.11 |
| moe_wide K1 (wide loads, dedup or not) + K2D | 14.72 |
| **K1D + K2D (`fused_experts_dd`)** | **13.93-14.02** |

Smaller threadgroups are much worse (K1D at 2 simdgroups 15.2, at 1 simdgroup 17.9); K2D at
OB=32 uses 4 simdgroups (tg 128 and 256 time the same).

- Fidelity (`test_moe_fused.py model`, 96 verify rows at 3k context, compile disabled so the
  swap takes effect): dedup vs live KL 1.2e-3, top-1 99.0%; stock experts vs live KL 1.2e-3,
  top-1 97.9% (the model's batched-vs-step noise). Unit test on real weights: worst 2e-3 relative
  vs stock (BF16 flips of per-expert values).
- Host cost: +0.8 us per call over the live pair (graph build), ~40 us per cycle.
- Chat: see the result above; acceptance unchanged (0.92-0.96 of 2 drafts).
- K2D's FP32 atomics make outputs nondeterministic at ~1e-7 (order of 8 slot terms); a
  deterministic version would need a per-slot buffer and a slot-order sum (another dispatch).

Also tried, no gain:
- **One launch, K1 then K2 pipelined per row** (`fused_experts_p`): threadgroups take a ticket
  from an atomic and get their role from it; K2 roles wait for their row's K1 counter.
  Bit-identical to live, but slower (127 vs 118 us at 3 rows): the K2 roles stream no faster
  than a separate K2 and the ramp just moves. Two lessons: **ordering waits by grid index is
  unsafe** (no ticket: the spin cap fired at 4 rows, wrong output), and **threadgroup memory is
  sized for the largest role**, so an 18 KB K2 staging buffer cut K1-role occupancy (88 vs 66 us
  at 1 row until staged per slot).
- MMA (`simdgroup_multiply_accumulate`, 10.9 TMAC/s FP32, 14.9 BF16 vs ~4 scalar in a probe): at
  3 rows each expert tile meets ~1.5 routed rows of 8 columns, ~45 us of MMA per visit.
- F at 1 row: 56.7 vs 66.3 us (microbench, Medium clock); not measured in the model with MTP off.

## Post-attention chain and thread counts (postmix.py, attnres.py, live)

**Where the verify block goes** (`chaincost.py`): for each piece f on the dependency chain,
run f twice in series with a real data dependency (y1 = f(x); x' = x + 0*y1[0]; y = f(x')) and
subtract a variant with only the dependency op. Numbers and routing stay exact, so this is the
in-chain cost of f inside the real 3-row verify on real text. (`mx.depends` alone does not
work: MLX inserts GPU barriers only on buffer dependencies, so the copy would run concurrently.)

Live stack before this round, 3-row block 14.63 ms synced (14.09 pipelined), per call:

| Piece | us/call | calls | ms/block |
|---|---|---|---|
| experts (K1+K2) | 98.7 | 48 | 4.74 |
| preproj (sliding input stage) | 44.2 | 39 | 1.72 |
| attention (vattn layout + SDPA) | 27.5 | 48 | 1.32 |
| full-attention input stage (stock) | 65.7 | 9 | 0.59 |
| gate + o_proj | 13.3 | 48 | 0.64 |
| window append (2 SliceUpdates) | 12.7 | 40 | 0.51 |
| loop controllers (loopmix) | 12.6 | 48 | 0.60 |
| route (casts + router matmul 5.2 + top-k 5.8) | 13.6 | 48 | 0.65 |
| attention-residual mix | 5.9 | 120 | 0.71 |
| short conv | 4.7 | 98 | 0.46 |
| rms_norm with weight | 5.2 | 74 | 0.39 |
| unit RMS | 2.6 | 108 | 0.28 |
| LM head | 537 | 1 | 0.54 |
| one extra dependent elementwise kernel | 1.3-2.3 | | |

`chain.py` (longest path in the block's DOT graph; MLX reuses array names in DOT output, so it
binds names sequentially) gives ~827 dependent kernels per block, ~17 per visit.

**What worked: fewer, wider latency-bound kernels.** The small kernels are one threadgroup per
row (3 at verify) and their cost is reduction latency, not bytes. Thread count is the lever:

| 3-row block, real text (ms) | |
|---|---|
| live | 14.70-14.77 |
| P1 (conv+RMS+mix+norm, 256 threads) + P2 (router, last-TG top-k) | 14.60-14.62 |
| PR merged, 256 threads | 14.46-14.49 |
| **PR merged, 768 threads** (16 or 32 threadgroups per row) | **14.05-14.09** |
| + stock residual mixes at 768 threads | 14.00-14.02 |
| + attnres (unit RMS folded into the attention-input mix) at 768 | 13.84 |
| + loopmix down split over 3 (or 6) simdgroups, 768 threads | **13.59-13.66** |

PR: each of 16 threadgroups per row redoes the row's conv/RMS/mix/norm (cheap, L2) with all
operands preloaded, keeps the expert input in threadgroup memory, computes 8 router logits
(3 simdgroups per expert) and the row's last threadgroup (atomic counter) runs top-k exactly as
`kernels.route_topk`. Loop visits keep the controller between P1 (768 threads) and PR in mode 1
(norm + router + top-k). P1 and P2 alone cost 11.6 and 12.9 us: as much as what they replaced.

- Fidelity (`test_postmix.py`): per call on 48 real visits, expert sets identical in 144/144
  rows, conv window exact, h within 4e-3 relative (FP32 reduction order); verify logits vs live
  KL 9.5e-4, top-1 97.9-99%. `check_logits.py` vs stock 1.06e-3 (old stack 1.09e-3).
- Chat (side server, 3 interleaved rounds, all four prompt types up in every round): 127.3 /
  127.6 / 127.0 -> 136.7 / 137.8 / 136.5 tok/s. Production: code 158-162, prose 130-135,
  explain 137-140, 11k context 126.
- attnres and route.py "did not help" earlier because they were measured at 256 threads and
  before overlap; the kernel count was never the problem, the per-kernel latency was.

## Full-attention input stage, kernel geometry, and what did not help (round 3b)

**fullproj.py** (full-attention `_pre`, layers 5/11/17/23, 8 visits per block): kernel A is
preproj's RMSNorm + 8-bit qmv over [q_proj | k_proj | v_proj] concatenated at install (each
segment zero-padded to 64 rows; per-segment input and norm weight), kernel B the epilogue
(dynamic convs with per-token taps, clips, unit RMS of v, tau of q and r, relative bias). Kernel B
is bit-exact given the stock projections; kernel A differs from the row-exact qmv in 1-4 of
26,016 outputs by one BF16 ulp (rows summed together). 59 us -> ~38 us per visit; 3-row block
13.64 -> 13.46 ms. `check_logits.py` vs stock 1.06e-3 (unchanged). With the geometry below:
chat (3 interleaved side-server rounds) 136.8 / 135.2 / 135.0 -> 141.9 / 141.9 / 144.3 tok/s
(+5.2%, all prompt types up every round); production code 155-172, prose 131-136, explain
143-147, 11k context 132-133.

**preproj kernel A geometry** (`INKLING_PREPROJ_ATG` threads, `INKLING_PREPROJ_RPS` rows per
simdgroup; rows per threadgroup must divide the segment boundaries). Same lesson as postmix:
the per-threadgroup RMSNorm prologue is latency, so wider threadgroups win.

| A geometry (with fullproj) | ms/block |
|---|---|
| 256 threads x 4 rows (32 rows/TG, old) | 13.41-13.49 |
| 512 x 4 (64 rows/TG) | 13.25-13.28 |
| 1024 x 1 (32 rows/TG) | 13.33-13.37 |
| **1024 x 2 (64 rows/TG)** | **13.05-13.06** |
| 512 x 8 (128 rows/TG; fullproj falls back) | 14.04 |

A misaligned geometry (64-row threadgroups over fullproj's unpadded 6560/8672 boundaries)
read 11.8 ms: wrong outputs are fast. Check alignment before trusting a big win.

**Host side is not the limit.** With overlap the verify build looks like 11.9 ms of host time,
but sampling (`sample` on the process) shows `mx.async_eval` spends ~55% of its time in a
condition-variable wait: MLX caps in-flight command buffers, so the host runs ahead and waits
for the GPU. Pure encode is ~1-3 us per primitive (`metal_kernel` 1.6 us, with `init_value`
2.9 us, views ~0.2 us). The block is GPU-bound (pipelined 12.9 ms before this sub-round).

Tried, no gain:
- **vattn2.py** (not enabled): sliding-window verify attention as one kernel per (kv head, key
  chunk) with the 9 queries of a kv head sharing each K/V load, inline bias, the window append
  done in place by the kernel (buffers written as inputs; state views `mx.depends` on the
  output). Correct (`test_vattn2.py`: unit exact / 1 ulp, verify logits as close to the exact
  path as vattn), but slower: last-threadgroup merge through `coherent(device)` loads 15.8 ms
  (+2.1), separate merge kernel 14.15-14.85 vs 13.62. MLX's SDPA vector kernel stays.
- The window append's SliceUpdates are already in place (append time is flat in buffer size).
- **gate + o_proj kernel** (`INKLING_POSTMIX_OPROJ=1`, strided inputs, weights shared by rows):
  13.69 (256 x 1 row), 13.87 (x2), 14.05 (x4), 14.46 (128 x 2), 13.43 (512 x 1) vs 13.44 off.
  Each threadgroup restaging the gated 3x3072 input costs what the shared weight loads save.
- `MLX_SDPA_BLOCKS=64`: -0.12 ms at 1k context, +0.1 ms at 11k; default kept.
- `MLX_METAL_FAST_SYNCH=1`: no change.
- Wider threadgroups elsewhere (ms/block, base 13.02-13.06): experts `INKLING_MOE_TG` 128
  13.05-13.09, 512 13.12, 1024 13.33-13.35; preproj/fullproj kernel B `INKLING_PREPROJ_BTG` 128
  13.17, 512 13.00-13.04. The width lever only pays for one-threadgroup-per-row reductions.

Remaining 3-row block (~13.0 ms synced; 12.7 after round 5): experts ~4.7 ms, attention (layout + SDPA) ~1.2,
sliding input stage ~1.3, LM head ~0.54 (at bandwidth), gate + o_proj ~0.6, PR ~0.5, loop
controllers ~0.5, full-attention input stage ~0.3, the rest small kernels and the first chunk's
host build (~0.6 ms between synced and pipelined).

## Attention and LM head (round 4)

**attnfuse.py (live).** For a row-exact verify visit of a sliding layer (window buffer has room, no
padding) the layer call runs preproj's mix + kernel A, then kernel B' (preproj's epilogue writing
SDPA's inputs: q [1, HQ*L, 1, D] ordered (kv head, group, row), the per-(head, row) sinks, the mask
[1, HQ*L, 1, S] in place of rel, and k/v into the window buffers at [n, n + L) in place; the
published state views `mx.depends` on its output), then the same MLX SDPA call as vattn.
`test_attnfuse.py`: verify logits and all 80 window views bit-identical to the live path over 40
blocks at 3k context and 60 at 11k (with rollback, no fallbacks at 11k). Standalone 3-row block
-0.1 ms (the layout kernel and the appends mostly ran beside each other); chat 3 interleaved rounds
mean 143.8 -> 145.9 tok/s (long context up every round). Full-attention visits are unchanged
(9 visits, ~0.02 ms at stake).

**MLX's SDPA stays.** At the sliding shape (72 query heads = 24 x 3 rows, 8 KV heads, S ~1030)
it costs ~20 us per call chained (K/V bytes ~4.4 us); S >= 1024 takes the 2-pass kernel, which is
faster here than the 1-pass one (S=1000: 28 us). At 11k context a full-attention call is ~84 us
(~55% of bandwidth, the 9 query heads of a KV head each re-read it).
- `gqattn.py` (not enabled; `INKLING_ATTNFUSE_ATTN=gqa`): grouped split-key kernel, each lane
  scores one key for all 9 queries of its KV head, one max/sum per query per 32 keys, then p.V
  with lanes over dims, plus a chunk merge with the sinks. Correct, but in the model 13.25 (32
  keys x 4 simdgroups), 13.41 (x2), 13.78 (64 x 4) vs 12.86 ms with SDPA. Without the
  threadgroup merge (a partial per simdgroup) it is slower still. Like vattn2 before it.
- `MLX_SDPA_BLOCKS` is read at eval time, not when the call is built, so it cannot differ per
  call: 256 helps 11k full attention (80 vs 84 us) but hurts the sliding calls (24 vs 20).
- Microbench trap again: chained single-kernel timings drift with the GPU clock state (the same
  kernel 5 -> 9 us baseline between runs); judge attention in the model.

**LM head: nothing left.** 8-bit, 0.49 GB, 537 us in the block vs 517 us at the measured 947
GB/s (96%). The system-level cache holds ~64-96 MB (chained reads: <= 64 MB hot at ~1.5 TB/s,
>= 96 MB at DRAM speed), so prefetching part of the head during the tail would save at most ~25
us. Fewer bytes would change the numerics (a 4-bit head for verify, or bounded approximate
logits with exact recompute, cannot keep top-p exact without frequent full fallbacks).

## Experts, round 3: K2C and prefetching (round 5)

**K2C (live, `moe.fused_experts_conv`, used by postmix for 1-4 rows).** The MLP short conv after the
experts was a separate dependent kernel (~4.7 us in chain, 48 visits). K2 runs one simdgroup per
(row, channel); K2C groups the rows of `OPT` channels in one threadgroup (rows x OPT simdgroups),
keeps the expert sums in threadgroup memory, then does the conv per (padded row, channel) with the
stock kernel's statement order (sum read as BF16, conv rounded to the weight dtype, residual in
FP32) and writes h and the padded window. `test_k2c.py`: unit (layers 0/7/21, 1-4 rows) and 120
verify rows with rollback bit-identical. OPT (ms/block): 1 12.78, **2 12.70-12.73**, 3 12.77, 4 12.78,
6 12.80; off 12.85-12.86. Chat (3 interleaved side-server rounds, on wins each): 145.1 -> 147.7 mean.
Off switch `INKLING_MOE_K2C=0`.

**Prefetching the next visit's attention weights during the experts: worse.** `prefetch.py` (not
enabled) streams the next visit's kernel-A weights (in_proj 21 MB, or fullproj's) beside K1 or K2 so
they would sit in the system-level cache when kernel A runs. In the model every setting lost
(ms/block vs 12.87): 64 threadgroups 14.17, 256 13.58, 1024 13.39, beside K2 13.80, 16 18.57. The
touch kernel is a poor streamer (~300 GB/s alone) and takes bandwidth from the experts; a probe
showed back-to-back rereads of 21 MB are hot (~2x faster), but no benefit survived 22 MB of other
traffic in between, and the clock-state noise of chained microbenchmarks made it hard to see more.
The experts' "spare" bandwidth is ramp and drain latency, not something a second stream can use.

## Dependent kernel chain (round 6)

**In-chain cost per call, live stack** (`chaincost.py`, new targets for the live kernels; 3-row
block 12.81 ms synced, 12.12 pipelined):

| Kernel | us/call | calls | Bandwidth floor |
|---|---|---|---|
| K1 (w13 + SwiGLU) | 54.1 | 48 | ~47 |
| K2C (w2 + sum + conv) | 43.4 | 48 | ~23 |
| kernel A (sliding in_proj) | 26.7 | 39 | ~22 |
| SDPA (MLX, 2-pass) | 24.3 | 48 | ~4.4 |
| fullproj A / B | 23.6 / 12.9 | 8 | |
| PR (postmix) | 13.5 | 48 | |
| P1 (loop visits) | 12.6 | 24 | |
| gate + o_proj | 12.0 | 48 | ~8 |
| attention-input mix (attnres) | 9.5 | 47 | |
| kernel B' (attnfuse) | ~8 | 39 | |
| loopmix up | 6.7 | 48 | |
| **one extra dependent elementwise kernel** | **0.7** | | |

**A dependent link by itself costs ~0.7 us** (corrected in round 7: `probe_cost.py` measures ~2-3 us
per dependent launch, and chaincost overstates small kernels); what a link costs is the kernel's own latency
(reductions, memory round trips). Fusing two kernels only pays when the absorbed work gets
cheaper; repeating a reduction in more threadgroups does not shorten it.

- **loopfuse.py (not enabled, `INKLING_LOOPFUSE=1`)**: on loop-pass visits, the attention-input
  mix folded into loopmix's down kernel (AD, 72 threadgroups each redoing the row's mix with the
  same 768-thread reduction) and P1 likewise (PD, 24 threadgroups); up reads the messages in place
  (no stack/transpose copies). Bit-identical (`test_loopfuse.py`), but slower: 12.71-12.78 vs
  12.65-12.68 ms; AD alone 12.68-12.74, PD alone 12.74-12.77.
- **K2C slot pairs (live)**: K2C's 8 slot dots run two at a time (scalar accumulators, same per-lane
  order): 12.79 -> 12.66 ms. All 8 interleaved through arrays 13.44 (spilled); 4 or 8 as scalars
  12.95 / 13.55. More loads in flight per lane hurts here.
- **K1 gate/up interleaved** (`INKLING_MOE_K1_PAIR=1`, bit-identical): no gain (12.69-12.79 vs 12.66).
- **K2E (live, `INKLING_MOE_K2E_O`, `_G`)**: K2C reads 8 scattered 576-byte w2 rows per simdgroup
  (one per slot). K2E gives each simdgroup one (row, slot) and O consecutive output channels of
  that expert (G at a time, sharing the activation loads), then sums the slots in order from
  threadgroup memory (T(z) and the coefficient stored separately so the multiply-add contracts as
  in K2: storing the product broke bit-identity at ~1e-7). `test_k2c.py` bit-identical at 3k and
  11k context. ms/block: O=8 G=2 **12.48-12.58**, O=8 G=1 12.94-12.96, O=6 G=2 12.59, O=16 G=2
  12.65-12.68, O=16 G=4 12.68, O=32 G=2 13.09-13.14, O=4 G=2 12.66; K2C 12.66.
  Chat (3 interleaved side-server rounds vs the production K2C, on wins each): 146.5 -> 149.6 mean.
- `chain.py` on the full live stack ran out of control (export_to_dot, >40% of RAM after 40 min);
  use chaincost for the live stack.

## Small single-threadgroup kernels (round 7): nothing shipped

**What a small kernel costs.** Synthetic kernels inserted before every visit of the real 3-row block
(`probe_cost.py`; result folded into h, so routing is unchanged):

| Inserted kernel | us each |
|---|---|
| dependent elementwise op (h * 1) | 1.9-2.7 |
| 1 threadgroup per row, 768 threads, read + write | 2.9 |
| ... + 1 / 2 / 3 reductions | 3.3 / 4.2 / 4.6 |
| ... at 256 threads, 1 reduction | 4.8 |
| 8 threadgroups per row (768), 1 reduction | 3.0 |

A dependent launch costs ~2-3 us; each reduction phase ~0.5 us. attnres measured the same way is
~5 us (its probe insert, 12.2-12.6 us, carries three elementwise dependency ops). chaincost's 9.5 us
for it is an overstatement. Stripping attnres in the probe: no h_n write -1.7 us, simdgroup final
reduction -0.9, no mix pass -2.1, no block reads +0.5, no blocks at all ~0: there is no big phase
inside it. Doubling its RMS phase in the real kernel costs ~0, its dot phase ~1 us.

**So the small kernels sit near their floor, and every way to remove one cost more in the kernel that
absorbed it** (in-model ms/block, all bit-identical unless noted):
- `mixa.py` (`INKLING_MIXA=1`): attention-input mix folded into kernel A's prologue on non-loop sliding
  visits (768 of A's 1024 threads redo attnres's reductions): 12.68-12.70 vs 12.61-12.64. The prologue
  delays every threadgroup's weight stream.
- Weight prefetch before kernel A's norm prologue (`INKLING_PREPROJ_WPF=N` iterations,
  `INKLING_FULLPROJ_WPF`): all 13.34-13.50, 1 iteration 12.73, 2 iterations 12.87-12.92 vs 12.57-12.62.
  Registers at 1024 threads.
- In-place loop controllers (`INKLING_LOOPMIX_INPLACE=1`: down/up read the mix and the messages in
  place, no stack/transpose copies): 12.58-12.63 vs 12.45-12.46. The copies were not on the chain.
- loopmix up with 4 channels per thread (`INKLING_LOOPMIX_UP4=96|192|576`): 12.76-12.90 vs 12.58-12.61.
- Gate + o_proj kernel at 1024 threads x 1 row (`INKLING_POSTMIX_OPROJ=1 INKLING_OPROJ_TG=1024`, not
  bit-identical: KL 1.1e-3 vs live, `check_logits` vs stock 1.10e-3 / 99.6% as before): -0.1 ms/block
  (12.40-12.52 vs 12.54-12.61), but chat 149.7 -> 149.6 mean (3 interleaved rounds, on lost 2). Left off.
  512 x 1 12.55-12.58, 768 x 1 12.53-12.61, 1024 x 2 12.59-12.62, 512 x 2 12.68.
- Widths: kernel B 1024 threads -0.04 (noise), 512 equal; PR 8 threadgroups per row 12.68-12.82, 32
  12.39-12.56 (16 kept); `MLX_MAX_OPS_PER_BUFFER` 100 / 400 / 1000 equal to 200.

## Drafting and acceptance (round 8)

oMLX logs per-request MTP stats (`MTP[n] ... tok/cycle accept depth[d1=a/b,d2=c/d] copy=x/y`);
`mtpstats.py` (scratch) groups them per prompt. d1 = first draft accepted, d2 = second accepted given
the first, copy = context-copy proposals accepted.

**Where acceptance stood** (bundled drafter, 9 runs per prompt, temperature 1.0):

| Prompt | tok/s | tokens/cycle | p(d1) | p(d2 \| d1) | copy tokens | cycle |
|---|---|---|---|---|---|---|
| code | 168.3 | 2.18 | 0.70 | 0.67 | 1.6% | 12.9 ms |
| prose | 144.8 | 1.84 | 0.56 | 0.50 | 0.5% | 12.7 ms |
| explain | 150.0 | 1.92 | 0.60 | 0.52 | 0.4% | 12.8 ms |
| 11k context | 135.3 | 1.89 | 0.58 | 0.53 | 0.3% | 14.0 ms |

The cycle is ~13 ms everywhere; throughput tracks acceptance.

**Verify cost by width** (`decode_bench --rows N --text`): 2 / 3 / 4 / 5 rows = 10.85 / 12.50 / 14.56 /
21.22 ms. The 4th row costs 2.06 ms (more than the 3rd, 1.65); at 5 rows the fast paths drop out
(`MAX_ROWS = 4` in preproj/postmix/overlap). A token is worth ~6.6 ms of cycle, so a third draft must
add >= 0.31 expected tokens per cycle; measured p(d1)p(d2|d1)p(d3) is ~0.28 on code and ~0.14 on prose.
Fixed depth 3 or adaptive depth does not pay at today's row costs (except on copy-heavy cycles, below).

**E1: Intuit DSpark drafter (live, `draftw.py`).** intuit/Inkling-2-Mini-dspark (0.64 GB bf16,
Apache-2.0; card: accept length 4.36 vs 3.81 for the bundled drafter at 7 drafts, greedy, H200) has the
bundled drafter's exact layout but different weights (sha256 differs). Loaded through
`INKLING_DSPARK_WEIGHTS="Inkling-2-Mini=<path>"` (oMLX's loader reads the weights from <path>; model id,
config and draftq quantization unchanged; falls back to the bundled weights if the layout differs).
3 interleaved side-server rounds: 148.0 / 149.0 / 147.5 -> 152.7 / 153.2 / 153.4 tok/s (+3.3%).

| Prompt | bundled -> Intuit tok/s | tokens/cycle | p(d1) | p(d2 \| d1) |
|---|---|---|---|---|
| prose | 143.1 -> 153.0 | 1.85 -> 1.97 | 0.56 -> 0.62 | 0.49 -> 0.55 |
| explain | 146.8 -> 154.0 | 1.89 -> 1.98 | 0.58 -> 0.63 | 0.52 -> 0.54 |
| code | 168.1 -> 170.6 | 2.17 -> 2.19 | 0.70 -> 0.71 | 0.65 -> 0.68 |
| 11k context | 134.7 -> 134.8 | 1.88 -> 1.88 | 0.58 -> 0.58 | 0.51 -> 0.53 |

Production after the switch: 152.7 mean (code 165-176, prose 152-155, explain 150-158, 11k 129-136).
Weights at `~/models-intuit/intuit-Inkling-2-Mini-dspark/mtp.safetensors`.

**E2: full-precision vs quantized drafter (with the Intuit weights).** `fuse,accept` (bf16 drafter) vs
production `fuse,head4,fold8,layers4,accept`: tokens/cycle +1-2% (code 2.18 -> 2.21, prose 1.95 -> 1.99),
but chat 152.7 / 152.4 / 149.9 (quantized) vs 146.6 / 148.4 / 148.1 (full). The quantized drafter stays.

**E3: temperature** (production config, 3 runs each, tok/s; 4-prompt mean):

| Temperature | code | prose | explain | 11k | mean |
|---|---|---|---|---|---|
| 1.0 | 175.6 | 153.1 | 153.2 | 134.2 | 154.0 |
| 0.6 | 174.2 | 153.0 | 152.6 | 135.8 | 153.9 |
| 0 (greedy) | 180.4 | 148.8 | 151.9 | 142.8 | 156.0 |

Temperature barely matters: acceptance at greedy is about what it is at 1.0 (code p(d1) 0.75 vs 0.74).
Best single run 182.4 (code). EXO's 210 is not explained by sampling settings; at depth 2 the cap is 3
tokens per cycle, and a 210 mean would need ~2.7.

**E4: an edit task** (`chat_bench.py --prompts edit`: `fixtures/weather_app.py` in context, "add --units
and a disk cache, reply with the complete file"). With reasoning on, 1024 tokens are all reasoning (1022
reasoning tokens, no content), so copy proposals never fire (1.5-2.9% of tokens). At `--max-tokens 4096`:
165.2 / 173.4 / 182.0 tok/s, 2.27-2.53 tokens per cycle, p(d1) 0.72-0.81, copy proposals 5.6-12.6% of
tokens with 85-91% of them accepted. Copy runs are long and near-certain, but a cycle can only take 2.

**E5: copy-aware depth (`copyk.py`, `INKLING_COPY_K=3`, not enabled).** oMLX lets a context copy
replace DSpark's block only when it fills it exactly (2 tokens at depth 2; verbatim 64-token matches
after a fully accepted copy may run to 15). With K=3 a copy of 2-3 tokens is used, so copy cycles verify
4 rows. Copies stay one-hot drafts under the same exact acceptance rule.
- First attempt keyed on `_dspark_host`, which only detects oMLX's embedded DSpark head: the wrapper fell
  through and the A/B compared K=2 with itself. Copy cycles are the calls with an explicit `block`.
- Greedy output can't be compared across settings here: K=2 alone flips a near-tie at character 408 of
  the edit reply from run to run (prompt-cache state).
- Edit task (4096 tokens): copy cycles take 3.47 of 3.95 drafts (3-token copies 2.70 of 3 accepted;
  wide copies 13.8 of 15), tokens/cycle 2.47 -> 2.55, greedy 2.57 -> 2.92. Throughput: 176.4 -> 179.3 and
  179.0 -> 178.6 in two 3-round A/Bs (~+0.7%, noise). Standard prompts unchanged (code 171.2 vs 172.8 over
  18 runs each; an earlier 3-round dip on code was text variance).
- Each 4-row copy cycle costs ~2.06 ms more, which takes back most of the extra tokens at ~10% copy cycles.
- Wide copies already pay: a 16-row verify is 54.1 ms (8 rows 27.1) for ~13.8 accepted tokens (3.9 ms per
  token vs ~6.6 in a normal cycle). A fast path above 4 rows would make them cheaper (77 wide cycles took
  ~6% of the edit runs' time).

**E6: wide verify fast path (live).** Above 4 rows every fast path dropped out (`MAX_ROWS = 4` in
overlap, postmix, preproj, fullproj; K2C's `K2C_ROWS`; vattn's 8-row cap). Now (`INKLING_WIDE_ROWS`,
default 16; 4 restores the old limits):
- overlap, postmix PR, K2C (threadgroup = rows x 2 simdgroups, <= 1024 threads), vattn (rows x 3 query
  heads per KV head) accept up to 16 rows; K2E stays at <= 4 rows (rows x 8 x 32 threads).
- preproj/fullproj kernel A stages its rows in threadgroup memory (`xs[L][H]`, 32 KB limit) and holds
  16 activations per row in registers, so wider blocks run as 4-row chunks (rows are independent: same
  values). Kernels B and B' gave each row one simdgroup (`if (sg < L)`); now they loop rows over
  simdgroups.
- Exactness: 3-row blocks bit-identical to before (`test_env.py`, `TEST_ROWS=3`); 8 / 16 rows vs the old
  fallback KL 7.6e-4 / 1.1e-3, top-1 100% (`TEST_ROWS=8|16`).
- Block time 4 / 5 / 8 / 16 rows: 14.55 / 25.09 / 32.80 / 53.82 -> 14.53 / 18.15 / 23.17 / 42.27 ms. At 16
  rows the experts dominate (K1 262 us + K2C 185 us per visit, 21 ms of 42; 128 (row, slot) pairs
  re-read shared experts), then SDPA 4.7 ms, kernel A chunks 3.9 ms.
- With 8-row windows at 23 ms, copy cycles can go deeper: `INKLING_COPY_K=7`. 3-arm A/B (edit 4096
  tokens x 3 + code, prose x 2, 3 rounds): old limits 176.3, wide alone 172.1, wide + K=7 **188.1**
  tok/s on edit (K=7 won every round: 177 / 197 / 191 vs 173 / 176 / 180); copy cycles take 6.5 of 8
  drafts, tokens/cycle 2.49 -> 2.78. Code looked lower in both wide arms (177.0 vs ~170.5, DSpark p(d1)
  0.739 vs 0.711), but an 18-run code A/B showed 173.2 vs 172.6 (p(d1) 0.721 vs 0.722): text variance.
- Production after enabling: standard prompts 154.5 mean, edit 177.7 / 196.0 / 182.8 (copy cycles draft
  7.5-9.8 tokens).

**E7: expert dedup at wide widths (`moe_dd.py`, live, `INKLING_MOE_DD=x`).** Bit-identical to the live
K1 + K2C; only 5-16 row blocks (3-row blocks never reach it).
- Reuse on real text (`route_probe` on the edit fixture and NOTES.md, 40 blocks): 3 / 8 / 16 rows route
  24 / 64 / 128 (row, slot) pairs to 17.9 / 31.2 / 43.4 distinct experts (1.34 / 2.05 / 2.95 slots per
  expert). One expert usually takes most rows (max rows on one expert 2.6 / 6.3 / 11.6).
- In-chain cost before (`chaincost.py --rows 8|16`, 48 visits): K1 135 / 269 us, K2C 87 / 183 us per
  visit; 10.6 of 23.0 ms and 21.7 of 42.0 ms. Linear in (row, slot) pairs.
- **K1W** (w13 + SwiGLU): threadgroup = (the ud-th present expert id from a bitmap of the routed ids,
  8 units); each lane decodes its words once and applies them to every routed row, 4 rows per pass.
  Per-row sums keep row_dot's per-lane order and statement shapes, so `act` is bit-identical. At 8 rows
  it reads the ~82 MB of distinct w13 in ~119 us (~690 GB/s, the chained-kernel plateau), so it is
  bandwidth-bound now.
- **K2X** (w2 + slot-order sum + short conv + residual, one launch): threadgroup = 16 output channels,
  1024 threads. Counting-sort the slots by expert in threadgroup memory; items = (expert, <= 2 slots,
  4 channels interleaved) spread over the 32 simdgroups; T(z) to threadgroup memory, then K2E's sum and
  K2C's conv tail. Used from 9 rows (`INKLING_MOE_DD_K2XMIN`); at 8 rows it ties K2C.
- Block time (ms, `decode_bench --rows N --text`, 1-2 rounds):

  | Rows | live | K1W + K2C | K1W + K2X |
  |---|---|---|---|
  | 5 | 18.26 | 18.17 | |
  | 6 | 19.91 | 19.69 | |
  | 8 | 23.3-23.4 | 22.53-22.60 (-3.4%) | 22.60-22.76 |
  | 10 | 29.47 | 28.25-28.56 | 27.38-27.55 (-6.8%) |
  | 12 | 34.45-34.49 | 32.79-32.84 | 31.32-31.36 (-9.1%) |
  | 16 | 43.0-43.2 | 40.4-40.6 | 39.04 (-9.5%) |

- Chat (side server, 3 rounds, edit x 3 + code, prose x 2): edit 182.6 / 179.6 / 181.8 -> 184.4 / 176.3 /
  171.5, i.e. noise (single edit runs range 170-194 with the text). The cycle log settles it: a 2-term
  fit of backbone time per request gives normal cycles 13.17 ms in both arms and copy cycles 27.27 ->
  26.66 ms. Copy cycles are only ~6% of edit cycles, so this is ~+0.3% on edits; worth more if wide
  blocks get more common (deeper copies, a lower copy entry threshold).
- Tried, not kept: a separate w2 dedup kernel + sum/conv kernel through a [S, H] buffer (`INKLING_MOE_DD=all`;
  -1.2 ms at 16 rows but +0.8 at 8: the extra launch); 16-byte activation loads (`INKLING_MOE_DD_XV=1`,
  slower); K1W with 8-row passes (spills, +2.6 ms at 8 rows), 2-4 units per simdgroup or 512 threads
  (slower: fewer threadgroups in flight).
- Production after enabling: standard prompts 154.3 mean (was 154.5); edit 175.7 / 179.5 / 174.1 (was
  177.7 / 196.0 / 182.8 after the last restart): tokens/cycle 2.47-2.68 and copy cycles 4.5-9.1% of
  cycles with the text; normal cycles ~13.2-13.4 ms (3-row blocks never reach moe_dd).
- **K2X at 5-8 rows (round 9b).** At 8 rows K2C (87 us/visit) sits ~20 us over its floor (~46 MB of
  distinct w2 + scales per visit at ~690 GB/s, ~67 us): at most ~1 ms per 8-row block, ~0.25% on edits.
  K2C's own knobs don't help (OPT 1 / 4, 4-slot interleave, row_dot loop: 22.76-23.29 vs 22.62 ms). K2X
  with 16 channels per threadgroup ties K2C at 8 rows; the channel block decides it: 8 channels 23.04,
  16 22.60, **32 22.34**, 24 / 36 / 48 / 64 24.3 / 24.6 / 26.3 / 25.9 (too few threadgroups, or block
  offsets off a power of two), 32 at 512 / 768 threads 23.76 / 22.55. 32 is worse at 12 / 16 rows than
  16. Now K2X runs from 5 rows (`INKLING_MOE_DD_K2XMIN=5`), 32 channels up to 8 rows (`..._K2XO8`), 16
  above: 5 / 7 / 8 rows 18.21 / 21.39 / 22.61 -> 18.00 / 20.91 / 22.33 ms (2 rounds), 12 rows unchanged;
  bit-identical (`TEST_DD=x test_dd.py`, 6 and 8 rows). About a third of the 8-row ceiling; the rest is
  worth ~0.1% on edits.
- Tests: `test_dd.py [ctx] [blocks] [rows]` (unit at 5-16 rows with heavy reuse + verify logits;
  `TEST_DD=x|all|k1`).

**E8: lower copy entry threshold (not enabled; `INKLING_COPY_TIERS`, `tools/copy_sim.py`).** oMLX copies
only on a >= 12-token match. `INKLING_COPY_TIERS="12:7,6:3"` lets copy length follow match length
(oMLX's matching otherwise; with "12:7" it reproduces oMLX's proposals exactly: 66,974 positions, 0
differences).
- Offline first: `INKLING_COPY_DUMP=dir` saves each request's token history; `tools/copy_sim.py dir`
  replays oMLX's matcher at every generated position against the sampled text (one-hot q: P(accept) =
  p(token) = P(sampled)) and simulates decodes per policy with measured block costs and per-prompt
  DSpark acceptance. Data: edit x 4, code/prose/explain/longctx x 3 (side server, temperature 1.0).
- Match quality on edit (positions / tokens of a 7-token copy that match / P(first)): 6-token matches
  3.2 / 0.78, 8: 3.8 / 0.79, 10: 4.0 / 0.86, 16-31: 6.0 / 0.96, 64: 6.8 / 0.99. Code is worse at the same
  lengths (12-15: 1.7-3.0 of 7), longctx worse still.
- Simulated vs the live rule: best policies +0.8-1.1% edit, +0.7-1.2% code, +0.2-0.4% prose/explain,
  ~0 longctx (12:7,6:3; 16:7,10:4,6:3; 16:11,12:7,6:3); a plain threshold of 4 loses ~3%. Longer copies
  on long matches add little (verbatim runs already take 15).
- Chat A/B (3 rounds; edit x 3, code x 4, prose x 4 per arm and round), live vs 12:7,6:3: edit 180.6 ->
  182.2 (se 3.8), code 171.5 -> 170.4 (se ~1.1), prose 154.7 -> 153.4 (se ~1.1). Backbone ms per token
  from the cycle log: edit 5.409 -> 5.361, code 5.742 -> 5.779, prose 6.344 -> 6.395. The new 3-token
  copies accept 1.8-2.0 of 3 (~5.3 ms per token on a 4-row cycle), the same as a DSpark cycle on edit
  (~5.4): short matches sit where the drafter is already good, so they only break even. Not enabled.

**E9: replay capture, block verification (live), 32-candidate cap and sibling bound (round 10).**
Second research round. One capture (`replaycap.py`, `INKLING_REPLAY_CAP=dir`; `tools/replay_table.py`)
records, per ordinary DSpark cycle (k=2) and draft position: r = p(x)/q(x) for the proposed token (p =
the target's top-p/temperature row, q = the production draft distribution), the overlap sum min(p, q)
for production q and for alternative draft samplers, max_v (p - q)+, the realized m and a timestamp
joined to requests. Code/prose/explain/longctx x 6 and edit x 2 on a production-config side server;
expected tokens per cycle from r match the realized m (pooled 12k cycles: +0.005 +- 0.004).
- Per prompt (tokens per cycle; % at fixed cycle time):

  | prompt | T | block verify | sibling bound | exact top-32 | top-64 | uncapped | top-16 | draft top-p 0.9 |
  |---|---|---|---|---|---|---|---|---|
  | code | 2.190 | +0.011 (+0.49%) | 0.220 | 0 | -0.001 | -0.002 | +0.001 | +0.003 |
  | prose | 1.963 | +0.016 (+0.83%) | 0.246 | 0 | -0.001 | -0.003 | +0.001 | +0.002 |
  | explain | 1.951 | +0.011 (+0.57%) | 0.289 | 0 | -0.003 | -0.005 | +0.004 | +0.005 |
  | longctx | 1.896 | +0.010 (+0.54%) | 0.314 | 0 | -0.003 | -0.007 | +0.002 | +0.001 |
  | edit | 2.309 | +0.005 (+0.23%) | 0.179 | 0 | -0.001 | -0.003 | +0.002 | +0.003 |

  (90% bootstrap intervals over requests are ~+-0.002 on block verify; `replay_table.py` prints them.)
- **32-candidate cap costs nothing**: the production candidate set equals the exact top-32 on every
  cycle, and widening to 64 or to the uncapped draft top-p *lowers* overlap (the draft's tail is worse
  than nothing). Draft top-p 0.9 / top-16 / temperature x0.8: within +-0.4%, below A/B resolution.
- **Sibling tree**: even an oracle choosing the best pre-verified sibling of draft 1 recovers at most
  E[max (p1 - q1)+] = 0.18-0.31 tokens, under the ~0.27-0.34 a 4th row costs. Dropped.
- **Block verification** (Sun et al. 2024, arXiv 2403.10444, Algorithm 2), `INKLING_ACCEPT_BLOCK=1`: in
  K4 of `accept.py`. Running weights P_{-1} = 1, P_j = min(P_{j-1} r_j, 1); row r's residual is
  max(P_{r-1} p_r - q_r, 0) (outside the support P_{r-1} p_r) with mass S_r; tau = the largest t with
  u_t <= h_t, h_K = P_{K-1}, h_t = S_t / (S_t + 1 - P_{t-1}). Same packet, same seeds; BLOCK=0 unchanged.
  - Exactness: exhaustive joint check (gamma 2 and 3, prefix-dependent rows, sparse and one-hot q,
    error 2e-16; E[tau] = E[a + P_1] at gamma 2); `test_block.py` through the kernels (marginals and
    joint vs direct draws, two-draft DSpark shape and a K=4 one-hot copy shape; a negative control with
    the unweighted residual is caught: joint TV 0.22 vs 0.01). `test_accept.py` still passes.
  - Cost: K4 +2.4 us (164.4 -> 166.8 us for the four kernels chained), ~0.02% of a cycle.
  - In the server (capture with block on, 12k DSpark cycles): realized m exceeds the tokenwise
    expectation by +0.013 +- 0.004 and matches the block expectation (+0.001 +- 0.0035); with block off
    the reverse (+0.005 / -0.007). So ~+0.6% on the standard prompts, ~0 on copy cycles (one-hot q:
    every r <= 1, no gain).
  - Chat A/B (3 rounds, runs 3): off 155.1 / 153.1 / 153.7 vs on 152.4 / 153.1 / 152.2, within noise; the
    accept log's accepted-per-cycle (1.020 vs 1.000) mixes in copy cycles (drafted 2.03 vs 2.01: fewer
    7-draft copies in the "on" runs). The paired capture is the measurement. Live.

**E10: GPU idle in the cycle, round 2: MLX's per-buffer MB cap (live).** Fresh Metal System Trace of
the production config (`tools/trace_prod.sh`), now joined to the host: `cycle_probe.py`
`INKLING_PROBE=4` logs host events (cycle, verify, predraft, rollback, every `mx.async_eval` /
`mx.eval`, GC) on CLOCK_UPTIME_RAW with thread CPU time, and `tools/gpu_gaps.py` aligns them on the
trace's `metal-application-command-buffer-submissions` table (every commit falls inside an
async_eval/eval call: alignment 100%, next best offset 80%).
- Traced idle 4.2-4.7% of steady decode (~600 us per 13.5 ms cycle; was ~2% in round 1 with a
  slower GPU). Tracing inflates host cost (Instruments' `__kdebug_trace64` is ~14% of the generation
  thread's samples), so traced idle overstates the real figure; judge changes untraced.
- Per gap, from commit times: the host commits the resuming buffer ~60 us late (median), then the
  GPU takes ~240 us to start it (commit -> driver 12 us, driver processing 54 us, driver end -> GPU
  start ~190 us). Any drain of the GPU queue costs the restart on top. Other processes' GPU work
  in our gaps: <1 ms over 2 s; GPU performance state Maximum 99%; the generation thread runs on
  Super cores only.
- Cause: commits were tiny (~7.6 per ms, ~130 us of GPU work each). One layer's stacked expert
  weights (`w13`, 340 MB) exceed MLX's per-buffer input cap (`MLX_MAX_MB_PER_BUFFER`), so every MoE op
  closed its own buffer, and MLX allows 10 buffers in flight (`MAX_ACTIVE_TASKS`): ~1 ms of queued
  GPU work. Python building the next 4 visits (~400 us) plus encoding up to the first commit
  (~140 us) then drained it mid-verify. The verify call holds 7.7 ms of thread CPU for ~11 ms of GPU
  work, so the host is ahead on average; the lookahead cap, not host speed, made the gaps.
  By position: ~130 us/cycle in the first 1.5 ms of the verify, ~340 us later (mid-verify and the
  predraft build).
- Untraced A/B (`tools/ab_host.sh`, probe3 sync-to-sync, 3 rounds; base pooled over 6):

  | variant | sync-to-sync ms | chat tok/s |
  |---|---|---|
  | base (ops 200, MB default) | 13.54 | 153.7 |
  | `INKLING_OVERLAP_EVERY=2` | 13.53 | 155.1 |
  | MB 1000 (+ ops 1000) | 13.36 | 155.1 |
  | MB 4000, ops 1000 | 13.33-13.38 | 156.2 |
  | MB 100000, ops 1000 | 13.32 | 154.7 |
  | MB 1000 + `MLX_METAL_FAST_SYNCH=1` | 13.34 | 156.2 |
  | **MB 4000, ops 1000, `INKLING_OVERLAP_EARLY=1,2`** | **13.23** | **157.9** |
  | MB 4000, ops 1000, EARLY=1 | 13.21 | 157.0 |
  | MB 4000, ops 1000, EVERY=8 + EARLY=1 | 13.63 | 153.1 |

  Big buffers move the remaining idle to the head of the cycle (traced: mid-verify gaps gone, ~470
  us/cycle in the first 1.5 ms, since the first commit now waits for the whole first async_eval);
  the early submits after visits 1 and 2 recover it. Chat tok/s alone swings +-1.5% with acceptance
  luck (tokens per cycle 1.98-2.12 between runs); sync-to-sync is the stable measure. Long-context
  prefill unchanged (~65k tok/s). `test_overlap.py` bit-identical under the new settings.
- Production (`examples/omlx-inkling.sh`: `MLX_MAX_MB_PER_BUFFER=4000`,
  `MLX_MAX_OPS_PER_BUFFER=1000`, `INKLING_OVERLAP_EARLY=1,2`): 154.3 -> **158.1** tok/s (code 175.8,
  prose 162.7, explain 157.2, longctx 136.9).
- Left at the head of the cycle: rollback (0.27 ms host, ~280 slice ops over 48 visits) and the
  scheduler between cycles (0.33 ms) run before the first verify commit while the GPU finishes the
  predraft (queued on every cycle that can take one, copy cycles included). **Mostly hidden**:
  slack test with the new settings (`INKLING_PROBE_DELAY_US` busy-wait after the sync, 2 rounds):
  +300 us -> sync-to-sync +0.055 ms (18% exposed), +600 us -> +0.385 ms (64%). The head has ~300 us
  of slack on average; only the tail of the host-time distribution reaches the GPU. Removing all
  0.6 ms of head work is worth <= ~0.1 ms per cycle (<= 0.8%), a lazy per-visit rollback ~0.3%:
  below A/B resolution, and it would touch oMLX's rollback (which the prefix cache also relies on).
  Not pursued.

**E11: research wave alpha, the cheap tests (2026-11-28).** Four outside research reports, ranked by
payout per day (`~/src/inkling-research/wave-alpha/`, with Fable's depth-gate patch and captures).
The hour-scale tests:

- **oMLX's native decode SDPA for the verify attention (live, `INKLING_ATTNFUSE_ATTN=omlx` +
  `INKLING_VATTN_ATTN=omlx`).** `omlx.custom_kernels.attention.fast.sdpa_decode` ships compiled in
  oMLX; it takes the rows-as-heads call unchanged (q `[1, 72, 1, 128]`, float mask, per-head
  sinks), shares each KV head's loads across its 9 queries and sizes the key split per call on
  Ultra parts. 3-row verify block (`decode_bench.py --rows 3 --text`, 2 rounds): 11.89 -> 11.78 ms
  at 128 keys, 12.26 -> 12.03 at 512, 12.33 -> 12.12 at 1k, 12.96 -> 12.63 at 11k. Logits vs live
  (96 verify rows): KL 1.5e-3 at 3k, 1.8e-3 at 11k, top-1 99% (the model's own batched-vs-step
  noise is 1.3e-3). Side-server chat A/B, 3 rounds: **ms/cycle -1.90% +-0.20**, every prompt
  (code -2.6, prose -1.4, explain -1.5, longctx -2.2); tokens/cycle -1.6% +-0.8, all of it code
  (base arms drew copy-heavy code: 14 copy cycles per request vs 5), prose/explain/longctx within
  noise. Falls back to MLX's SDPA when rows x 3 > 32 (above 10 rows).
- **K2X dedup at 3-4 rows (not enabled; `INKLING_MOE_DD_ROWS=3 INKLING_MOE_DD_MIN=3
  INKLING_MOE_DD_K2XMIN=3`, `INKLING_MOE_DD_K1=0` keeps the live K1).** 3 rows: live 12.38,
  K1 live + K2X 12.42, K1D + K2X 12.60 ms. 4 rows: 14.42 -> 14.25 (either). The 4th row costs
  ~1.87 ms instead of ~2.04: too little to change the depth-gate arithmetic.
- **Draft MLP through oMLX's M5 tensor-unit skinny matmul at 8 rows** (scratch, 3 calls per
  cycle): predraft 2.37 vs 2.37 ms (`draft_bench.py`, synced). No gain.
- **Last draft layer on only the rows read** (o_proj, MLP, norm on 2 of 8 rows; scratch):
  2.365 -> 2.345 ms. Below resolution.
- **Long context for the drafter's global layer (not enabled, `dsparkctx.py`,
  `INKLING_DSPARK_CTX=N`).** The config's `local_layer_ids` is `[0, 2]`, but oMLX gives every draft
  layer the newest 1023 positions. Rings of 16384 with layers 0 and 2 masked to 1023 (and a control
  with all three unmasked), longctx + edit, 2 rounds: tokens/cycle -0.2% +-1.8 (all layers: -2.2%
  +-2.7), first-draft acceptance on 11k unchanged (~0.59). The drafter does not use older context,
  so the 1023 window is not what holds longctx back. (The full-capacity rings also cost +8.9% per
  cycle as written; moot.)

**E12: expert-kernel K2 tail and register FP4 decode (round 12).** Carbon's K2 ideas, timed in the real
verify forward (`decode_bench.py --rows N --text`, live stack incl. E11):
- **16-lane rows in K2E (not enabled, `INKLING_MOE_K2E_HALF=1`).** w2 rows are I / 8 = 144 words, so
  the 32-lane loop's 5th step runs half empty; here each 16-lane half takes its own rows (9 full
  steps, 16-lane shuffle sum). 3 rows: 12.12 vs 12.13 ms (3 rounds); 4 rows: 14.10 -> 13.99. The tail
  is not what bounds K2E at 3 rows. Not bit-identical (bf16 flips of z).
- **Register FP4/int4 decode (live, `INKLING_MOE_FAST=1` + `INKLING_MOE_DD_FAST=1`).** The existing
  FP16 bit-trick decode (no threadgroup LUT) in K1 and K2E: 3-row block 12.125 -> 12.045 ms. Single-row
  it had measured nothing (round 2). moe_dd's guard required FAST off, because its kernels keep the
  LUT and would no longer match the 3-row path bit for bit; `INKLING_MOE_DD_FAST=1` lifts it (8-row
  blocks 21.55 ms vs 21.52 with FAST off, 21.82 without dedup). The 8-term sum order changes
  (0,4,1,5,.. vs 0..7), so outputs move within noise: `check_logits.py` vs stock KL 1.07e-3, top-1
  99.6% (same as live). Side-server chat A/B, 3 rounds: **ms/cycle -0.62% +-0.17** (code -1.0, prose
  -0.6, explain -0.7, longctx -0.3), tokens/cycle within noise. Production after restart (2 runs):
  161.1 tok/s (code 175.0, prose 163.0, explain 163.1, longctx 143.1).

**E13: per-cycle draft depth (live, `depthgate.py`, `INKLING_GATE=full`).** Built on Fable's
narrow-only gate (research wave alpha, `~/src/inkling-research/wave-alpha/`). The drafter proposes 3
tokens every cycle (+0.105 ms); a gated block starts 4 rows wide and, after verify visit 2 (the
last early submit), the host reads the drafts' entropies (scheduled with the draft's q arrays, so
the read waits only for the drafter) and keeps d2 iff H0 + H1 <= 2.8 nats, d3 iff also
H0 + H1 + H2 <= 1.7, dropping the other rows for the remaining 46 visits. oMLX's cycle still sees a
3-draft verify: padded rows, a re-laid acceptance packet (m <= kept), the first two visits'
caches trimmed before the rollback. Only cycles the gate takes have depth 3 (the row's depth is
raised until the verify starts); copy cycles, greedy and logits-processor requests keep the
stock two-draft path (and stop drafting the third token).
- Exactness: the depth for position i reads q_1..q_i only, never the drawn token's probability, so
  token-wise and block verification stay exact (`tools/check_variable_depth.py`, exhaustive);
  `test_depthgate_unit.py` (both modes): the re-laid packets emit the target's rows (Monte Carlo)
  and never accept past the kept drafts; trimmed rollbacks equal plain (j+1)-row ones.
  `test_depthgate.py`: 4 rows narrowed to 3 and to 2 are bit-identical to plain 3- and 2-row
  verifies (208/208 arrays each, through rollbacks and decode steps).
- Block costs (`--time`): 4 rows 13.88 ms; narrowed to 3: 12.09 (plain 12.01); to 2: 10.61
  (plain 10.49).
- Modeled from Fable's depth-3 capture with today's row costs (`rescore.py`): +2.1% (90% +1.9..+2.3).
- Side-server chat A/B, 4 rounds: **tok/s +1.84% +-0.74** (code +4.7, explain +1.7, longctx +2.4,
  prose -1.5); tokens/cycle +3.9%, ms/cycle +2.0%. Depth mix 1/2/3 drafts: ~30/43/27% of gated
  cycles; a kept-3 cycle accepts 2.13-2.19 drafts. Edit task, 5 rounds: +1.25% (paired SE 3.0;
  the last 3 rounds +4.6..+6.0%). Temperature 0: unchanged (169.7 vs 169.9; nothing gated).
- Production after restart (3 runs): 162.9 tok/s (code 177.1, prose 163.9, explain 162.4,
  longctx 148.1).
- **Retuning (dead end).** A larger depth-3 capture (60 requests, 30k cycles,
  `~/src/inkling-research/cap-depth3-big`) and `tools/gate_fit.py` (5-fold by request, mean of
  per-prompt throughput ratios). The A/B says a narrowed cycle saves ~1.12 ms in the server (the
  model with 1.32 under-predicted ms/cycle by ~0.7% on prose/explain/longctx, which narrow most;
  code matched). With that: live (2.8, 1.7) +2.59% modeled; best sum rule (3.06, 1.51) +2.65%
  held-out; d3 gated on its own entropy +2.19%, on top-1 probabilities +2.27%; per-prompt
  thresholds (an upper bound for any request-level adaptation) +2.67%. Prose stays at ~0 to
  +0.4% under every rule. The thresholds are at the optimum; what limits the gate is the signal
  and the 4th row's cost.
- Probe 3 counts the gate's mid-forward read as a sync, so its sync-to-sync is meaningless with
  the gate on; use ms per cycle from the MTP log lines (Fable's `ab_analyze.py` in the wave-alpha
  folder).

**E14: what the 4th verify row costs (round 13; nothing shipped).** The depth gate is limited by the 4th
row (13.95 vs 12.04 ms per block, +1.9 ms). In-chain prices (`chaincost.py --rows 3|4`, live stack,
`k2e` target added), per call at 3 -> 4 rows and per block:
- K1 51.5 -> 64.8 us (+0.64 ms): tracks the distinct experts (15.5 -> ~19.5 per visit), i.e. bytes.
- K2E 28.7 -> 39.9 us (+0.54 ms): ~half of it bytes, the rest above them.
- kernel A (projA) 24.1 -> 30.6 us (+0.25 ms): same 21 MB of weights, so not bytes.
- router +0.09, full-attention input +0.06, LM head +0.04; ~0.35 ms elsewhere (SDPA, B', ...).
About 0.8 ms of the row is unavoidable expert bytes (4 more distinct experts x ~4 MB x 48 visits at
947 GB/s); the rest is compute that grows with the row count, spread thinly. Tried at 4 rows:
- kernel A geometry (512 or 256 threads, 1 or 4 rows per simdgroup): +0.3..+0.4 ms, all worse;
  bf16x8 vector loads of the staged activations: +0.7 ms; rows-outer loop (one row's activations
  live): +0.19 ms. The live loop is what the compiler schedules best.
- K2E interleave 4 (`INKLING_MOE_K2E_G=4`): -0.05 ms; 4 or 16 channels per threadgroup: 0 / +0.2.
- K2X for 4-row blocks with the live K1 (`INKLING_MOE_DD_ROWS=4 INKLING_MOE_DD_MIN=4
  INKLING_MOE_DD_K2XMIN=4 INKLING_MOE_DD_K1=0`): -0.10 ms (K1D too: 0); 16 / 64 channels: worse.
-0.1 ms on a quarter of the gated cycles is ~+0.2% end to end, below A/B resolution, and K2X's LUT
decode would end the narrowed-vs-plain bit identity under the FP4 fast path: not enabled. A cheaper
4th row needs a new design of kernel A and K2 for 4+ rows, not knobs.

**E15: suffix evidence mixed into the second draft (dead end, offline).** Wave-alpha idea (Astra 2,
Neon 4a, Carbon 6; SuffixDecoding / SAM-decoding style). Capture `INKLING_REPLAY_SFX=1`
(`replaycap.py`: request history, first draft, the second draft's 32 candidates and q, the target's
filtered row-1 top 64; `tools/capture_depth3.sh SFX=1`), 47 requests / 26k DSpark cycles in
`~/src/inkling-research/cap-sfx`. `tools/sfx_price.py` prices q2' = (1 - w) q2 + w s, s the
next-token counts after the longest earlier match of (history, d1), by the second position's
block-verification contribution sum_v min(q2', a p2), a = min(1, p1(d1) / q1(d1)); policy grid
Lmin x w x entropy gate x purity weighting, chosen on held-out requests:
- held out: **+0.16%** mean (code -0.04, prose +0.04, explain +0.09, longctx +0.34, edit +0.35);
  in-sample best per prompt no better (<= +0.38%); picks Lmin 4, w 0.7-0.9 x purity, H(q2) >= 0.5.
- A match of 2+ tokens exists on 31% of DSpark cycles, 4+ on 10%, 8+ on 2% (long repeats are copy
  cycles already). DSpark already proposes what the short matches would.
- Bound if the suffix token were used only when the target accepts it (an oracle): +0.9% to +3.1%.
Below the +1.5% bar even before the GPU resample and the third draft's re-conditioning it would
need; not built. Mixing into d1 instead would be at most about twice this.

**E16: drafter vocabulary shortlist (`draftshort.py`, live).** Wave-alpha idea (Neon 2, Astra; FR-Spec,
Zhao et al. 2025). `INKLING_DRAFT_SHORTLIST=ids.npy[,EXTRA]`: in the fused draft path the 4-bit
draft head, the 8-bit Markov fold matmul and the candidate kernels run over a compact vocabulary,
a static list plus up to EXTRA (2048) tokens of the request's history (prompt and committed
output, from context copy) that the list misses. Tables are row gathers of the full ones,
rebuilt when the history adds a token outside the set (pad slots get logit -inf); drafts and
candidate ids map back to vocabulary ids, so the verifier sees an ordinary sparse q with q = 0
outside the set and the output distribution stays exact. Fallback paths (batch > 1, non-fused
selection) get full-vocabulary logits. `test_draftshort.py`: whole vocabulary as the list is
bit-identical to draftfuse (sampled and greedy); a 30k list + extras gives exactly the production
draft rule on the restricted, renormalized distribution; history bookkeeping.
- **List** (`data/draft-shortlist-32768.npy`): tokens ranked by the target's summed probability
  over every verify row (`INKLING_REPLAY_MASS=1`, 100k rows) on 97 chat prompts written for this
  (`tools/vocab_prompts.json`: code in many languages, prose, explanations, structured output,
  six other languages, advice; none of the benchmark prompts); `tools/make_shortlist.py --mass`.
- **Acceptance** (`INKLING_REPLAY_SHORTLIST_CTX=1` capture on the benchmark prompts, 14 requests,
  6.3k cycles, `~/src/inkling-research/cap-short`; `tools/short_price.py`), tokens per cycle at
  depth 3 vs production q, static list / with history: 16k -2.93 / -0.57%, **32k -1.32 /
  -0.16%**, 48k -0.38 / 0.00%. The history part recovers most of the loss (longctx and edit: all of
  it). On benchmark histories 1.7% of tokens are outside the 32k list, 0.66% outside it and not
  earlier in the request.
- **Cost**: microbenchmark of head + 2 fold steps + top-k, 201k -> 32k rows: 0.82 -> 0.40 ms
  (48k 0.48, 16k 0.36).
- **Side-server A/B** (6 rounds x 2 runs, arm order reversed in the second three, gate on in both
  arms; `~/src/inkling-research/ab-short-all`): chat **+2.53% ±0.60** tok/s (code +1.6, prose
  +3.3, explain +2.8, longctx +2.5); ms/cycle -2.21% ±0.25 (about -0.28 ms, every prompt);
  tokens/cycle +0.28% ±0.74 (offline -0.16%). The two halves read +1.57 ±0.82 and +3.52 ±0.83
  (tokens/cycle drew -1.1 and +1.7: noise). Edit (3 rounds) +0.3% ±2.6, ms/cycle -3.2%.
- Production after restart (4 runs): 163.1 tok/s (code 182.4, prose 164.3, explain 159.1, longctx
  146.4), within production's round-to-round swing of E13's 162.9.
- Generality: the list depends on the language mix it was fitted on, not on this model's weights
  beyond its tokenizer; the history part covers prompts in other languages and identifiers. 48k
  costs no acceptance at about 0.08 ms more per cycle, a safer choice for unusual workloads.

**E17: loop messages once per pass (`loopmsg.py`, dead end; not enabled).** Wave-alpha idea (Astra 5,
Carbon 7). Each of the 12 core layers reads the frozen previous-pass bank with its own 4 queries
(`layer.loop_message(*bank)`), 24 dispatches of 3 threadgroups per verify block on the same inputs.
`loopmsg.py` (installable as an `INKLING_KERNELS` name) computes all 12 layers' messages at the
first core visit of a pass in one dispatch (threadgroup per layer and row, oMLX's attn_res code at
Q = 4, output [12, B, L, 4, H] so each layer's slice is contiguous); rows <= 16 only.
- Bit-identical (`test_loopmsg.py`: kernel on 16 bank/row cases; verify logits on/off on 20 real
  blocks). Gotcha found on the way: postmix sets `kernels._ATTN_RES_TG = 768`, so a copy of the
  stock kernel must read the live threadgroup size; at 256 the messages differ by 1-2 ulp.
- Timing, pipelined 3-row verify blocks, on/off interleaved in one process: -0.019 ms (5 rounds),
  **-0.002 ms** (10 rounds x 300 blocks; paired round differences average +0.01 ms). The message
  dispatches depend only on the bank, so they already overlap the layers' dependent chain; removing
  them frees nothing. The prelude-mix reuse and layer-0 fusion parts of Carbon 7 were not built:
  they sit on the same overlapping work or on visit 0, which E10's early submits already hide.

**E18: what a verify row costs; kernel A2 and the LUT-free K1 (round 14; live).** The brief was a
redesign of kernel A and K2 so the depth gate's 4th row costs less. Each 0.1 ms off that row models
as ~+0.28% once the gate is refit (`tools/gate_fit.py`, r4 1.97 -> 1.6 / 1.4 / 1.2: +2.68 -> +3.65 /
+4.28 / +5.00%).

*Measurement first: E14's breakdown was wrong.* `chaincost.py`'s `dup:f` re-runs f on weights it has
just read, so for the weight-streaming kernels it prices warm compute, not the kernel's place in
the chain. New `cold:f`: the extra run takes its weight inputs from the call 6 back (another
layer, long evicted). us per call, warm | cold:

| | 2 rows | 3 rows | 4 rows |
|---|---|---|---|
| kernel A | 23.5 | 28-29 \| 35.3 | 33-36 \| 39.6 |
| K1 | 36.2 | 50-52 \| 66.9 | 66-67 \| 80.1 |
| K2E | 20.8 | 29-31 \| 38.5 | 41-44 \| 50.8 |

- Cold = warm + a little (7 us for kernel A's 21 MB, 13-17 for K1, 7 for K2E): the bytes are cheap
  and the kernels are **compute-bound**, all three at ~2.5 T multiply-adds/s (A: 85 M at 4 rows, K1
  170 M, K2E 85 M; the stock LM head too). A row is ~4.9 G multiply-adds per block, i.e. the ~2 ms.
- Routing override (`routehack.py`, timing only: every row on row 0's experts / pairs of rows / all
  distinct; 4 rows): 8 / 16 / 19.5 (real) / 32 distinct experts -> 13.29 / 13.92 / 14.57 / 16.31 ms.
  0.126 ms per distinct expert per block (2.6 us per visit for its 4 MB). The 4th row's ~4 new
  experts are ~0.5 ms of it, not 0.8; the rest is per-(row, slot) compute.
- Experiments that change values (drop a reduction, constant scales) are invalid for timing:
  the routing changes downstream. Cost probes must keep values: do a part twice and fold the
  copy into a dummy (`INKLING_MOE_K1_PROBE`, `INKLING_MOE_K2E_PROBE`, kept in `moe.py`).

*Registers are the budget (again).* `scratch/mac_rate.py`, `mac_rate2.py`: a thread holding L x 16
activations in 32-bit registers does 6.4 T multiply-adds/s at L = 2 and 3.5 at L = 3-4 (20x slower
at L = 6); with 16-bit registers (half, or BF16 bits converted at use) L = 4 stays at 6-11 T/s.
That is the occupancy cliff behind kernel A's 4th row and behind every "decode once, apply to n
rows" expert kernel that held decoded weights (K1D, K2X, moe_fused). The microbenchmark's ranking
of arithmetic types does **not** carry into the block, though: half products were no faster there.

*Kernel A2 (live, `INKLING_PREPROJ_A2=1`, `preproj.py`).* The projection turned column-major: a
thread owns 16 hidden channels, loads and normalizes its own activations for every block row once
(two float4 passes; nothing staged in threadgroup memory, nothing held across the barrier), and
walks 32 weight rows two at a time, decoding each code inline. Each row's partial is reduced with
simd_sum and the 5 simdgroup parts are summed at the end. 160-thread threadgroups, 288 of them.
- Activations as floats for 4-row blocks, as BF16 bits in 16-bit registers below (same values;
  4 rows 13.7 vs 13.8 ms, 3 rows 11.94 vs 11.90).
- In-model (`decode_bench.py --rows N --text`): 4 rows 14.00 -> 13.70; 3 rows 12.00 -> 11.90;
  2 rows and single steps +0.02 (noise). Used at every width so a narrowed block still equals a
  plain one bit for bit.
- Not bit-identical to kernel A (channel blocks sum across lanes): y flips one BF16 ulp on <= 0.2%
  of values (`INKLING_PREPROJ_A2=1 test_preproj.py`).
- What did not work: 8 / 16 / 64 / 128 / 256 weight rows per threadgroup (15.7 / 15.2 / 15.0 / 17.0 /
  21.1 ms with the first version; 32 is a sharp optimum, 16 and 64 +0.15 / +0.4 with the final one);
  1 or 4 rows per step (+0.08 / +0.18); half activations with half products or half 4-sums (13.89
  vs 13.73; not exact either); doubling the reductions, the norm prologue or the scale loads costs
  nothing, so the kernel is not bound by them.

*K1N (live, `INKLING_MOE_K1N=1`, `moe.py`).* K1 without the scale LUT and its threadgroup barrier:
NVFP4 scale bytes with sign 0 and exponent >= 1 (true for every expert scale in this checkpoint,
bytes 86..126; checked per layer in `_prepare`, else K1) decode as FP16 bits `(b << 7) + 0x2000`,
the table's values exactly. Gate and up words load together; lane k keeps unit k's sums and the
SwiGLU tail runs across lanes. **Bit-identical** to K1 (`test_k1n.py`, all units-per-simdgroup).
- In-model: 4 rows 13.68 -> 13.48; 3 rows 12.11 -> 11.96. Threadgroup size 32..1024: no difference.
- More than 2 units per simdgroup is slower (4 / 8 / 16 / 32: +0.25 / +0.7 / +1.1 / +2.4 ms): fewer,
  longer simdgroups lose more than the vectorized tail saves. (The affine layers 20-23 joined in E20.)
- K1 cost probes at 4 rows (us per call, of ~67 warm): FP4 decode 10.6, activation loads 6, scale
  lookups 5.1, weight-word loads 5.3, SwiGLU tail 4.9, multiply-adds 3.1, simd_sum 1. K2E (of ~43):
  decode ~12, weight loads ~11, activation loads ~5, scales ~5, multiply-adds ~3.
- Dead on the way: the same scale decode in K2E (`INKLING_MOE_K2E_PLAIN=1`: 0 / +0.05; it has
  barriers anyway); K1 with 16-byte loads of codes, scales and activations (9 full steps of four
  words: 14.5 vs 13.47 ms, and 40 ms at 4 units per simdgroup: registers); one 16-byte activation
  load per word (+0.03); `INKLING_MOE_V1=2|4`, `INKLING_MOE_TG=512|1024`, `INKLING_MOE_K2E_O=16`,
  `INKLING_MOE_K2E_G=4` at 4 rows (-0.03 .. +0.4).

*Together* (`test_depthgate.py --time`, live configuration): kept-3 block 13.91 -> 13.46 ms,
narrowed to 3 rows 12.17 -> 11.93, narrowed to 2 10.64 -> 10.58; 208 / 208 arrays of narrowed blocks
still bit-identical to plain ones. The 4th row is 1.53 ms instead of 1.74. `check_logits.py` vs
stock: KL 1.40e-3, top-1 99.2% (live 1.07e-3 / 99.6%; the model's batched-vs-step noise 1.31e-3).
- **Side-server A/B** (4 rounds x 2 runs, gate and shortlist in both arms;
  `~/src/inkling-research/ab-rows4`): **ms/cycle -1.85% ±0.31**, the same on every prompt (code
  -1.9, prose -1.8, explain -1.9, longctx -1.8; about -0.24 ms, as the block times predict for the
  31 / 43 / 27% depth mix); tok/s +1.66% ±0.74 (code +4.0, prose -0.1, explain +2.4, longctx +0.3);
  tokens/cycle -0.22% ±0.93 (noise).
- Production after restart (4 runs): 168.4 tok/s (code 192.0, prose 170.6, explain 161.9, longctx
  149.2); E16 was 163.1.
- Gate thresholds: refit for the new costs (r4 1.73, s1 0.99) picks (3.30, 1.94) for +0.14% over
  the live (2.8, 1.7): below A/B resolution, left alone (E21 measured the costs and tried it).
- Left for the 4th row: the expert kernels' per-(row, slot) compute (K1 ~13 us and K2E ~12 us per
  row and visit). Candidates: K1 for a group of rows on one expert with the group found inside
  each simdgroup (lane l loads inds[l], compares, simd_min picks the leader; no prologue, no plan
  kernel) and the decoded codes kept packed as half2 bits; K2E's weight loads (it pays ~3.7x K1's
  per load at 1024-thread threadgroups); kernel A2 for the 8 full-attention visits (~0.06 ms at 4
  rows); a LUT-free K1 for the affine layers.

**E19: K1 with the decode shared across rows (`INKLING_MOE_K1G=2`, live); the same for K2 is dead.**
E18's probes put the FP4 decode, the scale lookups and the weight-word loads at ~21 us of a K1
call at 4 rows, and 39% of (row, slot) pairs there repeat an expert another row already uses (35%
at 3 rows). The earlier dedup kernels (K1D / K1W, moe_fused) never paid: bitmap or sort prologues
with barriers in every threadgroup, and decoded weights held as floats.
- **K1G** (`moe.py`): K1N's grid (one simdgroup per (row, slot, unit), no barrier). Each simdgroup
  finds its expert's group itself: lane l loads `inds[l]` (at most 32 pairs at 4 rows) and, since
  an expert is in a row's top-k at most once, one `simd_min` per row gives that row's slot. Only
  the group's first pair works; the others return. It decodes each word once into FP16 pairs kept
  packed in 4 + 4 registers (converted at use), then runs the row loop: activation loads,
  multiply-adds, and the row's own accumulators. Lane q does row q's SwiGLU. Per-row sums keep
  K1's statements and per-lane order: **bit-identical** (`test_k1n.py`: real routing and every row
  on the same experts, 1-4 rows).
- In-model (`decode_bench.py --rows N --text`): 4 rows 13.45 -> 13.26, 3 rows 11.80 -> 11.68, 2 rows
  10.455 -> 10.405. `test_depthgate.py --time`: kept-3 13.45 -> 13.22, narrowed to 3 rows 11.94 ->
  11.79, to 2 rows 10.57 -> 10.52; narrowed blocks still equal plain ones (208 / 208). The 4th row
  is 1.43 ms (E13: 1.74).
- **Side-server A/B** (4 rounds x 2 runs, base = the E18 production settings;
  `~/src/inkling-research/ab-k1g`): **ms/cycle -1.06% ±0.33**, every prompt (code -1.2, prose -1.3,
  explain -0.9, longctx -0.8); tok/s +1.26% ±0.89; tokens/cycle +0.19% ±1.14 (noise).
- Production after restart (4 runs): 171.4 tok/s (code 201.3, prose 167.4, explain 164.4, longctx
  152.5); E18 was 168.4.
- **K2 the same way (dead, removed).** K2E's threadgroup holds all (row, slot) simdgroups until a
  barrier, so sharing decode there does not free anyone. Group's first simdgroup does all its
  rows: 13.50 vs 13.26 ms at 4 rows, 12.01 vs 11.70 at 3 (one output row at a time: 14.2). Members
  splitting the output-row steps between them (equal load, shared decode): 13.80 / 12.12. The
  grouped loop itself (per-row accumulator arrays, packed codes) is slower than K2E's at these
  1024-thread threadgroups.
- **K2F: barrier-free K2 dots + a separate sum / conv kernel (not enabled, `INKLING_MOE_K2F=2`).**
  K1G's shape for w2: one simdgroup per (row, slot) and 2 output rows, group found in the
  simdgroup, first pair decodes once and runs the group's rows, T(z) to a [rows x K, H] buffer;
  then moe_dd's KS. Bit-identical to K2E (`test_k1n.py`: real, partly shared and fully shared
  routing, 1-4 rows). In-model: 4 rows 13.22 vs 13.24 ms (even), 3 rows 11.80 vs 11.70 (worse).
  4 / 8 / 1 output rows per simdgroup: 13.32 / 13.56 / 13.68; 4 interleaved: 13.46; KS blocks of
  8..128 channels: no difference. The extra dependent launch costs what the shared decode saves.
  Moving the sum / conv into a kernel that runs anyway (the next visit's input mix) was priced in
  E22: it costs more there than the launch it removes.

**E20: kernel A2 for the full-attention visits (`INKLING_FULLPROJ_A2=3`, live; small).** `fullproj.py`
derives its kernel A from preproj's by text; the same for A2 (`_A2_SOURCE`: each segment's own
norm weight, FP32 copies made in `prepare`), 4 layers, 8 visits per block.
- In-model (`decode_bench.py --rows N --text`, 2 rounds): 4 rows 13.23 -> 13.18, 3 rows 11.72 ->
  11.69, 2 rows 10.39 -> 10.395. `test_depthgate.py --time` (2 rounds each) with it at every width:
  kept-3 13.23 -> 13.185, narrowed to 3 rows 11.82 -> 11.79, narrowed to 2 rows 10.465 -> 10.505.
  So it is used from 3 rows up: kept-3 13.225 -> 13.165, narrowed to 3 11.82 -> 11.795, 2-row blocks
  untouched. The full-attention layers (5 / 11 / 17 / 23) come after the gate's visit, so a
  narrowed block and a plain one of the same width still take the same kernel: 208 / 208
  bit-identical.
- About -0.027 ms per cycle over the depth mix (-0.2%): below what a chat A/B resolves, so none
  was run. `check_logits.py` vs stock: KL 1.38e-3, top-1 98.8% (E18: 1.40e-3 / 99.2%).
  `test_fullproj.py`'s logits bound (mean KL < 5e-3 over 96 rows vs the stock `_pre`) reads 5.8e-3
  with it (one row at 0.44; 2.1e-3 without): per call the outputs differ by the same single BF16
  ulps as before, and that bound was always loose (see the comment in the test).
- Production after restart (4 runs): 172.0 tok/s (code 202.5, prose 167.2, explain 170.2, longctx
  148.0), inside production's swing of E19's 171.4.

- **Affine layers on the lean K1 kernels too (live, default with K1N / K1G; `INKLING_MOE_K1_AFFINE=0`
  for the old path).** Layers 20-23 have affine 4-bit experts (one visit each, 4 of 48), which need
  no scale table at all but ran K1 with its table fill and barrier. K1N and K1G take a `MODE`:
  for affine, K1's `dot8_int4` statements and group scale / bias, and in K1G the codes packed as
  `1024 + q` FP16 pairs. Bit-identical (`test_k1n.py`, layers 20 and 23, real and fully shared
  routing). In-model, 3 rounds: 4 rows 13.203 -> 13.180, 3 rows 11.713 -> 11.697, 2 rows 10.42 ->
  10.43 (noise). About -0.02 ms per block, as estimated.

**E21: gate thresholds refit for the cheaper 4th row (dead end; (2.8, 1.7) stays).**
- **Costs measured directly**: side server with the gate forced (`INKLING_GATE_FORCE=1|2|3`, E20
  settings, 2 rounds x 2 runs; `~/src/inkling-research/ab-gate-costs`), ms per cycle keeping 1 / 2 / 3
  drafts: code 11.04 / 12.09 / 13.52, prose 10.91 / 11.95 / 13.38, explain 10.87 / 11.96 / 13.36,
  longctx 11.65 / 13.02 / 14.41. So the third draft costs r4 = 1.45-1.49 ms per cycle (the fit had
  1.97) and narrowing to one draft saves s1 = 1.04-1.09 (longctx 1.37; the fit had 1.12).
  `tools/gate_fit.py` now takes s1 per prompt.
- **Refit** (`cap-depth3-big`, 5-fold by request): sum rule (3.06, 2.36), +3.91% held out against
  +3.78% for the live (2.8, 1.7) under the same costs: **+0.16% modeled** (prose +0.7, the others
  <= +0.2, edit -0.1); kept-3 share 27 -> 36%. Neighbours (3.06, 2.08), (2.8, 2.2), (3.3, 2.6) are
  within 0.1% of it: the optimum is flat.
- **Side-server A/B**, (3.06, 2.36) against live, 4 rounds x 2 runs
  (`~/src/inkling-research/ab-gate-retune`): ms/cycle **+1.87% ±0.33** (model +1.6), tokens/cycle
  +1.12% ±1.01 (model +1.6 to +2.4; code +1.8, prose +1.5, explain +1.6, longctx -0.4), tok/s
  **-0.73% ±0.74** (code -0.7, prose 0.0, explain +0.1, longctx -2.4). Kept-3 share 23 -> 34% of
  gated cycles. The two components move as modeled and cancel; the net is zero within noise and
  leans negative. Not shipped.
- The cheaper row raised what the gate earns at the thresholds it already had (modeled +2.7% ->
  +3.8% over fixed depth 2), not where the thresholds should sit: the extra cycles a looser rule
  admits are the ones whose third draft is accepted least.

**E22: the K2 sum / conv inside the next visit's input mix (priced, not built: it cannot win).**
The idea from E19: K2F leaves the slot sum, short conv and residual to a separate kernel (KS); if
the next visit's attention-input mix (`attnres.attn_res_rms`, which reads the block output anyway)
did that work, the launch would go. Building it means crossing layer and compile boundaries (the
mix belongs to the next layer; the block output and the conv window still have to come out as
arrays for the residual path, the cache and the last layer), so both sides were priced first, with
values unchanged, in the real block (E20 settings):
- **What the launch costs**: `chaincost.py` target `ks`: 5.6 us per call at 3 rows, 5.8 at 4, i.e.
  0.25 ms per block (more than a bare dependent launch: it also has a barrier and the 8 slot loads
  per row and channel).
- **What the mix would pay** (`INKLING_ATTNRES_PROBE=1`: per channel 4 rows x 8 slot loads with
  coefficients, 4 taps, residual, and the two extra stores, in front of the mix's own work):
  11.81 -> 12.115 ms at 3 rows, 13.20 -> 13.50 at 4: **+0.30 ms per block**, 6.3 us per visit. The mix
  is one 768-thread threadgroup per row on the latency chain, and each row's threadgroup has to
  rebuild the three rows before it for the conv window; KS spreads the same loads over 72
  threadgroups.
- So the fold is +0.05 ms worse than keeping KS, before any of the plumbing. And the dot kernel
  itself is no faster than K2E (`k2f` 32.1 us warm / 39.6 cold at 3 rows, `k2e` 32.8 / 38.4;
  42.0 vs ~43 at 4 rows): even a free tail would leave K2F + fold within 0.03 ms of K2E at 3 rows
  and ~0.1 ms ahead at 4. K2E stays.

**E23: closing measurements for the wave-beta brief (2026-11-28; nothing shipped).**
- **Per-kernel costs at the E20 settings** (`tools/chain_live.sh`, 3 rounds;
  `research/results/chaincost-e22.txt`), us per call warm | cold, 3 rows -> 4 rows: K1G 44.7 | 56.4
  -> 56.9 | 65.2; K2E 27.9 | 36.3 -> 41.9 | 51.3; kernel A2 25.9 | 35.3 -> 31.2 | 33.8; attention
  (`sdpa_decode`) 18.5 -> 24.8; PR 13.8 -> 16.1; P1 11.0 -> 14.1; input mix 7.2 -> 8.8; loop
  controllers up 6.6 -> 9.5, down 5.7 -> 5.3; full-attention A2 17.4 | 31.9 -> 18.5 | 37.5, B 18.4 ->
  11.3; LM head 464 -> 489; a dependent tiny kernel 2.0 / 1.8. Calls x cold cost sum to 9.5 of the
  11.9 ms 3-row block and 11.3 of 13.5 at 4 rows; the rest (gate + output projection, attention
  epilogue, layer 0 and final norm, appends, the sync) is not hooked. K2E is now the largest
  part of the 4th row (+15 us per call), then K1G (+9 to +12) and attention (+6.3).
- **Synced against host-free blocks** (`chaincost.py` base lines, 2 rounds): live settings,
  3 rows 11.62 ms synced / 11.47 pipelined, 4 rows 13.07 / 12.72; without the early submits
  (`INKLING_OVERLAP_EARLY=`) 11.94 / **9.96** and 13.42 / **11.36**. With the next block built
  while this one runs and no extra submits, a block is 1.7 ms shorter than the synced one: that
  much of a synced block is the GPU waiting for the host. Early submits recover 0.3 ms of it in
  the synced case and cost 1.5 ms in the pipelined one. In the server the drafter's GPU work
  covers part of the wait (E10), not re-measured since the cycle went from 13.2 to 11.9 ms. The
  host side is the first thing to measure next (wave-beta brief, question E).
- **Tools brought in**: `tools/live_env.sh`, `tools/inmodel_ab.sh` (rows 2-4, live settings),
  `tools/chain_live.sh`, `tools/ab_analyze.py`; `tools/ab_host.sh` arms now start from the
  production settings; `tools/gate_fit.py` defaults to E21's costs; `chaincost.py` targets for the
  live kernels. `research/`: the wave-alpha reports and outcomes, A/B tables, data manifest and
  the wave-beta brief.

**E24: research wave beta (2026-11-29; nothing shipped yet).** Four reports against `ab68831`,
copied with their patches, tools and result summaries to `research/wave-beta/`; the synthesis
and plan are `research/wave-beta/SYNTHESIS.md`. Measured and ready, all behind switches that are
off: Neon's verify stack (gate + o_proj as one wide kernel, BF16 router reads, post-gate 16-lane
K2E at 4 rows, Python host diet; ms/cycle -0.28 and -0.30 in two independent A/Bs), Fable's
two-stage verify LM head (-0.14 to -0.17 ms in five A/Bs; not exact: the top-p line can move by
one tie group in 0.02% of rows, no outcome differed in 98k same-seed cycles), both together
-0.446 ±0.021 ms (-3.7%, +3.4% ±0.75 tok/s; Astra), and Carbon's layer-0 fusion (-0.05 to
-0.075 ms per block). Three agents independently found a legal, better gate input (the drafter's
probability of tokens already drawn): +0.3 to +0.5% modeled on the old capture.

Corrections to earlier entries:
- **E23's host conclusion was wrong.** The pipelined block in `chaincost.py` is not "the block
  with the host out of the way": consecutive blocks run on the GPU at the same time there
  (15.0 ms of command buffers per 9.97 ms of busy GPU; Fable 2.5), so the 1.7 ms difference is
  not GPU time waiting for the host. Two blocks in flight also hit MLX's 10-buffer cap, which is
  why early submits looked costly in that mode (Carbon 2.2). In the server, untraced A/Bs that
  add or remove host work (Fable 2.3-2.4) say the host is exactly sufficient up to about visit 8
  and ahead after visit 12; removing head-of-cycle work recovered nothing. Traced GPU idle (5-7%)
  is produced by the trace, which slows the host by ~30%. Open: Neon's host diet alone (Synthesis
  section 3).
- **The LM head is bandwidth-bound, not compute-bound** (E18 said "the stock LM head too"): a row
  adds 25 us to 464, and a column-major head measured +0.01 to +0.03 ms (Carbon). Fewer bytes are
  the only lever (the two-stage head).
- **`chaincost.py`'s `epi2` counts 0 calls** because the first block after a 1,024-token prefill
  takes the window-resize fallback during call counting (Carbon); the attention epilogue is
  0.18 to 0.47 ms per block, unhooked in E23's table. Gate + o_proj is 0.82 ms per 3-row block,
  1.03 at 4 (Carbon; 9.3 us warm per call, Fable), the largest item E23 did not hook.
- `tools/ab_analyze.py`'s gate shares come from each server's last 2,000-cycle log line, so they
  misweight rounds (Fable); `INKLING_PROBE_DELAY_US` and `tools/gpu_gaps.py` see only about a
  quarter of cycles with the gate on (Fable, Astra).

**E25: wave-beta Phase 1, the verify stack, the two-stage head and layer 0 (live).** Applied from
`research/wave-beta/patches/`: `verify-stack-combined.patch` (Neon's stack + Fable's head),
`carbon-wave-beta.patch` (three-way; its layer-0 path moved ahead of the host diet's fast path in
`preproj.attn_inputs`, which read `self.attn_input` first and layer 0 has none) and
`chaincost-alt-ctx.patch`. New switches, all live: `INKLING_POSTMIX_OPROJ=1` (gate + o_proj as one
1024-thread kernel, 2,304 simdgroups), `INKLING_POSTMIX_PR_BF16=1` (router weights read as BF16;
all 24 layers' FP32 weights are exactly BF16), `INKLING_MOE_K2E_HALF=4` (16-lane K2E rows on 4-row
blocks after visit 2), `INKLING_HOST_DIET=1` (cached per-layer tuples and refs in the graph build,
fast rollback), `INKLING_LAYER0_FUSE=1` (layer 0 on kernel A2 + attnfuse), `INKLING_HEAD2=4096`
(two-stage verify LM head; owner's decision, 29 November). Not live: `INKLING_GATE_SCORE=lpq`
(Carbon's gate input, Phase 2).
- Tests (`research/wave-beta` patches applied, all switches on): host diet on vs off with layer 0
  fused, 90 rows bit-identical (`test_env.py`); narrowed = plain 208 / 208 (`test_depthgate.py`);
  `test_head2.py 60` (every rescored value is the live head's; the certificate flags every row
  with a kept token off its exact logit at 256 / 1,024 tokens, none occur at 4,096) and
  `test_head2_guard.py`; `test_k2c.py`, `test_attnfuse.py`, `test_overlap.py`,
  `test_depthgate_unit.py` (both scores) bit-identical; `check_logits.py` vs stock KL 1.31e-3,
  top-1 98.8% (live 1.40e-3 / 99.2%; stock batched-vs-step 1.31e-3). `test_k1n.py`'s K2F check now
  pins its reference to the 32-lane K2E (the 16-lane rows differ in rare bf16 flips).
- Blocks (`tools/inmodel_ab.sh`, 2 rounds): 3 rows 11.70 -> 11.43 (stack) -> 11.34 (+ layer 0); 4 rows
  13.21 -> 12.80 -> 12.74. `test_depthgate.py --time`: kept-3 12.59, narrowed to 3 11.29, to 2 10.00
  ms (E20: 13.22 / 11.79 / 10.52).
- **Chat A/B** (6 rounds x 2 runs, arm order rotated; `~/src/inkling-research/ab-phase1`,
  `research/results/ab-phase1.txt`): ms/cycle **-0.474 ±0.007** (mix-adjusted, `tools/ab_adjust.py`;
  -4.0%), every prompt -3.4 to -4.5%; tok/s **+3.26% ±0.75** (code +1.6, prose +2.8, explain +4.0,
  longctx +4.6); tokens/cycle -0.9% ±0.9; gate mix unchanged (34 / 44 / 22%). The head redrew 3
  cycles in 51 requests (acceptance overflows, which the exact head has at the same rate).
- **The host question is closed.** A third arm without the host diet: +0.014 ±0.007 ms against the
  full stack, far under the 0.12 ms bar set before a native cycle path would be worth building.
  Fable's untraced A/Bs were right: the GPU paces the cycle. The diet stays (bit-identical,
  marginally positive).
- **Edit task** (4,096 tokens): first A/B (4 rounds x 2 runs, `ab-phase1-edit`) ms/cycle -0.499
  ±0.024 adjusted but tok/s -2.2% ±3.0, all of it fewer copy cycles in the new arm's texts (95 vs
  128 per request; Astra's run had leaned the same way). A larger repeat (4 rounds x 3 runs,
  `ab-phase1-edit2`): ms/cycle **-0.489 ±0.012** (-3.6%), tok/s **+3.1% ±2.0**, tokens/cycle -0.6%
  ±3.0, copy cycles 85 vs 92 per request: text luck, no regression. No patch touches the copy path.
- Production after restart (4 runs): **176.4 tok/s** (code 202.3, prose 178.7, explain 170.4,
  longctx 154.3); E20 was 172.0 / 173.5. Log: preproj and attnfuse on 20 layers (layer 0
  included), the two-stage head active, per-request lines with 0 redraws.
- Not done from the plan: the stale next-block draft after an acceptance-kernel overflow (Fable)
  is fixed only for the head's own cycles (`head2.py` redrafts); other overflows are about 2 in
  100,000 cycles and leave the output exact, so `accept.py` is unchanged.
- Tools: `tools/ab_adjust.py` (cycle-shape-adjusted A/B analysis); `depthgate.py` logs an
  `inkling-kernels gatemix` line per request, which it and `tools/ab_analyze.py` read;
  `tools/ab_host.sh ROTATE=1`; `chaincost.py` counts calls on the second block after the prefill
  (the first resizes the windows: `epi2` read 0 calls in E23).

**E26: wave-beta Phase 2, the gate reads the drafter's surprise at earlier draws (live).**
`INKLING_GATE_SCORE=lpq INKLING_GATE_HMAX=2.78 INKLING_GATE_H3MAX=2.23` (Carbon's rule, from
`carbon-wave-beta.patch`, applied in E25): keep d2 iff u0 + H1 <= 2.78, d3 iff also
u0 + u1 + H2 <= 2.23, with u_i = (H_i - log q_i(d_i)) / 2. A decision for draft j reads q_i(d_i)
only for i < j - 1, never the probability of the draft it decides, so the output distribution
stays exact (`tools/check_prefix_gate.py`, Neon's exhaustive check: 1e-16 for token-wise and block
verification, dense and sparse q; peeking at the decided draft fails at 8e-2).
- **Costs re-measured on the E25 stack** (gate forced to 1 / 2 / 3 drafts, 3 rounds x 2 runs,
  `ab-gate-costs2`): ms per cycle code 10.53 / 11.63 / 12.83, prose 10.40 / 11.48 / 12.81, explain
  10.40 / 11.44 / 12.71, longctx 11.17 / 12.45 / 13.83. A third draft costs r4 = 1.25-1.44 ms (E21:
  1.45-1.49), narrowing to one saves s1 = 1.04-1.28. Forced depth 3 now beats forced depth 2 on code
  (201.0 vs 198.0 tok/s). `data/gate-costs-e25.json`, the costs for `tools/gate_fit.py`.
- **Fresh capture** with the shortlist and the E25 kernels, head off (`cap-depth3-e25b`: 30,761
  cycles, 60 requests). `replaycap.py` could not see the drafter's rows with the shortlist on
  (draftshort maps the candidate ids to vocabulary ids through a new array; the first attempt,
  `cap-depth3-e25`, recorded nothing); `draftshort.MAP_HOOK` now hands the capture the mapping.
- **Fit**, 5 folds held out by request (`research/results/gate-fit-e26.txt`): live sum rule
  +4.06% over fixed depth 2, sum refit +4.12%, **lpq +4.37%** (prose +1.5 vs +0.9), a linear rule
  fitted by ridge regression on (H0, H1, NL0 | H2, NL1) +4.30% (`INKLING_GATE_SCORE=lin`, built,
  not used: a regression fit is not the throughput objective). Predicted against live on chat:
  tokens/cycle +1.5%, ms/cycle +1.1%, kept-3 share 27 -> 36%.
- **A/B** (6 rounds x 2 runs, rotated, `ab-gate-lpq`): tokens/cycle **+1.95% ±0.83**, ms/cycle
  **+0.99% ±0.25**, tok/s **+0.95% ±0.66** (code +1.9, prose +0.2, explain +1.9, longctx -0.2);
  kept-3 22 -> 29%; mix-adjusted ms/cycle +0.007 ±0.012 (the score costs nothing). Both halves as
  predicted.
- Production after restart (4 runs): **179.8 tok/s** (code 201.8, prose 177.9, explain 179.9,
  longctx 159.6); E25 was 176.4.
- `tools/gate_fit.py` gains the `lpq` and `lin` families and `--check "fam:a,b;..."`.

**E27: wave-beta Phase 4, the remaining kernel candidates, priced (nothing shipped).** Each was
priced in the chain before building (`chaincost.py`, E26 settings; `research/results/chaincost-e27.txt`).
- **Gate + o_proj after Neon's kernel** (new target `oproj`): 8.8 us per call at 3 rows, 6.4 at 4,
  i.e. 0.42 / 0.31 ms per block (Carbon measured 0.82 / 1.03 before it). Under the 0.5 ms bar:
  Carbon's split-K version is not built.
- **The full-attention mask at 11k** (targets `vfull` = mask build + attention, `sdpaf`, and
  `CHAIN_ALT=nomask`, the same attention call without its mask): 3 rows 82.1 us per call, of which
  the attention is 54.1 with the mask and 41.3 without it, so ~28 us is building the mask and ~13
  reading it; 4 rows 96.2 / 64.7 / 49.2. A mask-free path would save 0.32 ms per 11k block at 3
  rows and 0.38 at 4 (+~3% on long context, +~0.7% on the chat mean); at 1k the whole call is
  ~12 us. (E29: in the real block this saving does not exist; those were warm-cache figures.)
  oMLX's `sdpa_decode` ships only as a metallib (its C++ host code honors mask strides,
  its Metal source is not in the package), so the mask cannot be taken out of that kernel here.
  Prototype `vfa.py` (`INKLING_VATTN_FA=1`, off; hooked in `vattn.verify_attention_sdpa`): a 2-pass
  kernel pair computing the bias per key from the compact `rel` and reading q and sinks in place,
  numerically equal to the masked path (max |diff| <= 5e-4 on random inputs, 1k and 11k, 2-4 rows).
  Too slow: one query per simdgroup re-read each key 18-24 times per threadgroup; with each
  simdgroup on 1-2 heads x all rows, in the chain it is **177 us per call vs 73** (block +0.71 ms).
  Matching oMLX's tuned kernel is a project of its own; asking oMLX for an optional compact
  relative-bias input to `sdpa_decode` (far keys unmasked) would be the cheaper route.
- **Pre-decoded expert scales**: K1G with its scale load + decode done twice, values unchanged
  (`INKLING_MOE_K1G_PROBE=1`): +0.04 to +0.13 ms per block (mean ~0.08) at 3 and 4 rows. Pre-decoding
  would remove only the decode, not the load, and Astra's co-located layout lost: not built.

**E28: oMLX's decode attention ported with a compact relative bias (bit-identical; not enabled).**
E27 left the 11k mask (0.32-0.38 ms per long block) inside oMLX's compiled `sdpa_decode`. The
kernel's source is not in the installed package, but oMLX v0.8.3's repository has it
(`omlx/custom_kernels/attention/csrc/sdpa_decode_kernels.h`; copied with its licence and commit to
`~/src/inkling-research/omlx-0.8.3-attention-src/`, host code byte-identical to the installed one).
`vfa.py` (`INKLING_VATTN_FA=1`, replacing E27's slow prototype) is `omlx_sdpa_decode_2pass_1 / _2`
as an `mx.fast.metal_kernel` pair with the float-mask read replaced by the same bf16 value from the
compact `rel` tensor (0 past the relative window, the key skipped past the row's position), q and
the sinks read in place, and oMLX's block count for this GPU.
- **Bit-identical**: max |diff| 0 against the masked path on random inputs (1k and 11k keys, 2-4
  rows); verify logits through the model 90 / 90 rows identical at 1k and at 11k context
  (`test_env.py "INKLING_VATTN_FA=0" "INKLING_VATTN_FA=1" 11000 30`).
- **Speed, in the chain** (`vfull` = the whole full-attention call, us per call): at 11k, 3 rows
  72.9 -> 69.1, 4 rows 99.0 -> 98.3; at 1k 38.4 -> 37.8. About 0.03 ms per 11k block: not enabled.
  - Getting there: the first port put the bias load inside a conditional the score waited on (99
    us); loading the tile's values up front from a clamped address (77.8) and skipping the bias
    for tiles wholly past the window (69.1) recovered most of it.
  - The ceiling is the compiler, not the mask: with no bias at all the port runs 57.3 us against
    oMLX's own kernel without its mask at 41.3. The same code compiled by `mx.fast.metal_kernel`
    is ~16 us per call slower than oMLX's metallib (oMLX declares
    `max_total_threads_per_threadgroup(1024)` on the kernel, which a metal_kernel cannot, and
    builds with its own flags).
- The full ~0.3 ms per 11k block needs the modified kernel compiled as oMLX compiles it: a small
  native extension (MLX's `mlx.extension` helper with nanobind, a metallib, linked against the
  production venv's libmlx). Nanobind is not installed in the production venv; building in a
  separate venv against the same MLX avoids touching it.

**E29: the native build of E28's kernel, and why the 11k mask saving was never there.** The
modified kernels built as oMLX builds its own: `native/vfa` (kernels generated from oMLX's
`sdpa_decode_kernels.h` with only the mask read replaced, `max_total_threads_per_threadgroup(1024)`
kept; a primitive mirroring oMLX's 2-pass dispatch; nanobind binding), compiled by
`tools/build_native.sh` with MLX's own CMake helpers in a separate venv (nanobind 3.1.0, MLX
0.32.4's ABI, on production's Python 3.12.16) and linked against the production venv's libmlx
(rpath to it; nothing installed into the production venv). Output in `native/lib/` (gitignored).
`vfa.py` uses it when `INKLING_VATTN_FA=1` (`INKLING_VFA_IMPL=metal` for the metal_kernel pair).
- Bit-identical: random inputs max |diff| 0; verify logits 90 / 90 identical at 1k and 11k.
- **No gain in the real block.** Whole 3-row blocks at 11k context (`decode_bench.py --ctx 11000`,
  2 rounds): 11.88 / 11.89 ms masked vs 11.86 / 11.92 native; 4 rows 13.26 / 13.27 vs 13.26 / 13.27.
  `chaincost.py` at 11k: `vfull` 79.3 vs 79.8 us per call (3 rows), 104.7 vs 111.7 (4 rows).
- A chained microbenchmark of the same call says otherwise (11k, 3 rows: masked path 212.6 us,
  sdpa_decode without its mask 152.7, native 142.6): there the 45 MB of keys and values of one
  layer stay in the cache, so the mask's 3-4 MB of writes and reads are a large part of the call.
  In the block, the 8 full-attention visits read 8 different layers' caches cold and the call is
  bound by those reads; the mask is ~8 MB of 360 MB.
- **Correction to E27**: its 0.32-0.38 ms per 11k block came from `dup` / `alt` variants, which
  run the extra call on keys and values the first call has just read (warm). For calls bound by
  cache reads that differ by layer, price with whole-block time at the target context, not with
  in-chain duplicates. Carbon's estimate (from microbenchmarks) has the same flaw. Not enabled;
  `native/vfa` and the build script stay as the working recipe for building an MLX extension
  against production (the ABI pin and rpath are the parts that matter).

**E30: concurrent requests decoded garbage (fixed 2026-11-29).** Found while building the
distillation prompt set: with 4 concurrent requests on a side server at production settings, 3 of 4
replies were `!!!!...`. The server batches concurrent requests (scheduler `max_concurrent_requests`
8), and `preproj._pre_fused` (the fused input stage of the 20 sliding layers) never checked the
batch size: its kernels compute one sequence, so every sequence after the first in a batch read
uninitialized projections. `fullproj`, `attnfuse`, `postmix`, `vattn` and `mixa` already fell back for
batch > 1; `loopmix`, `attnres` and the expert kernels work on batch x rows and were fine.
- Present since preproj went live (early rounds), so production garbled every request that
  overlapped another (a LibreChat title request alongside a reply, two chats at once).
- Fix: `_pre_fused` falls back to the stock path when `h.shape[0] != 1`. Batch 1 is unchanged.
- Stock oMLX (no hook) and the fixed stack: 0 of 4, 6 and 8 concurrent replies wrong on the side
  server; production after restart, 6 concurrent: all correct. (A first reading of "stock 1 of 4"
  was a false alarm of the check itself: "391" for 17 x 23 has few distinct characters.)
- `test_batch.py`: 4 sequences batched vs each alone, prefill + 8 decode steps; with the fix 36 / 36
  top-1 agree (worst KL 1.1e-2, the stock batched path vs the kernels), without it 12 / 36. Every
  new kernel entry point must fall back on batch > 1 or handle it, and this test must pass.

**E31: research jobs leaked GPU resources and hung the Mac (fixed 2026-11-29).** Four
`gen_capture.py` workers (distillation data, alongside production) ran from 14:23. From 17:04 the
kernel flagged three of them with "may be leaking IOGPUResource (count=400000)". At 17:45
WindowServer hung inside the GPU driver (`IOGPUFamily` / `AGXG17X`), the watchdog killed it, it could
not render on restart, and the owner had to reboot (the workers died at 17:45:58; 2,154 of 2,305
sequences were on disk, none half-written).
- Cause, part 1 (the burst): `gen_capture.py` prefilled prompts in 2048-token chunks through
  `bg._call_backbone_captured`, oMLX's verify entry point. For this model it runs every row of a
  multi-row input with one-row decode arithmetic (the stock path's 300-row prefill taps equal
  one-token decode exactly), right for 3-4 verify rows but on a 2048-row chunk a graph of per-row ops:
  the system-wide AGX resource count rose ~75,000 per second, past 228,000 within 2 s of one
  5.5k-token prompt (stock model or kernel stack alike; the plain model call: +6,000). Production never
  does this: its scheduler prefills with `model(..., capture_layer_ids=...)` and uses the verify entry
  point only for decode and verify rows.
- Cause, part 2 (never released): the scripts never emptied MLX's buffer pool. oMLX keeps the cache
  limit at total memory on purpose (`omlx/cli.py`, issue #300: releasing a buffer on free can release
  one the GPU still uses, a kernel panic on M4) and clears the pool only at safe points after
  `mx.synchronize()`; a script that loads the model directly inherits the high limit but not the
  clearing. Context-sized decode buffers add ~17 resources per token on top (+24,000 over three
  short sequences without clearing).
- Fix: `gen_capture.prefill_captured` prefills the way the scheduler does (peak on the same
  5.5k-token prompt: 16,800, back to 7,300 after the sequence). `research/distill/gpuguard.py`:
  `settle()` = `mx.synchronize(); mx.clear_cache()` between sequences (`gen_capture.py`,
  `eval_accept.py`) and every 10 steps (`train.py`); `check()` reads `ioclasscount AGXResource` and
  stops the job above `INKLING_GPU_GUARD` (default 150,000; a quiet system with production loaded
  sits near 5,000) after settling and re-reading 3 times (the count is system-wide). A first resume
  with only the settle fix was stopped by the guard at 18:39 (398,913 during another worker's first
  long prefill), which is how part 1 was found.
- Data: the prompt taps of the 2,191 sequences generated through the verify path carry decode
  arithmetic; the scheduler-style prefill differs from it by a median 5-7% relative on taps 1-3,
  the same size as the kernel stack vs stock decode (4-7%), so they are kept. New sequences match
  production's own drafter context (prompt through prefill, completion through decode).
- Rule: any script that loads the model and runs for more than a few minutes calls `settle()`
  between units of work and `check()` periodically, and prefills with the plain model call. Generation
  now runs 2 workers, not 4, beside production. Short benchmarks (`decode_bench.py`,
  `chaincost.py`) exit long before this matters.
- `mediaanalysisd` also logged failed GPU command preparations from ~17:01, most likely a symptom of
  the same exhaustion.

**E32: distilling the DSpark drafter, round 1 (2026-11-29; `research/distill/PLAN.md`).** 2,305 prompts
the target wrote over a seed grid (6 categories, 17 languages, ~8% long context from oMLX's corpora,
15% of seeds held out), completions sampled at temperature 1 / top-p 0.95 with the production
kernels (~1.7M completion tokens, taps and top-64 log-probabilities per token). Offline measure:
production quantization, shortlist, top-32 / top-p, teacher-forced acceptance, tokens per cycle at
depth 3 on 385 held-out sequences.
- Intuit drafter (production): 2.414. Forward-KL fine-tune, 12k steps: 2.402 (KL -19%, acceptance
  flat to worse: KL pays for covering the teacher's tail). Total-variation loss (1 - sum min(p, q),
  `train.py --loss tv`), lr 1e-5, 12k steps: **2.447 (+1.4%)**, every category up (prose +0.057,
  explain +0.048, long context +0.061). Higher rates are worse (3e-5, 1e-4).
- Live (side server, 6 rounds chat, 4 rounds edit): with production's gate, chat -0.55% +-0.67
  (tokens per cycle +1.66%, ms per cycle +2.21%: the gate keeps 3 drafts in 41% of cycles instead of
  30%), edit +4.1%; with thresholds refit on a depth-3 capture of the new drafter (lpq 2.716 / 1.571),
  chat -0.42% +-0.62, edit +5.0% +-2.5. Not shipped: a confidence gain the gate spends on rows.
- Tools: `research/distill/` (`make_prompts.py`, `finalize_prompts.py`, `gen_capture.py`,
  `dspark_train.py`, `train.py`, `eval_accept.py`, `gpuguard.py`, `run_round1.sh`), results in
  `research/distill/results/`, checkpoints in `~/src/inkling-research/distill/train-r*/`.

**E33: distilling the DSpark drafter, round 2 (2026-11-30; `research/distill/PLAN.md`). Not shipped; the
line stops.** Second generation pass (seed 11, 3 guarded workers, peak 46k GPU resources), TV loss
through the production quantization (`--qat`; probes showed it and position weights within noise),
3,840 sequences, 24,000 steps: offline **2.460 tokens per cycle (+1.9%)**, every category up (code +1.4%,
prose +3.6%, explain +3.2%). Gate refit on a 30k-cycle capture that includes the code suite: lpq
2.629 / 1.869. Live A/B against production: code suite (8 prompts, 8 rounds) -0.64% +-0.67, chat
-0.80% +-0.67, edit +2.6% +-2.8. Live tokens per cycle rose only +0.3-0.6% (offline +1.9%) while ms per
cycle rose +1.0-1.4% (more cycles kept at depth 3). Lesson: teacher-forced acceptance gains of a
couple of percent do not survive the live gate; a drafter change needs a much larger offline gain or
a cheaper depth-3 row to pay. Tools: `run_round2.sh`, `run_ab_r4.sh`, `tools/replay_drive.py --prompts
codesuite` (code-suite requests recorded as code for the gate fit).

**E34: what the third draft's row costs on the E25 stack, and what cutting it would buy (2026-11-30;
measurements, nothing built).**
- **Worth**: `gate_fit.py` with r4 lowered by 0.2 / 0.4 / 0.6 ms: production drafter (`cap-depth3-e25b`)
  +4.40 -> +5.16 / +5.96 / +6.93% over fixed depth 2 (refit), round-2 drafter (`cap-depth3-r4`) +4.38 ->
  +5.19 / +6.09 / +7.09%. About **+0.4% per 0.1 ms**, for either drafter, most of it already at the live
  thresholds; the distilled drafter gains only ~0.1% more per 0.1 ms than production's.
- **Where the row goes** (`chain_live.sh`, 1k context, 3 -> 4 rows; new `chaincost.py` target `k2eh`, the
  16-lane K2E that 4-row blocks use after visit 2; `research/results/chaincost-e34.txt`): base 11.24-11.38
  -> 12.60-12.93 ms. K1G 43.5 -> 56.2 us per call warm, 55.0 -> 70.8 cold (**+0.6-0.76 ms per block**, the
  largest piece); K2E 37.0 cold -> k2eh 44.5 (+0.35 cold, +0.15 warm); gate + o_proj +0.1-0.23; kernel A2
  +0.1; attention epilogue +0.1; full-attention `sdpa_decode` +0.1; router, loop controllers, mixes and
  the LM head flat. The expert part tracks E18's 0.126 ms per distinct expert per block (~4 new experts
  per visit for the 4th row): it is the cost of the new experts' decode and bytes, which an exact verify
  has to pay, and E14-E27 already took the per-row compute around it from 2.06 to ~1.3 ms.
- **A second, later cut** (idea): the gate decides at visit 2 from the drafter alone. Whether d1 and d2
  survive is prefix information for d3, so a cut of row 3 after visit k that reads the target's rows 0-2
  keeps verification exact (it must not read p at row 2 evaluated at d3). Bound with the capture's
  final values standing in for a mid-forward predictor (`tools/lategate_bound.py`,
  `research/results/lategate-bound-e34.txt`): knowing P2 exactly at visit 8 / 16 / 24 is worth +0.78 /
  +0.59 / +0.43%, +1.00 / +0.72 / +0.51% with the early thresholds refit around it (kept-3 at visit 2
  41-54%); the illegal P3 oracle +1.25% at visit 8. A real predictor at visit k sees only partial
  hidden states (needs a capture of mid-verify rows to measure), and the cut has to happen on the GPU
  (a host read mid-verify drains the queue, ~0.3 ms, E10): every 4-row kernel would read a live-row
  count, and oMLX's compiled `sdpa_decode` cannot. Not started.

**E35: the mid-verify cut of the 4th row, measured with real predictors (2026-11-30; dead end).** E34's
bound assumed the cut knew whether d1 and d2 survive. `replaycap.py` now records the verify's rows 0-2
after visits 6, 12, ..., 42 (`INKLING_REPLAY_HID`, `capture_depth3.sh HID=`): the hidden states and a
logit lens through the model's own final attention-residual mix, norm and head, full-vocabulary and
restricted to the draft's 32 candidates. Capture `~/src/inkling-research/cap-hid` (30,513 depth-3
cycles, 69 requests incl. the code suite; 2.8 GB). `tools/lategate_probe.py`: out-of-fold ridge
predictors of the 4th row's value P3 from the drafter's gate inputs, plus the lens (only what does
not read d3), plus a linear probe on the PCA-256 hidden rows; every cut threshold swept
(`research/results/lategate-probe-e35.txt`).
- The full-vocabulary lens is near useless part way through (overlap with q ~0.03-0.19 where the
  final rows give 0.90): the loop passes restart from the prelude and the coda is missing.
- Correlation with P3: drafter alone 0.58; + lens 0.61-0.64; + probe 0.64 (visits 6-12), 0.69-0.72
  (visits 18-42). Gain of the cut over the live gate: **+0.00 to +0.13%** at every visit (best
  +0.13% after visit 18, cutting 9% of kept-3 cycles); loosening the early gate around it adds
  nothing. The perfect-knowledge bound on the same capture is +0.90% at visit 6 and +0.11% at 42.
- So the target's partial state says little beyond the drafter about the drafts' fate until the
  late visits, where a cut saves too little. Not built; the 4th row's cost line ends here (with E34).

**E36: K2E reading an 8-bit copy of w2's codes (2026-11-30; dead end, kept off).** E18's probes put
K2E's FP4 decode at ~12 us of a ~43 us call, and E18 found the expert kernels compute-bound, not
byte-bound; but pre-dequantizing had only been measured on o_proj (wave beta). `INKLING_MOE_K2E_W8=1`
builds per NVFP4 layer an 8-bit copy holding 2 x E2M1 per byte (+0.34 GB per layer, 6.8 GB) and K2E
(both the 32- and 16-lane forms) reads two words per 8 values with `dot8_i8`: same (j, j+4) summation
order, power-of-two scale, so bit-identical to the live kernel (`test_k2e_w8.py`: layers 0, 7, 19 at
1-4 rows equal; affine layers 20-23 stay on the 4-bit kernel). In-model A/B
(`tools/inmodel_ab.sh`, `research/results/k2e-w8-e36.txt`), ms per block, live vs w8: 2 rows 9.99 vs
10.84, 3 rows 11.30 vs 12.41, 4 rows 12.66 vs 13.65. About +25 us per call: doubling w2's bytes adds
~1 GB of cold expert reads per 3-row block (16-20 distinct experts x 1.33 MB more x 40 visits), ~1 ms
at DRAM rate. So "compute, not bytes" holds only at 4-bit; the cold expert reads bind as soon as the
bytes grow. Pre-dequantized or wider expert formats are closed.

Also re-checked this round (both already measured in wave beta, `research/wave-beta/SYNTHESIS.md`
section 5, but missing from HANDOFF's open list): the shorter draft block (8 -> 4 inputs: chat
-0.31% ±0.67, positions 1-2 lose calibration, TV 0.33 / 0.60) and grouped attention at 11k (tied at
3 rows, +0.16 ms at 4).

**E37: the small kernel tweaks left from waves alpha and beta (2026-11-30).** In-model A/B
(`tools/inmodel_ab.sh`, 2-3 rounds per batch; `research/results/loopmix-ups-e37.txt`,
`kernel-tweaks-e37-b2..b5.txt`), ms per verify block against live (11.33-11.37 at 3 rows, 12.66-12.73
at 4, 9.98-10.09 at 2).
- **Loop controller up kernel with its 64-term sums split over 4 threads** (`INKLING_LOOPMIX_UPS=4
  INKLING_LOOPMIX_UPS_MODE=t`: 4 simdgroup bands of 16 terms each, combined through threadgroup memory).
  Over four batches: -0.06 to -0.12 ms at 3 rows (mean ~-0.09), -0.12 to -0.15 at 4, -0.02 to -0.07 at
  2. 8 bands: equal to 4. The shuffle form (S adjacent lanes per channel, interleaved terms): 2 lanes
  +0.28 ms, 4 lanes +0.02. Not bit-identical (sum order): `check_logits` KL 1.46e-3, top-1 99.2% against
  stock, where live reads 1.31e-3 / 98.8% and stock's own prefill-vs-decode noise 1.31e-3
  (`kernel-tweaks-e37-fidelity.txt`). Side-server A/B, 6 rotated rounds x 2 runs per arm
  (`ab-e37-t4.txt`, `ab-e37-t4-code.txt`): chat ms/cycle **-0.75% ±0.32**, tok/s +0.74% ±0.53, tokens
  per cycle -0.03% ±0.67; code suite ms/cycle **-1.01% ±0.24**, tok/s +0.19% ±0.69, tokens per cycle
  -0.8% ±0.89 (noise: same draft and gate code). **Enabled in production 30 Nov** (owner's decision;
  not bit-identical).
- **The loop down kernel's message half** (Neon 8). Bound with a probe that skips it
  (`INKLING_LOOPMIX_DOWN_PROBE=1`, wrong values): -0.28 ms at 3 rows, -0.32 at 4. Built two ways, both
  within one BF16 ulp of live: per visit as its own kernel (`INKLING_LOOPMIX_SPLITM=1`) +0.18 ms, since
  each visit builds its messages just before using them, so the extra kernel sits in the chain; once per
  pass with `loopmsg` (`=2`): the 12 layers x 4 slots computed in one dispatch and carried in the
  messages as 64 extra columns (the compiled layer stages take messages as an input, so a side
  channel fails `mx.compile`), each visit's down kernel reading only x: 0.00 ms at 3-4 rows, +0.08 at
  2. The wider message copies and the pass-entry kernels eat the bound. `loopmsg` alone: -0.02 (E17).
- **Pre-decoded expert scales** (`INKLING_MOE_SCH=1`: FP16 copies of the NVFP4 scale bytes, the same
  half the bit trick builds, for K1G and K2E; bit-identical): +0.45 ms at 3 and 4 rows. As in E36,
  more expert bytes cost more than the decode they save.
- **Producer's last threadgroup doing a tiny consumer's work** (atomic ticket): priced, not built.
  Every small consumer in the chain (P1, attnres, the input mix) runs one threadgroup per row; the
  last producer threadgroup would run all 3-4 rows serially (3-6 us at `probe_cost.py`'s 1-2 us of
  work per row) to save one ~2 us dependent launch.
- **Gate + o_proj at 1024 threads** is live already (`op_fast1024`, E25); HANDOFF's entry was stale.
- **Stale draft after an acceptance overflow** (Fable, E25's leftover): `head2.py`'s settle wrapper
  now records what a redraw committed on stock-head cycles too, so `adopt_predraft` redrafts from it
  (`test_head2_redraft.py`, mocked settle: overflowed cycles record the accepted drafts plus the token
  after them, valid ones nothing). About 2 cycles in 100,000; output was exact before as well.


**E38: the small speed ideas left after wave beta (2026-11-30; all closed).** Four ideas, each
priced before building:
- **Copies longer than 7 tokens, and the copy length in general.** Fresh token histories from the
  side server at production settings (edit x 3 at 4,096 tokens, the code suite and the four chat
  prompts x 2; `~/src/inkling-research/copy-dump-e38/`), verify blocks re-measured on today's stack
  (3 / 4 / 5 / 6 / 8 / 10 / 12 / 16 rows: 11.25 / 12.56 / 15.53 / 17.27 / 20.25 / 24.98 / 29.18 /
  35.63 ms, `research/results/verify-costs-e38.txt`) and `tools/copy_sim2.py` (copy_sim's matcher
  with gated DSpark cycles at today's tokens and ms per cycle, the code suite, drafter skipping).
  Every longer policy loses: 12:9 edit -0.50%, 12:11 -0.89%, 16:11 / 24:11 / 32:11 / 32:15 over
  12:7 -0.04 to -0.35% (the code suite -0.02 to -0.29%). Shorter copies or a later entry lose on
  edit too (12:5 -0.33%, 12:4 -0.60%, enter 16 -0.50%); the verbatim-run length (15 / 11 / 7) is
  within 0.02%. The live rule (12:7, verbatim 15) is the optimum within ~0.3% on every prompt, with
  1 or 0.5 ms of copy-cycle overhead (`research/results/copy-sim-e38.txt`). Copying is worth +1.9%
  on edit and +1.2% on the code suite over DSpark alone in the same model.
- **Skipping the drafter on copy streaks** (Carbon, wave alpha). The host queues the next drafter
  run before it knows the copy's fate, so a skip after a copy cycle is followed by a DSpark cycle
  about as often as by another copy (edit 370 / 406, code suite 173 / 166). At 0.3 ms saved per
  hit and 0.6 ms exposed per miss: edit -0.05%; at 0.7 / 0.6 +0.01%. Copy cycles are 1.5-3.7% of
  cycles, so even a free predictor is worth < 0.1%.
- **Full-attention loop visits' input mix** (the 4 loop visits of layers 11 and 17 run attnres
  with 3 queries and loopmix on 3 inputs). Bound with a timing probe that skips their message mix
  outright (`INKLING_FULLPROJ_PROBE=skipmix`, wrong values; `tools/inmodel_ab.sh`, 3 rounds):
  3 rows 11.28 -> 11.26 ms, 4 rows 12.55 -> 12.54 (`research/results/fullloop-probe-e38.txt`).
  The work overlaps the chain (as E17's loop messages did); a fused version cannot pay.
- **Split-K gate + o_proj** (Carbon, wave beta): the call is 0.42 ms per block (E27), 8.75 us per
  visit against 7.5 us to read its 7.08 MB of 8-bit weights at 947 GB/s, so at most ~0.06 ms is
  left for any kernel; SYNTHESIS's bar was 0.5 ms. Not built.

**E39: the four configurations never measured (2026-11-30).** Data for wave gamma; nothing changed
in production.
- **MTP off** (side server with its own oMLX data folder, `OMLX_BASE` in `tools/side.sh`, where
  `mtp_enabled` is false; `~/.omlx` untouched; chat_bench 4 prompts x 2 runs, 3 interleaved rounds,
  `research/results/mtpoff-e39.txt`): stock oMLX **61.7** tok/s (code 62.2, prose 62.3, explain
  62.3, longctx 60.0), the live kernels **111.1** (114.5 / 114.5 / 114.5 / 101.0; **1.80x**, was
  87.6 before overlap), fastpath (`loopmix,moe,preproj,fastpath`) **100.6**. Fastpath is now 9%
  slower than the live set: its parked +4.5% is gone. With MTP the same stack is at 180 (1.62x
  over MTP off).
- **Concurrent requests** (`tools/concurrency_bench.py`, side server at production settings, MTP on,
  2 rounds; `research/results/concurrency-e39.txt`): aggregate tok/s at 1 / 2 / 4 simultaneous
  requests, live stack **185 / 115 / 178** (per stream 185 / 58 / 45), stock oMLX 85 / 79 / 135
  (per stream 85 / 40 / 34). A second request costs the first two-thirds of its speed: oMLX marks
  Inkling 2 "single-request Lightning MTP only" (`batch_generator._is_mtp_eligible`), so a batch of
  2+ decodes without MTP, and our kernels are batch-1 paths; the surviving request regains MTP when
  the batch shrinks to one. Outputs stay sound (distinct 4-grams >= 0.96 in every request; E30's
  garbage does not recur). The live stack is still 1.3-1.5x stock per stream at 2-4 requests.
- **Inkling 2 Small**: not measured, because none of the stack applies. Small has 48 plain layers
  (no `loop_config`; every kernel install checks it) and an MTP chain head, not a DSpark drafter
  (draftfuse, the shortlist, the gate and the acceptance kernels are DSpark-only). [Wrong, corrected by E76: Small's
  drafter is DSpark too (5 layers at hidden 4,608), and the drafting options install on it.] The one generic
  setting, `MLX_MAX_OPS_PER_BUFFER`, is set server-wide in production already. The weights are no
  longer on disk (341 GB). [Wrong, corrected 4 Dec: all 49 shards, 338 GB, are in the HF cache since 25 Nov; the
  cache keeps the files in a shared `~/.cache/huggingface/hub/blobs/`, so `du` on the model folder shows only links.] Supporting Small is a port (hidden 4,608, non-looped schedule, chain
  drafter), not a measurement.
- **Fidelity outside English, temperature 1.0.** (a) The two-stage head, same-seed shadow on live
  cycles (Fable's `fable_shadow.py` via `SIDE_PYPATH`; 8 languages x 4 runs: zh, ja, ko, es, de, ru,
  ar, hi; `research/fidelity/langs.json`; `research/results/shadow-lang-e39.txt`): 14,583 cycles,
  **no outcome differs** (95% bound 2.5e-4 per cycle; control 0). The top-p line moved in 0.30% of
  rows (English live text: 0.02%), a kept token was off the exact logit in 32 rows / 22 cycles, and
  the certificate failed exactly those 22 cycles (1.5e-3 per cycle), which redraw from the exact
  head. The model reasons in English (reasoning ~1-26% non-ASCII), so about half the tokens are in
  the target language. (b) Teacher-forced on human-written passages per language
  (`check_logits.py --prompt --seq-text`, 400 tokens, live stack incl. the split-sum up kernel;
  `research/results/fidelity-lang-e39*.txt`): KL vs stock zh 9.6e-3 (stock's own prefill-vs-step
  floor on the same text 1.1e-2), ja 5.8e-3 (6.6e-3), ko 5.3e-3 (3.4e-3), es 1.5e-2 (3.5e-3), de
  2.1e-2 (9.9e-3), ru 4.8e-3 (4.2e-3), ar 1.9e-2 (9.5e-3), hi 4.4e-3 (4.3e-3); top-1 95-99%. On an
  English passage written the same way the floor is 7.5e-2 and the stack 3.5e-2: human text puts
  single positions at 2-3 nats in stock's own comparison too, so these figures are far above the
  1.3e-3 measured on the model's greedy output. Without the split-sum kernel es / de / ar read
  1.2e-2 / 2.0e-2 / 1.7e-2: their single-position spikes come from the older kernels, not E37. No
  language-specific problem.
- Tools: `tools/side.sh` `OMLX_BASE` (separate oMLX data folder) and `SIDE_PYPATH` (a measurement
  hook in front of the repo's); `tools/concurrency_bench.py`; `check_logits.py --prompt / --seq-text`.

**E40: why two streams are slow, and queueing as a stopgap (2026-11-30).** oMLX opts Inkling 2 out
of batch MTP on purpose: `patches/inkling2/model.py` sets `_omlx_drafter_single_row = True` ("Rows
that accept different counts would need a ragged conv rollback": every visit keeps short-conv and
sliding-window state that `mtp_partial_rollback` trims for one sequence), so DFlash's
`attach_drafter` leaves `_omlx_mtp_multi_request` false and a batch of 2+ decodes without MTP, on
the stock fallback of our batch-1 kernels. A real fix needs a ragged (per-sequence) rollback of
those caches or a uniform accepted count per batch, batch-aware gate / head / acceptance / copy
paths, and kernels that take batch x rows: research, not a switch.
- Stopgap measured: a side server whose own data folder sets `scheduler.max_concurrent_requests`
  to 1 (`OMLX_BASE`; the CLI flag is `--max-concurrent-requests 1`), so requests queue instead of
  batching (`tools/concurrency_bench.py`, 2 rounds; `research/results/concurrency-queue-e40.txt`).
  Aggregate tok/s at 1 / 2 / 4 requests: **188 / 184 / 185** (batched: 185 / 115 / 178). Finish
  times of two simultaneous 1,024-token replies: queued 4.9-5.8 s and 10.7-11.6 s, batched
  17.6-17.9 s for both; of four: queued 5.1 to 22.6 s, batched 22.7-23.1 s for all. Every request
  finishes no later queued. The cost is head-of-line waiting: a short request (a LibreChat title)
  behind a long reply waits for all of it. The setting is server-wide (every model oMLX serves).

**E41: several copies of the model behind a load balancer (2026-11-30).** Two or three side servers
(127.0.0.1:8011-8013, each with its own oMLX data folder, `SIDE_PORT` in `tools/side.sh`), the live
stack in each, requests spread round-robin by `tools/concurrency_bench.py --url a,b[,c]`
(`research/results/concurrency-copies-e41.txt`; 2 rounds). Aggregate tok/s (per stream):

| Requests | 1 copy, batched (today) | 1 copy, queued (E40) | 2 copies, batched in each | 2 copies, queued in each | 3 copies, queued in each |
|---|---|---|---|---|---|
| 1 | 185 | 188 | 191 | 192 | 188 |
| 2 | 115 (58) | 184 | 245 (127) | 238 (124) | 229 (120) |
| 3 | | | | | 243 (85) |
| 4 | 178 (45) | 185 | 155 (39) | 244 (127) | 228 (105) |
| 6 | | | | | 246 (86) |

- Two single-request copies overlap on the one GPU far better than a batch of two: each keeps MTP
  and the batch-1 kernels, and one copy's chain of latency-bound kernels leaves room for the other
  (a GPU busy ~95% of the time is not saturated). The GPU saturates at ~245 tok/s aggregate; a third
  copy adds nothing and only spreads it thinner. A lone request loses nothing to an idle second copy.
- Queue inside each copy (`max_concurrent_requests` 1): with batching in each, 4 requests put 2 in
  each copy, both lose MTP, and the total falls to 155. Queued, 4 requests finish at 7.2-8.8 s (two)
  and 15.2-16.8 s (two), against 22.7-23.1 s for all four batched in one copy.
- Outputs sound in every request (distinct 4-grams 0.97-1.0; one 0.86, a repetitive but coherent
  reply). GPU resources back to baseline after each run (AGXResource 6,181-6,293).
- So the ~250 aggregate that batch MTP for Inkling 2 might reach (E39's estimate) is ~95% available
  without it. Cost: ~20 GB more memory, a second oMLX service, and a proxy that sends each request
  to the least busy copy (none is installed). Prompt caches are per copy.
- Held in reserve by the owner (30 Nov), not deployed: passed to wave gamma (BRIEF question A) as
  the baseline for designs that scale better and avoid queueing.

**Tool: a GPU turn lock for concurrent research agents (2026-11-30, `tools/gpulock.py`).** `fcntl.flock`
on `~/src/inkling-research/gpu-lock/gpu.lock` (released by the kernel when the holder dies), a
first-come-first-served ticket queue, re-entry through `GPULOCK_HELD`, a turn log with
AGXResource before and after (growth over 2,000 flagged), `status`. Taken automatically by
`ab_host.sh`, `inmodel_ab.sh`, `chain_live.sh`, `capture_depth3.sh`, `side.sh` (server lifetime) and
`decode_bench.load()` (process lifetime). Tested: three contenders served in arrival order, a GPU
tool run inside a held turn does not wait on itself, a `kill -9`ed holder frees the GPU within one
poll, the process-lifetime hold releases at exit.

**E42: wave gamma closed (2026-12-01).** Three research agents and a replicator, all GPU work under
`tools/gpulock.py` (185 turns). Full account: `research/wave-gamma/SYNTHESIS.md`. Replicated:
NEON's bit-identical verify stack (`INKLING_ATTNFUSE_EPI2_SP=4 INKLING_ATTNFUSE_EPI2_TG=256
INKLING_MOE_K1G_V2=1 INKLING_MOE_K2E_V3=1`) -0.137 ±0.010 ms/cycle, chat +1.85% ±0.84, committed off
by default (`7a44c1b`); NEON fast math +0.4 pp more on chat, not exact, left off; CARBON's 5-row verify
fix 15.55 -> 14.46 ms/block (exact); CARBON's long-prompt trunk routing alone edit +6.01% ±2.65 (exact;
patch only, next to A/B on chat); CARBON's full4 gate edit +3.65% pooled (claimed +6.6%), chat flat,
held; FABLE's `INKLING_CONC=slice` 2 requests 114 -> 172 tok/s and `lanes:2` -> 195 in one process,
against two copies' 238; joined requests diverge at temperature 0 in every mode, production included
(0/15). Pre-existing: `test_batch.py` fails at `88e30cf` (6.75e-2 vs 0.05; E30 had 1.1e-2).
Production (1 Dec, owner's yes): NEON's exact switches added to the service script and `live_env.sh`.
`chat_bench` against E37's run (`research/results/prod-bench-e42.txt`): chat 180.2 -> 182.2 (+1.1%;
code 206.2, prose 180.5, explain 176.8, longctx 165.5), code suite 211.6 -> 213.9 (+1.1%), edit
215.2 -> 226.0 (4 runs, 218-243, noisy), greedy 178.7 -> 180.7 (+1.1%).

**E43: long-prompt drafter trunk routing, A/B against production with NEON's kernels (2026-12-01).**
CARBON's `draftw.activate_long` alone (`INKLING_DSPARK_LONG_WEIGHTS=1024:~/models-intuit/
long-trunk-r4Lay-intMkv/r4Lay_intMkv.safetensors`; r4's three drafter layers on the shipped Markov
head, prompts of 1,024+ tokens only; exact, only proposals change). Side server, `ROTATE=1`, chat 4
rounds, edit 5 rounds (`research/results/route-e43.txt`). Chat +1.30% ±0.81: longctx +1.1% (tok/cycle
+2.5%, ms/cycle +1.4% from deeper cycles), and the unrouted prompts +1.0-1.6% (they run the base trunk,
logged per request, so that part is noise or unexplained). Edit +1.13% ±2.33 (tok/cycle +2.4%; edit
runs scatter 213-242 tok/s); with ASTRA's +6.01% ±2.65 the pooled edit gain is ~+3.3% ±1.75. Gate mix
moves deeper (edit kept-3 share 60 -> 66%). Peak memory within 1 GB of base. Committed off by default;
the per-request route line logs at info.
Production (1 Dec, owner's yes): `INKLING_DSPARK_LONG_WEIGHTS` added to the service script and
`live_env.sh`. `chat_bench` against E42's run (`research/results/prod-bench-e43.txt`): chat 182.2 ->
182.4 (longctx 165.5 -> 162.5 sampled, 4 runs each, within run spread), edit 226.0 -> 222.1 (runs
211-244), code suite 213.9 -> 218.7 (unrouted: run-to-run drift), greedy 180.7 -> 184.4 with greedy
longctx 167.1 -> 180.4 (+8%, both runs). Sequential production runs resolve ~2%; the interleaved side
A/B above is the better measure of the sampled gain.

**E44: `test_batch.py`'s failure is a knife-edge position, not a batch-path regression (2026-12-01).**
Wave gamma found it failing at `88e30cf` (worst KL 6.75e-2 against 0.05; E30 had 1.1e-2). Its inputs
were slices of `NOTES.md`, which has grown since E30, so both texts were run, three ways each
(`research/results/test-batch-e44.txt`, scratch `~/src/inkling-research/testbatch-e44/`):

| Text | Live | Live, split-sum off (`INKLING_LOOPMIX_UPS=0`) | Stock oMLX, no kernels |
|---|---|---|---|
| NOTES.md as of E30 | 6.75e-2, 36/36 | 1.11e-2, 36/36 | **1.86e-1, 35/36** |
| NOTES.md today | 6.75e-2, 36/36 | 1.41e-2, 35/36 | **1.86e-1, 35/36** |

- The worst position is the same in every failing run: sequence 1, position 2, a token whose top
  probability is ~0.45. Stock oMLX's own batched path moves it more (KL 0.186, top-1 flipped) than
  the live stack does; the split-sum kernel (E37) shifts the batch-1 side's rounding at that position
  from 0.011 to 0.068. The text change is not the cause (same outlier on both texts).
- Every other position stays under 0.03; the live median is 9.2e-4. The batch path is sound.
- The test now reads a pinned text (`data/test_batch_text.md`, NOTES.md as of E30) and passes on top-1
  >= 90%, median KL < 0.01 and worst KL < 0.25 (above stock's own 0.186). The E30 bug (12/36 top-1)
  still fails it. Live: PASS (worst 6.75e-2, median 9.2e-4, 36/36).

**E45: concurrency on today's code, FABLE's `INKLING_CONC=slice` in one and two copies (2026-12-01).**
FABLE's patch (`research/wave-gamma/patches/fable-wave-gamma.patch`) on `bf74ee0` (NEON exact +
routing) in `~/src/inkling-research/conc-e45/`; side servers with their own data folders
(`omlx-base-e45a/b`, production's `max_concurrent_requests` 8); `concurrency_bench.py` 3 rounds,
FABLE's short-request and temperature-0 output checks (`research/results/concurrency-e45.txt`).
Aggregate tok/s, mean of 3 rounds (per stream):

| Requests | Today (batch drops MTP) | `slice`, one copy | `slice` in each of two copies | E41: two copies, queued in each |
|---|---|---|---|---|
| 1 | 182 | 186 | 179 | 192 |
| 2 | 116 (58) | 172 (90) | 243 (127) | 238 (124) |
| 3 | 150 (50) | 172 (61) | 212 (91) | |
| 4 | 180 (45) | 170 (45) | 230 (62) | 244 (127, two wait) |
| 6 | | | 233 (41) | |

- A 24-token request arriving during two long ones finishes in 0.63-0.69 s on one copy, both modes
  (queued copies would hold it behind a long reply).
- Temperature 0: today 0/15 concurrent outputs equal the request alone, `slice` 3/15 (the request that
  joins last, all three trials); alone-twice identical in both. No errors in the server logs, outputs
  sound (distinct 4-grams 0.93-1.0).
- `slice` costs ~5% at 4 requests against today's batch (170 vs 180) and gains +48% at 2. Two copies
  with `slice` match two queued copies at 2 requests without their queueing, ~6% lower at 4, and still
  need ~20 GB, a second service and a request router (none installed; per-copy prompt caches want
  sticky routing by conversation).

**E46: a request joining one already decoding at 11k context, and `slice` in production (2026-12-01).**
`tools/join_bench.py`: request A (the 11k long-context prompt, 1,024 tokens, streamed) runs; 3 s later
B joins: a short chat prompt, the edit prompt (1,699 tokens), or a long one (11k; in E46b with a fresh
first line each round, so the prefix cache misses). Side server, today's settings vs `slice`, 2-3
rounds (`research/results/join-e46.txt`):

| B joins | A's longest stall after the join, today / slice | B's first token, today / slice | both done, today / slice |
|---|---|---|---|
| short | 0.20-0.21 / 0.13 s | 0.33-0.36 / 0.43 s | 13.5-13.9 / 9.3-10.9 s |
| edit | 0.66-0.68 / 0.44-0.50 s | 0.89-0.95 / 1.22-1.31 s | 13.9-14.9 / 9.4-11.6 s |
| long, cached | 0.24-0.73 / 0.15-0.18 s | 0.33-4.84 / 0.43-0.44 s | 14.5-18.9 / 10.2-11.1 s |
| long, uncached (E46b) | 0.61-0.80 / 0.65-0.67 s | 4.38-5.09 / 4.60-5.05 s | 17.4-19.0 / 14.0-15.0 s |

- The merged-cache rebuild at a join costs nothing visible: the running request stalls no longer
  than today, and both requests finish ~30% sooner. B's first token comes ~0.1-0.4 s later under
  `slice` when its prompt is cached (it waits for A's cycle); an uncached 11k prefill dominates
  either way. No errors, outputs sound.
- Production (1 Dec, owner's yes): `INKLING_CONC=slice` in the service script and `live_env.sh`, the
  patch committed as `44495ba`. After the restart: one request 204.6 tok/s (code), two overlapping
  107.0 + 101.5 (were ~58 each), chat 4-prompt 181.8 (E43: 182.4).

**E47: CARBON's full4 gate with the 5-row fixes, retested on today's production (2026-12-01). Dead.**
ASTRA's merged versions of depthgate/head2/preproj/fullproj/moe (NEON's one-ballot K1G kept to
`rows * k <= 32`) on `4f01275`, CARBON's switches (`INKLING_GATE=full4`, streak EMA 0.45/0.55/0.80,
H4MAX 0.95, head2 at 5 rows, K1G up to 64 slots, single-launch A2 at 5 rows). Exactness held: 5-row
narrowing 158/158 at 2/3/4 rows, head at 5 rows 0 of 1,756,135 rescored values differing, certificates
pass, `test_batch` PASS. Side A/B against production, `ROTATE=1` (`research/results/full4-e47.txt`):
chat +0.63% ±0.73 (prose -0.7%), code suite +0.39% ±1.28, edit **-3.50% ±2.29** (kept-3 share 65 ->
49%, ms/cycle +2.5%). With the routed long drafter already taking deep cycles on long prompts, the
fourth draft no longer pays; ASTRA's +3.65% edit was against the old drafter. Not shipped.

**E48: stock oMLX 0.8.4 against production (2026-12-01).** oMLX 0.8.4 (26 Nov) ships fused Inkling 2
kernels (attention, experts, loop layers) and batch MTP; it rewrites the files our hook patches
(`inkling2/model.py` +532/-77, `kernels.py` +1,386, `mlx_lm_mtp/batch_generator.py`). Installed in a
separate environment (`~/src/inkling-research/omlx-084-env`, MLX 0.32.5; wheel sha256 matches the
release digest), side server, no hook, own data folders (`omlx-base-e48a/b`); production untouched
(`research/results/omlx084-e48.txt`). Decode tok/s:

| Benchmark | Stock 0.8.4, production settings (depth 2) | Stock 0.8.4, oMLX default depth | Production (0.8.3 + this repo) |
|---|---:|---:|---:|
| Chat, 4 prompts | 119.9 | 109.7 | 182.4 (+52%) |
| Code suite | 138.6 | 140.9 | 218.7 (+57%) |
| Edit, 4,096 tokens | 146.3 | 144.2 | 222.1 (+52%) |
| Greedy | 126.4 | 126.0 | 184.4 (+46%) |
| 2 requests, aggregate | 128-132 | 119-128 | 208 (production pair, E46); 172 side (E45) |
| 4 requests, aggregate | 182-192 | 181-188 | 170 (E45) |

- Stock 0.8.4 is ~+40% over stock 0.8.3 on our prompts (0.8.3: ~85 on one request, E39), in line with
  its notes (+42%). Its "2 requests 2.6x, 220 tok/s" did not reproduce here: 130 at 2 requests.
- Production's MLX buffer caps change nothing on 0.8.4 (arm c: chat 119.2, edit 149.1).
- 0.8.4 prefills faster: the uncached 11k prompt at 2,900-5,000 tok/s against ~2,300 on production
  (E46b), and its notes claim 2x decode at 128K. A port of this repo onto 0.8.4 would keep both.
- So this repo still adds ~+50% over current oMLX; the remaining work is porting it, not concurrency.

**E49: the hook ported to oMLX 0.8.4, and production moved to it (2026-12-02).** Branch `omlx-0.8.4`
(merged fast-forward; notes, scripts and logs in `research/omlx-0.8.4-port/`, `PLAN.md` there).
`tools/patch_sites.py` lists the 62 oMLX attributes the hook patches. 39 were unchanged in 0.8.4,
including nearly all of the MTP cycle and drafter; 16 changed (the layer stages, the MoE call, the
model forward, attention).

Changes:
- **loopmix** keeps its kernel layout beside the original loop weights; callers read it through `_LW`.
  0.8.4's own fused loop path reads the originals on prefill.
- **attnres** hands chunks over 16 rows to 0.8.4's `_post`.
- **overlap and the depth gate** pass per-row counts to 0.8.4's `windows.trim`. Per-row rollback and
  LoopCD thinking flags go to the stock rollback; gated cycles take the fast rollback.
- **vattn** takes row-exact verify rows back from 0.8.4's long-decode attention, which handles 32K+
  keys.
- **side.sh** gained `OMLX_BIN` / `SIDE_REPO`; `live_env.sh` exports `OMLX_BIN` / `OMLX_PY` for the
  0.8.4 install, and `inmodel_ab.sh` / `chain_live.sh` use `OMLX_PY`.

Measured:
- **Verify blocks** 11.07 / 12.34 ms at 3 / 4 rows, as on 0.8.3 (stock 0.8.4: 14.05 / 15.79).
- **Long context**, 3-row blocks: 64K 13.60 ms (stock 0.8.4 17.34); 128K 16.73 ms (stock 19.62; ours
  on 0.8.3 failed at 128K in `decode_bench` with a TypeError).
- **Uncached 11k prefill** 3,900 tok/s (stock 0.8.4 3,916; 0.8.3 production 2,690).
- **Exactness suite** passes; multilingual logits are in the same class as 0.8.3's.
- **Side-server chat A/Bs against 0.8.3 production**: -1.52 / +0.25 / -0.01%. Mix-adjusted
  ms/cycle is +0.19 ±0.01 ms, spread across verify, drafter and oMLX's steps (runtime overhead; 0.8.4
  does not run on MLX 0.32.4); tokens per cycle +2%.
- **`slice`** is still better than 0.8.4's own batch MTP: 175 vs 137 tok/s at 2 requests.
- **Open: routing has no effect on 0.8.4** in side-server greedy longctx (2.02 vs 2.05 tokens per
  cycle; on 0.8.3 2.10 vs 2.03). The long trunk is applied; cause not found.

Production (owner's yes): the service script runs `~/.local/share/omlx-0.8.4/bin/omlx`. The wheel is
kept in `~/.local/share/omlx-wheels/`; `~/.omlx` settings were backed up first (0.8.4 adds two keys).
Rollback: `OMLX_BIN=omlx`, the 0.8.3 uv tool, kept.

`chat_bench` against E43 (`research/results/prod-bench-e49.txt`):

| Benchmark | E43 | E49 | Change |
|---|---:|---:|---:|
| Chat | 182.5 | 178.9 | -2.0% (code 204.4, prose 178.9, explain 175.2, longctx 157.2) |
| Edit | 222.1 | 220.3 | -0.8% |
| Code suite | 218.7 | 210.8 | -3.6% (E42: 213.9) |
| Greedy | 184.4 | 180.3 | -2.2% |

Cached 11k longctx TTFT halved, 0.16 -> 0.073 s.

**E50: the routing drafter on 0.8.4 (2026-12-02). No gain.** Single greedy runs are a poor instrument
here: the text itself changes between arms and runs, because the verify rows' arithmetic depends on
how many drafts are kept and near-ties flip. Tokens per cycle then swing ±5% by text. E50's greedy
table (clean data folders, `research/results/route-e50.txt`) shows:
- 0.8.3: routing 2.05 / 1.99 tokens per cycle vs 1.91;
- 0.8.4: 2.28 / 2.10 vs 2.11, and edit 2.47 vs 2.56.

The sampled A/B on 0.8.4, interleaved, is the measure:
- longctx (4 rounds x 3 runs): tok/s **-0.74% ±1.09**, tokens per cycle +0.56% ±1.10, ms/cycle
  +1.36% ±0.83. The trunk keeps 3 drafts more often (28 -> 33%) without more of them being accepted.
- edit (4 x 2): **+0.43% ±3.20**.

On 0.8.3, E43 measured longctx +1.1% (tokens per cycle +2.5%), and edit +1.1% ±2.3 (ASTRA +6.0%).
The trunk is applied: a debug counter (`INKLING_DSPARK_LONG_DEBUG=1`) shows ~500 routed drafts per
request. On 0.8.4 it is just no better calibrated than Intuit's. A likely reason is that the prompt
context now comes from 0.8.4's own prefill stages (E49), whose rows differ slightly from those the
r4 layers were trained on; not tested. Retraining on 0.8.4 captures would be the fix if it is wanted.
Production (owner, 2 Dec): routing switched off in the service script and `live_env.sh` (commented,
weights kept at `~/models-intuit/long-trunk-r4Lay-intMkv/`).

**E51: the long trunk retrained on 0.8.4, with CARBON's code-edit corpus (2026-12-02). Long-context
+3.0%.** Data:
- `recapture.py` replayed the 340 long-prompt sequences (stored tokens, fresh 0.8.4 taps and teacher
  log-probs; tokens equal, top-1 agreement 97.6-98.6% vs the originals);
- `make_code_prompts.py` made 1,200 English code-edit prompts over real .py/.h/.cpp/.c files from 84
  packages (median 4.3k prompt tokens; edits, tests, reviews, ports; effort low), generated on 0.8.4
  by `gen_capture.py` (1,024 tokens max). Together about 4 h under the GPU lock and gpuguard.

Training (`train_long.py`): init r4Lay (step 0 beat Intuit on both held-out sets), Markov head frozen,
QAT, K=3, long data weighted 2x, 10,000 steps at 0.82 s/step.
- CARBON's loss mix (TV 0.55, KL 0.35, cal 0.15) lowered held-out loss but *lowered* acceptance
  (long -1.6, code -0.4 points at step 1000; drafter entropy 0.79 -> 1.10 nats vs the target's 0.52):
  KL spread mass over the teacher's tail. Stopped at step 2000.
- TV-heavy (0.85 / 0.10 / 0.15) climbed steadily: step 10,000 long +1.1, code +2.1 points.

Offline, all held-out (54 long, 90 code), mean per-position acceptance: Intuit 54.5 / 69.1%, r4Lay
57.1 / 70.3%, **E51 58.0 / 72.0%**. Live, sampled, interleaved, rotated, 3 arms on 0.8.4
(`research/results/route-e51.txt`):
- longctx (4 x 3): **E51 tok/s +2.98% ±1.31** (tokens per cycle +2.3%, ms/cycle -0.6%); r4Lay
  +1.31% ±1.17 (tokens per cycle +2.9% but ms/cycle +1.6%).
- edit (4 x 2, 4,096 tokens): E51 +1.46% ±2.06; r4Lay -0.45% ±2.21.
- Why E51 is cheaper per cycle: the depth gate keeps 3 drafts less often (longctx 24% vs r4Lay's 35%,
  no routing 26%), so fewer wide verifies, while acceptance per draft rises. r4Lay was overconfident
  for the gate on 0.8.4 taps (E50's finding); E51's calibration is close to Intuit's.
Routing only touches prompts of 1,024+ tokens; short chat uses Intuit's trunk. Weights:
`~/models-intuit/long-trunk-e51/e51_long_trunk.safetensors` (sha256 5eeaf773...; since 5 Dec at
`~/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors`, the old folder deleted, and published as
`algr-net/Inkling-2-Mini-dspark-long-algr`, file `long_trunk.safetensors`). Enable with
`INKLING_DSPARK_LONG_WEIGHTS=1024:<that path>`.
Production (owner, 2 Dec): enabled in the service script and `live_env.sh`. Production benchmark
(`research/results/prod-bench-e51.txt`) vs E49 (routing off): chat 182.7 vs 178.9 (longctx 162.8 vs
157.2, +3.6%; the short prompts are not routed and move within noise), edit 227.9 vs 220.3 (+3.4%),
code suite 214.3 vs 210.8 (+1.7%), greedy 179.5 vs 180.3.
**E52: join isolation at temperature 0 on 0.8.4 (2026-12-02). Not a leak: stock oMLX's batched
arithmetic; plus a cache-sharing bug in the side-server tooling.** Wave gamma found joined requests
never reproduce their solo text (0/15). Token-level check (`research/join-isolation/logprob_check.py`:
top-3 logprobs at the first differing token, and the chosen-token drift over the shared prefix;
`research/results/join-e52.txt`):
- **Solo runs were not reproducible on side servers**: run 1 differed from runs 2-3, which matched
  (code split at token 81 with 'T' -0.40 -> -0.93 nats, a real shift). Cause: side servers shared
  production's SSD prompt cache (`~/.omlx/cache`, 253 GB), which holds prefixes computed by other
  stacks (0.8.3, research arms). With a fresh data folder, solo runs are identical (production
  settings and stock 0.8.4 alike, 3 of 3 prompts, zero drift).
- **Joined requests still diverge, in stock oMLX 0.8.4 with no hook too.** Every split is at a
  near-tie (several are bf16-exact ties, margin 0.000) after gradual drift: production 0.10-0.38
  nats, stock 0.06-0.29. A request's tokens computed in oMLX's batched steps (the join handoff,
  `_initial_batch_forward`, `_feed_batch_mains_to_standard`) differ by rounding from its solo
  cycles, and on our stack the verify arithmetic also depends on the draft count (head2, preproj's
  one-ulp rows), so the schedule change alone moves near-ties. No sign of state from another
  request. FABLE's "last arrival is exact" does not hold on 0.8.4 (explain, arrival 3 of 3, splits).
- Making joins bit-identical would need batch-invariant join steps *and* row-count-invariant verify
  (no head2, exact preproj rows): a large job with a speed cost, for greedy determinism under
  concurrency that most servers do not offer either. Not pursued; the output distribution is exact.
- Fixed: `tools/side.sh` now gives each side server a fresh data folder
  (`~/src/inkling-research/side-bases/<time>-<pid>`, production's settings, empty prompt cache)
  unless `OMLX_BASE` is set (`SIDE_SHARED_CACHE=1` for the old behaviour). Earlier side-server runs
  (every A/B through wave gamma and E51) read and wrote production's cache: throughput A/Bs are
  unaffected in kind (every arm read the same blocks), but text-level comparisons were.
- Production's prompt cache moved to a new folder (owner's yes, 2 Dec 15:11): `~/.omlx/cache` held
  blocks written by 0.8.3 and by research side servers, so requests that hit them decoded from
  another stack's KV. `examples/omlx-inkling.sh` sets `OMLX_SSD_CACHE_DIR=~/.omlx/cache-2026-12-02`
  (an env var, not `settings.json`, so side servers copying `settings.json` keep their own cache).
  Verified: the scheduler logs the new folder (scan 0 blocks), kernels and the E51 trunk loaded,
  a repeated prompt hits the cache. The old folder (253 GB) is left in place for the owner to delete.

**E53: `INKLING_CONC=lanes:2` hardened on 0.8.4 (2026-12-02).** FABLE's lanes (wave gamma): on top of
`slice`, the verify forwards of the requests in a cycle run on worker threads with their own MLX streams;
the depth gate is decided before the forward and the two-stage head runs in the lane; acceptance,
rollback and drafting stay on the generation thread. The one shared write off that thread was
`overlap.py`'s visit counter (it only picks where partial graphs are submitted); it is now
thread-local (`test_overlap.py` PASS, bit-identical at EVERY 1/4/8). Side server, fresh data folder
per arm, production settings, `concurrency_bench.py` 3 rounds, arms interleaved
(`research/conc-lanes/`, `research/results/lanes-e53.txt`). Aggregate tok/s:

| Requests | slice (run 1 / 2a / 2b) | lanes:2 (run 1 / 2a / 2b) | lanes:4 |
|---|---|---|---|
| 1 | 189 / 187 / 196 | 184 / 183 / 185 | 188 |
| 2 | 171 / 172 / 174 | 195 / 192 / 189 (+11%) | 189 |
| 3 | 172 / 172 / 174 | 186 / 189 / 186 (+8%) | 193 |
| 4 | 174 / 174 / 173 | 201 / 195 / 198 (+14%) | 198 |

- One request takes the same path in both (lanes only run when 2+ requests share a cycle); the
  1-request spread is round 0's warm-up.
- A 24-token request during two long ones: 0.44-0.51 s with lanes, 0.51-0.61 s with slice.
- `lanes:4` = `lanes:2`: two command queues already keep the GPU busy.
- Temperature 0 (logprob check): solo runs identical; joined requests split at near-ties (margins
  0.000, 0.030, 0.203) after drift 0.10-0.38, as `slice` and stock 0.8.4 do (E52). No new divergence.
- Per lane group (2.8 requests on average): before the forwards 2.1 ms, forwards 22.4, heads and cycle
  tails 4.8, between groups 5.3. The ~12 ms of serial work per ~35 ms is what whole-cycle lanes (each
  request's entire cycle on its own thread; FABLE's estimate ~240 tok/s at 2 requests) would hide.
  They need thread-local versions of `depthgate._CYC`/`_PENDING`, `head2._CYCLE`, `accept._SEED` and
  a per-request predraft slot in oMLX's drafter.
- Production (2 Dec 18:57, owner's yes): `INKLING_CONC=lanes:2` in the service script and `live_env.sh`.
  After the restart (wall-clock aggregate, prefill included, 1,024 tokens each, two passes): 1 request
  197 / 192 tok/s, 2 requests 181 / 200, 4 requests 201 / 204. No errors in the log.

**E54: whole-cycle lanes, `INKLING_CONC=cycles:N[:K]` (2026-12-02).** In a scheduler step with 2+
requests, each request runs its own single-request cycles, unchanged (gate, two-stage head, copies, long
trunk), on a worker thread pinned to it with its own MLX stream, up to K cycles in a row; then the engine
thread emits the tokens as before. Lanes drift apart inside a step, so one request's acceptance,
rollback and drafting run while another's verify is on the GPU (`lanes:2` overlapped only the forwards
and left ~12 ms of serial work per ~35 ms, E53). What it took (`omlx_hook/conc.py`, `tlmap.py`):
- Per-thread cycle state: `depthgate` (`_T.cyc`, `_PENDING`) and `head2._CYCLE` as per-thread maps
  (`tlmap.TLMap`), a lock on `accept`'s seed counter, a shortlist copy per lane (`draftshort._short()`;
  oMLX's engine thread keeps the shared one).
- A drafter clone per lane: oMLX's `DFlashDrafter` keeps one cohort, one predraft slot and per-draft
  state on its model (the Markov head's `_state`/`_hidden`, draftw's trunk swap, draftfuse's
  `_draft_rows`). The clone copies the module tree (weights, rows, request contexts and `_f_rnn`
  shared) and has its own cohort; `bg._drafter_for` returns it on lane threads. Cohorts are written
  back to the rows on the engine thread when a request changes lanes, runs a cycle there, is released,
  or the generator resets (uids restart at 0).
- MLX 0.32.5: compiled functions run from any thread (FABLE's "no Stream" on single-row forwards does
  not reproduce), but an array built and not yet scheduled can only be evaluated on the thread that
  built it. Every handoff schedules what the other side may touch (state arrays, cache, drafter row,
  cohort). Lane threads draw from their own random key (oMLX's dense fallbacks use `mx.random`).
- Between in-lane cycles the row carries its own token list, token count and stop matcher, advanced as
  emission would, so the cycle's clamps (token limit, stop sequences, commit alignment) match sequential
  cycles. Rows with logits processors run one cycle per step.
Side server, fresh data folder per arm, arms interleaved, 3 rounds (`research/results/cycles-e54.txt`).
Aggregate tok/s:

| Requests | lanes:2 (a / b) | cycles:2:2 (a / b) | cycles:2:1 | cycles:2:3 | cycles:4:2 |
|---|---|---|---|---|---|
| 1 | 185 / 181 | 189 / 180 | 185 | 191 | 184 |
| 2 | 195 / 195 | 230 / 231 | 227 | 227 | **231 (+18%)** |
| 3 | 186 / 188 | 198 / 203 | 200 | 202 | **231 (+23%)** |
| 4 | 199 / 195 | 220 / 221 | 210 | 224 | **237 (+20%)** |
| 6 / 8 (2 rounds) | 197 / 196 | | | | **221 / 223 (+13%)** |

- 4 lanes: with 2, a third request shares a lane and runs serially. K = 2: K = 3 holds a short request
  longer (0.57 s vs 0.44-0.51 s during two long ones; `lanes:2` 0.44-0.49).
- Tokens per cycle unchanged (2.13 vs 2.14; 2.18 vs 2.21 with 11k prompts, 12 long-trunk requests each),
  so no drafter state crosses lanes. (The logged acceptance ratio is lower, 0.57 vs 0.65, only because
  `lanes:2` clips narrowed drafts before counting them.)
- Temperature 0 (logprob check): solo runs identical; joined requests split at the same tokens, margins
  and drift as under `lanes:2` (oMLX's join steps, E52).
- 11k-context joins (`join_bench`): both requests done 8-15% sooner; the running request's longest stall
  and the joiner's first token unchanged. No errors in any server log; 14 of 2,500 steps fell back to
  the engine thread (the step after a join, when a request still holds a queued token).
- Per step at ~2.8 requests: 5.6 cycles, 52 ms of lanes (94 ms of lane work summed), 0.6 ms engine-side.
- Tests: `test_depthgate.py`, `test_head2_redraft.py`, `test_draftshort.py` pass. Pre-existing on master:
  `test_depthgate_unit.py` fails in its mock (`_caches_thinking_flags`, oMLX 0.8.4), `test_accept.py`'s
  nucleus lines sit at their Monte Carlo threshold (the overall verdict passes).
- Production (2 Dec 21:08, owner's yes): `INKLING_CONC=cycles:4:2` in the service script and `live_env.sh`
  (rollback `lanes:2`). After the restart (same check as E53: wall-clock aggregate, prefill included,
  1,024 tokens each, two passes): 1 request 188 / 202 tok/s, 2 requests 235 / 231, 4 requests 246 / 240
  (E53 production: 197 / 192, 181 / 200, 201 / 204). Log: 2.86 requests and 5.71 cycles per step,
  3 fallback steps of 500, no errors.

**E55: multilingual logits on oMLX 0.8.4, against stock 0.8.4's own floor (2026-12-02). No
language-specific problem; the spikes are rounding-sensitive positions.** E49's port check kept only
the kernels-vs-stock line, so it had no floor, and ko / hi read ~4x their 0.8.3 KL (2.5e-2 / 2.1e-2).
Wave gamma (SYNTHESIS open issue 3) had production above stock's floor on de, es and ar.
`research/fidelity/run_e55.sh` runs `check_logits.py --seq-text` on `research/fidelity/langs.json`
(9 human-written passages, 400 steps) with the production stack and env. `check_logits.py` now has
`--out` (keep the arrays), `--also LABEL=KERNELS[|ENV=V ...]` (more variants against the same stock
runs), `--spikes N` (worst positions with stock's own prefill-path KL there), and prints the median
KL and the count of positions over 0.1. `research/fidelity/spike_table.py` tabulates chosen positions.
Results `research/results/fidelity-lang-e55.txt`, `fidelity-lang-e55-ablate.txt`; arrays in
`~/src/inkling-research/kl-084-e55/`.

| | zh | ja | ko | es | de | ru | ar | hi | en |
|---|---|---|---|---|---|---|---|---|---|
| Production: mean KL (e-3) | 13.5 | 29.9 | 18.3 | 7.0 | 21.6 | 6.2 | 8.1 | 20.3 | 29.2 |
| Stock floor: mean KL (e-3) | 13.9 | 32.1 | 17.8 | 16.5 | 17.0 | 4.8 | 11.7 | 7.9 | 23.3 |
| Production: median KL (e-3) | 2.80 | 1.09 | 0.35 | 0.66 | 1.36 | 0.60 | 1.18 | 0.65 | 2.63 |
| Stock floor: median KL (e-3) | 2.74 | 1.04 | 0.31 | 0.67 | 1.44 | 0.65 | 1.22 | 0.58 | 3.57 |
| Positions over 0.1, production / floor | 8 / 7 | 1 / 4 | 2 / 3 | 1 / 1 | 6 / 5 | 3 / 0 | 3 / 7 | 4 / 4 | 12 / 11 |
| Top-1, production / floor (%) | 95.7 / 95.4 | 96.6 / 96.3 | 97.1 / 96.3 | 97.6 / 98.4 | 96.0 / 94.4 | 97.1 / 98.9 | 95.8 / 96.8 | 97.4 / 97.8 | 96.2 / 96.2 |

- Medians match the floor in every language (0.74-1.12x); over all 9, positions over 0.1 are 40 vs
  42 and the pooled mean KL is 1.71e-2 vs 1.61e-2. The mean is set by one to three positions per
  passage.
- ko's 4.69 (pos 9) and ja's 8.07 (pos 322) are stock's own: the stock prefill path moves the same
  positions by 4.74 and 8.29. es and ar are now under the floor.
- Positions where production exceeds the floor: hi 50 (3.66 vs 0.50), de 229 (1.77 vs 0.17),
  zh 206 (0.53 vs 0.04), en 243 (0.89 vs 0.12); all at flat distributions (stock top probability
  0.11-0.64). Kernel-by-kernel ablation on hi, de, zh, en: attnfuse, overlap and vattn change
  nothing (multi-row verify only). Every other removal lowers some spikes and raises others
  (no-loopmix de 237 0.39 -> 3.23; noups zh 206 0.53 -> 2.79; no-preproj hi 50 3.66 -> 4.71).
  Removing attnres lowered most flagged positions, but the positions were picked as production's
  worst. On the 5 held-out languages, no-attnres is not systematically better: mean KL lower on ja,
  ko, es, level on ru, higher on ar; positions over 0.1 1->3, 2->2, 1->1, 3->2, 3->5. Knife-edge
  positions, as in E44, not a faulty kernel.
- SYNTHESIS open issue 3 is closed for 0.8.4. Teacher-forcing human text puts single positions at
  1-8 nats in stock's own comparison too; the model's greedy output reads ~1.3e-3 (E18 onward).

**E56: what a shared forward could buy over whole-cycle lanes, priced on today's stack (2026-12-02).**
`research/shared-forward/cost.sh` (FABLE's `fable_bxr.py`, ctx 1,024, median of 100;
`research/results/shared-forward-cost-e56.txt`). ms per round for all requests' blocks:

| Requests x rows | One after another | oMLX batch path | Own threads and streams (what `cycles` runs) | One wide block (proxy for a shared forward) |
|---|---|---|---|---|
| 2 x 1 / 4 x 1 / 8 x 1 | 16.9 / 34.1 / 68.2 | 17.2 / 20.1 / 26.5 | (1-row blocks can't run off-thread) | 9.9 / 12.2 / 19.7 |
| 2 x 2 | 19.6 | 19.8 | 14.1 | 12.3 |
| **2 x 3** | 22.2 | 22.6 | **16.3** | **17.1** |
| 3 x 3 | 33.2 | 26.9 | 24.2 | 22.6 |
| 4 x 2 | 38.9 | 25.7 | 28.1 | 19.9 |
| **4 x 3** | 44.2 | 31.2 | **33.0** | **28.9** |

One sequence, R consecutive rows (`wide1`): 1 / 2 / 3 / 4 / 6 / 8 / 12 / 16 rows = 8.5 / 9.7 / 11.0 /
12.3 / 17.1 / 20.0 / 28.9 / 35.3 ms. Past 4 rows the cost per row rises from ~1.25 to ~2.4 ms (rows 4-6), ~1.5
(6-8) and ~2.2 (8-12): the fast paths are tuned for at most 4 rows (CARBON's 5-row cliff, wave gamma).
- At the shape the server verifies (2-4 rows per request), thread overlap already matches a wide block at 2
  requests (16.3 vs 17.1) and nearly at 3 (24.2 vs 22.6). The proxy's ceiling over `cycles` is -12% verify
  time at 4 x 3 and -29% at 4 x 2, before what the proxy leaves out (B separate KV caches read in attention,
  per-sequence conv state).
- A shared forward pays off only at 4+ requests, and much only if the 5-16-row regime is made as cheap per row
  as 2-4 rows (~1.25 ms; 12 rows would be ~22 ms instead of 28.9). That is two projects (sequence-aware
  kernels and wide-row kernels), against a gain at 2 requests of ~0.

**E57: the 5-16-row regime, piece by piece (2026-12-03; first round of the wide-row project).** Goal: make
5-16-row blocks cheap per row, the precondition E56 set for a shared forward at 4+ requests. All block times
are `chaincost.py` under the live env at 1k context (`research/wide-rows/`, raw output
`research/results/wide-rows-e57.txt`).
- **Where the rows go** (in-chain ms/block, `profile.sh`; new chaincost targets `fec` = the whole expert block,
  `ddk1`/`ddk2x` = moe_dd's K1W/K2X):

  | Rows | Block | Experts | Attention (sdpad + vfull) | Kernel A2 (sliding + full) | o_proj | LM head |
  |---|---|---|---|---|---|---|
  | 4 | 12.45 | 4.72 | 0.42 | 1.35 | 0.41 | 0.64 |
  | 6 | 17.27 | 7.94 | 0.55 | 1.69 | 0.94 (stock) | 1.03 |
  | 8 | 20.15 | 9.93 | 0.71 | 2.25 | 1.10 (stock) | 1.17 |
  | 12 | 29.15 | 13.83 | 2.85 | 3.24 | 1.56 (stock) | 1.66 |
  | 16 | 35.69 | 17.42 | 3.27 | 4.04 | 1.82 (stock) | 2.13 |

  Experts are 55% of the growth from 4 to 16 rows. Attention jumps 4x between 8 and 12 rows (sdpad 48 -> 171
  us). Kernel A2 runs as 4-row chunks (weights read once per chunk). o_proj falls back to stock above 5 rows
  (its input is staged in 32 KB of threadgroup memory). The LM head drops to oMLX's row-exact head, which
  reads the 0.49 GB head once per 4 rows (CARBON, wave gamma).
- **Stock oMLX 0.8.4 is not faster at any width.** Arms with per-module row caps (new `INKLING_PREPROJ_ROWS`,
  `INKLING_FULLPROJ_ROWS`, `INKLING_POSTMIX_ROWS`, `INKLING_OVERLAP_ROWS`, `INKLING_MOE_ROWS`; each defaults to
  `INKLING_WIDE_ROWS` / 16), synced ms/block, 2 repeats agreeing within 0.05: ours 19.98 / 28.50 / 34.94 at 8 /
  12 / 16 rows; stock projections 21.37 / 29.20 / 35.95; stock post-attention + experts 21.69 / 30.29 / 36.9;
  all stock 23.42 / 29.74 / 36.76. (A "pipelined" base, blocks queued back to back, had made stock look 2.4 ms
  faster at 12-16 rows; a verify cycle can't pipeline, since acceptance needs each block.)
- **Experts in a shared forward** (`route_mix.py`, distinct experts per visit, real text): 1 request x 3 rows
  16.4; 4 requests x 3 rows together 45.6 (4 x 16.4 = 65.6 read separately: -30% bytes); one text x 12 rows
  35.5. So 4 different requests' blocks read ~28% more experts than the same-text proxy E56 timed.
- **K1W is at its bit-identical design limit at 12-16 rows** (`k1w_bench.py`, standalone chain of 48 visits):
  - A block with 21% more distinct experts costs 3% more (201 vs 195 us at 12 rows). Time follows routed
    (row, slot) pairs, not weight bytes.
  - A grid sized to the distinct experts (idle threadgroups skipped) gains only 4-5%.
  - K1X (`INKLING_MOE_DD_K1UX=U`, U units per simdgroup sharing one load of each row's activations; act
    bit-identical to K1W): slower in every shape. At 8 / 12 rows, K1W (RC 4) 148 / 201 us; RC 2 155 / 214;
    RC 1 176 / 243; U 2, RC 2 185 / 254; U 4, RC 1 212 / 303. Fewer threadgroups in flight cost more than
    the reloaded activations, and every extra pass re-reads the weights.
  - A split-K layout would change summation order, so the experts would stop being bit-identical to stock.
    Not tried.
- **Wide gate + o_proj** (`INKLING_OPROJ_WIDE=1`, off by default; `test_oproj_wide.py`, 0 values differ from
  the live kernel at 5-16 rows): the input is staged in column chunks of 512-value multiples, so each lane's
  weight order is unchanged. In-chain, interleaved: 6 rows -0.13 ms/block, 8 rows -0.21, 12 rows tie, 16 rows
  +0.2 (stock wins). Capped at 10 rows (`INKLING_OPROJ_WIDE_MAX`). A real but small win; worth turning on
  only with the rest of the wide-row work.
- **Revised outlook for a shared forward at 4 x 3:**
  - E56's wide-block proxy was 28.9 ms against `cycles`' 33.0.
  - Experts don't drop: 4 requests read 45.6 distinct experts, and K1W/K2X are bound by routed slots.
  - Left to win, about 2.5-3.5 ms per 12-row block: the LM head ~1.0 (head2 rescoring in <= 4-row chunks,
    certified per request), kernel A2 in 6-row chunks ~0.7-1.0, mixmsg ~0.5, o_proj ~0.2.
  - The attention cliff (~1.9 ms) belongs to one sequence's wide block; a shared forward attends per request.
  - Best case: ~25.5-26.5 ms against 33.0, -20% verify time at 4 requests. That is before the shared
    forward's own costs (separate KV caches and conv states, the sequence-aware kernels), and needs both
    projects.

**E58: the cheap wide-row wins (2026-12-03; second round of the wide-row project).** E57 left ~2.5-3.5 ms per
12-row block outside the experts: the LM head ~1.0, kernel A2 in wider chunks ~0.7-1.0, the loop-message mix
~0.5, o_proj ~0.2. One of the three new pieces wins; the other two are slower and stay off. All
switches default to current behaviour; production is unchanged. Raw output `research/results/wide-rows-e58.txt`.
- **Two-stage LM head on wide blocks** (`INKLING_HEAD2_ROWS=N`, default 4 = off; `INKLING_HEAD2_CHUNK`,
  default 4): blocks of 5..N rows run the 4-bit screen once over all rows, then exact rescoring (K-res) in
  chunks of at most 4 rows. A token is rescored in a row when it reaches the threshold in any row of that
  row's chunk. `test_head2.py` with `TEST_ROWS=3,4,6,8,12,16`: 0 rescored values differ from the live head
  and 0 other values differ from the screen at every width. The certificate, with the real acceptance kernels
  drawing up to 15 drafts, flags every row in which top-p keeps an inexact token (256 / 1,024 / 4,096 exact
  tokens: 82 / 2 / 0 such rows, 0 missed).
  - In-chain head cost (chaincost `lmhead`, head2 installed): 4-row chunks 0.53 / 0.60 / 0.76 ms at 8 / 12 /
    16 rows against the row-exact head's 1.17 / 1.66 / 2.13 (E57). 8-row chunks are slower (0.75 / 0.78 /
    1.12): K-res's union of hits grows with the chunk.
  - Synced block, interleaved: 6 rows 17.10 -> 16.53, 8 rows 19.91 -> 19.33 (2 repeats each, within 0.02),
    12 rows 28.32 -> 27.38, 16 rows 34.77 -> 33.36.
  - In serving it would cover copy cycles (up to 8 rows, `INKLING_COPY_K=7`) of sampled top-p requests: ~0.6
    ms per copy cycle at 4.5-9% of edit-task cycles, so well under 1% on edits. Not turned on.
- **Wide gate + o_proj** (E57's `INKLING_OPROJ_WIDE=1`, capped at 10 rows), on top of the wide head: 6 rows
  16.53 -> 16.28, 8 rows 19.33 -> 19.09. Together with the head: -0.82 ms (-4.8%) at 6 rows, -0.82 (-4.1%)
  at 8.
- **Kernel A2 in wider chunks** (`INKLING_PREPROJ_A2_WIDE=W`, default 4 = off; sliding and full attention):
  chunks of up to W rows instead of 4. Kernel A2 keeps each row's activations in registers, so a chunk reads
  the weights once.
  - Bit-identical to the 4-row chunks (`test_wide_rows.py`, whole verify blocks and decode steps after them).
    The exceptions are 5/6/10-row blocks whose full-attention remainder chunk of 1-2 rows ran kernel A
    (`INKLING_FULLPROJ_A2=3`); with `INKLING_FULLPROJ_A2=1` in both arms those match too.
  - The 16-bit activation mode (XMODE 1) gives WRONG values at 8 rows (17k of 69k outputs) while it matches at
    6. Wide chunks use float registers (`INKLING_PREPROJ_A2_WIDE_X=0`), and XMODE 1 is refused above 6 rows.
  - Much slower: float registers at W 8 add 12.4 / 8.6 / 21.0 ms per block at 8 / 12 / 16 rows (W 6: +8.6 at
    12, +6.6 at 16). The registers spill. XMODE 1 at W 6: +0.9 / +1.1 ms at 12 / 16 rows. 4-row chunks are
    what this register file allows.
- **Loop-message mix with shared weight reads** (`INKLING_LOOPMIX_WIDE=RT`, default 0 = off): the down and
  split-sum up kernels with one threadgroup per RT rows, so each controller weight (1.2 MB per controller) is
  read once per RT rows. Bit-identical at 6 / 8 / 16 rows (`test_wide_rows.py`). No gain: RT 8 +1.3 / +0.9
  / +0.9 ms at 8 / 12 / 16 rows, RT 4 +0.3 / +0.2 / +0.1, RT 2 ties. The mix's growth with rows is
  threadgroup count and latency, not repeated weight reads from L2.
- **Outlook for a shared forward at 4 x 3**, revised again: of E57's ~2.5-3.5 ms, ~1.0 is won (head 0.94 at 12
  rows; o_proj ~0.2 at 6-10 rows only). Kernel A2 and the mix need different designs, not wider tiles. E56's
  wide proxy goes 28.9 -> ~28.0 against `cycles`' 33.0: about -15% verify time at best, before the shared
  forward's own costs.


**E59: a shared verify forward for 4+ requests, built and bit-identical (2026-12-03; integration pending).**
`sharedfwd.verify(model, inputs [B, W], caches)` runs B requests' W-row verify blocks as ONE forward, each
request on its own private cache (the caches `INKLING_CONC=cycles` keeps). Row-wise work runs over all B*W
rows: embedding, attention-residual mixes, loop controllers, kernel A2, gate + o_proj (per request inside
the shared post), mlp_norm, router, experts (moe_dd K1W/K2X: each distinct expert read once for all
requests), readout and LM head. Per request, on its own cache: the attention input epilogue (convs from its
states, clips, the window append) and attention. The post-attention and MLP short convs run inside shared
kernels with one state per request (new sequence-aware variants: `postmix._seq_conv` for PR/P1,
`moe_dd.k2x_conv_seq`). A visit whose fast path does not apply runs per request through the ordinary layer
call. `fullproj.fused_project` is now `project_rows` + `epilogue` (same kernels, same values).
- **Bit-identical to each request's own verify** (`test_sharedfwd.py`: logits, final hidden rows and drafter
  taps of every row, then ragged per-request rollbacks and 4 decode steps per request): 4 x 3, 2 x 3, 4 x 2,
  3 x 4 and 4 x 4, all PASS. Two kernel choices had to follow the per-request width, not the chunk size: the
  full-attention projection runs kernel A2 for every chunk when a request alone would (`seq_rows`), else
  kernel A. With `INKLING_MOE_K2E_HALF=4` (live), a 4-row request alone uses the 16-lane K2E, which differs
  from K2X in rare bf16 flips (E12); the 4-row shapes pass with it off.
- **Forward time** (`fable_bxr.py --modes thr,shared,wide`, ctx 1,024, median of 100; `research/results/
  shared-forward-e59.txt`; no two-stage head in any mode):

  | Requests x rows | Own threads and streams (`cycles`) | Shared forward | One wide sequence (E56 proxy) |
  |---|---|---|---|
  | 4 x 3 | 32.35 | **29.40 (-9%)** | 28.87 |
  | 4 x 2 | 27.69 | **22.73 (-18%)** | 19.94 |
  | 3 x 3 | 24.06 | 24.48 (+2%) | 22.62 |
  | 2 x 3 | 16.29 | 18.10 (+11%) | 17.13 |

  The per-request pieces cost ~0.5 ms over the wide proxy at 4 x 3. A shared forward pays from 4 requests,
  as E56 priced.
- **In serving it loses to `cycles` at 4 requests.** `INKLING_CONC_SHARED=N` (off by default) adds shared
  rounds to `cycles` mode: in a step with N+ requests whose next blocks can be given one width, the depth gate
  is decided before the forward, the group's blocks run as one shared forward on the engine thread (exact LM
  head), then each request's acceptance, rollback and next draft run in its own lane in parallel
  (`_run_verify_cycle_chain(verify_result=...)`). Copy cycles and narrower requests keep their own lane
  cycles. `INKLING_CONC_SHARED_W` picks the group width. Side server, `concurrency_bench.py` 4 requests, 3
  rounds, two interleaved passes (`research/results/shared-forward-e59-serving.txt`), aggregate tok/s:

  | Arm | Pass a | Pass b | Widths | ms per round: before / forward / after |
  |---|---|---|---|---|
  | `cycles:4:2` (production) | **237.5** | **236.3** | | |
  | shared, widest asked (`max`) | 210.6 | 217.2 | mostly 4 | 1.2 / 33.4 / 5.1 |
  | shared, at most 3 (`3`) | 224.0 | 226.4 | 3 | 1.3 / 27.5 / 4.7 |
  | shared, most asked (`mode`) | 223.9 | 229.1 | 2-4 | 1.3 / 28.8 / 5.0 |
  | shared, narrowest (`min`) | 225.0 | 223.3 | mostly 2 | 1.3 / 23.4 / 4.5 |

  - A shared round costs ~8.4 ms per request-cycle against `cycles`' ~9.0 (E54's log: 75.2 ms per 8.35
    cycles), but commits ~1.9 tokens per cycle against ~2.1. One width for the group discards each request's
    depth-gate choice. Each round also has ~6 ms of serial work: acceptance, rollback and the next draft run
    between forwards, where `cycles` overlaps them with other requests' verifies.
- **Ragged widths** (`INKLING_CONC_SHARED_W=own`, now the default of the switch): each request verifies its
  own gate's width (2-4 rows, up to `INKLING_CONC_SHARED_ROWS=16` rows per forward; wider copy blocks keep
  their own lane cycles). The sequence-aware conv kernels take per-row tables instead of a fixed SL
  (`postmix._rag_conv`, `moe_dd.k2x_conv_rag`), `sharedfwd.verify` takes blocks of any widths.
  - `test_sharedfwd.py 4 r 24` (widths 2-4 changing every round): with moe_dd on every block size
    (`INKLING_MOE_DD_ROWS=2 INKLING_MOE_DD_MIN=2 INKLING_MOE_DD_K2XMIN=2`, `INKLING_MOE_K2E_HALF=0`), 576 of
    576 arrays and all decode steps bit-identical. On the live settings a request diverges after ~11
    rounds: a 2-4-row block alone runs K1G, the shared block K1W, and those differ in rare one-ulp
    activation flips (5 values in 300 random 12-row blocks; E19's K1G was checked against K1, not K1W).
    The same holds for equal widths. Width 5+ blocks would also differ (their full-attention projection
    runs 4 + 1 rows alone, E58), hence the 2-4 limit.
  - Serving, 4 requests (`research/results/shared-forward-e59-ragged.txt`): `cycles` 236.5 / 232.0,
    ragged shared rounds 229.6 (warm-up round left out) / 225.8 tok/s. Tokens per request-cycle now match
    (2.10-2.19 against 2.14-2.18, within run spread). The rounds are no faster: ~36 ms per four request-cycles (before 1.2,
    forward 28-31, after 5.0), about what `cycles` takes per four.
- **The two levers, tried** (`research/results/shared-forward-e59-head2.txt`):
  - Two-stage head in shared rounds (`INKLING_CONC_SHARED_HEAD2`, default on with the switch): one screen
    over all rows, K-res per request (`head2.two_stage(segs=...)`), the exact head for requests head2 does
    not serve. Each lane builds its request's lazy exact logits in an armed scope and hands head2 its
    certificate at the cycle's acceptance (per thread, as `lanes:2` did on one thread): 8,000 of 8,000
    two-stage request-cycles certified, no redraws. Forward 28.2-31.2 -> 26.6-27.0 ms per round.
  - Batched drafting: not built. Profile of the work after the forward (ragged, exact head): each request's
    cycle takes 3.24 ms of wall time in its lane plus 0.85 ms of emission and scheduling, against 1.64 +
    0.32 ms for one cycle alone. Four in parallel take 4.9 ms per round, serially ~7.9. It is Python host
    work (acceptance read-back, rollback, the drafter's graph) contending under the GIL. oMLX's batched
    `draft(jobs)` would build one drafter graph instead of four, but its path (`draft_jobs`) skips the
    predraft and context copies, and the members' acceptance would then run serially on one thread: about
    what the parallel lanes cost now.
  - Serving, 4 requests: `cycles` 237.0 / 239.4, shared rounds with the two-stage head 235.4 / 232.2 tok/s
    (-1 to -3%). Per round: before 1.2, forward 26.8, after 4.9 ms.
- **Verdict:** at 4 requests a lockstep shared round matches `cycles` at best. The forward saves ~6 ms per
  four request-cycles, and the ~6 ms of host work between forwards (which `cycles` overlaps with other
  requests' verifies) gives it back. What would change that is overlapping the host work with a forward:
  two groups alternating (one group's acceptance and drafting while the other's forward runs), which needs
  8+ requests (two-request groups are slower than threads, table above). Everything stays off by default
  (`INKLING_CONC_SHARED` unset); production is unchanged.
  - Outputs sound in every arm (distinct 4-grams 0.97-0.99), no errors in the server logs.


**E60: shared rounds at 5-16 concurrent requests: whole-lane groups that take turns, +14-16% with 8 lanes
(2026-12-03).** E59's shared rounds were measured at 4 requests only. Sweep at 1-6, 8, 12 and 16 requests
(side servers, fresh data folders with `max_concurrent_requests` raised to 16 in the copy, `concurrency_bench.py`
1,024 tokens; `research/results/shared-forward-e60-levels.txt`). Aggregate tok/s, mean of rounds:

| Requests | `cycles:4:2` (production; 4-6 rounds) | `cycles:4:2` + shared | `cycles:8:2` | `cycles:8:2` + shared |
|---|---|---|---|---|
| 1 / 2 / 3 / 4 | 189 / 233 / 232 / 235 | 191 / 232 / 238 / 240 | | 193 / 232 / 240 / 239 |
| 5 | 219.5 | 230.2 | 230.7 | **251.2 (+14%)** |
| 6 | 227.2 | 248.0 | 232.4 | **261.8 (+15%)** |
| 8 | 226.9 | 250.9 | 232.9 | **263.8 (+16%)** |
| 12 | 224.4 | 241.9 | 227.4 | **254.8 (+14%)** |
| 16 | 226.8 | 252.3 | 226.2 | **258.3 (+14%)** |

- `cycles` is flat from 2 requests up (the GPU is saturated), so more requests only split ~230 tok/s.
- What changed in `omlx_hook/conc.py` (`INKLING_CONC_SHARED=N`, still off by default):
  - Groups are made of whole lanes (every request of a lane shareable, at most `INKLING_CONC_SHARED_ROWS=16`
    rows, at least N requests). A lane's drafter clone then serves members only or non-members only. Mixing
    them crashed at 5 requests: one request's draft switched the clone's cohort and rewrote another's
    drafter rows on the lane thread, unscheduled.
  - Up to `INKLING_CONC_SHARED_GROUPS=4` groups per step take turns. While one group's forward runs, the
    previous group's acceptance, rollback and next draft run in its lanes, which hides the ~5 ms of host
    work E59 left between forwards.
  - Each lane runs its members' post-forward cycles as one job and then schedules every array the engine
    thread may touch, including the emitted tokens' logprobs and the drafter rows of a member that left the
    group mid-step. Each of those was a cross-thread crash before the fix.
- 8 lanes alone add 0-5%. With shared rounds they matter: lanes of 1-2 requests pack into more groups, so
  more forwards alternate (1.6 groups per step, 4.6 requests per round, forward 35 ms, waiting 3.4 ms).
- At 1-4 requests `cycles:8:2` + shared equals production within noise (4 requests: one group, nothing to
  alternate with).
- Short request during two long ones: 0.47-0.53 s against 0.50-0.52. Temperature 0: concurrent outputs
  split from their solo runs at exactly the same characters as production (452 / 462 / 471 / 383; oMLX's
  join steps, E52), solo runs identical. Distinct 4-grams 0.87-1.00. No errors in any server log.
- **Past 16 requests** (`research/results/shared-forward-e60-32.txt`, cap raised to 32 in the side copies),
  aggregate tok/s: `cycles:8:2` without shared rounds 223.8 / 222.7 / 222.9 at 16 / 24 / 32 requests; with
  shared rounds (two runs, 4 rounds) 255.1 / 242.8 / 249.3 (+14 / +9 / +12%); 16 lanes with shared rounds
  247.8 / 249.2 / 244.2 (no better). The aggregate stays flat: the GPU peaks at ~255-265 tok/s around 6-8
  requests, and more requests only split it (32 requests: 8.3 tok/s each against 7.5 without shared rounds).
  Per round at these counts: 2.6 groups per step, forward 47-49 ms, waiting 4.5-4.8 ms. 24 requests is a
  little lower: 3 requests per lane pack less well into 16-row groups. Raising `max_concurrent_requests`
  above 8 admits more requests at once without raising total throughput, a latency and fairness choice.
- Production (3 Dec 15:55, owner's yes): `--max-concurrent-requests 16` on the serve line in the service script
  (the flag also persists `scheduler.max_concurrent_requests: 16` to `~/.omlx/settings.json`). Check: 16
  requests at once, 1,024 tokens each, 261.5 / 270.7 tok/s aggregate, prefill included
  (`research/results/prod-check-cap16.txt`); the log shows 14.4 requests per scheduler step over the run
  (the tails finish apart), so they ran together rather than 8 + 8 queued. No errors.
- Since the production switch, `tools/live_env.sh` exports `INKLING_CONC_SHARED=4`, and the A/B drivers source
  it: a baseline arm needs `INKLING_CONC_SHARED=0`.
- Production (3 Dec 14:17, owner's yes): `INKLING_CONC=cycles:8:2 INKLING_CONC_SHARED=4` in the service script
  and `live_env.sh`. `max_concurrent_requests` stays 8, so the gain applies at 5-8 requests. After the restart
  (wall-clock aggregate, prefill included, 1,024 tokens each, two passes, the first of each warming up;
  `research/results/prod-check-e60.txt`): 1 request 181 / 206 tok/s, 4 requests 211 / 256, 8 requests 253 /
  272 (E54's check: 1 request 188 / 202, 4 requests 246 / 240). Log: two-stage head on 6,830 shared
  request-cycles, all certified; no errors.


**E61: stock oMLX 0.8.4 at 2-32 concurrent requests: its batched MTP overtakes this hook from ~12 requests
(2026-12-03).** Side server, every `INKLING_*` switch off (`research/shared-forward/stock_conc.sh`;
`research/results/stock-conc-e61.txt`), production's model settings (MTP fixed depth 2), same
`concurrency_bench.py` as E60. Aggregate tok/s, mean of 2 rounds:

| Requests | Stock 0.8.4 | This hook (E60 config: `cycles:8:2` + shared rounds) |
|---|---|---|
| 2 | 130.8 | 231 (+77%) |
| 4 | 182.1 | 239 (+31%) |
| 8 | 219.8 | 263.8 (+20%) |
| 12 | 251.5 | 254.8 (tie) |
| 16 | 268.7 | 255.1 (-5%) |
| 32 | **408.6** | 249.3 (-39%) |

- Stock's 2- and 4-request figures match E48's (128-132, 182-192), so the setup reproduces.
- An empty `INKLING_KERNELS` is not stock: the drafter, acceptance, gate, two-stage head and concurrency
  modules read their own switches. A first run with only the kernels off (still +40% over stock at 2
  requests) is kept in the results file, marked discarded.
- Stock verifies all requests' blocks in one batched forward ([B, depth + 1]: 96 rows at 32 requests) and
  gets more efficient as B grows. This hook's shared forwards hold at most 16 rows, because its kernels are
  built for at most 16. So its aggregate is flat at ~250 tok/s past 8 requests.
- With the production cap at 16, the hook is ahead up to ~12 requests and 5% behind at 16. Next candidate:
  past ~12 requests, hand the batch to oMLX's own batched MTP (merged caches, ragged rollback, stock's fused
  kernels at B > 1), or let shared forwards grow past 16 rows on stock's kernels for those pieces.


**E62: past 12 requests, hand the batch to oMLX's batched MTP (`INKLING_CONC_BATCH=12`): +13% at 16 requests,
+72% at 32 (2026-12-03).** E61 found stock's batched MTP overtaking the hook from ~12 requests. First, the hook
with its concurrency module off (oMLX's batched path with this repo's kernels, drafter, acceptance and gate):
4 / 16 / 32 requests 180 / 284.7 / 426.5 tok/s, against stock's 182 / 269 / 409. So the batched path gains
~5% from the rest of the hook at B > 1 (the kernels fall back to oMLX's own at B > 1; the drafter
checkpoint and draft modules still apply). `omlx_hook/conc.py` now switches per scheduler step: at N or more
requests oMLX's own `advance` runs on the merged batch cache. On entering, the private row caches merge back
into the batch cache and the lane drafter clones write their cohorts back. While it runs, oMLX's
independent-verify flag is off and its draft clips are back on. Below N, cycles and shared rounds run as
before, extracting each request's cache from the merged one on first use. Side servers, cap 32 in the copies,
`concurrency_bench.py`, 2 rounds (`research/results/handoff-e62.txt`), aggregate tok/s:

| Requests | Hand-off at 8 | **Hand-off at 12** | E60 (production) | Stock 0.8.4 |
|---|---|---|---|---|
| 4 | | 245.5 (smoke) | 239 | 182 |
| 6 | 259.6 | 258.4 | 261.8 | |
| 8 | 242.2 | **265.1** | 263.8 | 219.8 |
| 10 | 253.0 | 254.7 | | |
| 12 | 267.2 | 263.8 | 254.8 | 251.5 |
| 16 | 286.5 | **288.4** | 255.1 | 268.7 |
| 24 | 394.1 | **392.9** | 242.8 | |
| 32 | 427.2 | **429.0** | 249.3 | 408.6 |

- At 8 requests cycles with shared rounds beat the batched path (265 vs 242). They tie at 10, and from 12 the
  batched path wins and keeps scaling. Threshold 12.
- A 24-token request joining 14 long ones (15 requests, batched mode): done in 1.64-2.38 s against 2.21-3.14 s
  with E60's config, aggregate 278-281 against 247-251. No errors in any arm. The mode switched in and out 100
  times in the threshold-8 arm without one.
- In batched mode the depth gate, the two-stage head and the shared forward are idle (oMLX verifies all rows
  at its batch policy's depth). Outputs are oMLX's batched-verify outputs: exact acceptance, near-tie splits
  as at any join (E52).
- Production (3 Dec 17:46, owner's yes): `INKLING_CONC_BATCH=12` and `--max-concurrent-requests 32` in
  the service script (`INKLING_CONC_BATCH=12` in `live_env.sh`). After the restart (wall-clock aggregate, prefill
  included, 1,024 tokens each, two passes; `research/results/prod-check-e62.txt`): 1 request 187 / 203 tok/s,
  16 requests 292 / 302 (with the cap-16 config 262 / 271), 32 requests 440 / 456. The log shows the batched
  mode entered at 12+ requests; no errors. GPU resources (`ioclasscount AGXResource`) with production idle:
  ~6-10k before, ~22.8k after the first 32-request batch. Across two more 32-request rounds (454-457 tok/s each)
  it peaked at ~25k and fell back to ~23.1k between rounds: a working set that plateaus, not a per-request leak
  (E31's leak was ~400k per worker).


**E63: oMLX's batched verify forward profiled; padding mid-sized expert blocks: +14-28% at 14-20 requests
(2026-12-03).** From 12 requests production runs oMLX's own batched MTP (E62). Whole forwards (`fable_bxr.py
--modes batch`, [B, 3] on a merged cache, ctx 1,024; `research/results/batched-e63.txt`):
- This repo's kernels change nothing at B > 1: every module steps aside (61.1 / 74.5 / 64.5 / 71.4 ms at 12 /
  16 / 24 / 32 requests, with or without them).
- A cliff: 4 / 8 / 14 / 20 requests 30.7 / 47.6 / 68.2 / 90.1 ms, then 22 requests 64.4. Per request the cost
  falls from 4.5 to 2.9 ms between 20 and 22 requests.
- Component cost in the chain (chaincost.py `--batch B`, new: B sequences on one merged cache; oMLX's own
  functions as targets), ms per forward at 16 / 24 requests: experts (`Inkling2Experts.routes`) **48.1 / 30.2**,
  sliding attention 8.9 / 13.4, loop-controller row matmuls 5.1 / 5.9, projections 3.5 / 5.6, loop messages
  3.4 / 3.6, LM head 0.8 / 1.6, the rest ~6.
- The experts are the cliff. Below `verify_experts.PAIRS_PER_EXPERT` x 128 = 512 routed pairs (64 rows) oMLX
  runs them pair by pair; at 36-63 rows nearly every expert is touched anyway, so that costs up to 1.4 ms
  per visit against ~0.95 on its batched path (`research/batched/expert_bench.py`, random top-8 routing):

  | Rows (pairs) | Per pair | Padded to 512 pairs | Forced sorted | moe_dd in 16-row chunks |
  |---|---|---|---|---|
  | 24 (192) | 681 us | 790 | 760 | 803 |
  | 36 (288) | 894 | 893 | 1,020 | 1,151 |
  | 48 (384) | 1,147 | **938** | 1,305 | 1,513 |
  | 60 (480) | 1,369 | **944** | 1,574 | 1,891 |
  | 72 (576) | 956 | 956 | 956 | 2,237 |

  (Lowering oMLX's threshold alone, "forced sorted", is slower below 512 pairs: MLX's own kernel choice
  inside `gather_qmm` follows the pair count too. The hook's moe_dd re-reads experts per 16-row chunk.)
- `exppad.py` (`INKLING_EXPERT_PAD=300`, off by default; installed by `conc.py`): a batched expert block of
  300-511 pairs is padded to 512 pairs with dummy rows that repeat already-routed rows (no new expert read),
  zero weights; their outputs are dropped. Each real row gets the arithmetic oMLX's batched path gives it at
  22+ requests. Row-exact (armed) blocks are left alone.
- Batched forward: 14 / 16 / 18 / 20 requests 67.9 / 74.6 / 83.1 / 90.1 -> **54.5 / 56.5 / 59.8 / 62.1 ms**;
  12 requests (288 pairs) unchanged.
- Serving (side servers, production config with and without padding, 2 rounds), aggregate tok/s: 12 requests
  269.4 / 268.6, **14: 281.0 -> 319.1 (+14%), 16: 288.7 -> 345.2 (+20%), 20: 292.4 -> 374.6 (+28%)**, 24 397.9
  / 403.8. No errors; distinct 4-grams 0.92-0.98.
- Production (3 Dec, owner's yes): `INKLING_EXPERT_PAD=300` in the service script and `live_env.sh`. After the
  restart (wall-clock aggregate, prefill included, two passes; `research/results/prod-check-e63.txt`): 1 request
  193 / 217 tok/s, 16 requests 364 / 365 (E62's check: 292 / 302), 32 requests 466 / 457. No errors since the
  restart; GPU resources back at the ~24k working set after 32 requests.
- What else the profile shows for B > 1: sliding attention (9-13 ms) and the loop controllers' row matmuls
  and messages (~9 ms) are next. The hook's single-sequence versions don't take a batch dimension.


**E64: batch-aware kernels for oMLX's batched forward: little left to take (2026-12-03).** After E63 the
batched forward at 16 requests costs ~56 ms: experts ~30, sliding attention ~9, loop controllers ~9 (row matmuls
5.1 + messages 3.4), projections 3.5, LM head 0.8, the rest ~5 (E63's chain profile).
- **Loop controllers** (`batchkern.py`, `INKLING_BATCH_KERNELS=loop`, off): oMLX's `_mix_messages_normed` uses
  its BF16 loop kernels up to 16 rows and per-row FP32 matmuls above (a limit meant for prefill chunks); a
  batched verify forward could take the BF16 kernels (each row on its own grid slot, the arithmetic a request
  alone gets). Batched forward ([B, 3], expert pad on, `research/results/batched-loop-e64.txt`): 8 / 16 / 24 /
  32 requests 46.50 / 56.24 / 64.65 / 71.48 ms without, 45.66 / 56.30 / 65.49 / 73.25 with. No gain: the
  per-row kernels re-read the controller weights for each row, while the FP32 path is a batched matmul that
  reads them once.
- **Sliding attention**: for B > 1 and few query rows oMLX already runs a dedicated batched flash-decode kernel
  (`gqa_flash_decode_attention`, left padding read in the kernel). 185 us per call at 16 requests = 11.6 us
  per sequence per visit, against ~8.75 us for this repo's single-sequence attention (E57). A batch kernel as
  efficient as that would save ~2 ms per forward at 16 requests (~4%) and ~3 ms at 24 (~5%). Not built.
- **Experts** (~30 ms at 16-24 requests since E63) are near the floor of reading every touched expert once
  (~25 ms at full bandwidth for ~120 of 128 experts x 48 visits).
- So in batched mode the remaining kernel headroom is ~5%. The levers that moved it were structural: the
  hand-off (E62) and the expert padding (E63).


**E65: 32-64 requests plateau at ~450 tok/s; where a batched step's time goes (2026-12-03).** Production config on
a side server (cap 64 in the copy; `research/results/batched-e65.txt`), aggregate tok/s over 2 rounds: 32 requests
431.6 / 429.1, 48 448.1 / 461.7, 64 451.5 / 450.0 (8 tok/s per stream). The cap of 32 sits at the knee.
- Batched-step split (`INKLING_CONC_BATCH_PROF=1`, diagnostic: syncs after the forward; hand-off lowered to 4 so
  8 requests run batched): at 8 requests a step is 65.6 ms, of it the forward (graph build + GPU) 53.8 and the
  rest (each request's acceptance, rollback, drafting, host work) 11.8. Over the window that reached ~32
  requests, ~129 ms per step: forward ~88, rest ~40.
- Two reasons the batched path loses to cycles and shared rounds below 12 requests:
  - Tokens per request-cycle ~1.85 (226 tok/s x 65.6 ms / 8) against ~2.15 with the depth gate: oMLX verifies
    every request at its fixed depth 2.
  - The rest runs serially between forwards (18-21% of a step at 8-11 requests, ~31% at 32). Lanes and shared
    rounds overlap the same work with other requests' forwards.
- The same serial rest is what flattens 32-64 requests at ~450.


**E66: the 8-12 request band: bigger shared groups don't amortize; oMLX's batched forward is the efficient engine
there (2026-12-03).** Between ~8 and 12 requests aggregate sits at ~255-270 tok/s (shared rounds below 12,
batched hand-off from 12).
- Shared forwards past 16 rows: with the module row caps raised (`INKLING_POSTMIX_ROWS`, `INKLING_FULLPROJ_ROWS`,
  `INKLING_MOE_ROWS`, `INKLING_PREPROJ_ROWS` = 32) `test_sharedfwd.py` stays bit-identical at 8 x 3, 10 x 3 and 8
  requests with ragged widths up to 32 rows (moe_dd K1W / ragged K2X fit 32 rows).
- But they don't amortize (`fable_bxr.py`, ms per forward, `research/results/wide-groups-e66.txt`):

  | Requests x 3 rows | One shared forward | Own threads (`cycles`) | oMLX batched forward (expert pad on) |
  |---|---|---|---|
  | 4 | 29.4 | 33.1 | 31.2 |
  | 6 | 47.3 | 48.8 | **41.2** |
  | 8 | 60.1 | 64.8 | **48.4** |
  | 10 | 72.0 | 81.0 | **56.8** |

  One 24-row shared forward (60.1) costs what two alternating 12-row groups do (2 x 29.4). Kernel A2 still runs
  4-row chunks that each re-read the weights, and the attention input stage, attention and o_proj run per
  request. oMLX's batched forward is ~20% cheaper per row at 18-30 rows.
- In serving the batched path still loses below 12 requests (E65): ~1.85 tokens per request-cycle without the
  depth gate against ~2.15, and 12-20 ms per step of acceptance, rollback and drafting serially after the
  forward. Estimate with both fixed at 8 requests: ~48 ms forward with the rest hidden and ~2.15 tokens, about
  +25-30% over today's ~265 tok/s; similar or more at 16-64 requests, where the serial rest is ~30% of a step.
  That needs the batched step split into two alternating halves, each on its own persistent merged cache
  (one half's acceptance and drafting while the other's forward runs), plus per-request widths inside oMLX's
  rectangular batched verify: a rebuild of oMLX's batched-step driver, not a kernel change. Not started. The
  raised row caps are not committed (no gain).


**E67: the batched-step driver rebuild, priced before building: it doesn't pay (2026-12-03).** E66 proposed
splitting oMLX's batched step into two alternating halves, so one half's acceptance and drafting would run
during the other's forward, and bringing the depth gate in.
- **Two halves cost more than they hide.** oMLX's batched forward is strongly sublinear in batch size (8 / 16 / 32
  requests 48 / 56 / 71 ms, E63/E66): the weights are read once per forward. Two halves of 32 cost 2 x 56 = 112
  ms of forward against 71 + ~40 serial today. At 16 requests the split costs 96 ms of forward to hide ~22.
  Not built.
- **Depth 3 in batched mode** (`INKLING_CONC_BATCH_DEPTH=3`, off: batch policies made in batched mode verify 3
  drafts): 12 / 16 / 32 requests 256.8 / 255.3, 327.9 / 324.1, 411.6 / 415.7 against depth 2's 257.9 / 255.9,
  328.7 / 322.6, 423.0 / 420.0; tokens per request-cycle 2.058 vs 2.041 (`research/results/batched-e67.txt`).
  No gain. Per-request logs also correct E65's estimate: batched mode already commits ~2.04 tokens per
  request-cycle (E65 derived ~1.85 from wall time), close to the gated lanes' ~2.15, so the depth gate has
  little to add there.
- **Where a batched step's time goes** (`INKLING_CONC_BATCH_CPROF=path`: cProfile of the engine thread over 300
  steps at 16 requests; inflated by the profiler):
  - waiting for the forward on the GPU, inside `_advance_group`: ~27 ms per step
  - building and submitting the forward graph: ~17 ms (host, partly overlapped with the GPU by overlap.py)
  - drafting the next blocks, `DFlashDrafter.draft`: ~9 ms, ~6 of it inside the call
  - per-request acceptance (`_verify_stochastic`), cycle code and rollback: ~5 ms together
  
  The serial work is a dependency chain: the next forward needs the drafts, which need the acceptance, which
  needs this forward. What is left is single-digit percent in oMLX's drafter and cycle code: the drafter's
  in-call sync, which a predraft-style asynchronous batched draft might remove, and per-row Python. Batched
  mode, 12-64 requests, stays as E62/E63 left it.


**E68: batched predraft: the batch's next blocks drafted before the host reads acceptance (2026-12-04).** The
host pass E67 left: in oMLX's batched step the drafter ran only after the acceptance read, the per-request cycle
code and the rollback, so its host build (~9 ms per step at 16 requests in E67's profile) sat on the serial path
with the GPU idle. A single-request cycle already avoids that (oMLX's predraft). `bpredraft.py`
(`INKLING_CONC_BATCH_PREDRAFT=1`, off; installed from conc.py, batched steps only) does it for the whole batch: a
fork of oMLX 0.8.4's `fused_batch._advance_group` that, right after building the acceptance graph, schedules it
alone and builds the drafter's batched forward for every row from all verify rows with lazy committed counts
and anchors (`DFlashDrafter._draft_batched(..., counts, commit=False)`, the call oMLX's own predraft makes for
one row). At the end of the step the queued blocks are adopted only if every request drafted and committed the
predicted count and token; otherwise (a dense redraw changed a count, a request finished or hit a stop) they
are dropped and the step drafts as before. Adoption depends only on the committed count and token, never on the
draft's draws, so outputs keep the target distribution.
- **Adoption:** 99.0-99.4% of steps (2768 / 2800 and 2782 / 2800); every drop was a changed count.
- **Throughput** (side servers on production settings, interleaved base / predraft arms, two rounds each,
  `research/results/batched-e68.txt`): 12 requests 268.1 -> 276.3 (+3.1%), 16 342.2 -> 349.7 (+2.2%), 32
  432.6 -> 436.5 (+0.9%). Smaller than the profile suggested: most of the drafter's host time is replaced by
  waiting for the forward, and at 32 the forward dominates.
- **Exactness:** `test_bpredraft.py` drives two copies of the real DSpark drafter (production INKLING_DRAFT
  options) with the same captures, greedy: oMLX's batched draft on the committed rows against predraft-and-adopt.
  Drafts, per-request bookkeeping and the attended ring window (keys, values, positions) are bit-identical at
  12 / 16 / 32 requests over 24 / 24 / 12 rounds, and a round predicted wrong on purpose is dropped and leaves
  both copies in step. (A predraft also writes the rejected verify rows into the ring, past each request's
  committed count; they are never attended and are overwritten as positions advance.) A server-level greedy
  comparison does not work here: two baseline runs of 16 simultaneous temperature-0 requests agree on only 5 of
  16 outputs, because batch membership per step depends on arrival timing (`tools/batched_greedy_check.py`,
  `research/batched/greedy_arms.sh`).
- **Per-request vectorization** (the rest of E67's host pass, ~5 ms per step at 16 requests in the profile):
  priced, not built. With the predraft, the cycle code now runs while the drafter's forward is on the GPU, so
  vectorizing it would mean forking oMLX's whole per-request cycle (`_run_verify_cycle_chain`: stop matching,
  clamps, stats, history) for at most ~1-2%.
- **Live** from 4 Dec (service script and `tools/live_env.sh`). Production check (`research/results/batched-e68.txt`):
  1 / 16 / 32 requests 196 / 204, 365 / 369, 462 / 461 tok/s (E63's check: 193 / 217, 364 / 365, 466 / 457); no
  tracebacks; AGXResource back to ~24.5k after the run.

**E69: batched verify attention with the K/V tile shared across a block's rows (2026-12-04).** E64's remaining
batched-mode headroom was sliding attention: oMLX's batched decode kernel (`kernels.gqa_flash_decode_attention`)
runs one threadgroup per (key-distance chunk, KV head, query row, sequence) and indexes its tile by distance from
the row's own key, so the 3 rows of a verify block stage three copies of the same keys, shifted by one: ~3x the
unique K/V bytes. `batchattn.py` (`INKLING_BATCH_KERNELS=attn`, via `batchkern.py`) is oMLX 0.8.4's kernel with
asserted text substitutions: one threadgroup per (chunk, KV head, sequence) stages BK + L - 1 keys per step and
gives every row its own simdgroup, which reads the shared tile at an offset of L-1-pos. Each row multiplies
exactly the tile oMLX's threadgroup for it would stage (same keys, same half conversion, same distance tiles and
online-softmax steps), so the result is bit-identical (`test_batchattn.py`: 168 of 168 cases, batches 1-32
with left padding, 2-4 rows, 9-2100 keys, sliding and full attention); keys a row does not see may hold real
values where oMLX staged zeros, with probability exactly 0 as there.
- **Per call** (3 rows, 1600 keys, sliding): 8 / 16 / 24 / 32 sequences 79.5 / 144.5 / 205.3 / 246.3 us -> 57.0
  / 97.6 / 135.1 / 164.9 (~650 GB/s of unique K/V at 16).
- **Batched forward** (`fable_bxr.py --modes batch`, 3 rows, 1k context, expert pad on): 46.6 / 56.3 / 64.7 /
  71.6 ms -> 46.2 / 55.1 / 62.4 / 67.9 (-1% / -2% / -3.6% / -5.3%).
- **Side servers** (production settings with E68's predraft, interleaved, two rounds each,
  `research/results/batched-e69.txt`): 12 requests 278.6 -> 281.0 (+0.8%, noise), 16 353.5 -> 352.9 (noise), 24
  406.1 -> 411.9 (+1.4%), 32 435.4 -> 441.9 (+1.5%); at 24 and 32 every shared-tile run beats every baseline run.
  Outputs are unchanged by construction (bit-identical attention).
- That closes E64's list: the experts are near their read floor, the loop controllers' FP32 path already
  reads their weights once (E64), and attention now runs near bandwidth.
- Live from 4 Dec (`INKLING_BATCH_KERNELS=attn` in the service script and `tools/live_env.sh`). Production check
  (temperature 1, 1024 tokens, two passes): 1 request 204 / 211 tok/s, 16 370 / 374, 32 466 / 467 (E68 check 196 / 204,
  365 / 369, 462 / 461); no tracebacks, predraft adoption 99%, AGXResource back to ~24.6k after the run.

**E70: split-K NVFP4 experts for oMLX's batched verify: +17% at 12 requests, +4-7% at 16-32 (2026-12-04).** E64 had
put the batched experts "near their read floor"; measured alone they were not. MLX's sorted gather_qmm (on M5 its NAX
`gather_qmm_rhs`, which already groups the pairs by expert) reads the touched experts at ~670 GB/s, while a dense NVFP4
matmul over all 128 experts' w13 reads at 940-948 GB/s (`research/results/batched-e70.txt`).
- `expsplit.py` (`INKLING_EXPERT_SPLITK=1`, off by default; installed by `conc.py` and `fable_bxr.py`): one
  threadgroup per (expert, 32 output columns) reads those weight rows once, decodes each NVFP4 code straight into NAX
  fragments and multiplies them with the expert's pairs (16 per fragment; more take another pass). K is split over
  4 simdgroups whose partials are added in threadgroup memory, and each lane loads its next chunk's codes and scales
  before working on the current one. The layout is oMLX's skinny NAX matmul (`nax_skinny_qmm.py`) with NVFP4 codes
  and an expert per grid row. Blocks of 256-511 pairs (12-21 requests) go to it unpadded instead of oMLX's per-pair
  path or E63's pad to 512.
- Per call (`test_expsplit.py`, chain of 48): w13 at 576 pairs 567 -> 428 us (~880 GB/s), w2 296 -> 242; at 384
  pairs 723 -> 407 and 491 -> 233. What mattered: the K split (S 4 beats 1, 2, 8) and the one-chunk-ahead load
  (-10%); 64 columns per simdgroup or 32 rows per weight pass did not help. Expert block per visit including routing
  at 288 pairs (12 requests): per-pair 896 us, padded 859, split-K 680.
- Batched forward (rows 3, ctx 1,024, production batch settings): 16 / 24 / 32 requests 55.1 / 62.2 / 67.9 ->
  **49.6 / 56.2 / 61.7 ms** (-9 to -10%).
- Not bit-identical to stock (summation order). The weights decode exactly as MLX's, products accumulate in FP32;
  expert outputs differ from stock's by at most ~one BF16 rounding step of the row's largest value (99.99% equal).
  Logits on real text (`test_expsplit_logits.py`, each arm in its own process): stock batched vs each request alone
  already differs by mean KL 1.2-2.4e-3, top-1 98.6-99.7%; split-K vs alone 1.0-1.3e-3, top-1 99.3-99.7%; split-K vs
  stock 0.7-3.0e-3. So split-K moves the logits no more than batching already does.
- Side servers on production settings, 4 runs per arm interleaved, aggregate tok/s: **12 requests 278.7 -> 325.8
  (+17%), 16 352.6 -> 378.0 (+7%), 24 409.4 -> 431.8 (+5.5%), 32 442.3 -> 460.8 (+4.2%)**; at every level every
  split-K run beats every base run. No tracebacks; distinct 4-grams 0.91-0.98; predraft adoption unchanged (~99%).
- Test pitfall: oMLX traces the batched forward once per shape, so a switch flipped inside one process replays the
  first arm's graph (the expert code is not re-entered); A/Bs need one process per arm.
- Live from 4 Dec (`INKLING_EXPERT_SPLITK=1` in the service script and `tools/live_env.sh`). Production check
  (temperature 1, 1024 tokens, two passes): 1 request 186 / 200 tok/s (single-request path, untouched: 24 pairs), 12
  requests 322 / 335, 16 398 / 397 (E69 check 370 / 374), 32 492 / 487 (466 / 467). No tracebacks, predraft
  adoption 99%, AGXResource back to ~22.5k after the run.

**E71: the batched hand-off moved from 12 to 8 requests: +5% at 8, +20% at 10 (2026-12-04).** E62 set the hand-off at 12
because cycles with shared rounds beat oMLX's batched path at 8 requests (265 vs 242 tok/s) and tied at 10. The batched
path has since gained E68 (predraft) and E70 (split-K experts), so the comparison was rerun.
- Below 256 pairs (8-10 requests x 3 rows x 8 experts = 192-240) E70's kernel did not run. Expert block per visit
  including routing (oMLX per-pair / padded to 512 / split-K unpadded): 96 pairs 467 / 602 / 444 us, 192 pairs 770 /
  786 / 617, 240 pairs 893 / 850 / 663. So the arms lower its minimum to 128 pairs (`INKLING_EXPERT_SPLITK_MIN=128`).
- Side servers on production settings, arms interleaved, 4 runs each (`research/results/handoff-e71.txt`), aggregate
  tok/s at 6 / 8 / 10 / 12 requests:

  | Hand-off | 6 | 8 | 10 | 12 |
  |---|---|---|---|---|
  | 12 (production) | 261.0 | 264.2 | 254.7 | 328.3 |
  | **8** | 259.2 | **277.8** | **306.3** | 332.0 |
  | 6 | 237.0 | 272.8 | 308.1 | 332.5 |

  At 6 requests cycles still win (-9% batched); from 8 the batched path does. At 8 and 10 every hand-off-8 run beats
  every production run. The old dip at 10 requests (255, below 8's 264) is gone: 8 -> 10 -> 12 now rises 278 -> 306 -> 332.
- No tracebacks; the mode switched in and out at every level change in the hand-off-8 arms. Distinct 4-grams 0.91-0.99.
- The lower minimum also sends short prefill chunks (16-31 tokens, 128-255 pairs) to the split-K kernel; 32-127-token
  chunks already went there under E70 (prefill is never row-exact).
- Live from 4 Dec (`INKLING_CONC_BATCH=8 INKLING_EXPERT_SPLITK_MIN=128` in the service script and
  `tools/live_env.sh`). Production check (temperature 1, 1024 tokens, two passes): 1 request 191 / 218 tok/s, 8
  requests 299 / 293, 10 326 / 328, 16 399 / 400. Batched mode entered at 8 requests; no tracebacks; AGXResource
  ~12.4k after the run.

**E72: split-K experts for shared rounds (4-7 requests): no headroom, not built (2026-12-04).** Below 8 requests
production runs cycles with shared rounds of up to 4 requests (6-16 rows, 48-128 pairs) on this repo's moe_dd kernels
(K1W, then K2X with the short conv folded in), bit-identical to a request verified alone. E70's kernel was timed against
K1W at those sizes (mid-stack layer, random top-8 routing, chain of 48), us per visit:

| Rows (pairs, experts) | K1W (live) | Split-K w13 alone | Split-K + sort + SwiGLU + unsort |
|---|---|---|---|
| 6 (48, ~40) | 149 (800 GB/s) | 145 | 188 |
| 8 (64, ~54) | 198 (797 GB/s) | 199 | 271 |
| 12 (96, ~66) | 249 (778 GB/s) | 234 | 293 |
| 16 (128, ~88) | 332 (810 GB/s) | 307 (875 GB/s) | 354 |

- K1W already reads its distinct experts at ~800 GB/s; MLX's sorted gather, which E70 replaced, ran at ~670. The
  split-K matmul alone is 0-8% faster, and the sort, SwiGLU and unsort around it make it slower at every size.
- A fused version (SwiGLU in the epilogue, act written unsorted) could save at most ~15-25 us per visit at 12-16 rows,
  ~1 ms of a ~30 ms shared forward (~3%), and would end the shared rounds' bit-identity with single-request verify.
  Not built.

**E73: above 32 requests after E68-E71: the plateau is ~460 tok/s and 32 now reaches it; the cap stays 32
(2026-12-04).** E65 measured 32 / 48 / 64 requests at ~430 / ~455 / ~451 tok/s with the cap raised to 64. Rerun with
everything since (side servers on production settings, 2 rounds, `research/results/cap64-e73.txt`), aggregate tok/s:

| Requests | Cap 32 (production) | Cap 64 | Per stream at cap 64 |
|---|---|---|---|
| 32 | 454.9 / 453.7 | 461.0 / 459.8 | 16.0 |
| 48 | 401.2 / 398.4 | 456.2 / 466.3 | 10.7 |
| 64 | 409.6 / 414.1 | 467.6 / 459.8 | 8.2 |

- With a cap of 64, 32-64 requests all sit at ~460: past 32 more requests add no throughput (E65's serial per-step
  rest), and the knee has moved down to 32.
- Cap 32 loses ~12-15% at 48 and 64 in this bench only because every request is 1,024 tokens: the first 32 finish
  together and the rest run as a partly filled batch. Under steady traffic the queue refills each slot as it frees,
  keeping 32 active at ~455. A cap of 64 would halve each stream's speed (16 -> 8 tok/s) and only shorten bursts of
  equal-length requests. The cap stays at 32. No tracebacks in either arm.

**E74: the rest of the batched expert block fused into the split-K kernels: +1-2% at 8-32 requests (2026-12-04).**
Around E70's two matmuls oMLX's sorted path runs an argsort, an inverse argsort, a gather of the input rows, the
expert boundaries (twice), the tensor-scale gather and cast, the softcapped SwiGLU and an unsort gather.
- `expsplit.fused_routes` (`INKLING_EXPERT_SPLITK_FUSE=1`, off by default): one argsort and the boundaries once;
  gate/up reads its rows through the sort order and applies the NVFP4 tensor scale and the softcapped SwiGLU in its
  epilogue (each lane holds adjacent gate/up column pairs), with `_softcapped_swiglu`'s rounding points; down writes
  each pair to its unsorted position. **Bit-identical to E70's path** (`test_expsplit_fused.py`: 100% equal at 192-768
  pairs), so no new quality question.
- Expert block per visit (routes + moe_sum, chain of 48): 192 pairs 592 -> 549 us, 288 690 -> 644, 576 760 -> 703,
  768 779 -> 718 (-6 to -8%). In the whole batched forward the removed kernels partly overlapped other work: 8 / 16 /
  24 / 32 requests 39.4 / 48.6 / 56.1 / 61.7 -> 38.9 / 48.0 / 55.5 / 61.1 ms (-1.2%, both reps).
- Side servers, 4 runs per arm interleaved (`research/results/fused-e74.txt`): 8 requests 274.9 -> 280.5 tok/s
  (+2.0%), 16 380.1 -> 384.6 (+1.2%), 32 457.2 -> 466.3 (+2.0%). Small, same sign at every level; no tracebacks.
- Live from 4 Dec (`INKLING_EXPERT_SPLITK_FUSE=1` in the service script and `tools/live_env.sh`). Production check
  (temperature 1, 1024 tokens, two passes): 1 request 201 / 206 tok/s, 8 requests 294 / 292, 16 405 / 407 (E70 check
  398 / 397), 32 490 / 488 (492 / 487). No tracebacks; AGXResource back to ~22.3k after the run.

**E75: hand-off at 7 requests: a tie, the hand-off stays at 8 (2026-12-04).** With E74 live, side servers on production
settings, 4 runs per arm interleaved (`research/results/handoff7-e75.txt`), aggregate tok/s at 6 / 7 / 8 requests: hand-off 8
(production) 260.0 / 261.4 / 282.3, hand-off 7 259.4 / 263.1 / 282.4. At 7 requests cycles with shared rounds and the batched
path are within noise (+0.6%, ranges overlap). No tracebacks.

**E76: Inkling 2 Small on oMLX 0.8.4: stock numbers, where its decode time goes, and which pieces of the Mini stack
carry over (2026-12-04).** Side servers only (`research/small/small_arms.sh`: :8011, each arm its own data folder with
copied settings edited in place, Mini unpinned so the side server doesn't preload it); standalone tools on Small
through `INKLING_MODEL=Inkling-2-Small-oQ4e` in `decode_bench.load()` (new, off by default). Production untouched.
- **What Small is** (`config.json`, shard headers): 48 plain layers (no `loop_config`: 40 sliding, 8 full attention),
  hidden 4,608, 48 query / 8 KV heads of 128, 384 routed NVFP4 experts (intermediate 2,304, top 8), 8-bit affine
  projections, 8-bit LM head. Weights 338 GB: experts w13 220 GB + w2 110 GB, attention projections 4.8 GB, LM head and
  embedding 1 GB each, router 0.34 GB. **The drafter is DSpark, not an MTP chain** (E39 was wrong): `mtp.safetensors` has
  Mini's drafter layout (block 8, Markov head rank 256, `target_layer_ids`) with 5 BF16 layers at hidden 4,608 (3.4 GB;
  Mini: 3 layers, 0.6 GB), and oMLX runs it through the same `Inkling2DSparkModel`. Per decoded row Small reads ~13.1 GB
  (experts 6.9, projections 4.9, LM head 1.0, router 0.3): ~16 ms at 800 GB/s.
- **Loading.** oMLX lists HF-cache models itself (`model_discovery`, `hf_cache_enabled`; `--model-dir ~/models` is
  empty); the id is `mlx-community--Inkling-2-Small-oQ4e`, and `~/.omlx/model_settings.json` already had an entry (MTP on,
  adaptive max depth 4, not pinned). Load ~30 s from page cache, 320.8 GB resident; with production's Mini (16.7 GB)
  the machine sat at ~24% free. iogpu wired limit 480 GiB. Only one copy of Small fits: every Small process went
  through the GPU lock, one at a time.
- **A standalone process must wire the weights.** oMLX's server calls `mx.set_wired_limit`; `decode_bench.load()` did
  not, and unwired Small paged on every step (chaincost: 3.5 s per 1-row block instead of 22 ms) and pushed ~13 GB of
  production's GPU buffers into the compressor (its RSS fell from 16.7 to 4.9 GB; footprint unchanged, so they come
  back on its next request). Stopped at once. `load()` now sets the wired limit when `INKLING_MODEL` is given
  (`INKLING_WIRED_GB`, default 400, capped by `iogpu.wired_limit_mb`), and `research/small/memguard.sh` kills a run
  if production's resident memory drops or free memory runs out. Wired, a decode step is 22.1 ms.
- **Stock 0.8.4 on Small** (`concurrency_bench.py --model mlx-community--Inkling-2-Small-oQ4e`, 1,024 tokens, temperature
  1, two rounds; round 0 of the 1-request level is the code prompt, round 1 prose; `research/results/small-e76.txt`),
  aggregate tok/s:

  | Requests | MTP as configured (adaptive, max depth 4) | MTP fixed depth 2 | MTP off |
  |---|---|---|---|
  | 1 | 52.3 / 44.3 | 55.2 / 42.3 | 44.3 / 43.8 |
  | 8 | 100.2 / 108.0 | 95.7 / 95.9 | |
  | 16 | 136.3 / 138.8 | 112.5 / 111.5 | |
  | 32 | 160.4 / 167.6 | 126.7 / 126.7 | |

  - One request: MTP gives +25% on code and nothing on prose. A fixed-depth-2 cycle is 41 ms of backbone for 2.38
    tokens (430 cycles, 76% acceptance), 1.86x a 22 ms decode step (Mini: ~1.3x): each verify row brings mostly new
    experts, ~7 ms of them.
  - From 8 requests oMLX's batch policy (`batch_policy.py`: MTP's tokens per ms at its best depth against plain batched
    decode, park unless 3% ahead) **parks batched MTP**: at 8 rows plain decode was 63-72 ms per step, at 16 104-108,
    at 32 164-179, and the cooldowns double to 2,048 tokens. So stock Small's batches run almost entirely without MTP;
    forcing depth 2 costs 8-23%. Distinct 4-grams 0.93-1.0 (one 0.77, a repetitive but coherent reply at 16).
  - oMLX's batched decode MMA kernel (`batched_decode_qmm.py`) fails inside `mx.compile` for Small's in_proj shapes
    (N 15,152 and 13,104 at 7-11 rows: "Attempting to eval an array during function transformations") and falls back
    to stock qmm: a stock-oMLX bug that costs Small a fast path for its 4.8 GB of projections at small batches.
- **Where a forward goes** (chaincost.py on Small, stock, ctx 1,024, `research/results/small-e76.txt`). Base 22.27 ms
  synced / **18.39 pipelined** for a 1-row step, 37.00 / **32.75** for a 3-row verify block. In-chain cost, ms per
  block (1 row / 3 rows): routed experts (`Inkling2Experts.routes`, 48 calls) **8.23 / 20.22**; projections (`_linear`:
  in_proj, o_proj, the full layers' q/k/v; 113 calls) **5.00 / 6.65**; router + top-k 1.32 / 1.37; sliding attention
  (`banded_sink_attention`) 1.10 / 2.20; LM head 1.06 / 0.93; KV append 0.70 / 0.12; short convs, norms, qkv post,
  attention-residual mix together ~1.7. A dependent tiny kernel costs 2.2-5 us.
  - The experts are 45% of a decode step and 62% of a verify block, and already run near bandwidth: 6.9 GB in 8.2 ms
    (~840 GB/s) at 1 row; 20.2 ms at 3 rows is ~20 distinct experts per layer at the same rate. Projections ~950 GB/s.
    A 1-row step is within ~12% of its byte floor. Single-request headroom is therefore not in the kernels: it is the
    ~8 ms per cycle outside the verify forward (41 ms server cycle against 32.75 pipelined: drafting with a 3.3 GB BF16
    drafter, sampling, host), and how many verify rows a cycle pays for.
- **The batched pieces fit Small's guards.** `expsplit.supported()`: NVFP4 group 16, BF16 input, no biases, N % 32, K % 64
  (w13 4,608 x 4,608, w2 4,608 x 2,304). `batchattn.ok()`: 48 / 8 heads, group 6 <= 8. `bpredraft.py` is generic too (a
  fork of `fused_batch._advance_group` around `DFlashDrafter._draft_batched`), but it needs `conc.py`'s batched driver,
  whose single-sequence side is Mini-only: not tried. `exppad.py` is moot: oMLX's per-pair threshold scales with the
  expert count (`PAIRS_PER_EXPERT` 4 x 384 = 1,536 pairs), so **every batched block up to 64 requests runs oMLX's
  per-pair expert path on Small**, and E70's `routes()` hook already sends 128-1,024 pairs to split-K unpadded.
  New: `INKLING_BATCH_ONLY=1` in `omlx_hook/sitecustomize.py` installs `batchkern` / `expsplit` without `conc.py`
  (off by default; ignored when `INKLING_CONC` is set, as in production).
- **Exactness on Small** (`research/small/checks.sh`): shared-tile attention bit-identical at 48 query heads (168 of 168
  cases; per call 8 / 16 / 32 sequences 82.5 / 152.7 / 265.1 -> 59.9 / 104.0 / 190.2 us; `TEST_HQ=48 test_batchattn.py`).
  Split-K on Small's real experts: 99.99% of outputs equal to MLX's sorted gather, max 5.2e-3 of the row's largest
  output (one BF16 step is 3.9e-3); per call at 768 pairs w13 5,261 -> 4,025 us (stock 749 GB/s), w2 3,028 -> 2,007.
  E74's fused block equals E70's path at 192-576 pairs and differs once by 2.6e-4 at 768 (bit-identical on Mini).
  Logits (`test_expsplit_logits.py 16 32`, E70's path): split~stock mean KL 6.1e-4 / 1.1e-3 at 16 / 32 requests, top-1
  100% / 99.65%, against stock~single 4.9e-4 / 7.3e-4: within what batching already moves, as on Mini.
- **Batched forwards** (`fable_bxr.py --modes batch`, ctx 1,024, one process per arm), ms per forward:

  | Requests | 3 rows: stock | + shared-tile attention | + split-K (fused) | both | 1 row: stock | split-K |
  |---|---|---|---|---|---|---|
  | 8 | 137.0 | 136.5 | 118.8 (-13%) | 118.3 | 69.1 | 68.9 (64 pairs: not engaged) |
  | 16 | 233.4 | 231.8 | 179.1 (-23%) | 177.5 | 108.4 | 101.7 (-6%) |
  | 32 | 405.6 | 401.7 | 257.0 (-37%) | **253.4 (-38%)** | 176.3 | 151.5 (-14%) |

  Stock's verify block costs 2.0-2.3x a plain decode step, which ~2.0-2.4 tokens per cycle cannot repay: hence the
  parking. With split-K it costs 1.7x. Attention is a small share on Small (-0.4 to -1%), unlike Mini's +1.5%.
- **Split-K misses 8 of 48 layers.** `research/small/splitk_layers.py`: layers 0-7 never reach it. oMLX 0.8.4 loads their
  experts as affine 4-bit, group 64, with biases (`ExpertProj.mode` "affine"), although the shards hold NVFP4 for
  every layer; `supported()` declines them. Why the loader does that was not traced. The first 8 layers are a sixth
  of the expert bytes, so an affine variant of the split-K kernel is worth roughly another 30 ms of the 253 at 32
  requests (estimate from the per-layer saving, not measured).
- **Serving** (side servers, Small's own MTP settings unless noted, two rounds per arm, arms in sequence; stock = the
  two stock runs above plus an interleaved stock arm), aggregate tok/s:

  | Requests | Stock (4 runs) | Split-K + attention (sk) | sk at fixed depth 2 | Stock at fixed depth 2 |
  |---|---|---|---|---|
  | 1 | 52.3 / 44.3 (code / prose) | 56.7 / 46.1 | | 55.2 / 42.3 |
  | 8 | 104.4 (100.2-108.0) | 105.4 (103.2, 107.6) | 106.9 | 95.8 |
  | 16 | 137.1 (136.3-138.8) | **142.6 (+4.0%)** (140.2, 144.9) | 137.2 | 112.0 |
  | 32 | 162.7 (156.1-167.6) | **184.0 (+13.1%)** (184.9, 183.0) | 178.6 | 126.7 |

  At 16 and 32 every sk run beats every stock run; 8 is a tie and 1 request is untouched (24 pairs, below the
  kernel's minimum). With split-K oMLX keeps batched MTP at 32 (no park) and still parks it at 8 and 16 (10 parks):
  its own measured comparison, so the result is the better of the two modes at each size. Forced depth 2 with split-K
  is +12 / +22 / +41% over forced depth 2 stock. No tracebacks besides the stock `batched_decode_qmm` fallback;
  distinct 4-grams 0.94-1.0; AGXResource back at ~22.4k after every stop.
- **Drafter options on one request** (fixed depth 2; `INKLING_DRAFT=fuse,head4,fold8,layers4,accept` and the
  32,768-token shortlist, all generic DSpark hooks that installed on Small without changes): code 57.8 vs 55.5 / 55.2,
  prose 46.2 vs 42.0 / 42.3 (+4% / +10%, one run per prompt per arm). The backbone cycle falls from 41.1 to ~38.0 ms,
  partly given back by acceptance (code 2.34 vs 2.48 tokens per cycle): the 4-bit drafter and a shortlist built from
  Mini's outputs are not tuned for Small. Promising; needs a real chat A/B.
- Tools added: `INKLING_MODEL` / `INKLING_WIRED_GB` in `decode_bench.py` (so chaincost, fable_bxr, the tests take
  Small), `concurrency_bench.py --model / --out`, `TEST_HQ` in `test_batchattn.py`, the `chaincost.py` fix for targets
  that return None (oMLX's `attn_res_fused`), `research/small/{small_arms.sh, profile.sh, checks.sh, memguard.sh,
  splitk_layers.py}`. Nothing changed in production; no switch is on by default.
- **Plan for the Small port, ranked by expected value per effort:**
  1. **Serve Small with split-K + shared-tile attention** (`INKLING_BATCH_ONLY=1 INKLING_EXPERT_SPLITK=1
     INKLING_EXPERT_SPLITK_MIN=128 INKLING_EXPERT_SPLITK_FUSE=1 INKLING_BATCH_KERNELS=attn`): measured +4% at 16 and +13%
     at 32 requests, nothing lost at 1-8. Ready whenever the owner decides to serve Small (a production change: the
     owner's call; memory allows it beside Mini, ~120 GB free with both resident and 32 requests).
  2. **Split-K for affine 4-bit experts** (layers 0-7, a sixth of the expert bytes): the decode step of the existing
     kernel plus biases; estimated another ~10-12% of the batched forward at 32 requests. Small kernel work.
  3. **Drafter options for Small** (`INKLING_DRAFT`, shortlist): +4-10% on one request in a first look; needs an A/B
     on chat_bench, a shortlist built from Small's own outputs, and a check of `layers4`'s acceptance cost (maybe 8-bit
     draft layers instead). The drafter is DSpark, so the rest of the single-request stack's drafting side
     (`draftfuse`, `accept`, `INKLING_ACCEPT_BLOCK`, `copyk`) installs as is; the gate (`INKLING_GATE`, E13/E26)
     needs thresholds refit for Small.
  4. **Single-request host and cycle overhead**: ~8 ms of a 41 ms cycle sits outside the verify forward. `overlap.py`
     is opted in on looped checkpoints only; porting its graph-submit overlap to the plain layer loop is the next
     single-request lever after the drafter. The kernels themselves have little to give at batch 1 (experts ~840 GB/s,
     projections ~950 GB/s; a 1-row step within ~12% of its byte floor).
  5. **Depth on Small**: a verify row costs ~7 ms (mostly new experts), against ~1 ms on Mini, so fewer, better rows
     pay: the depth gate refit, and in batched mode an expert-aware depth (rows whose drafts route to experts the batch
     already reads are nearly free).
  6. **oMLX upstream**: the `batched_decode_qmm` compile failure for Small's projection shapes, and the loader's affine
     experts on layers 0-7, are worth reporting once understood.
  Not worth porting: Mini's single-sequence kernels (loopmix, preproj, fullproj, postmix, attnres, attnfuse, vattn)
  are loop-specific or win on Mini's small hidden size; moe (K1G/K2E) would face experts already at ~840 GB/s.

**E77: the projections and loop-controller matmuls in the batched forward: ~5-7 ms of headroom, half of it cheap
(2026-12-04).** Measurement only, nothing changed in production. E64 had judged these pieces near their floor from a
time budget; E70 showed that the experts were not, so this checks them by bandwidth. Production's batch pieces on (expert
pad, shared-tile attention, fused split-K experts), [B, 3] on a merged cache, ctx 1,024
(`research/results/projbw-e77.txt`).
- **Re-profile** (chaincost.py `--batch B`, now installing the live batch pieces; new target `gqa`), ms per forward at
  8 / 16 / 32 requests, forward 37.8 / 46.6 / 60.5 ms synced: experts 17.3 / 21.3 / 27.2, batched sliding attention
  3.8 / 5.7 / 11.7, all QuantizedLinear calls 4.6 / 6.0 / 7.7 (LM head 0.5 / 1.1 / 1.4 of it), FP32 row matmuls
  (router, loop messages) 4.6 / 4.0 / 3.6, the rest ~6-10. The loop messages cost little besides their two matmuls.
- **Bandwidth** (`research/batched/proj_bw.py`: every `_linear`, `_row_matmul` and other QuantizedLinear call of one
  forward recorded, then replayed per group as a dependent chain on each layer's own cold weights):
  - The projections are 8-bit affine g64. MLX's multi-row qmm reads them at 70-360 GB/s; the same weights at one row
    (qmv) at 240-1,030 GB/s. At 16 requests the QuantizedLinear calls take ~6.9 ms per forward against ~3.2 at the
    one-row rate; at 32 requests ~8.7 against ~3.2. The LM head is fine up to 48 rows (760-810 GB/s) and halves at
    96 (400 GB/s, 1.23 ms against 0.49).
  - The small ones (k/v 1056 x 2304, the in_proj slices of 1024 rows, 2.5 MB) are bound by a ~10 us cost per call
    even at one row; at 48-96 rows they take 19-38 us. A sliding layer's loop-mixed visit runs in_proj as four
    `_row_slice` calls (q 3072, k 1024, v 1024, the rest 3480 rows, each its own input): 123 us at 16 requests for
    21 MB, against 78 us for the unmixed visit's single in_proj call.
  - The FP32 row matmuls are not bandwidth-bound at all: the router (`[R, 2304] @ [2304, 128]`, 1.2 MB) takes 48-59
    us at 20-25 GB/s, and the loop messages' down projection (`[6, R, 2304] @ [6, 2304, 64]`, 3.5 MB) 55-68 us. BF16
    does not help the down projection, and layout does not help either (contiguous weights, transposed product).
    Both have only 64-128 output columns, so MLX's GEMM gets a handful of threadgroups that each walk K = 2304 alone.
- **Candidates** (`research/batched/proj_alt.py`, same recorded calls):
  - oMLX's NAX skinny qmm (`nax_skinny_qmm`, 9-48 rows, 8-bit supported; oMLX runs it only for armed Qwen verify
    calls) is no fix: 0-20% faster on most groups at 8-16 requests (q_proj slower at 8), ~0.45 ms per forward in
    all; slower at 32 (two 48-row passes). Outputs match stock to BF16 rounding. It
    needs N % 32 == 0, which in_proj (8600) and q_proj (6552) are not (priced with a stock tail).
  - Splitting K in plain MLX ops (a batched matmul over K/S chunks and a sum, FP32) cuts the router 48-59 -> 16-23 us
    and the down projection 57-68 -> 21-25 us at all three sizes; max difference ~1e-6 relative (another FP32
    summation order). That alone is ~3.2 / 2.1 / 2.0 ms per forward at 8 / 16 / 32 requests (8 / 4.5 / 3.3%). The
    gates matmul (64 x 4608) is already fine and gets slower split.
- **For the next round, by size and cost:**
  1. Split-K FP32 router and loop down projection: ~2-3 ms per forward, an afternoon (plain MLX ops already get most
     of it; one small kernel would get the rest). Needs a logits check like E70's, since the router's FP32 sums change
     order (top-8 ties could flip; batching already moves logits by about the same).
  2. One kernel for a loop-mixed visit's four in_proj slices (one launch, one pass over 21 MB, each column range with
     its own input) and for the full-attention layers' q/k/v: ~1.5-2.5 ms at 16 requests.
  3. An E70-style 8-bit dense kernel for 24-96 rows reading at ~900 GB/s: the rest of the projections' ~3.7 ms (16
     requests) to ~5.5 ms (32), less what (2) takes. E70-sized.
  So E64's "~5% left" was low: about 5-7 ms of a 38-61 ms forward (12-15%) sits in these pieces, before attention
  (11.7 ms at 32 requests, which grows with the batch) is looked at again.


**E78: split-K FP32 row matmuls in the batched forward: forward -11 / -7 / -5% at 8 / 16 / 32 requests, serving
+5.5 / +2.6 / +0.9% (2026-12-04).** E77's item 1. `rowsplit.py` (`INKLING_ROWMM_SPLITK=1`, off by default; installed
by `omlx_hook/conc.py` and `fable_bxr.py`) replaces oMLX's `_row_matmul` for the router logits (`[R, 2304] @
router_weight.T`) and the loop messages' down projection (`[6, R, 2304] @ [6, 2304, 64]`): K split 16 ways in plain MLX
ops (x as [.., S, R, K/S], the weights as a [.., S, K/S, N] view, one batched matmul, a sum over S). FP32 throughout,
another summation order (`research/results/rowsplit-e78.txt`).
- Armed only inside oMLX's batched backbone call (`_call_backbone_captured` with [B, L] inputs, B > 1, L <= 8), for
  17-1024 rows. The first version went by row count alone: a 1,024-token prefill chunk is a 1,024-row router call, so
  the prompt's whole cache changed and the logits test failed (split~stock KL 5.5-6.8e-3, 5x batching's own drift)
  although every call matched stock to ~1e-6. Prefill now keeps stock.
- Unit (`test_rowsplit.py`, the layers' own weights): max difference 1.0-2.0e-6 of the row's largest output, the
  router's top-8 set unchanged in every row; per call the router 45-52 -> 14-23 us, the down projection 56-66 -> 20-28
  us at 24-96 rows. The gates matmul (K = 64) stays stock.
- Logits (`TEST_SWITCH=INKLING_ROWMM_SPLITK test_expsplit_logits.py`, which now takes the switch to test): split~single
  KL 1.35 / 1.28 / 1.25e-3 against stock~single 1.85 / 1.13 / 1.31e-3 at 8 / 16 / 32 requests; top-1 agreement
  99.5-100%. PASS.
- Batched forward ([B, 3], one process per arm, 2 rounds agreeing to 0.1 ms): 8 / 16 / 32 requests 39.7 / 48.4 / 60.7
  -> **35.2 / 45.1 / 57.4 ms**, more than E77's per-call estimate (4.5 / 3.3 / 3.3 ms against 3.2 / 2.1 / 2.0).
- Serving (side servers, production settings with and without, interleaved, 2 rounds each): 8 requests 277.0 ->
  **292.3 tok/s (+5.5%)**, 16 379.6 -> **389.4 (+2.6%)**, 32 460.2 -> 464.5 (+0.9%). At 32 requests the step's
  non-forward part (E65: ~40 of ~129 ms) and the plateau dilute it. No errors; distinct 4-grams 0.92-0.99 (base
  0.95-0.99; E63 saw 0.92-0.98).
- Live from 4 Dec (owner's yes): `INKLING_ROWMM_SPLITK=1` in the service script and `live_env.sh`. Production check
  (`research/results/prod-check-e78.txt`, wall-clock aggregate, prefill included, two passes): 1 request 191 / 206 tok/s,
  8 requests 311 / 316 (E71's check 299 / 293), 16 408 / 421 (E74's 405 / 407), 32 493 / 489 (E74's 490 / 488).
  No errors.
- Left from E77: one kernel for the loop-mixed in_proj slices and q/k/v (item 2), an 8-bit dense kernel for 24-96
  rows (item 3). A fused split-K kernel (one launch instead of a matmul and a sum) might take the router and down
  projection from ~20 us to ~10.


**E79: fused 8-bit attention projections in the batched forward: forward -3 / -5 / -2% at 8 / 16 / 32 requests,
serving +2.8 / +3.9 / +0.7% (2026-12-04).** E77's item 2. `projfuse.py` (`INKLING_PROJ_FUSE=1`, off by default;
installed by `omlx_hook/conc.py` and `fable_bxr.py`) runs a loop-mixed sliding visit's four in_proj slices (q, k, v,
the rest; three inputs) and a full layer's q/k/v (concatenated once, ~21 MB per layer, 4 layers) as one launch each,
and the unmixed visit's one-input in_proj up to 64 rows. The kernel is expsplit's layout (E70) with 8-bit affine
decode and a per-tile table (first column, width, which input). Armed only inside oMLX's batched backbone call, as
E78. Not bit-identical: ~99.97% of outputs equal stock, the rest one BF16 step apart (`research/results/projfuse-e79.txt`).
- Shape (`test_projfuse.py`): one 16-row fragment per weight pass is fastest; two to four spill registers and run
  slower even though they decode the weights fewer times; 64-column tiles are slower too. Per visit at 24 / 48 / 96
  rows: loop-mixed in_proj 99 / 156 / 141 -> 53 / 65 / 104 us, q/k/v 150 / 361 / 182 -> 76 / 54 / 88 (MLX's qmm is
  slow for the 1056-column k/v at 48 rows), one-input in_proj 63 / 76 / 84 -> 43 / 54 / 85. o_proj (2304 columns,
  72 tiles) is slower at every size and stays stock. Because RF 1 decodes the weights once per 16 rows, cost grows
  by ~10-20 us per 16 rows: a kernel that decodes each chunk once into threadgroup memory and lets simdgroups take
  different rows (instead of splitting K) is the next step if more is wanted at 96+ rows.
- Logits (`TEST_SWITCH=INKLING_PROJ_FUSE`, E78 on in both arms): split~single KL 1.70 / 1.34 / 1.40e-3 against
  stock~single 1.35 / 1.28 / 1.25e-3 at 8 / 16 / 32 requests (within the test's 1.5x bound), top-1 99.3-100%. PASS.
- Batched forward ([B, 3], one process per arm, 2 rounds): 35.0 / 44.9 / 57.2 -> **33.9 / 42.7 / 56.3 ms**; less
  than the per-visit sums (1.1 / 2.2 / 0.9 ms against 1.9 / 4.7 / 1.5).
- Serving (side servers, production settings with E78, interleaved, 2 rounds): 8 requests 293.5 -> **301.8 tok/s
  (+2.8%)**, 16 391.5 -> **406.8 (+3.9%)**, 32 470.8 -> 474.0 (+0.7%). No errors; distinct 4-grams 0.91-0.99 (base
  0.95-0.99; one 16-request run at 0.91).
- Live from 4 Dec (owner's yes): `INKLING_PROJ_FUSE=1` in the service script and `live_env.sh`. Production check
  (`research/results/prod-check-e79.txt`, two passes): 1 request 195 / 198 tok/s, 8 requests 314 / 319 (E78's check
  311 / 316), 16 423 / 426 (408 / 421), 32 493 / 503 (493 / 489). No errors; GPU resources back to ~22.6k after the
  32-request passes.


**E80: batched verify attention at 8-32 requests: ~3.5 ms of headroom, a third of it a one-line chunk change
(2026-12-04).** Measurement only. `research/batched/attn_bw.py` records every `gqa_flash_decode_attention` call of a
[B, 3] forward (ctx 1,024, production settings with E78/E79) and replays them cold, against the unique K/V bytes each
must read (`research/results/attnbw-e80.txt`).
- Per forward at 8 / 16 / 32 requests: **5.1 / 7.4 / 10.7 ms**, against 1.8 / 3.6 / 7.2 at 900 GB/s of unique K/V.
  Each of the 24 layers is visited twice, and each visit re-reads its K/V (134 MB per visit at 32 requests).
- **Sliding** (40 calls, E69's shared-tile kernel): 81 / 129 / 207 us per call, 414 / 521 / 650 GB/s; the fold is
  10-14 us of it. The rate grows with the batch, so a fixed cost per call dominates at 8-16. At 900 GB/s: ~1.8 / 2.2 /
  2.3 ms per forward less.
- **Full attention** (8 calls) is the weak spot: 231 / 277 / 304 us per call, 146 / 243 / 444 GB/s, nearly flat in
  the batch. oMLX splits full layers' keys in 1,024-key chunks (`_DECODE_CHUNK`; sliding uses 128), so at ctx 1k a
  (sequence, KV head) gets two chunks, one of them 4 keys: too few threadgroups, each walking 1,024 keys alone. With
  256-key chunks: 95 / 141 / 228 us (128: 93 / 139 / 227), **~1.1 / 1.1 / 0.6 ms per forward less**. Not
  bit-identical (the online softmax folds other partials): 98.5% of outputs equal, max |difference| 7.8e-3. At longer
  contexts the full layers' chunks multiply anyway; the loss is at short contexts and small batches.
- Next, by cost: (1) full-attention chunk 256 in `batchattn.attention` behind a switch, a logits check and an A/B
  (an hour or two, ~1-3% at 8-16 requests); (2) a sliding kernel with less fixed cost per call (~2 ms, E69-sized).


**E81: 256-key chunks for full-attention layers: forward -3 / -2 / -1% at 8 / 16 / 32 requests, serving +2.6 / +0.6
/ +1.2% (2026-12-04).** E80's item 1. `INKLING_BATCH_ATTN_FULL_CHUNK=256` (off by default; read by `batchattn.py`,
logged by `batchkern.py`) gives the full-attention layers of the shared-tile batched attention 256-key chunks
instead of oMLX's 1,024, so a 1k context gets four chunks per (sequence, KV head) instead of 1 + 4 keys
(`research/results/fullchunk-e81.txt`).
- Not bit-identical (the online softmax folds other partials): 98.5% of outputs equal, max |difference| 7.8e-3 (E80).
  Logits: split~single KL 0.95 / 0.88 / 1.32e-3 against stock~single 1.70 / 1.34 / 1.40e-3 at 8 / 16 / 32
  requests (closer to a request verified alone than oMLX's chunk is). PASS.
- Longer contexts gain too: full attention per call at 4k 287 / 443 -> 228 / 399 us (8 / 16 requests), at 8k 481 /
  819 -> 377 / 727. (At 8k and 16 requests full attention is 6.6 ms of a forward, ~650 GB/s.)
- Batched forward ([B, 3], ctx 1k, 2 rounds): 34.0 / 42.8 / 56.5 -> **32.9 / 41.8 / 56.0 ms**.
- Serving (side servers, production settings, interleaved, 2 rounds): 8 requests 299.9 -> **307.7 tok/s (+2.6%)**,
  16 409.7 -> 412.1 (+0.6%, noise), 32 469.5 -> 475.1 (+1.2%). No errors; distinct 4-grams 0.93-0.99 in both arms.
- Live from 4 Dec (owner's yes): `INKLING_BATCH_ATTN_FULL_CHUNK=256` in the service script and `live_env.sh`.
  Production check (`research/results/prod-check-e81.txt`, two passes): 1 request 199 / 226 tok/s, 8 requests
  323 / 327 (E79's check 314 / 319), 16 426 / 436 (423 / 426), 32 500 / 509 (493 / 503). No errors; GPU resources
  back to ~22.5k after the 32-request passes.


**E82: what is left after E81: half of a 32-request step is the draft tail and acceptance (2026-12-04).** Four
leads from the post-E81 list, measured (`research/results/research-e82.txt`; side servers on production settings).

1. **Time outside the forward** (the biggest by far). Real batched step times (plain side server, predraft's 200-step
   log timestamps at full load): ~50 / ~72 / ~118 ms at 8 / 16 / 32 requests, against a synced backbone forward of
   36 / 45 / 58-65 ms: the rest is ~17 / ~30 / ~60 ms, about 1.8 ms per request. The GPU is busy through it (ioreg
   device utilization ~96% at every level), so it is GPU work, not host gaps. `INKLING_PREDRAFT_PROF=1` (new
   diagnostic in bpredraft.py, off: syncs at each phase of a batched step) splits it, ms per step at 8 / 32 requests:
   forward 36 / 56-61, **acceptance 5.6 / 16** (host graph 2 at 32), **drafting the next blocks 13 / 40.6** (host graph
   19 at 32, GPU ~21), adopt 1.8 / 6.4, row cycles + rollback 1.3 / 2.4. Cause: in batched mode the drafter's tail
   is oMLX's stock one. `draftfuse.py` (the LM head on the positions a cycle verifies, 64-candidate sampling, a sparse
   q) only takes one request (`hidden.shape[0] == 1`), so `select_markov` samples every mask position of every
   request with full-vocabulary top-p (201k-wide) and keeps a dense q per draft; with a dense q `accept.py`'s
   kernels are not eligible (logged for a batched row: `q list`, `accept kernel False`), and each request runs oMLX's
   dense nucleus verify (top-512 over 201k, sorts, dense q gathers; ~30 small ops per request). accept.py's kernels
   on sparse q take 2.3 ms for 32 requests even one request at a time (`research/batched/accept_bench.py`).
   **Candidate: a batched draft tail** (draftfuse's head-on-needed-positions and candidate sampler for B rows, sparse
   q, accept.py's kernels or a batched variant of them). Rough reach at 32 requests: acceptance 16 -> ~3 ms, drafting
   40 -> ~15-20 ms (host graph shrinks with the steps), so ~30-35 ms of ~118 (+25-30% at 32 requests, ~+20% at 8);
   unbuilt. The draft distribution changes as single-request `draftfuse.py` changed it (proposals from the
   nucleus' best candidates, q reported exactly), so outputs keep the target distribution.
2. **Sliding attention knobs** (`research/batched/attn_knobs.py`): oMLX's 128-key sliding chunk with 2 stagers is
   already the fastest at 8 / 16 / 32 requests (64 / 256 / 512 keys and 4-8 stagers are 0-49% slower; stagers keep
   the numbers bit-identical, chunks do not); for full layers E81's 256 with 2 stagers stays best. The fold (~13 us x
   40 calls) could only be removed by fusing it into the partial kernel: <= 0.5 ms per forward. No change.
3. **Wide-row 8-bit projections** (`projwide.py`, prototype, not wired in: each 64-value weight chunk decoded once
   into threadgroup memory, double-buffered, each 16-row fragment on its own simdgroup, optional split K; test
   `test_projwide.py`, 99.97% of outputs equal to stock). Per visit at 48 / 64 / 96 / 128 rows against the best of
   stock and E79: loop-mixed in_proj 66 / 78 / 104 / 129 -> 56 / 56 / 77 / 86 us, the one-input in_proj 53 / 64 / 84 /
   82 -> 45 / 46 / 62 / 75; q/k/v stays with E79 (wide 95-142 vs 54-113); o_proj ~34 vs 38 at 96 rows (SK2), else
   stock; the LM head no gain (1,129 vs 1,172 us at 96 rows). About 1.2 ms of a 56 ms forward at 32 requests, 0.4 ms
   at 16: ~1% of a 32-request step. Small.
4. **One-kernel FP32 row matmuls** (`rowmm.py`, prototype, not wired in: 8x8 FP32 simdgroup products, K split 16
   ways in one threadgroup, one launch; `test_rowmm.py`). Router 24 / 48 / 96 rows: E78 9.5-17.5 -> 4.6 / 9.3 / 11.4 us
   (S16 CB2); loop down 15.4 / 18.6 -> 11.4 / 13.7 at 24 / 48 rows (E78 better at 96). ~0.3-0.4 ms per forward, ~0.5-1%
   of a step. It also corrects a precision gap: **stock MLX FP32 matmul on this GPU is only ~6e-4 close to a float64
   reference on the router logits** (relative to the row's largest; loop down ~1e-6), and E78's split inherits it;
   the kernel is ~4e-7. Batched router logits are thus less exact than decode's one-row path; whether the exact
   router narrows the batched~single KL (~1e-3) is untested.

Winner: item 1's batched draft tail, by an order of magnitude. Items 3 and 4 are worth ~1% each and could ride along
later; item 2 has nothing left at the knob level.

**E83: batched DSpark draft tail: +11 / +20 / +22% at 8 / 16 / 32 requests (2026-12-04).** E82 found half of a
32-request batched step in the drafter's tail and acceptance: draftfuse.py's fused tail took one request only, so
oMLX's batched draft sampled every mask position of every request with full-vocabulary top-p and kept a dense q,
which also kept accept.py's kernels out. `draftbatch.py` (`INKLING_DRAFT_BATCH=1`, off; needs `INKLING_DRAFT=fuse`;
installed from conc.py after the predraft) gives a batched draft (`DFlashDrafter._draft_batched`, both the predraft
and the normal draft) draftfuse's tail for all B rows at once:
- the drafter's LM head as lazy per-position rows (the positions the requests' proposal counts need; later ones only
  if read), draftfuse's compiled Markov step on [B, ...];
- draftfuse's two candidate kernels with a row index: one launch each per draft position for the whole batch,
  per-row top-p, temperature and seed (`test_draftbatch.py`: every row equals the single-request kernels on that
  row with the same seed; one launch for 32 rows 0.37 ms against 0.97 for 32 single calls);
- a sparse q per request (32 candidates per position, exactly what its draft was sampled from), so acceptance keeps
  the target distribution and accept.py's kernels apply (logged: `q SparseDraftQ ids (2, 32)`, `accept kernel
  True`). The batched q is kept out of the depth gate's scoring (fixed batch depth). Full vocabulary (draftshort's
  shortlist has per-request history slots). Rows mixing greedy and sampled requests, or differing in top-k, take
  oMLX's path (0 fallbacks in the A/B).

Results (`research/results/draftbatch-e83.txt`):
- One sampled batched predraft (`research/batched/draft_cost.py`, real drafter): 8 / 16 / 32 requests 15.8 / 29.4 /
  55.2 -> **7.5 / 11.4 / 20.1 ms** (host graph 22.8 -> 6.8 ms at 32).
- Synced phases of a batched step (`INKLING_PREDRAFT_PROF=1`) at 32 requests: acceptance 16.0 -> 3.7 ms, drafting
  40.6 -> 24.2 (host graph 19.3 -> 10.2); at 8: 5.6 -> 1.1, 13.0 -> 8.2.
- Predraft bookkeeping (`INKLING_DRAFT_BATCH=1 test_bpredraft.py 12 16`, greedy): 416 of 416 checks equal.
- Serving (side servers, production settings, interleaved, 2 rounds per arm, 4 runs each): 8 requests 303.4 ->
  **337.9 tok/s (+11.4%)**, 16 406.7 -> **486.5 (+19.6%)**, 32 477.0 -> **584.2 (+22.5%)**. No errors; distinct
  4-grams 0.93-0.99 (base 0.86-0.99); accepted drafts per cycle 1.044 / 1.037 -> 1.056 / 1.054 (the 32 best
  candidates propose a little better than the full nucleus), accept-kernel misses 0.00%.
- Live from 4 Dec (owner's yes): `INKLING_DRAFT_BATCH=1` in the service script and `live_env.sh`. Production check
  (`research/results/prod-check-e83.txt`, two passes): 1 request 202 / 214 tok/s, 8 requests 355 / 361 (E81's check
  323 / 327), 16 509 / 509 (426 / 436), 32 623 / 617 (500 / 509). No errors, 0 fallbacks; GPU resources back to
  ~21.8k after the 32-request passes.

Left in drafting at 32 requests: ~20 ms per step (host graph ~7, GPU ~13): oMLX's batched draft still writes each
request's ring slots one request at a time in every drafter layer (~2 x 32 scatters per layer, 32 position
scatters, 32 index arrays per step), and adopt costs 6.4 ms (per-request commits and syncs).

**E84: batched draft without per-request ops: +6 / +9 / +13% at 8 / 16 / 32 requests (2026-12-04).** After E83 a
32-request batched draft still took ~20 ms (host graph ~7, GPU ~13). One switch, `INKLING_DRAFT_VEC=1` (off), three
changes:
- `draftvec.py`: oMLX's `DFlashDrafter._draft_batched` rebuilt from its own source with asserted substitutions:
  the per-request position scatters and, in every drafter layer, the per-request key and value ring writes become one
  scatter each over flat (request, slot, source row) indices (MLX scatters `[request, :, slot, :]` only through a
  flat `[B * H * capacity, D]` view). Bit-exact (`test_draftvec.py`: oMLX's and draftvec's drafters side by side,
  800 of 800 checks equal: drafts, bookkeeping, positions, rings, predrafts). Installed from sitecustomize before
  draftw and draftbatch wrap the method. Host graph 6.9 -> 2.7 ms at 32 requests; GPU unchanged.
- `draftbatch.py`: the batched drafter head as one 2-D matmul. A section profile (eval + sync per section) put
  6.3 ms of a 32-request draft in the 4-bit head on 96 rows that takes 0.9 ms alone: `hidden[:, :first]` is a
  strided 3-D slice, and MLX's quantized matmul ran it per request, each re-reading the 201k-row head. Flattened:
  0.67 ms (2.25 -> 0.50 at 8 requests).
- `bpredraft.py` adopt: one host read of all requests' committed anchors and one async_eval for all drafts instead of
  one per request (`test_bpredraft.py` with the switch: 416 of 416 checks equal).

Results (`research/results/draftvec-e84.txt`): one sampled batched predraft 7.7 / 11.6 / 20.2 -> **4.7 / 6.5 / 11.0
ms** at 8 / 16 / 32 requests. Serving (side servers, production settings incl. E83, interleaved, 4 runs each): 8
requests 338.2 -> **357.7 tok/s (+5.8%)**, 16 484.4 -> **530.0 (+9.4%)**, 32 584.9 -> **659.4 (+12.7%)**. No errors,
0 fallbacks, distinct 4-grams 0.95-0.99; accepted drafts per cycle 1.051 / 1.045 vs 1.061 / 1.056 (the head's
kernel changed, so proposals differ slightly; the gap is about the two base runs' spread). Live from 4 Dec (owner's
yes): `INKLING_DRAFT_VEC=1` in the service script and `live_env.sh`. Production check (`research/results/prod-check-e84.txt`,
two passes): 8 requests 381 / 396 tok/s (E83's check 355 / 361), 16 567 / 557 (509 / 509), 32 696 / 715 (623 / 617).
No errors; GPU resources back to ~21.5k after the 32-request passes.

Left in the draft at 32 requests (synced sections): drafter attention ~6.3 ms for 3 layers (the ring copy for the
out-of-place write, `concatenate([ring, block keys])` before attention, the masked attention over 1,031 slots),
Markov steps and sampling ~2.3, MLP ~1.7.

**E85: drafter attention kernel and batched acceptance: +4.5% at 32 requests (2026-12-04).** A re-profile after
E84 (synced phases, 32 requests): forward 55-60 ms, drafting 14.5 (host graph 6.0), acceptance 3.9, rollback and row
cycles 2.3, adopt 0.9 (6.4 before E84). A section profile of the draft put the drafter's attention at ~6 ms of it:
SDPA 3.4 ms and concatenating ring and block keys 1.3 ms for 3 layers (MLX's kernel reads K/V once per query row; a
block has 3 heads x 8 rows per KV head). Two switches, both off:
- `INKLING_DRAFT_ATTN=1` (`draftattn.py`, used by draftvec's rebuilt `_draft_batched`): one partial kernel per (key
  chunk, KV head, request) stages each K/V tile once for all 24 query vectors of the KV head, reading the ring
  (masked by ring validity) and the block keys in place; oMLX's decode fold kernel merges the chunks from the sink
  logit. `test_draftattn.py`: within one bf16 step of concat + SDPA, with and without sinks; per layer 0.42 / 0.68 /
  1.18 -> 0.25 / 0.33 / 0.46 ms at 8 / 16 / 32 requests. One batched predraft 4.4 / 6.9 / 10.8 -> 4.0 / 5.4 / 9.2 ms.
- `INKLING_ACCEPT_BATCH=1` (`accept.verify_packets`, used by bpredraft's stochastic step): accept.py's four kernels
  over all requests' rows in one launch each (batched copies by asserted substitution: request-local rows, per-request
  top-p, temperature, floor and seed), logprobs once for the batch. `test_acceptb.py`: packets identical, request by
  request, to verify_packet with the same seeds; 32 requests 4.3 -> 3.3 ms on synthetic logits. Falls back per request
  when a request is not eligible (0 fallbacks in the A/B).

Synced phases at 32 requests with both: acceptance 3.9 -> 2.3 ms, drafting 14.5 -> 11.7. Serving (side servers,
production settings incl. E84, interleaved, 4 runs each): 8 requests 363.5 -> 361.4 tok/s (-0.6%, noise), 16 537.5 ->
545.1 (+1.4%), **32 655.8 -> 685.5 (+4.5%)**. No errors; distinct 4-grams 0.89-0.99 (base 0.93-0.98); accepted drafts
per cycle 1.050 / 1.042 vs 1.056 / 1.062 (the attention's numbers differ slightly, so proposals do; acceptance itself
is identical). `research/results/draftattn-e85.txt`. Live from 4 Dec (owner's yes): `INKLING_DRAFT_ATTN=1
INKLING_ACCEPT_BATCH=1` in the service script and `live_env.sh`. Production check (`research/results/prod-check-e85.txt`,
two passes): 8 requests 373 / 398 tok/s (E84's check 381 / 396), 16 580 / 579 (567 / 557), 32 723 / 729 (696 / 715).
No errors, 0 fallbacks in either path; GPU resources back to ~22.1k.

**E86: re-tests after E83-E85: depth 3 in batched steps and a higher cap still give nothing (2026-12-04).** Both had
been tried when drafting and acceptance were expensive (E65, E67); E83-E85 made each request's share of a step much
cheaper, so they were re-run on side servers with production settings (`research/results/retest-e86.txt`).
- **Depth 3 in batched steps** (`INKLING_CONC_BATCH_DEPTH=3`, interleaved, 4 runs each): 8 / 16 / 32 requests 367.8 /
  551.6 / 692.8 -> 365.2 / 553.9 / 686.9 tok/s (-0.7 / +0.4 / -0.8%, noise). Drafts verified per cycle 2.08 against
  2.00 (accepted 1.075 vs 1.062): as in E67, batched steps still verify about two drafts per request, so the switch
  barely takes hold. Making three drafts reach the batched verify would need work in oMLX's batch policy and clip;
  not pursued.
- **Cap 64** (`scheduler.max_concurrent_requests` raised in a side data folder's copy of production's settings, 2
  rounds): 32 / 48 / 64 requests 680.5 / 684.9 / 690.6 tok/s while each stream drops 24.3 -> 16.6 -> 12.8 tok/s. The
  plateau starts at 32 as in E65 (now ~690 instead of ~450), so production's cap of 32 stays.

**E87: the five small items after E86: +0.5 / +1.7 / +2.6% at 8 / 16 / 32 requests; a real third draft loses
(2026-12-05).** `research/results/e87.txt`; side servers on production settings, 8 runs per arm over two A/Bs.
1. **Draft host ops** (`INKLING_DRAFT_HOST=1`, draftbatch.py / bpredraft.py): batched drafts build only the
   positions the requests verify (fixed batch depth) and hand each request its tokens and q as one array (one
   `mx.split` per output instead of ~21 slices per request); `_queue` joins the captures once and splits anchors and
   counts; the Markov head normalizes every request's taps in one call. Bit-identical with the switch off and on
   (`test_drafthost.py`, same seeds: 171 arrays); `test_bpredraft.py` 416 / 416. One batched predraft at 8 / 16 / 32
   requests 3.8 / 5.6 / 8.6 -> 3.3 / 4.4 / 6.25 ms (host graph 2.8 -> 1.1 ms at 32).
2. **Deferred ring writes** (`INKLING_DRAFT_DEFER=1`, off, needs `INKLING_DRAFT_ATTN`): a predraft leaves the rings
   alone and attends its new rows from the context keys (draftattn.py gained an overlay key range, the overwritten
   slots masked); adopt writes the rows into the cohort's rings in place. Rings, positions and bookkeeping exact
   (`test_bpredraft.py` 415 / 416: one greedy draft of 192 differs, the attention's summation order). Serving
   +0.4-0.6% over the rest of the bundle, inside the runs' spread: not kept.
3. **The per-request cycle window**: 2 ms of host sleep after rollback (`INKLING_PREDRAFT_DIAG_SLEEP_MS=2`,
   diagnostic) costs 6.9% at 8 requests but 0.8 / 1.0% at 16 / 32: from 16 requests oMLX's per-request cycle code
   and rollback run while the GPU drafts the next blocks, so trimming them would only help at 8-12 requests. Not
   built.
4. **E82's forward prototypes wired in**: `INKLING_ROWMM_KERNEL=1` (rowsplit.py routes the router, and the
   loop-message down projection up to 64 rows, to rowmm.py's one-kernel FP32 matmul) and `INKLING_PROJ_WIDE=48`
   (projfuse.py routes a sliding layer's in_proj, loop-mixed and one-input, from 48 to 128 rows to projwide.py; q/k/v
   stay on E79's kernel). Forward 32.95 / 41.83 / 56.06 -> 32.44 / 40.92 / 54.66 ms (-1.5 / -2.2 / -2.5%). Logits
   (teacher-forced vs the same requests alone): the router kernel passes (split~single 1.05-1.39e-3 vs stock~single
   0.88-1.32e-3); the wide kernel failed the 6-block check at 16 requests (1.83e-3 vs 0.88e-3) and passed with 18
   blocks (16 requests 1.99e-3 vs 2.02e-3, 32 1.64e-3 vs 2.00e-3); per call against float64 it equals stock and E79
   (max 3.6-3.9e-3, mean 2.8e-4: the BF16 output rounding).
5. **A real third draft in batched steps**: E86's `INKLING_CONC_BATCH_DEPTH=3` did not take hold because oMLX builds
   the batch policy before the batched step sets conc's BATCHED flag (policies kept depth 2), and the predraft used
   each request's restored depth. Both fixed in conc.py (policy depth by batch size; `_proposal_count` returns
   BATCH_DEPTH inside batched steps): 2.98 drafts verified per request, 2.26 tokens per request-cycle against 2.06.
   Serving on top of the bundle: 8 / 16 / 32 requests -0.9 / -0.9 / -2.1% against base (-2.5 / -1.5 / -5.2% against
   the bundle): the [B, 4] forward costs more than the extra 10% of tokens. Stays off.

Serving, bundle (`INKLING_ROWMM_KERNEL=1 INKLING_PROJ_WIDE=48 INKLING_DRAFT_HOST=1`, plus DEFER in the first two
A/Bs) against base, two A/Bs: 8 requests -0.6 / +1.7%, 16 +2.7 / +0.6%, 32 +1.8 / +3.3%. No errors; distinct
4-grams 0.94-0.99; acceptance unchanged. Live from 5 Dec (owner's yes): `INKLING_ROWMM_KERNEL=1 INKLING_PROJ_WIDE=48
INKLING_DRAFT_HOST=1` in the service script and `live_env.sh`. Production check (`research/results/prod-check-e87.txt`, two
passes): 8 requests 383 / 393 tok/s (E85's check 373 / 398), 16 589 / 581 (580 / 579), 32 738 / 744 (723 / 729). No errors.

**E88: the batched hand-off moves from 8 to 5 requests: +3% at 5, +24% at 6, +36% at 7 (2026-12-05).** E71 put the
hand-off at 8 because cycles with shared rounds still won at 6 requests (261 vs 237 tok/s). The batched path has since
gained ~40% at 8 requests (E78-E87), so the cut was rerun (`research/results/handoff-e88.txt`; side servers on
production settings, interleaved, 4 runs per cell):

| Requests | hand-off 8 (production) | 6 | 5 | 4 | 2 |
|---|---|---|---|---|---|
| 2 | 232.1 | 231.7 | | 238.6 (cycles) | 164.3 |
| 4 | 235.0 | 239.7 | | 236.8 | 224.5 |
| 5 | 246.9 | 248.4 | **254.2** | | |
| 6 | 256.4 | **318.5** | | 320.9 | 317.4 |
| 7 | 260.6 | 353.9 | **354.6** | | |
| 8 | 374.0 | 381.1 | | 380.2 | 377.6 |

Batched ties cycles at 4 requests, edges them at 5 (+3%, ranges overlapping) and wins clearly from 6; at 2 it loses
29%. Hand-off 5: below it nothing changes. No tracebacks; distinct 4-grams 0.93-0.99. Live from 5 Dec (owner's yes):
`INKLING_CONC_BATCH=5` in the service script (an override after E71's line) and `live_env.sh`. Production check
(`research/results/prod-check-e88.txt`): 6 requests 312 / 335 tok/s, 8 404 / 404, 16 579 / 585, 32 738 / 729;
batched mode entered at 5 requests; no errors.

**E89: the batched draft's remaining GPU work: ~1 ms to take at 32 requests, inside the noise (2026-12-05).** A
section profile (synced) of one batched draft on production settings spreads the drafter's GPU time evenly, none
of it dominant: at 32 requests attention kernel 1.6 ms, MLP 1.7, projections/norms/RoPE 2.0, ring write 1.5, Markov
steps and sampling 1.2, LM head 0.7, gate/o_proj 0.7 (`research/results/draftgpu-e89.txt`). Two ways to do less work,
both switches off:
- `INKLING_BATCH_DRAFT_COUNT=1` (conc.py): batched steps draft the batch policy's depth (2); the depth gate's
  proposal count (3, for its own widening, idle in batched mode) made the drafter compute a position nobody verifies.
- `INKLING_DRAFT_BLOCK=4` (draftvec.py): batched drafts run the anchor plus 2 masks instead of 6 (the rings and
  capacity keep the drafter's block size). The drafter attends non-causally, so the masks behind a position shape it
  and proposals change (q stays exact); acceptance 1.048 vs 1.054 drafts per cycle. One batched predraft 6.6 -> 5.7
  ms at 32 requests, 3.7 -> 3.3 at 8; `test_bpredraft.py` 416 / 416.
Serving (side servers, interleaved, 4 runs each): count 8 / 16 / 32 requests +1.3 / -0.2 / +1.3%, count + block 4
+0.4 / +0.4 / +1.3%, all inside the runs' spread. Neither kept. The rest of the draft scales with the rings (attention
over 1,031 slots, the ring write; E87's deferred writes were noise too), so the drafter is near what its shape allows
on this path.

**E90: trimming the per-request window after acceptance: ~1.5 ms to work with at 8 requests, oMLX's per-visit Python
(2026-12-05).** E87's sleep test showed this window exposed at 8 requests (2 ms of host sleep cost 6.9%) and hidden
from 16. A cProfile of the engine thread at 8 requests (`research/results/cyclewindow-e90.txt`, profiler-inflated)
splits it: rollback 1.15 ms per step (oMLX's `mtp_partial_rollback`: 40 sliding-visit trims 0.60, 192 conv-slot row
picks 0.21, the full-attention realign), the per-request cycle chain 0.32 plus ~0.2 in this repo's three wrappers
(head2, depth gate, shortlist; each returns early for a batched row), adopt 0.52; real time ~1.5 ms in all (synced
phases: row cycles 0.3-0.4, rollback 0.8, adopt 0.5).
- `INKLING_ROLLBACK_MEMO=1` (`rollfast.py`, off): oMLX's trim (source asserted) with each shift pattern's array built
  once and the native roll's row vector reused. Bit-identical (`test_rollfast.py`: 344 cache arrays after three
  rollbacks with mixed accepted counts), but host time per rollback only 0.72-1.17 -> 0.72-0.79 ms: rebuilding the
  shifts was a small part. Not A/B'd (~0.1 ms is below what an A/B resolves); left off.
- The rest is oMLX's per-visit and per-request Python (trim bookkeeping, slot picks, token emission, stop checks,
  detokenizing). Rewriting it might recover ~0.5-0.8 ms, ~1-2% at 5-12 requests only. Not pursued.
- The larger host cost at 5-12 requests is the forward graph build itself (13.4 ms per step under the profiler at 8
  requests, of which overlap.py hides most behind the GPU); any host saving at that size competes with it.

**E91: the batched forward is GPU-bound with 14-24 ms of host slack; no forward-build project would pay (2026-12-05).**
E90 left the forward graph build (13 ms per step under the profiler at 8 requests) as the large host cost at 5-12
requests. Sized directly (`research/batched/fwd_host.py`, production settings, compile on;
`research/results/fwdhost-e91.txt`): building one [B, 3] forward takes 10.5 / 11.6 / 12.1 / 13.2 / 13.5 ms of host at
5 / 6 / 8 / 12 / 16 requests against 37 / 33 / 38 / 46 / 50 ms synced, and forwards issued back to back run at 38 /
35 / 40 / 51 / 58 ms each, so the GPU is the limit with 14-24 ms of host slack per forward. Compiling or otherwise
trimming the forward build would save host time that is not on the critical path. What is exposed is narrower: just
after a step reads acceptance the GPU holds only the predraft (~2-3 ms at 8 requests), and the per-request window
(~1.5 ms, E90) plus the head of the next forward (overlap already submits after visit 1) must fit in it. ioreg's ~4%
GPU idle per step bounds anything host-side to ~2-4% at 5-8 requests and less above. Closed.

**E92: single-request decode, fresh profile: GPU-bound, every piece near its limit (2026-12-05).** First full look at
one request since E34 (`research/results/single-e92.txt`). Unprobed server logs: ~11.6 ms per cycle at ~2.1 tokens
per cycle (1.95-2.46 by prompt; ~180-205 tok/s), 10.97 ms of it inside the verify call (oMLX's "backbone" timer).
- **The verify forward** (`fwd_host.py 1`): 5.3 ms of host build against 10.3 ms per forward pipelined, 3.2 ms of host
  slack: GPU-bound, as E10 found. The cycle is ~10.3 ms of verify GPU plus ~1.3-1.5 ms of drafter GPU (the next
  verify needs the drafts), so the GPU is close to always busy; ioreg's 76% includes the gaps between the bench's
  requests. Probe 2's large post-sync window (1.85 ms, drafter predraft 1.3 of it under cProfile) comes from its own
  sync at logits ready.
- **Where the 10.9 ms block goes** (`chain_live.sh 3`, warm): the expert block (`fused_experts_conv`) 3.80 ms, 79 us
  per visit; sliding input projections (A2) 1.20 (1.63 cold, ~515 GB/s); gate + o_proj 0.55; post-attention chain
  0.51; full-attention input stage 0.48; LM head (two-stage) 0.29 (0.56 in E34); loop messages 0.26; full-attention
  SDPA 0.24; attention-residual RMS 0.13; ~3 ms in sliding attention, norms, convs and per-kernel overhead. Close to
  E34's 11.24 ms: the experts were taken to their 4-bit compute limit in E14-E36, the projections run near the
  single-row rate (E77: ~590 GB/s), and E37 closed the small kernel tweaks.
- **The drafter** (~13% of a cycle): the shorter block that cut batched drafts ~15% (E89) was A/B'd for single
  requests in wave beta: chat -0.31% ±0.67, positions 1-2 lose calibration.
So no cheap lead at one request. The remaining lever is tokens per cycle (2.1 at the depth gate): a better drafter,
a training project (E50: routing drafter no gain; E51: long trunk +3% on long context).

**E93: stock oMLX 0.8.5 against 0.8.4 and this repo (2026-12-05). No gain at one request; -11% at 32 requests; this
repo +55% / +92% over it; the hook does not run on it yet.** oMLX 0.8.5 (4 Dec) lists Inkling 2 work: batched MTP with
ragged KV rollback (#5680), shared-tile verify bit-identical to decode (#5760), 8-bit attention on the tensor units
(#5761), external DFlash2 drafters (#5808). Separate venv (`~/src/inkling-research/omlx-085-env`, wheel sha256 =
release digest, MLX 0.32.5 as in 0.8.4), side server with its own data folder per arm-round and production's settings
(depth 2, 32 concurrent), three arms interleaved and rotated over 2 rounds (`research/omlx-0.8.5-check/bench.sh`,
`research/results/omlx085-e93.txt`). Decode tok/s:

| Benchmark | Stock 0.8.4 | Stock 0.8.5 | This repo on 0.8.4 |
|---|---:|---:|---:|
| Chat, 4 prompts | 118.0 | 117.2 | 181.7 (+55%) |
| Code suite | 139.6 | 139.3 | 218.7 (+57%) |
| Edit, 4,096 tokens | 146.7 | 145.3 | 208.8 (+44%) |
| 1 request (concurrency bench) | 128-132 | 128-133 | 196-203 |
| 2 requests, aggregate | 135-137 | 127-133 | 235-236 |
| 4 requests | 186-190 | 198-203 | 242 |
| 8 requests | 230-234 | 236-240 | 372-381 |
| 16 requests | 278-281 | 286 | 556-563 |
| 32 requests | **412-418** | **369** | 708-711 (+92% over 0.8.5) |

- One request: 0.8.5 = 0.8.4 within noise on every prompt, the 11k longctx included (107.8 / 105.6); its long-context
  verify gains are claimed at ~98K. Tokens per cycle unchanged.
- **32 requests: 0.8.5 is 11% slower than 0.8.4, both rounds.** Same acceptance (1.97-1.98 vs 1.98-2.01 tokens per
  cycle) and drafter time (1.18 ms per request-cycle), but backbone 3.54 vs 3.05 ms per request-cycle (about 113 vs
  98 ms per batched step). At 8-16 requests 0.8.5's backbone is slightly faster (5.72 vs 5.98). Cause (E94): the
  sliding-window cache writes ragged rows one request at a time.
- **The hook on 0.8.5**: `tools/patch_sites.py`: 55 of the 68 patched attributes unchanged, 13 changed, none gone
  (attention `attend` / `project` / `banded_sink_attention` with a new `tails` argument and an 8-bit KV path, single-
  request verify now on oMLX's shared-tile kernel; `Experts.routes` and `_post` with sorted rows; `trim` and
  `mtp_partial_rollback`; batched predraft and a sparse top-k verify in the cycle; `research/omlx-0.8.5-check/fn-diff.txt`).
  check_logits fails at the first forward (our `banded_sink_attention` gets `tails`). A port is smaller than E49's.
- Found on the way: the timeline probe (`INKLING_PROBE=3`, `omlx_hook/cycle_probe.py`; `ab_host.sh` sets it) broke
  oMLX's batched rollback, which passes a list of accepted counts, so probed side servers failed from 8 requests.
  Fixed; production never loads the probe.
So 0.8.5 adds nothing this repo needs at our contexts, and moving production to it would cost the 32-request
regression unless the port avoids it (E94 has the fix). Upstreaming has to target 0.8.5's main: the PR candidates (HANDOFF section 6)
need re-measuring there after a port.

**E94: 0.8.5's 32-request slowdown is the ragged sliding-window write, one slice assignment per request (2026-12-05).
One scatter instead: bit-identical, batched forward 113 -> 70 ms at 32 requests, server +16%.** Isolated offline on
stock 0.8.5, no hook (`research/omlx-0.8.5-check/`, `research/results/omlx085-e94.txt`):
- **Reproduced**: oMLX's batched verify forward (`research/batched/fwd_host.py`, [B, 3] blocks on a merged 1k cache,
  mixed rollbacks) 89.0 ms on 0.8.4 vs 113.4 on 0.8.5 at 32 requests, equal at 16 (84.4 / 83.9), 0.8.5 faster at 8
  (52.4 / 47.9). Same with compile off (93 / 116).
- **Not the shared-tile verify**: 0.8.5 sends verify blocks of up to 8 rows to new shared-tile variants of its decode
  attention kernel; with them off (`_WINDOW_ROWS_MAX=0`, `_VERIFY_MAX_ROW_GROUPS=0`) 32 requests still take 113-115 ms.
- **Per function** (synced timers): everything equal except `gqa_flash_decode_attention` on the 42 sliding visits,
  0.81 -> 1.43 ms per call at 32 requests (0.53 -> 0.58 at 16); full-attention calls got faster (1.31 -> 0.90). The
  kernel itself is faster on 0.8.5 (in the loop with inputs evaluated first: 0.43 vs 0.50 ms; neither contiguous K/V
  nor dropping `tails` changes it), so the extra ~1 ms per visit is in producing its inputs.
- **Cause**: `cache.append` (`omlx/patches/inkling2/cache.py`, from #5680's ragged rollback). Once rows are ragged
  (after any verify block where requests accepted different counts; they stay ragged until the buffer is re-cut
  about every window of steps) it writes each row's new keys and values with its own slice assignment: 2 x B updates
  per sliding visit, ~2,700 per forward at 32 requests against 84 on 0.8.4. Still so on oMLX main (5 Dec).
- **Fix tried**: the ragged branch as one `mx.put_along_axis` per tensor (index = each row's start + arange(L)).
  Logits bit-identical (32 requests, 12 verify blocks with mixed rollbacks, 12 x 32 x 3 rows). Batched forward at
  8 / 16 / 32 requests 46.4 / 74.2 / **69.9** ms (stock 0.8.5 47.9 / 83.9 / 113.4; 0.8.4 52.4 / 84.4 / 89.0). Side
  server, 2 rounds interleaved: 32 requests 369-372 -> **428-433** tok/s (+16%; 0.8.4: 412-418), 16 284-287 -> 291-294,
  8 238-244 -> 241-247; no errors. The server gains less than the forward (113 -> 70 ms would be ~+40% of a ~150 ms
  step); not looked into.
- Upstream: a bug report with this repro and fix, or a small PR (HANDOFF section 6). `realign` and the re-cut path
  loop per row too, but they run rarely.
- **PR opened** (owner's TL;DR, 5 Dec): https://github.com/jundot/omlx/pull/6045 from the fork `dkrisman/omlx`; branch `fix/inkling2-ragged-window-write` in `~/src/omlx-pr` (oMLX main
  8b153658, commit 6416c2a0; the fix plus the existing ragged-rollback test run in BF16, the only dtype that reaches
  the ragged branch). On main, same Mac: batched forward at 32 requests 112-114 -> 66.5 ms, server 368-375 -> 431-432
  tok/s; 16 requests 286-289 -> 292-293; oMLX's default test suite passes. Body in `release/upstream/`; the TL;DR
  is the owner's to write (oMLX rule).

**E95: the hook ported to oMLX 0.8.5 (2026-12-05). Single requests unchanged, 8 / 16 / 32 requests +12 / +10 / +5%
over this repo on 0.8.4; the same code still runs on 0.8.4.** Branch `omlx-0.8.5` (worktree
`~/src/inkling-research/port-085`; scripts and logs in `research/omlx-0.8.5-port/`, `research/results/port085-e95.txt`).
- **What changed for the hook** (E93: 13 of the 68 scanned patch sites changed, none gone; the scanner misses patches
  made through an alias, such as `expsplit`'s `cls.__call__`, so the tests and a live server were the check):
  - `vattn`: `banded_sink_attention` gained `tails` (ragged batch rows); passed through, our kernel only without it.
  - `exppad`, `expsplit`: `Inkling2Experts.routes(sorted_rows=)` and `ExpertProj.__call__(token_rows)`; accepted,
    our paths return route-order outputs (rows None), which 0.8.5's `_post_mlp` takes as before.
  - `batchattn` (E69/E81) edits 0.8.4's decode-kernel source, which 0.8.5 rewrote; 0.8.5 also verifies blocks with
    its own shared-tile variants at every batch size, so batchattn steps aside there (E81's 256-key chunk with it).
  - `raggedwin.py` (new, `INKLING_RAGGED_WRITE=1`): E94's one-scatter ragged window write, applied only when
    oMLX's `append` has the per-row loop (0.8.5; gone once jundot/omlx#6045 lands; 0.8.4 has no ragged rows).
  - Everything else ported unchanged: the single-row kernels give the same logits on 0.8.5 as on 0.8.4 group by
    group, and the full list matches too (vs stock: top-1 100%, KL mean 1.80e-3 on both); the ten release GPU tests
    pass on both versions; the shared forward costs the same offline (4 x 3 rows 29.5 ms on both).
- **Side server, this tree on 0.8.4 vs 0.8.5** (production settings, 2 rounds interleaved, 0 errors):

| Requests | 0.8.4 | 0.8.5 | Change |
|---:|---:|---:|---:|
| Chat, 4 prompts | 182.8 | 181.9 | -0.5% |
| Edit, 4,096 tokens | 231.4 | 226.6 | -2.1% (1 run per round) |
| 1 | 191-195 | 193-205 | about equal |
| 2 | 234.0 | 229.3 | -2.0% (12 rounds each) |
| 4 | 239-242 | 242-245 | about equal |
| 8 | 371-374 | 416-419 | +12% |
| 16 | 554-563 | 615 | +10% |
| 32 | 702-713 | 738-750 | +5% |

  - 2 requests: tokens per cycle 2.160 vs 2.178 and backbone 15.41 vs 15.52 ms per cycle, so the ~1% left is
    outside the forward (oMLX's scheduling); not looked into. A first single smoke run read 4 requests 209 tok/s;
    the A/B shows 242-245 (noise).
  - Against stock 0.8.5 (E93): chat +55%, 32 requests 738-750 vs 369-372 (2.0x).
- Live on 0.8.5 since 5 Dec, 20:18 (owner's yes). `~/.local/share/omlx-0.8.5` from the release wheel (copy in
  `~/.local/share/omlx-wheels/`), packages pinned offline to the tested env's (identical freeze). the service script: the
  0.8.5 binary, `INKLING_RAGGED_WRITE=1`, and a fresh prompt-cache folder (`~/.omlx/cache-2026-12-05`, E52's rule:
  one per stack). Settings backed up to `~/.omlx/backup-pre-085-2026-12-05`. `tools/live_env.sh` defaults to 0.8.5.
  Rollback: `OMLX_BIN=~/.local/share/omlx-0.8.4/bin/omlx` and `OMLX_SSD_CACHE_DIR` set to a new empty folder (the
  0.8.4-era caches were deleted 5 Dec), restart.
  Production check (`research/results/prod-check-e95.txt`): chat 182.4 (code 209.3, prose 178.9, explain 174.8,
  longctx 166.7; E49 on 0.8.4: 178.9); every install line present, incl. batchattn stepping aside and the ragged write;
  no tracebacks; only 0.8.5's libmlx mapped. No concurrency check on :8000 (`concurrency_bench.py` refuses production
  by design); the batched numbers are the side-server A/B above.


**E96: the release table re-measured on oMLX 0.8.5 (2026-12-05). The hook is +56% on chat and +100% at 32 requests
over stock 0.8.5.** Stock 0.8.5 (production's settings: MTP fixed depth 2, 32 concurrent) against this tree's launcher
switches on 0.8.5 (`~/.local/share/omlx-0.8.5`), side server, a fresh data folder per arm-round, arms alternated over
2 rounds (`research/omlx-0.8.5-release/bench.sh`, `summ.py`; `research/results/release085-e96.txt`). Decode tok/s, means
over all runs and prompts; concurrency as the range over four runs per level:

| Benchmark | Stock 0.8.5 | Hook on 0.8.5 | Change | Published on 0.8.4 (stock / hook) |
|---|---:|---:|---:|---|
| Chat, 4 prompts x 4 runs | 118.9 | 185.2 | +56% | 119.9 / 182.7 |
| Code suite, 8 prompts x 2 | 137.8 | 216.0 | +57% | 138.6 / 214.3 |
| Edit, 4,096 tokens x 4 | 148.4 | 217.7 | +47% | 146.3 / 227.9 |
| Greedy, 4 prompts x 2 | 125.1 | 178.9 | +43% | 126.4 / 179.5 |
| 1 request | 101-136 | 171-208 | +59% | |
| 2 requests | 130-139 | 217-242 | +73% | 128-132 / 231 |
| 4 requests | 194-202 | 234-250 | +22% | 180-192 / 237-240 |
| 8 requests | 234-241 | 406-413 | +73% | 218-222 / 361-385 |
| 16 requests | 283-287 | 597-616 | +112% | 267-271 / 556-571 |
| 32 requests | 371-378 | 746-761 | +100% | 408-409 / 695-716 |

- Single requests match the 0.8.4 table; 8-32 requests are E95's gain (the batched path), and stock 0.8.5 is lower
  at 32 (E93/E94: the ragged window write), so the 32-request change grows from +72% to +100%.
- Edit spreads widest (hook 202-228, stock 139-165; the second run of each hook arm-round was the lower one, prefill
  equal). Its mean is 4% under the 0.8.4 production figure (E51, a different server and 4 runs); E95's interleaved
  0.8.4/0.8.5 A/B had edit level (231 vs 227), so this reads as run-to-run spread, not a 0.8.5 change.
- No errors in any arm-round; the hook's install lines in both hook arm-rounds.
- The release README now publishes this table (0.8.5 first, 0.8.4 "also works"); the fidelity figures and the time
  breakdown stay labeled as measured on 0.8.4 (E95 found the same teacher-forced numbers on 0.8.5).
- In passing: bpredraft replaces oMLX's `_advance_group` on batched steps with 0.8.4's plus its insertions. 0.8.5's
  version differs only by its own batched predraft, so nothing else of 0.8.5 is dropped; ours vs 0.8.5's native
  predraft: E97.
- The built release tree verifies on 0.8.5 (`research/release/verify.sh`, `~/src/inkling-research/rel-e96-verify`):
  hook installed from the tree, 0 errors, chat code 219 / 204, prose 179 / 172, 16 requests 603 tok/s; all 10 GPU tests
  pass.

**E97: batched predraft on 0.8.5, ours vs oMLX's native one (2026-12-05). oMLX never predrafts for Inkling 2's DSpark
drafter (a gate); with the gate lifted, native is ~3% faster than ours at 6-16 requests and level at 32. Not switched
yet.** 0.8.5's `fused_batch._advance_group` queues the next blocks before the host sync (`drafter.predraft_batch`), the
same idea as bpredraft (E68), but only `if not drafter.context_copy`, and `inkling2/dspark.py` sets
`drafter.context_copy = True` on the DSpark drafter. The batched step reads `context_copy` nowhere else (the context copy
runs in the single-row path only), so for Inkling 2 the gate turns native predraft off with nothing to protect there.
Side server on 0.8.5, production's switches, 3 rounds alternated, concurrency 6 / 8 / 16 / 32 x 2 runs per arm-round
(`research/omlx-0.8.5-predraft/`, `research/results/predraft-e97.txt`). Aggregate tok/s, range over 6 runs (mean):

| Requests | ours (bpredraft) | no batched predraft (A) | native, gate lifted (B) | ours in B |
|---|---:|---:|---:|---:|
| 6 | 325-346 (335) | 330-338 (334) | 339-357 (350) | 332-343 (339) |
| 8 | 405-426 (412) | 384-405 (396) | 416-429 (425) | 409-417 (413) |
| 16 | 597-603 (599) | 580-593 (588) | 616-639 (622) | 596-617 (605) |
| 32 | 733-763 (745) | 706-736 (718) | 733-773 (754) | 742-771 (756) |

- A: `INKLING_CONC_BATCH_PREDRAFT` unset ran without any batched predraft (probe2: `context_copy=True` on every batched
  step); ours is +4% at 8, +2% at 16, +4% at 32 over that (E68 on 0.8.4: +2-3%).
- B: `probe3/sitecustomize.py` clears the flag for the length of each batched `_advance_group` call only. Native
  queued every block (4,000 of 4,000 per arm-round, none refused; ~1% discarded) and ran without errors; ours is -3.0 /
  -2.7 / -2.8 / +0.3% against it. Ours' run of the same arms in A and B agrees within 1%.
- Native is faster without the pieces that live only inside bpredraft's copy of `_advance_group` (batched acceptance
  E85, host diet E87), so a combination may do better again. Not measured.
- Not checked here (E98 does): fidelity of native predraft under our drafter patches (draftvec / draftbatch / draftattn rebuild
  `_draft_batched`, which native calls with `commit=False`, as ours does; `INKLING_DRAFT_DEFER` is off, so native's
  adopt sees the ordinary ring writes). Before switching: a hook switch that lifts the gate (default off), a
  teacher-forced / same-seed check as test_bpredraft's, then an A/B in the full configuration and the owner's yes.
- Upstream: E99.


**E98: `INKLING_NATIVE_PREDRAFT=1`, oMLX 0.8.5's own batched predraft with its DSpark gate lifted (2026-12-05).
Drafts bit-identical to the normal draft; in the full configuration +2.8 / +3.8 / +2.6 / +1.7% at 6 / 8 / 16 / 32
requests over bpredraft. Off by default; live in production since 5 Dec.** `nativepre.py` rebuilds
`fused_batch._advance_group` from its own source without the one condition `not getattr(drafter, "context_copy", False)`
(asserted present once, and `context_copy` read nowhere else in the function; executed in the module's namespace, as
raggedwin.py does). `omlx_hook/conc.py` installs it before bpredraft and skips bpredraft when it took (bpredraft would
replace this `_advance_group` on batched steps). On 0.8.4 the condition is absent and it steps aside. Unlike E97's probe
this does not touch the drafter's flag, so the single-row path's context copy is unaffected and nothing races with
the lane threads.
- Fidelity, at the drafter (`tests/test_nativepre.py`, test_bpredraft's harness with `predraft_batch` /
  `adopt_predraft_batch` / `discard_predraft` as `fused_batch` calls them, draftvec and draftattn on): greedy drafts,
  per-request bookkeeping, ring positions and keys all equal to the normal draft, 416 of 416 checks at 12 requests x 16
  rounds and 1,584 of 1,584 at 32 x 24; a round with a wrong count is discarded and redrafted, leaving both copies in
  step. test_bpredraft on 0.8.5: 416 of 416. Like test_bpredraft this checks greedy drafts; sampled drafts differ only in
  when the random draws are made, and acceptance uses the q each committed proposal was drawn with.
- Native adopts when the committed counts match (bpredraft also compares the anchor token, for the two-stage head's
  redraw, which is idle on batched steps).
- Full configuration, production's switches on 0.8.5 with and without the switch, side server, 3 rounds alternated,
  6 runs per level per arm (`research/omlx-0.8.5-predraft/ab3.sh`, `research/results/nativepre-e98.txt`), aggregate
  tok/s:

| Requests | bpredraft (production) | native predraft | Change |
|---|---:|---:|---:|
| 6 | 335-346 (340) | 343-356 (350) | +2.8% |
| 8 | 406-411 (409) | 420-428 (425) | +3.8% |
| 16 | 599-609 (605) | 615-631 (621) | +2.6% |
| 32 | 735-749 (742) | 742-764 (754) | +1.7% |

  No errors; the install line in every native arm-round and no bpredraft line; distinct-4 min 0.95+. Same picture as
  E97's probe (B).
- With the switch, batched acceptance (E85, `INKLING_ACCEPT_BATCH`) and the host diet's predraft inputs (E87,
  `INKLING_DRAFT_HOST` in bpredraft) are idle: they live in bpredraft's `_advance_group`. Native is faster without them.
- Live from 5 Dec, 23:43 (owner's yes): `INKLING_NATIVE_PREDRAFT=1` in the service script, `live_env.sh` and the release
  launcher; the release README's 8-32 hook rows now carry the native arm's figures (420-428, 615-631, 742-764). Production
  check (`research/results/prod-check-e98.txt`): native predraft installed and bpredraft not, no tracebacks, chat 184.4.
  Upstream: see E99 (on stock the gate pays; main already relaxed it).


**E99: the predraft gate on stock oMLX: it pays there, and main already relaxed it (2026-12-06). No issue filed.**
Before drafting an oMLX issue against E97's gate: stock 0.8.5 (no hook) with only that condition removed
(`research/omlx-0.8.5-predraft/stocklift/`, `nativepre.install()` at interpreter start) against stock 0.8.5, side server,
production's settings, 2 rounds alternated, 4 runs per level (`stock-ab.sh`, `research/results/stockgate-e99.txt`):

| Requests | stock 0.8.5 | gate removed | Change |
|---|---:|---:|---:|
| 8 | 238-243 (240) | 236-241 (239) | -0.6% |
| 16 | 285-286 (285) | 271-282 (277) | -2.9% |
| 32 | 373-376 (374) | 357-366 (360) | -3.8% |

- On stock the gate is a win: native predraft costs 1-4%. With the hook it gains 2-4% (E98). Not isolated; a likely
  part: a predrafting step passes `allow_nucleus=not can_batch_predraft` to oMLX's acceptance, so stock loses its
  nucleus fast path there, while the hook's acceptance kernels do not take that path. Stock's batched drafter is also
  slower than the hook's (E83-E85), so the queued draft overlaps less.
- `tests/test_nativepre.py` with the drafter left stock (no INKLING_DRAFT* patches): 416 of 416 checks equal, PASS.
- oMLX main changed the gate in #5941 (merged 6 Dec, after 0.8.5): a context-copy drafter now predrafts unless a row
  holds copied drafts or is within depth + 1 tokens of a commit boundary. So the issue would have been moot, and on
  main stock Inkling 2 will predraft on most batched steps, which this measurement says may cost stock 1-4% at 16-32
  requests. Measured on main: E100.
- `nativepre.py` now recognizes main's relaxed gate: it changes nothing there and returns installed, so conc.py keeps
  bpredraft's older `_advance_group` (no copy-aware gate) out. Checked against main's source (f7a8136f) by a stubbed
  `inspect.getsource`; 0.8.5 and 0.8.4 behave as before.


**E100: on stock oMLX main, #5941's relaxed predraft gate costs Inkling 2 2-4% at 16-32 requests (2026-12-06).**
Main at f7a8136f (6 Dec) in its own env (`~/src/inkling-research/omlx-main-env`: 0.8.5's pinned packages offline, a
`.pth` to a detached worktree `~/src/omlx-main`; native extensions and metallibs copied from the 0.8.5 release, since no
native source changed between v0.8.5 and f7a8136f). No hook. Arms: main as merged vs main with 0.8.5's gate
(`not getattr(drafter, "context_copy", False)`) rebuilt into `_advance_group`; both count batched steps and predrafts
(`research/omlx-main-predraft/probe/`). Side server, production's settings, 2 rounds alternated, 4 runs per level
(`research/omlx-main-predraft/ab.sh`, `research/results/maingate-e100.txt`):

| Requests | main, 0.8.5's gate | main as merged (#5941) | Change |
|---|---:|---:|---:|
| 8 | 236-242 (239) | 235-241 (238) | -0.5% |
| 16 | 282-286 (284) | 274-280 (277) | -2.4% |
| 32 | 370-373 (371) | 350-363 (357) | -3.8% |

- As merged, Inkling 2's DSpark drafter predrafts on 1,999 of every 2,000 batched steps (no row holds copied drafts
  and the model sets no commit alignment); with the old gate, on none. No errors in any arm-round.
- Same size as E99 (0.8.5 with the gate removed: -0.6 / -2.9 / -3.8%), so main's other changes do not move it.
- So the upstream report is a regression in main for Inkling 2, not E97's "gate blocks a win": draft in
  `release/upstream/omlx-issue-inkling2-batched-predraft.md` (not posted; the owner posts it, as a comment on #5941 or
  an issue). The hook is unaffected: on 0.8.5 nativepre lifts the gate and wins with the hook's drafter and acceptance
  (E98); on main it keeps main's gate (E99).
- Main itself is ~ 0.8.5 for stock Inkling 2 here (smoke: 1 request 131 tok/s, 8 requests 236).


**E101: the fix for E100, on a branch: Qwen4 keeps #5941's batched predraft, other context-copy drafters go back to
0.8.5's condition. Stock main +2.8% at 16 requests, +5.5% at 32 (2026-12-06).** Why not keep the predraft and the
nucleus path both: the nucleus verify fast path can return a packet the host later redraws (`_settled_verify`), and a
predraft is queued from the GPU-side packet before that read, so a predrafting step must pass `allow_nucleus=False`.
That trade is what loses for Inkling 2's sampled rows. Branch `fix/inkling2-batched-predraft-gate` on
github.com/dkrisman/omlx (3bf916f2, off main f7a8136f; worktree `~/src/omlx-main`): `DFlashDrafter.predraft_between_copies`
(default False; the Qwen4 DFlash2 loader sets it next to `context_copy` and `wide_after_one_window`), and the gate lets a
context-copy drafter predraft between copies only with that flag. #5941's own test sets the flag; a new regression test
(`test_context_copy_drafter_skips_batched_predraft_without_opt_in`) fails without the gate change and passes with it.
DFlash / MTP / Qwen4 suites 1,265 passed; Inkling / DSpark / VLM MTP 378 passed. Hardware, stock main as merged
(`~/src/omlx-main-base`) vs the branch, same env, side server, production's settings, 2 rounds alternated, 4 runs per
level (`research/omlx-main-predraft/ab-fix.sh`, `research/results/gatefix-e101.txt`):

| Requests | main as merged | main + fix | Change |
|---|---:|---:|---:|
| 8 | 239-242 (240) | 235-241 (239) | -0.7% |
| 16 | 274-278 (277) | 281-289 (284) | +2.8% |
| 32 | 355-362 (358) | 373-382 (377) | +5.5% |

- Counters: as merged, predraft on 1,999 of 2,000 batched steps; with the fix, on none. No errors.
- Qwen4's path is unchanged by construction (same condition when the flag is set); not run here (no Qwen4 model on
  this machine). Greedy requests not measured (they don't use the nucleus path, so predraft may help them).
- Branch pushed (owner's go-ahead, "if it pans out"). The #5941 comment linking it (version A of
  `release/upstream/omlx-issue-inkling2-batched-predraft.md`, paragraphs unwrapped) was posted on 6 Dec with the owner's
  OK: https://github.com/jundot/omlx/pull/5941#issuecomment-7454889983

**E102: the E101 fix rebased on main after #6045 for the PR: +0.8% / +3.1% / +5.1% at 8 / 16 / 32 requests
(2026-12-06).** #6045 (the ragged sliding-window write, E94) merged on 6 Dec, and main moved 46 commits to 546aa681
(`fused_batch.py` gained `reserve_append_room` in `advance`, away from the gate; no native or runtime-dependency
changes, so the env's copied kernels still fit). The branch rebased cleanly (574dc3d5, force-pushed to the fork; the
commit message now carries these numbers and the Co-Authored-By trailer). Same harness as E101
(`research/omlx-main-predraft/ab-pr.sh`, base worktree moved to 546aa681), `research/results/gatefix-e102.txt`:

| Requests | main 546aa681 | main + fix | Change |
|---|---:|---:|---:|
| 8 | 240-247 (242) | 242-245 (244) | +0.8% |
| 16 | 277-286 (282) | 287-294 (291) | +3.1% |
| 32 | 401-416 (407) | 424-431 (428) | +5.1% |

- With #6045 in, stock main at 32 requests is ~407 (E101's f7a8136f: ~358); the gap the fix closes is about the same.
- Counters as E101: main predrafts on 1,999 of 2,000 batched steps, the fix on none; 0 errors in all four arms.
- Tests on the rebased branch: the new regression test fails against main's code and passes here; #5941's test
  passes in both. Default suite (`-n auto`): 20,322 passed, 3 failed in `tests/test_m5_gather_qmm_nax.py` (not
  touched); that file alone passes 534/534 on main and on the branch, so the three are a parallel-run artifact.
- Black/Ruff flag these files on main too (CI runs neither); no flag falls on a changed line.
- Opened 6 Dec as https://github.com/jundot/omlx/pull/6074 (body in `release/upstream/omlx-pr-inkling2-batched-predraft.md`, the owner's TL;DR);
  merged 2026-12-06 as 4fb81c92 in the maintainer's own form, not ours: "keep the nucleus verify on predrafted
  sampled steps". `_verify_stochastic` loses `allow_nucleus` (the nucleus verify always runs) and a batched or
  single-row predraft is discarded when any row's packet needs a host redraw; #5941's relaxed gate stays, and no
  `predraft_between_copies` flag exists (E104).

**E103: bpredraft's batched acceptance (E85) and predraft inputs (E87) ported to 0.8.5's native predraft: both work,
neither measurably faster; and native predraft survives jundot/omlx#6074 (2026-12-06).** With native predraft (E98)
bpredraft is not installed, and two pieces lived only in its copy of `_advance_group`: production's
`INKLING_ACCEPT_BATCH=1` did nothing on 0.8.5, and `INKLING_DRAFT_HOST=1` kept only its draftbatch.py half.
`nativepre.py` now has, each off by default and only with native predraft:
- `INKLING_NATIVE_ACCEPT=1`: the stochastic branch's per-request acceptance stack (on 0.8.5 already accept.py's
  kernel per request, since accept.py's `_verify_stochastic` ignores `allow_nucleus`) is tried after one
  `bpredraft._accept_batched` call (accept.verify_packets; a batch with an ineligible request keeps the stack).
  Source rewrite, asserted once; the same block in main.
- `INKLING_NATIVE_HOST=1`: `fused_batch._predraft_rows` replaced by `_predraft_rows_host` (`_predraft_rows` +
  `predraft_batch` with one capture join and one split per array, bpredraft's `_queue`). `test_nativepre.py` with
  `NATIVEPRE_HOST=1`: 416 / 416 (12 x 16) and 1584 / 1584 (32 x 24) checks bit-identical; the plain mode 416 / 416;
  `test_acceptb.py` PASS (8 / 16 / 32 requests 1.98 / 2.13 / 6.46 -> 1.28 / 1.08 / 3.41 ms).
- **Forward compatibility.** With #6074 merged, the old "already on" branch would have stepped aside while the DSpark
  drafter (no `predraft_between_copies`) got no predraft, and bpredraft would be skipped too. (As merged, #6074 has no
  such flag, E104; the branch stays for safety.) Where the source reads
  `predraft_between_copies`, the rebuilt step now sets it on a context-copy drafter (upstream's condition, not the
  lifted gate). Checked by installing against 0.8.5 (gate lifted), main 546aa681 (relaxed gate kept) and main +
  #6074 (opt-in set), switches on and off.

Side server, production's switches on 0.8.5, 3 rounds, arm order rotated, 6 runs per level per arm
(`research/omlx-0.8.5-native-extras/ab.sh`, `research/results/nativex-e103.txt`), aggregate tok/s:

| Requests | base (production) | + accept | + accept + host |
|---|---:|---:|---:|
| 6 | 340-360 (350) | 340-358 (349) -0.2% | 341-356 (348) -0.5% |
| 8 | 415-433 (422) | 423-434 (428) +1.4% | 420-434 (428) +1.4% |
| 16 | 608-627 (617) | 611-626 (618) +0.2% | 617-632 (624) +1.3% |
| 32 | 744-772 (759) | 744-768 (755) -0.6% | 738-782 (765) +0.7% |

- Per round only accept + host at 16 requests is ahead every time (+0.3 / +1.8 / +1.7%); every other cell swings both
  ways. Batched acceptance took every counted step (0 per-request fallbacks); acceptance 2.05-2.06 tokens per cycle in
  all arms; 0 errors. E85's synced phases at 32 requests split its saving into drafting -2.8 ms (the drafter attention
  kernel, active on 0.8.5 anyway) and acceptance -1.6 ms (the part ported here: ~2% of a step if it sat on the critical
  path, which these runs neither show nor rule out); E87's bundle gain at 32 requests was largely its forward kernels
  (forward -2.5%, also active), the predraft inputs ported here saving ~2 ms of host graph that overlaps GPU work.
- Not turned on; production unchanged. the service script notes which E85/E87 switches still act on 0.8.5 (infra 4cabcc4).
- Seen while porting, not changed: 0.8.5 adopts a predraft on counts alone and relies on `allow_nucleus=False` so the
  GPU packet equals the settled one. accept.py's hook keeps `allow_nucleus=True` on its fallback and its kernel misses
  are redrawn densely, so a redraw that keeps the count but changes the anchor would adopt a block drafted from another
  anchor: a draft-quality cost only (acceptance uses the q it was drawn with). Production: 1 miss in 58,000 cycles.

**E104: the hook on oMLX main after #6045 and #6074: level with production on 0.8.5, after one compatibility fix
(2026-12-06).** Main at 4fb81c92 (base worktree `~/src/omlx-main-base`, main env, side server via `SIDE_PYPATH`; no
native changes since 0.8.5, so the copied kernels fit). #6074 merged in the maintainer's form, not ours: the nucleus
verify now always runs and a predraft is dropped when any row needs a host redraw; `_verify_stochastic` lost its
`allow_nucleus` argument, and the predraft gate is #5941's relaxed one.
- **The fix.** depthgate.py, replaycap.py, accept.py and draftfuse.py wrap `_verify_stochastic` and pass
  `allow_nucleus` to the original, so on main every call that fell through (depthgate on most cycles) would raise
  `TypeError`. `compat.verify_caller` hands each wrapper the original as is when it takes the argument (0.8.4, 0.8.5,
  or another hook's wrapper) and otherwise drops it, which is what main does anyway. On 0.8.5 test_accept,
  test_draftfuse and test_depthgate_unit (gate full) pass. Needed before production moves to a release with #6074.
- Smoke (`research/omlx-main-hook/smoke.sh`): every kernel and batched piece installs as on 0.8.5; raggedwin steps
  aside (oMLX writes ragged rows with one scatter now, #6045); nativepre keeps main's relaxed gate (E99 branch).
- A/B, 2 rounds, order reversed (`research/omlx-main-hook/ab.sh`, `research/results/hookmain-e104.txt`):

| | 0.8.5 (production) | main | main, gate lifted |
|---|---:|---:|---:|
| 1 request, mean of code / prose / explain | 187.8 | 186.7 (-0.6%) | 186.8 (-0.5%) |
| 6 requests | 343-361 (353) | 350-354 (351) -0.5% | 344-349 (347) -1.9% |
| 8 requests | 416-438 (429) | 407-424 (418) -2.6% | 422-427 (425) -1.0% |
| 16 requests | 607-625 (617) | 611-624 (619) +0.3% | 608-624 (616) -0.1% |
| 32 requests | 738-764 (749) | 742-754 (748) -0.2% | 747-755 (751) +0.2% |

- Every cell within the runs' spread; 0 errors; acceptance 2.06-2.08 tokens per cycle in every arm. Lifting main's
  relaxed gate (`INKLING_NATIVE_PREDRAFT_LIFT=1`, research switch) buys nothing: keep main's gate. With #6074 the
  predraft keeps the nucleus verify, which is why stock main no longer loses from it; the hook's acceptance kernel never
  used that path, so the hook sees no change.
- So the next oMLX release needs no new hook work beyond `compat.py`: the ragged-write patch steps aside on its own,
  and the batched path is as fast as on 0.8.5. (E103's wrong-anchor note no longer applies there: main drops the
  predraft on a redraw.)

**E105: the release README's 0.8.4-only figures re-measured on oMLX 0.8.5 (2026-12-06).** Production's switches
(`research/omlx-0.8.5-measure/run.sh`, `research/results/measure085-e105.txt`):
- **Verify forward**, 3-row block (`decode_bench.py --rows 3 --text`): stock 14.30 ms, hook 11.12 ms (E38 on 0.8.4:
  11.25).
- **One request**, synced parts (`INKLING_PROBE=1`): verify 11.6-11.9 ms (graph build 6.0), draft 2.5 ms; 1.85-2.09
  tokens per cycle.
- **Batched step**, synced phases: new `INKLING_PROBE=5` (cycle_probe.activate_batched), which marks the phases of the
  native-predraft step from functions it looks up at call time (backbone, `_predraft_rows`, `_ragged_trim_rows`,
  `_clear_rollback`), as bpredraft's `INKLING_PREDRAFT_PROF` did for its own step. ms per step at 8 / 16 / 32
  requests: forward 32.4 / 39.7 / 52.5, acceptance 1.0 / 1.7 / 3.5, predraft 4.2 / 5.8 / 9.0, settle and row
  cycles 0.4 / 0.6 / 1.0, rollback 0.5 / 0.5 / 0.6, adopt 0.1 / 0.2 / 0.4; step 38.6 / 48.6 / 67.1, plus 1.4 / 2.2 /
  4.4 to the next step's forward. Against 0.8.4's ~75 ms at 32 requests (forward ~58, drafting ~12, E85/E89) both
  the forward and the drafting are lighter; not broken down further.
- **Fidelity, full stack** (`check_logits.py`, 256 steps, stock's greedy output): KL 1.80e-3, top-1 100.0%;
  stock's prefill floor 1.53e-3, 99.2%. Same as this stack on 0.8.4 (E95). The README's old 1.46e-3 / 99.2% was E37's
  measurement of the stack as it was then (floor 1.31e-3); why it differs (later kernels, MLX 0.32.4 -> 0.32.5) was
  not looked into. These replace it.
- **Fidelity, 9 languages** (`run_e55.sh`): median KL 0.74-1.12x the floor, 40 single-position spikes against the
  floor's 42; identical to E55 on 0.8.4 (the single-row kernels give the same logits on both versions, E95).
- **Batched path** (`test_expsplit_logits.py`, 18 blocks, 16 and 32 requests), each switch against oMLX's batched
  forward vs batching's own drift: all five pass (split~stock 1.3-2.1e-3, stock~single 1.6-2.9e-3); the whole batched
  stack is 1.6-1.9e-3 from each request alone. The test counted only expsplit's per-matmul `calls`, which the fused
  block (E74, production) never moves, so its split arm failed "ran in the wrong arm"; it now counts all three paths.
- Release README updated (time breakdown, fidelity bullets).

**E106: public release, github.com/dkrisman/inkling-kernels (2026-12-06, owner's go-ahead).** One commit (44c8508) of
the draft repository's tree at 15eb125 (this repository at 205bf96, built by `release/build.sh`: 677 files, 6.6 MB),
no draft history; the commit identity is the owner's GitHub noreply address. Before it:
- `research/release/verify.sh` on a separate export of the same tree (`research/results/relverify-e106.txt`): the
  tree's own launcher on a side server, 0 errors, every kernel and native predraft installed, chat code 198-210 /
  prose 176-182 / explain 167-189 / ~11k context 164 tok/s, 16 requests 631 tok/s; the ten GPU tests from inside the
  tree pass.
- Scan of the tree: no HANDOFF or briefs, no email addresses but the commit trailers' noreply, no home paths,
  hostnames, private repository or service names.
- A fresh clone of the public repository equals the verified tree.

**E107: E51's checkpoint as the only drafter is level with production everywhere measured; no training needed to
drop the routing (2026-12-06). Not switched on.** Goal (owner): one drafter for short and long prompts, replacing
Intuit's checkpoint plus the routed long trunk. `long_trunk.safetensors` is a complete drafter checkpoint (same 54
tensors as Intuit's; E51's layers, norm, mask embedding and fuse weights, Intuit's Markov head unchanged), so it loads
through `INKLING_DSPARK_WEIGHTS` with no routing. Scripts `research/unified-drafter/`, results
`research/results/unified-e107.txt`; oMLX 0.8.5, production's switches, side server.
- **Offline** (`eval_accept.py`, held-out, tokens per cycle at depth 3), Intuit -> E51: the short mix (385 sequences,
  0.8.3 captures) 2.414 -> 2.443 (+1.2%, no category worse), long prompts 2.294 -> 2.391 (+4.2%), code edits 2.778 ->
  2.883 (+3.8%).
- **Live, production (Intuit + routed E51) vs E51 only** (`ab.sh`): chat -0.12% ±0.68, code suite -0.50% ±0.74, edit
  -2.74% ±2.57 (4 rounds) and 225.7 vs 220.9 in the second A/B (pooled 20 runs each: 223.6 vs 223.3); 8 / 16 / 32
  requests -0.6 / -0.7 / +0.4% (6 runs each); 8 concurrent ~11k-token prompts +0.1% per stream. 0 errors.
- **Long prompts, single requests, three arms** (`ab-long.sh`, 6 rounds x 2, 4,096 tokens), against Intuit only:
  production's routing +1.48% ±1.03, E51 only +2.68% ±1.18 (long-context chat +1.4 / +1.6%, edit +1.5 / +3.7%). So
  the trunk still pays on 0.8.5 (E51 on 0.8.4: +3.0% ±1.3).
- **Where the gain comes from.** On the short prompts and the long chat prompt E51 does not accept more drafts than
  Intuit's: batched steps (fixed 2 drafts, no gate) accept 63.38% with either (a1 0.650 vs 0.648; ~290k drafts each),
  and 60.2 vs 60.5% on the 8 long prompts, which production drafts with Intuit's trunk (routing only covers
  single-request drafts, `len(rows) != 1` in draftw.py). Single requests gain through the gate instead: with E51 it
  keeps 3 drafts less often (chat 30 -> 27%, code 52 -> 48%, long prompts 49 -> 42%), so cycles are 0.5-1.2% cheaper
  at about the same tokens. Only edit shows more tokens per cycle (+6.8% vs Intuit).
- **The offline measure does not predict live acceptance** on the benchmark prompts: +1.2% (short) and +4.2% (long)
  offline, 0.0 live. Rounds 1-2 saw the same (PLAN.md). Batched steps are a far sharper live instrument than tok/s:
  no gate, ~300k drafts in 12 minutes, so acceptance resolves to ~0.1 point; with a broad prompt set
  (`concurrency_bench.py --prompts`, added here) it is the measure to train against.
- Before any training: recapture a held-out slice on 0.8.5 and check the stored taps and the offline numbers against
  it (the short captures are from 0.8.3; E50 showed a version change can erase a trunk's gain).

**E108: production runs E51 as its only drafter; the long-prompt routing is off (2026-12-06, owner's yes).**
The launcher sets `INKLING_DSPARK_WEIGHTS` to `~/models-intuit/Inkling-2-Mini-dspark-long-algr/long_trunk.safetensors`
and no longer sets `INKLING_DSPARK_LONG_WEIGHTS`; `tools/live_env.sh` and the example launcher (`omlx-inkling.sh`) match.
Basis: E107. Results `research/results/unified-switch-e108.txt`.
- Production check (`chat_bench.py`, 3 runs per prompt, before -> after the restart): code 205.2 -> 206.3, prose
  178.1 -> 171.6, explain 171.7 -> 177.6, long context 167.9 -> 167.4; mean 180.7 -> 180.7. Six more prose and
  explain runs on the switched server: 178.4 and 173.8, so the two swings were run-to-run noise (E107's 12-run A/B:
  prose -0.9%, explain +0.4%).
- Server log: drafter weights from the E51 file, no `drafter route` lines (routing not installed), native predraft
  on, 0 errors.
- What changes in behavior: batched drafts (5+ requests) and short single requests now draft with E51's trunk
  (before: Intuit's), long single requests as before. No per-request trunk swap in `_draft_batched` any more.
- `draftw.activate_long` stays in the repo, unused by production (a research switch: `INKLING_DSPARK_LONG_WEIGHTS`).
  Intuit's checkpoint stays on disk (`~/models-intuit/intuit-Inkling-2-Mini-dspark/`) for rollback; the launcher's
  comment says how to go back.
- `research/unified-drafter/ab.sh` and `ab-long.sh` now set their "prod" and "intuit" arms explicitly (they relied on
  `live_env.sh`'s old default), so they still measure what E107 measured.
- Published the same day (owner's yes): the public repository's README and example launcher install and load the
  one checkpoint, and the Hugging Face model card describes the file as a drafter for every prompt (it was
  introduced as a long-prompt trunk; the file and its name, `long_trunk.safetensors`, are unchanged).
  Before the push, `research/release/verify.sh` on the updated tree (`research/results/relverify-e108.txt`): the
  tree's launcher loads the one checkpoint, 0 errors, chat code 197-202 / prose 171-178 / explain 175-182 / ~11k
  context 159-172 tok/s, 16 requests 622 tok/s; the ten GPU tests pass.

**E109: drafter groundwork on oMLX 0.8.5: the stored captures are still valid, and a live acceptance benchmark that
separates drafters to ±0.4% (2026-12-06).** Parts 1 and 2 of the drafter plan; no training yet. Scripts
`research/drafter-085/`, tool `tools/accept_bench.py`; results `research/results/recapture-e109.txt` and
`research/results/accept-live-e109.txt`.
- **Captures (part 1).** `recapture.py --split heldout` replays stored tokens through the current stack. The first 24
  long sequences captured on 0.8.4 came back bit-identical on 0.8.5 (taps, top ids, top log-probs), so `gen-long-084`
  and `gen-code-084` need no redo. The 385 held-out sequences captured on 0.8.3 (`gen`) drifted a little: relative
  RMS tap difference 0.9% at layer 5, 4.0% at 23, 5.2-6.5% at 41, 5.6-7.5% at 48 (long context up to 15.8%);
  teacher top-1 agreement 98.32%, total variation 0.014. Offline scores on old and new captures are the same
  (Intuit 2.4138 -> 2.4135 tokens per cycle, E51 2.4431 -> 2.4425; no category moves by more than 0.003). So the
  training data needs no recapture, and stale captures are not why offline gains failed to show live.
- **Live benchmark (part 2).** `accept_bench.py` sends the held-out distillation prompts (475 prompts in 8
  categories, 532 requests with prose and long context repeated) to a side server and reads oMLX's per-request
  finish line (`depth[d1=acc/att,...]`). Three things were needed before the counts meant anything:
  - Waves of requests that start together. oMLX rebuilds a request's state when another joins, so with a pool that
    refills the finish line covered only 25% of the tokens.
  - A forced depth: `INKLING_CONC_BATCH=99 INKLING_GATE_FORCE=3` puts every request on the single-request lane path
    with 3 drafts every cycle. With the gate on, which cycles try a second and third draft depends on the drafter.
  - Each line tied to its prompt, so arms compare prompt by prompt (most of the spread between requests is the
    prompt: ±1.9 points on a1 for 50 chat requests). `INKLING_LOG_UIDS=1` (research, off by default; `draftw.log_uids`)
    logs each request's uid and prompt length; the tool matches on that, then on finish reason and token count
    (each request of a wave has its own token cap). 2-6 of 532 lines per arm stay unmatched and are left out.
  One arm takes 35 minutes (not the 12 first estimated) and resolves tokens per cycle to ±0.4% over all prompts,
  ±0.8-1.5% within a category.
- **Baselines** (tokens per cycle with 3 drafts, 1 + a1 + a1 a2 + a1 a2 a3; ± jackknife over prompts):

  | Category | Intuit | E51 vs Intuit | Bundled vs Intuit |
  |---|---:|---:|---:|
  | chat | 2.108 | -0.57% ±0.98 | -11.33% ±1.47 |
  | explain | 1.829 | +3.85% ±0.91 | -10.22% ±0.88 |
  | prose | 1.878 | +2.26% ±1.41 | -5.41% ±1.45 |
  | code | 2.303 | -0.72% ±1.00 | -5.29% ±1.24 |
  | structured | 2.436 | -0.54% ±0.78 | -6.63% ±0.74 |
  | math | 2.622 | -0.56% ±1.48 | -7.73% ±1.11 |
  | long context | 2.067 | +3.93% ±1.50 | -4.55% ±1.19 |
  | code edits | 2.534 | +2.34% ±0.74 | +2.17% ±0.80 |
  | short (first six) | 2.167 | +0.97% ±0.44 | -7.63% ±0.48 |
  | all | 2.212 | +1.43% ±0.39 | -5.87% ±0.43 |

  E51's first draft is accepted 1.21 ±0.32 points more often than Intuit's over all prompts (61.1% against 59.9%).
  The bundled drafter is the better one on code edits only.
- **Live against offline.** Over the 7 categories `eval_accept.py` scores, E51's live gain is +1.40% ±0.44 against
  +1.20% offline. By category the levels track closely (r = 0.997) and the gains loosely (r = 0.80): offline gains of
  2% or more show live (explain, prose, long context), gains under 1.5% do not (chat, code, structured, math: live
  -0.5 to -0.7%, each within one standard error of zero).
- **A gap at the first draft.** Live tokens per cycle sit 7-10% under the offline figure in every category, and the
  first draft is accepted 6-9 points less often live than offline (chat 56.9% against 63.1%, structured 67.5% against
  75.8%). Offline a2 and a3 are teacher-forced marginals and live a2|1 and a3|2 are conditional, so those columns
  don't compare; a1 does. Not explained yet. If it is mechanics (what the drafter sees at the first position of a
  live cycle) and not the offline measure being optimistic, it is worth more than E51's whole gain.
- **Read for training:** the offline score is a usable target if a candidate has to clear +2% offline, and one arm of
  the live benchmark confirms or rejects it in 35 minutes. E51's +1% on short prompts is too small to see in tok/s
  (E107, E108: level).
- **Launcher:** production no longer sets `INKLING_ACCEPT_BATCH` (inert on 0.8.5 with native predraft, E103; infra
  c6ff545, owner's request). After the restart: code 206.0, prose 172.1, explain 173.8, long context 161.5 tok/s
  (3 runs each), 0 errors. `tools/live_env.sh` and the example launcher keep it: on oMLX 0.8.4 native predraft steps
  aside and bpredraft, which reads it, is installed.

**E110: the gap between live and offline acceptance is how each counts, not a fault in the live path
(2026-12-06).** E109 left live tokens per cycle 7-10% under the offline score and the first draft accepted 6-9 points
less often. Script `research/drafter-085/cyclesim.py`; results `research/results/cyclesim-e110.txt`.
- **Cause.** `eval_accept.py` averages over anchors drawn evenly from the completion. A server does not visit
  positions evenly: a cycle that accepts k drafts moves the next anchor k + 1 tokens on, so a stretch where drafts
  are rejected holds a cycle per token or two and an easy stretch one per 4. oMLX counts per cycle, so the live
  figures are averages over cycle starts, which sit more often in hard text (anchors whose first draft is accepted
  under 10% of the time are 12% of positions and 16% of cycle starts).
- **Check.** `cyclesim.py` scores every completion position of the 385 held-out sequences as an anchor (288,221;
  the same drafter path as `eval_accept.py`), then walks each sequence in expectation, cycle by cycle. For Intuit's
  drafter the walk gives the live numbers within their standard errors in nearly every cell:

  | Category | a1 live | a1 walk | Tokens per cycle live | walk | even (the old score) |
  |---|---:|---:|---:|---:|---:|
  | chat | 56.9% ±1.9 | 57.5% | 2.108 ±0.051 | 2.110 | 2.303 |
  | explain | 47.0% ±1.2 | 47.3% | 1.829 ±0.026 | 1.838 | 2.027 |
  | prose | 49.1% ±1.9 | 48.7% | 1.878 ±0.057 | 1.852 | 2.041 |
  | code | 62.3% ±1.3 | 62.3% | 2.303 ±0.039 | 2.264 | 2.484 |
  | structured | 67.5% ±1.5 | 69.2% | 2.436 ±0.045 | 2.462 | 2.645 |
  | math | 71.5% ±1.9 | 71.1% | 2.622 ±0.057 | 2.584 | 2.802 |
  | long context | 55.8% ±2.6 | 55.3% | 2.067 ±0.066 | 2.058 | 2.283 |

  The walk is within -1.7% to +1.1% of live tokens per cycle by category; the even score is 7-10% over. Code's later
  drafts are accepted 2-3 points more often live than the walk says (a2|1 65.3% against 62.7%); not looked into.
- **So nothing is lost in the live path.** The offline drafter model (4-bit layers, 4-bit head, folded Markov bias,
  shortlist, candidate rule) describes what the server does; there is no 7-10% to recover there.
- **E51's gain, three ways** (tokens per cycle over the 7 offline categories): live +1.40% ±0.44, walk +1.46%, even
  +1.11%. Short categories: +0.97% ±0.44, +1.05%, +0.76%. Per category the live figures scatter around the walk's
  (chi-square 13.4 on 7, p about 0.06), so a category's live figure from one run is not finer than the walk's.
- **A screening tool.** The walk takes about 6 minutes of GPU per checkpoint and compares drafters on the same text,
  so it has no sampling spread between arms. It replaces the 35-minute live run for screening candidates; the live
  benchmark confirms a winner.
- **What a loss would weight to count cycles** (`--sens`: cycles saved per unit of acceptance, from the walk's
  backward pass; short categories). By draft 1 : 0.47 : 0.18, where training uses 1 : 0.6 : 0.35 (`WPOS`). For the
  first draft, an anchor accepted under 10% of the time weighs 1.59x the mean and one over 90% 0.79x. Both are
  moderate shifts; whether a loss weighted this way trains a better drafter is untested.

**E111: one training run with a loss weighted to count cycles: +0.5% tokens per cycle on short prompts, under the
+2% bar. The drafter line stops (2026-12-06).** Scripts `research/drafter-085/train.sh`, `cycweights.py`,
`research/distill/train_long.py --cycle-weights`; results `research/results/cycle-train-e111.txt`.
- **Run.** Start from production's drafter (E51) with E51's recipe (Markov head frozen, QAT, loss 0.85 TV / 0.10
  KL / 0.15 calibration, lr 1.5e-5, 10,000 steps). Data: the short sequences of `gen` and `gen-b` (1,777 + 1,000,
  weighted 2x), plus `gen-long-084` (3x) and `gen-code-084` unweighted so the checkpoint keeps E51's gains there.
  For the short sequences, the TV term of each anchor and draft is weighted by the cycles a unit of acceptance saves
  there (E110's sensitivities, from E51's acceptance at every position: 2,149,591 anchors, 32 minutes of GPU; the
  walk's start spread over the first 4 anchors). Training 1 h 44 min at 0.62 s per step.
- **Result** (`cyclesim.py`, 385 held-out sequences, against E51): short prompts **+0.51%** tokens per cycle per
  cycle walk (+0.29% counted evenly), first draft at cycle starts +0.64 points; all categories +0.49%. Every
  category is up a little (explain +0.94%, prose +0.97%, chat +0.70%, code +0.35%, long context +0.35%, structured
  +0.16%, math +0.10%). The weighting moved the gain toward cycle starts as intended (the walk gains more than the even
  count), but the size is a quarter of the bar. No live run; the
  held-out long-context and code-edit sets were not screened. Not shipped, and the checkpoints were
  deleted the same day (owner; the final one's sha256 was 2f3203d02c81d09c...). `train.sh` reproduces the run.
- **Why more of the same will not help.** E51 scores the same on its training text as on held-out text (walk: 2.222
  and 2.220 tokens per cycle on `gen` and `gen-b` train, 2.211 held-out short). There is no gap for more data or more
  steps to close: the drafter is at what its size and its inputs allow on this distribution, and reweighting only
  moves that capacity around. Four training attempts now sit between +0.5% and +1.9% offline (E32, E33, E51, this).
  A larger gain would need a different drafter (more layers or width, more taps), which is a new model, not a
  fine-tune, and costs draft time per cycle.
- **Memory.** The first start was stopped by memguard at step ~750 (compressor +55 GB with 76% of memory free): a
  step on a 15-25k-token sequence peaks at 130-160 GB in MLX, and the freed buffers stayed in MLX's pool until the
  settle every 10 steps. `train_long.py` now settles right after any step that peaked over 40 GB and logs the peak;
  the second start ran 10,000 steps with no compressor growth and 68% or more of memory free.

*Entries E112-E125 of the lab's log are not in this repository; a few references elsewhere point at them.*

**E126: the upstream note's server numbers on oMLX as released (0.8.6rc1) with the public model: stock, oMLX's
affine8, and kvpack alone. Backbone time per cycle at 738k tokens 47.4 / 36.3 / 28.9 ms, footprint in decode 41.0 /
31.1 / 24.8 GB, restore peak 65.7 / 38.0 / 25.0 GB; short and concurrent requests unchanged.**
(`research/kvcore/upstream.sh`, `research/results/upstream-e126.txt`; the draft in `release/upstream/` is updated)
- **Setup.** oMLX 0.8.6rc1 from its release wheel (checksum as published; kept in `~/.local/share/omlx-wheels/`)
  in its own environment `~/.local/share/omlx-0.8.6rc1`, which takes its dependencies from 0.8.5's through a
  `.pth` file (the two wheels declare the same requirements; MLX 0.32.5). Model:
  `mlx-community--Inkling-2-Mini-oQ4e-mtp` from the Hugging Face cache, MTP on, fixed depth 2 (its entry in
  `model_settings.json`). Stock and affine8 arms: no hook on the path, no `INKLING_*` or `MLX_*` variable (so
  oMLX's default buffer limits, not production's). Packed arm: the hook with `INKLING_KERNELS=kvpack
  INKLING_KV_FORMAT=fit4` and nothing else. One fresh server and cache folder per arm, the model folder empty so
  only this model loads. Quiet machine throughout (no ffmpeg, load about 2). One run per cell.
- **kvpack alone works**: on 0.8.5 first (a 67k prompt: backbone 19.8 -> 18.5 ms per cycle), then on 0.8.6rc1; the
  six kvcore tests, storetail, snapthin and omlxcheck pass on 0.8.6rc1.
- **Long prompts** (dense / affine8 / packed; `trace_long.py`, each size cold and again from the prompt cache):

  | Prompt tokens | 66,773 | 186,959 | 738,293 |
  |---|---:|---:|---:|
  | Backbone ms per MTP cycle, cold | 20.1 / 19.3 / 18.2 | 24.2 / 22.4 / 19.6 | 47.4 / 36.3 / 28.9 |
  | ... restored | 19.9 / 19.1 / 18.3 | 24.8 / 22.4 / 19.6 | 46.3 / 36.6 / 28.9 |
  | Decode tok/s, cold (sampled text) | 96.8 / 95.3 / 113.9 | 79.5 / 79.1 / 93.9 | 46.2 / 55.0 / 68.5 |
  | Tokens prefilled cold | 66,773 | 121,423 | 551,925 |
  | Prefill tok/s (those over the first-token time) | 4,804 / 5,097 / 5,021 | 3,309 / 3,282 / 3,345 | 1,518 / 1,429 / 1,477 |
  | Footprint peak in prefill, GB | 23.2 / 22.7 / 22.1 | 27.3 / 25.5 / 24.5 | 44.5 / 37.7 / 35.2 |
  | Footprint peak in decode, GB | 19.1 / 18.2 / 17.6 | 23.2 / 20.7 / 19.7 | 41.0 / 31.1 / 24.8 |
  | Restore: first token, s | 0.4 / 0.3 / 0.2 | 0.8 / 0.5 / 0.3 | 2.6 / 1.7 / 1.0 |
  | Restore: footprint peak, GB | 21.6 / 19.4 / 18.0 | 35.3 / 22.5 / 18.8 | 65.7 / 38.0 / 25.0 |

  The packed cycle is 9%, 19% and 39% shorter than dense and 6%, 13% and 20% shorter than affine8.
  The prompts share their beginning, so the two longer ones restore the shorter one's blocks first.
- **affine8 does lower the prefill peak on stock** (44.5 -> 37.7 GB at 738k), which the draft denied; that
  sentence is gone. After the cold 738k reply the affine8 server's footprint settled at 28.2 GB instead of 16.7
  (18.1 at the next request's start); not looked into.
- **Prompt cache on disk** (the three prompts): KV blocks 22.65 / 13.05 / 6.64 GB (32.2 / 18.5 / 9.4 KB per
  token), sliding-window snapshots 58.36 GB in every arm (no thinning here), folder 81.0 / 71.4 / 65.0 GB.
- **Short requests are unchanged** (stock against packed): chat_bench code 129.9 / 134.8, prose 112.9 / 112.8,
  explain 118.2 / 121.7, long context 109.8 / 110.9 tok/s (3 runs each; backbone 15.8-16.0 ms per cycle in both);
  4, 8, 16 concurrent 200.5-204.0 / 205.1-214.5, 242.4-243.9 / 245.2-251.5, 287.6 / 290.7-293.4 tok/s (2 rounds).
- **Not main itself.** oMLX asks for numbers on main; main at a0d4cc78 (10 Dec) is 73 commits and 215 files past
  0.8.6rc1 with nothing under `omlx/cache/`, in `turboquant_kv.py`, in Inkling 2's model or kernels; of the files
  kvpack patches, `models/vlm.py` and `scheduler.py` changed in three unrelated functions. A source build of main
  needs oMLX's kernel build (cmake, the Metal toolchain); not set up. The draft says so to the owner.
- **Not re-measured on stock:** the attention-alone table. The quality replay, recall and acceptance are in E139
  (the public model, with this path alone and with the other kernels loaded).

*Entries E127-E134 of the lab's log are not in this repository; a few references elsewhere point at them.*

**E135: the dedup test's rounding difference is the order of the eight terms in each dot. The dedup kernels (K1W,
K2X) add them 0..7; the fast decode of the other expert kernels adds the pairs (0,4), (1,5), (2,6), (3,7). Both
stages differ, in about 1.5% of expert calls by one bf16 step in one element; `INKLING_LAYER0_FUSE` has no part in
it. Nothing changed. 11 Dec 2026.**
Raw output: `research/results/dd-order-e135.txt`. Tool: `tools/dd_stage_diff.py` (new).

- **The question** (E131): `test_dd` under production's full switch set has 3 of 160 rows of 8-row blocks differ
  from the path without dedup, and it looked as if `INKLING_MOE_FAST` and `INKLING_LAYER0_FUSE` were both needed.
- **Method.** The tool wraps `moe.fused_experts_conv` during verify blocks on real text (3,000 tokens of context)
  and computes every expert call on both paths from the same inputs: K1 alone (the live K1N against `moe_dd.k1`,
  K1W), both K2 kernels on the same K1 output through `moe.K1_HOOK` (K2C against K2X), and the whole call.
- **Both stages differ.** 200 blocks of 8 rows, 9,600 expert calls, production's switches: K1 differs in 141 calls,
  K2 on the same K1 output in 40 (always the conv window, the output in 24 of them), the whole call in 80. NVFP4
  layers (seen in 1-17) and the affine ones (20-23) alike. 100 blocks of 16 rows: 127 / 30 / 70 of 4,800. A call that
  differs has one differing element (of 73,728 activations in K1); an event shows in up to eight consecutive blocks
  here because the blocks advance by one token and the same token passes through rows 7 to 0.
- **`INKLING_LAYER0_FUSE` is incidental.** Without it: 133 / 59 / 109 of 9,600, the same rate. E131's "bit-identical
  without `LAYER0_FUSE`" was 20 blocks of luck: the switch moves the inputs by rounding steps, and 20 blocks hold
  only about four events (here 6 and 8 calls from four).
- **The cause is the fast decode's sum order.** Without `INKLING_MOE_FAST` (and `INKLING_MOE_DD_FAST`): 0 of 9,600.
  `dot8_fp4` / `dot8_int4` under FAST take two 4-bit codes per `half2`, the nibble pairs (j, j+4), and add
  `x[j] * v.x + x[j+4] * v.y` for j = 0..3; the dedup kernels decode through the table and add `xv[j] * f[j]` for
  j = 0..7. The same eight products, associated differently, so the float sum can differ in its last bit. With the
  dedup kernels rebuilt in memory with the pair order (`DD_PAIR=1`; the repo's kernels untouched): 0 of 9,600 at 8
  rows and 0 of 4,800 at 16 rows, in all three comparisons. E12 said as much when it lifted the dedup guard for
  FAST ("the 8-term sum order changes"); E131 did not connect the two.
- **Why a last-bit difference is visible at all.** The kernels round each dot to the activation type as stock's
  `gather_qmm` does (`float(T(g))`, again after the post-scale, and `T(z)` per slot in K2), and that type is bf16:
  8 significant bits. A float32 last-bit difference that straddles a bf16 rounding boundary becomes a whole bf16
  step, 0.4-0.8% of that value. Seen: an activation 183 -> 184 x 2^-25 (layer 4), 131 -> 130 x 2^-13 (layer 21), a
  conv-window value -239 -> -241 x 2^-10 (layer 23, two steps: the sum of eight rounded slot terms).
- **What it means in production.** Blocks of 5 or more rows run the dedup kernels, narrower ones the fast-decode
  kernels, so the same token in a wide and in a narrow block can differ by such a step: E60's note on shared
  forwards and `test_dd`'s KL of 4.2e-5 at most with top-1 equal, three orders below the stack's distance to stock.
  No request computes a token on both paths, so nothing depends on it.
- **A fix exists and is not built.** Two statements per kernel (K1W, K1X, K2W, K2X and its two variants) under
  `#if FP4_FAST` would make wide and narrow blocks agree bit for bit and let `test_dd` hold under production's
  switches (the runner gives it FAST off today, and says why). It would need timing on 8- and 16-row blocks (the
  loop the compiler builds changes) and the whole test set, and it moves production's numbers by rounding steps,
  so it is the owner's call.

**E136: `INKLING_MOE_DD_PAIR=1` (new, off) makes the dedup expert kernels bit-identical to the kernels of narrower
blocks under production's switches, and with it a request in a shared forward gets the numbers it gets alone. It
costs 0.9-1.7% of a wide block, so it is not enabled. Beside it: below about 11 rows the dedup path is now slower
than the kernels it replaces. 11 Dec 2026.**
Raw output: `research/results/dd-pair-e136.txt`.

- **The switch** (E135's fix, built on the owner's word). `moe_dd._order` rewrites the accumulation loops of K1W, K1X,
  K2W and K2X (its two shared-forward variants are built from K2X's source) to the fast decode's order,
  `a += xv[j] * f[j] + xv[j + 4] * f[j + 4]` for j = 0..3, when the switch and `INKLING_MOE_FAST` are both set.
  Otherwise the sources are unchanged byte for byte.
- **It does what it should.** `tools/dd_stage_diff.py` under production's switches plus the switch: 0 differing calls
  of 9,600 at 8 rows, of 4,800 at 16 and of 4,800 at 5 (K1, K2 and the whole call). `test_dd` under production's full
  switch set: PASS in modes `all` and `x` (without the switch FAIL, as known); with FAST off the switch changes
  nothing (PASS). `test_sharedfwd` under production's full switch set, without the settings the runner gives it:
  288 of 288 arrays bit-identical to each request's own verify and 16 of 16 decode steps after (without the switch
  285 of 288 and 12 of 16). So E60's rare flips in shared forwards were this sum order too.
- **The cost.** Ms per verify block in the model (`tools/inmodel_ab.sh`, four interleaved rounds, spread 0.02-0.05):
  5 rows 15.57 -> 15.71 (+0.9%), 8 rows 20.21 -> 20.43 (+1.1%), 16 rows 36.52 -> 37.15 (+1.7%). Presumably because
  0..7 compiles to eight fused multiply-adds per dot and the pair order needs four multiplies, four fused
  multiply-adds and four adds (read off the statements, not off the compiled code). Blocks of 5 or more rows are
  copy cycles (up to 8 rows) and the shared forwards of four or more requests, so that is where the cost would
  land; single requests' ordinary cycles (up to 4 rows) never run these kernels.
- **Dedup against no dedup by width** (`INKLING_MOE_DD=0` as an arm, two rounds, same tool; production -> no dedup):
  5 rows 15.56 -> 15.09 (-3.0%), 6: 17.29 -> 16.96 (-2.0%), 7: 18.74 -> 18.32 (-2.2%), 8: 20.27 -> 20.03 (-1.2%),
  9: 22.85 -> 22.38 (-2.1%), 10: 24.92 -> 24.75 (-0.7%), 12: 29.74 -> 29.80 (+0.2%), 16: 36.58 -> 37.63 (+2.9%). At 8
  rows the live K1 in front of the dedup K2 (`INKLING_MOE_DD_K1=0`) reads 20.11, so most of the gap is K1W. When
  dedup went in it was ahead at 8 rows (21.55 against 21.82, E12); the kernels of narrow blocks have gained since.
  This is one request's text, where rows share experts most; a shared forward of several requests has more
  distinct experts.
- **Not a setting as it stands.** `INKLING_MOE_DD=0` or a higher `INKLING_MOE_DD_ROWS` also switches off the shared
  forward below that width (`moe.conv_seq_ok`: K2X is the only kernel with a conv state per sequence). A threshold
  for single-sequence blocks only would be a new switch; it would give copy cycles 0.25-0.5 ms (dedup's own 0.6 ms per
  copy cycle was about +0.3% on edit tasks when it went in, so +0.1-0.25% there) and make those blocks bit-identical to narrow ones for free. Not built.
- **Reading it.** The switch buys exactness (a wide block equals the same rows in narrow blocks; a request in a
  shared forward equals itself alone; both tests hold on production's switch set) for about 1-1.7% of copy cycles
  and of shared forwards. Nothing visible depends on that exactness today (E135), so it stays off; the owner's call.
- **Tests, and two that production's batch rule had broken in the runner.** `tests/run_all.sh` with the switch
  exported: 60 pass, 2 fail, 3 skipped or tools. The two fail without the switch as well, since `tools/live_env.sh`
  mirrors `INKLING_KV_SPLIT=all` (E132; the runner had not been rerun since): `test_kvpack` 30/35, its five checks
  of the outlier rule, which `all` replaces by design; `test_rollfast` with "'PackedBatch' object has no attribute
  '_idx'", because it merges eight rows (a `PackedBatch` under `all`) and calls the model's rollback directly.
  Serving does not do that: oMLX's `fused_batch._ragged_trim_rows` trims a `PackedBatch` row by row and marks it
  speculating, so the model's rollback leaves it alone (kvpack's `_omlx_ragged_trim`); production's batches and
  the side servers' ran with 0 errors. The runner now gives both tests `INKLING_KV_SPLIT=4096`, the setting their
  claims are for (35/35; 344 arrays bit-identical). `test_rollfast` also printed FAIL with exit status 0 on
  0.8.6rc1, where the rollback memo (an off switch) is not installed; it now prints SKIP. The whole set again with
  production's switches after that: 61 pass, 0 fail, 4 skipped or tools.

*Entry E137 of the lab's log is not in this repository; a few references elsewhere point at it.*

**E138: a second guess in the same verify block does not pay for one request: at most +1.2-2.1% with a perfect
gate at today's row costs, +3.1-4.4% if rows past the fourth cost nothing. Not built.** (11 Dec, 18:11-18:19; offline,
nothing changed.) E137 left the question whether a single request can use the GPU width it leaves idle. The only
use is a second candidate: x1, another token for the first draft's position, tried when d1 is rejected (the current
token's row already holds the target distribution there; x1's own row lets the cycle go on after it), a draft
after it (x1c), or y2 for the second position when d1 is accepted and d2 is not. `research/drafter-085/branchsim.py`
scores this on E110's ground: the 385 held-out sequences (gen-085h, base Mini, E51's drafter), every completion
position an anchor (288,221), teacher-forced; then it walks each sequence with a cost per cycle by rows and picks the
block's shape per anchor with its true acceptances, so both sides are ceilings of any gate. Results:
`research/results/branch-e138.txt`.
- **How often a second candidate is accepted.** After a rejected first draft, a second one drawn from the drafter's
  remaining candidates (recursive rejection sampling, the output stays exact; formulas checked against a simulation)
  is accepted 22.3% of the time, the likeliest remaining one 19.9%; at the second and third positions 18.6 / 17.3%
  and 16.9 / 16.2%. The rejections sit where the drafter knows nothing: anchors whose first draft is accepted under
  10% of the time are 11% of anchors and 34% of all rejections, and there a second candidate is accepted 4.1%; under
  30%, 56% of rejections and about 10%. Where a second candidate would be good (over 50% of the time, first draft
  accepted over 90%) there is almost nothing left to reject (1.5% of rejections).
- **Row costs** (`tools/inmodel_ab.sh`, 2 rounds, ms per verify block): 2 rows 9.70, 3 rows 11.08, 4 rows 12.42, 5 rows
  15.44, 6 rows 17.18. A third and fourth row cost 1.34-1.38 ms each; the fifth costs 3.0 (the wide-row path starts
  there), the sixth 1.74. A cycle is priced at the block + 0.7 ms.
- **Priced**, throughput against the best chain depth per cycle (2.152 tokens and 11.42 ms per cycle; three drafts
  always is 10.9% behind it), all 385 sequences; the categories are within 0.6 points of these:

  | Second candidate | Measured costs, up to 4 / 5 / 6 rows | Rows 5 and 6 at the narrow rows' 1.36 ms | Rows past 4 free, up to 5 / 6 rows |
  |---|---|---|---|
  | drawn | +1.19 / +1.19 / +1.19% | +1.25% | +2.42 / +3.12% |
  | the likeliest remaining | +1.98 / +1.99 / +1.99% | +2.11% | +3.25 / +3.87% |
  | the better of the two per anchor | +2.13 / +2.13 / +2.13% | +2.26% | +3.60 / +4.39% |

  With the measured costs nothing wider than four rows is ever chosen: the gain is a second candidate in place of a
  later draft (d1+x1 in 7-9% of cycles, d1+d2+y2 in 4-5%). Even with free rows past the fourth the ceiling is 4.4%.
- **Reading it.** These are ceilings twice over: the shape is chosen knowing each anchor's acceptance, where a real
  gate reads only the drafter's own distribution, and a draft after x1 is given the anchor's ordinary a2. A real
  gate would keep a part of +2%, and the build is large: a verify block whose rows branch needs a tree mask in
  every attention kernel, the sliding-window and conv state per branch, and a KV write that keeps only the accepted
  path. The idle width E137 measured is not reachable this way; what limits a single request is how often the
  drafter is right, as E111 concluded.

**E139: the packed KV cache on the public model: its design in brief and what it costs there. On prompts of 8,192+
tokens the next token agrees with the unquantized cache 97.1% of the time (oMLX's own 8-bit cache 97.5%; this
repository's other kernels with nothing packed 97.4%), draft acceptance on 50k-token contexts is unchanged
(-0.25% +- 0.97), and codes planted in 100k-880k tokens are recalled 91 of 104 times against 97 of 104 unpacked,
8 of the difference being one reply at 400k that used its whole token limit reasoning and never answered (it
answered 8 of 8 when the same prompt was run again).** (11 Dec, 20:15-22:52; measurements, nothing changed.)
The entries that built this cache step by step are not in this repository; this one describes what was built and
holds every quality measurement of it on `mlx-community--Inkling-2-Mini-oQ4e-mtp` with oMLX 0.8.6rc1. Speed,
memory and disk on the same model are in E126. Raw: `research/results/kvpack-base-e139.txt`.

- **What is packed.** Inkling 2 Mini has 8 full-attention visits per forward; each keeps keys and values of 8
  heads x 128 values in bf16, 32,768 bytes per context token in all, and nothing else in the model's cache grows
  with the context. `kvcore.py` holds those rows as records instead: one 128-value vector becomes 74 bytes
  (`kvcore_ref.py`, the definition the Metal encoders match byte for byte): 128 nibbles, each a sign and an index
  into 8 magnitudes; one E4M3 scale per block of 16 values; one power-of-two exponent for the vector. That is
  9,472 bytes per token (the prompt cache on disk: E126). The 8 magnitudes (`fit4`) are a least-error grid for the
  model's keys and values (`research/kvcore/kvfit.py`); NVFP4's grid, 8-bit MXFP8 and block-scaled int8 records
  are selectable (`INKLING_KV_FORMAT`).
- **What stays exact.** A request under `INKLING_KV_PACK_MIN` tokens (32,768 by default) keeps mlx-lm's `KVCache`
  and oMLX's paths, bit for bit (checked below). In a packed request the newest 1,024 rows stay bf16
  (`INKLING_KV_TAIL`): that is the extent of the model's relative-position bias, so the bias band and a block's own
  rows never reach a record, and rows are encoded in blocks as they leave the tail.
- **Reading it in place.** Nothing is decoded back to bf16. `kvattn.py` (decode and verify blocks of 1-16 rows) is
  oMLX's 8-bit tensor-unit decode kernel with its staging replaced by the record decode, plus oMLX's bf16 kernel
  on the tail and a fold over both; `kvprefill.py` does the same for prefill blocks. `INKLING_KV_CHUNK=auto` picks
  the keys per partial by context length and folds a row's partials in parallel (same sums, another order).
- **On the server** (`kvpack.py`, `INKLING_KERNELS=...,kvpack` and `INKLING_KV_FORMAT=fit4`). A request's cache is
  turned into the packed class in place when a visit reaches `PACK_MIN` rows, so no other cache site in oMLX learns
  a new type. A batch that holds a packed request keeps every row on its own cache (nothing padded to the longest
  row) and stays on oMLX's batched MTP forward; `INKLING_KV_SPLIT=all` holds dense rows apart the same way. oMLX's
  own KV quantization must be off for the model (it converts the same caches).
- **The prompt cache** (`kvdisk.py`). Records go to disk as they are, in oMLX's block layout, and a restore
  rebuilds the packed cache without the history ever being dense; the block a stored prompt ends with also carries
  its exact tail, so a restored cache equals the one that was stored, byte for byte. Blocks with records carry the
  format in their signature: a server without kvpack does not index them (`omlxcheck.py` says so at start-up).
  `INKLING_KV_SHORT=exact`: a request under `PACK_MIN` whose prefix was first stored by a packed one stops its
  restore at the first block of records and prefills the rest, so short requests never read quantized rows. Two
  changes to what is stored, usable without kvpack: `INKLING_STORE_TAIL=1` ends a stored conversation at the
  prompt (the next turn reuses all of it), `INKLING_SNAP_EVERY=8` keeps every eighth sliding-window snapshot.
- **The table fits the public model.** `kvfit.py` on key and value samples of 16 held-out sequences (|x| over
  its block's maximum; 24.6 million each, 6 million drawn for the fit): a table fitted to them has a relative RMS
  error of 0.0739 for keys and 0.0734 for values, against 0.0945 / 0.0948 for NVFP4's grid and 0.0859 / 0.0850
  for a uniform one. The table in `kvcore_ref.py` reads 0.0739 / 0.0734 on all the samples, and its levels are
  within 0.003 of that fit's.
- **Agreement of the next token** (`research/kvcore/kvsim.sh`, `m1_replay.sh`). 69 held-out sequences of the
  model's own text (27 with prompts of 1.8k-29k tokens, 42 short ones), teacher-forced; the reference is the
  unquantized cache on oMLX's own path with no kernel of this repository. Per arm, over the completion positions:
  how often the likeliest next token is the same, and the total variation between the two next-token
  distributions (top 64 of each). 0 errors in every replay.

  | Against the unquantized cache on oMLX's path | all 27 long | prompts of 4,096+ (21) | 8,192+ (10) |
  |---|---|---|---|
  | oMLX's 8-bit cache (`Affine8KVCache`, last visit exact) | 97.66% / 0.0195 | 97.67% / 0.0194 | 97.51% / 0.0194 |
  | kvpack alone, packed from 4,096 rows | 97.89% / 0.0187 | 97.35% / 0.0235 | 97.13% / 0.0240 |
  | the other kernels, nothing packed | 97.65% / 0.0207 | 97.64% / 0.0208 | 97.41% / 0.0208 |
  | the other kernels and kvpack from 8,192 rows (the author's setting) | 97.50% / 0.0224 | 97.45% / 0.0229 | 97.07% / 0.0251 |

  Only the rows of a column that are packed in an arm are comparable: with kvpack alone that is the 4,096+ and
  8,192+ columns, with the author's setting the last one. There the 4-bit records cost 0.3-0.4 points of agreement
  and 0.004-0.005 of total variation against oMLX's 8-bit cache, and the same on top of the other kernels
  (97.41% -> 97.07%, 0.0208 -> 0.0251). The third row has no quantization at all: the other kernels
  sum in another order than oMLX's, and that alone moves the likeliest token at 2.4% of positions (and at 0.8-2.8%
  on the short sequences), which is the size of everything in this table. With kvpack alone the 42 short sequences
  are identical to the reference at every tapped layer (100.00%, 0.0000): under `PACK_MIN` nothing changes.
  The longest prompt here is 29k tokens; beyond that there are only the two live measurements below.
- **Draft acceptance** (`research/kvcore/accept_long.py`, `accept_cmp.py`): 8 contexts of 44k-56k tokens (novel and
  code), 8 questions each, 1,024 new tokens, three drafts forced, the other kernels loaded in both arms. Tokens per
  cycle unpacked 2.262, packed from 8,192 rows 2.257: -0.25% +- 0.97 over 64 pairs (novel -0.07 +- 1.59, code
  -0.41 +- 1.05; the first question of a context, prefilled, +1.82 +- 2.78; the later ones, restored from the
  prompt cache, -0.62 +- 1.05). First-draft acceptance 0.6405 -> 0.6416.
- **Recall** (`research/kvcore/needle.py`): 8 sentences with a five-digit code planted at even depths of a long
  text, then a request to list them; temperature 0, reasoning effort low; the other kernels loaded in both arms.
  Codes recalled exactly, unpacked / packed from 8,192 rows:

  | Prompt tokens | 100k (2 prompts) | 400k (3 prompts, replies up to 1,500 tokens) | 400k again (6 prompts, up to 4,000) | 880k (2 prompts) |
  |---|---|---|---|---|
  | unpacked | 16 / 16 | 22 / 24 | 45 / 48 | 14 / 16 |
  | packed | 16 / 16 | 15 / 24 | 47 / 48 | 13 / 16 |

  The ordinary miss is one code of a reply, and it comes in both arms, often on the same prompt (one 400k prompt
  lost the same code in all four of its replies). The 15 of 24 is something else: one packed reply spent all 1,500
  tokens in its reasoning (720 of them accepted from the copy drafter, so mostly text repeated from the context)
  and gave no answer (0 of 8; the other two replies 15 of 16). The second run was made to see how often that
  happens: six prompts per arm, the first three the same as before, and room for 4,000 tokens. No reply ran long
  (450-834 tokens each) and the prompt that had failed answered 8 of 8. That prompt is the one whose reply
  changed between the runs in both arms (unpacked 626 and then 596 tokens); the other two repeated prompts gave
  replies of the same length both times. The difference: in the first run it came after the 100k prompts, shares
  its first 3,133 tokens with one of them, and oMLX cut its prefill there; in the second run it was prefilled in
  one piece. So a different split of the prefill, which changes rounding and nothing else, decided between no
  answer and 8 of 8 with the packed cache, and between two different complete replies without it. The failure was
  seen once in 9 packed replies at 400k and in none of 9 unpacked; that does not separate the arms, and it does
  not clear the packed cache either. At 100k the unpacked arm had one reply of 1,251 tokens where the others took
  450-630; packed, that reply reached the 1,500-token limit with all 8 codes in it.
  (E141 ran 24 more prompts per arm at 400k: it happened once more packed and never unpacked.)
  Prefill dominates these requests in both arms: 28-34 s at 100k, 157-171 s at 400k, 566-596 s at 880k.
- **Speed** with everything loaded, same model: chat_bench on oMLX 0.8.5 / 0.8.6rc1 (the release check,
  `research/release/verify.sh`; for 0.8.6rc1 the range of two checks on 11 Dec, two runs per prompt each): code
  202-212 / 204-211, prose 173-181 / 166-179, explain 176-189 / 168-188, an 11k context 162-168 / 168-176 tok/s,
  16 requests at once 612 / 614-622: the two versions are level within what two checks of one version differ by. A cold 97k-token
  prompt prefills at 4,390 tok/s and decodes at 148 tok/s (E140); the later questions on a 50k-token
  context above, restored from the prompt cache, had their first token after 0.3 s.

**E140: GPU use while serving, on the public model: the GPU is busy 96.5-99.9% of the time while decoding, at any
number of requests, on its top clock; what changes with load is its power, 68 W for one request, 120 W for 32,
against 146-155 W (peaks of 183-192) in a long prefill.** (11 Dec, 22:11-22:19; a measurement, nothing changed.)
The question was how much of the GPU serving uses; until now there was only the argument that single-request decode
is GPU-bound. `research/gpuuse/gpu_use.sh` starts a side server with this repository's kernels and switches as the
author runs them (oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, the packed KV cache from 8,192
tokens) and samples `macmon pipe -i 200` (no sudo: the GPU's share of time out of its idle state, its clock, its
power), ioreg's "Device Utilization %" each second and the server's CPU time, per window in which every request is
decoding (last first token + 0.5 s to the first request that finishes). Another server was loaded beside it and
idle; no ffmpeg, load 2.1-2.5. Raw: `research/results/gpu-use-e140.txt`.

| At once (1,024 new tokens each; means of 2 rounds after a warm-up) | tok/s total | GPU active | GPU clock | GPU power | server CPU |
|---|---|---|---|---|---|
| nothing (8 s) | | 3.0% | 431 MHz | 0.1 W | |
| 1 request | 177.3 | 99.9% | 1,619 MHz | 68.1 W | 0.97 cores |
| 4 (shared forward) | 228.6 | 98.1% | 1,619 | 90.5 W | 1.23 |
| 8 | 427.0 | 99.5% | 1,619 | 109.5 W | 0.77 |
| 16 | 618.9 | 98.6% | 1,618 | 116.7 W | 0.76 |
| 32 | 766.7 | 96.5% | 1,619 | 120.4 W | 0.80 |
| one cold prompt of 97k tokens: prefill (4,390 tok/s) | | 90.1% | 1,617 | 154.6 W (median 164, max 192) | 0.66 over the request |
| then its decode (147.6 tok/s) | | 99.9% | 1,619 | 73.6 W | |
| one cold prompt of 37k tokens: prefill (5,140 tok/s) | | 88.5% | 1,617 | 145.8 W (median 148, max 183) | 0.78 over the request |
| then its decode (150.3 tok/s) | | 99.8% | 1,619 | 68.5 W | |

- **Time.** With one request the GPU has work in 99.9% of the time (lowest 200 ms sample 98.4%); the wait for the
  host that a batch adds is 0.5% at 8, 1.4-1.9% at 16 and 4, 3.5% at 32, the same size as the host time E91 bounded
  at 2-4% for 5-8 requests. So there is no idle GPU time to win back, as the earlier rounds concluded from cycle
  times. "Active" is the GPU's power state over 200 ms: gaps of microseconds between command buffers do not show in
  it, and a Metal trace cannot show them either (E24).
- **Width.** Power says how much of the GPU a moment of that time uses. One request draws 68-74 W, 35-38% of the
  highest sample seen (192 W, in the prefill) and 44-48% of that prefill's mean; batches draw 91 W at 4, 110 at 8,
  117 at 16 and 120 at 32, which is 63% of that highest sample. Tokens per joule: 2.6 with one request, 3.9 at 8,
  5.3 at 16, 6.4 at 32. From 16 to 32 requests power rises 3% and throughput 24%, so past 16 the batch gains by
  sharing work per cycle, not by lighting up more of the GPU; why decode levels off near 120 W while a prefill
  reaches 150-190 W was not looked into (my guess: decode's 4-bit weight reads are bound by memory traffic, a
  prefill's wide products by arithmetic).
- **ioreg's counter** read 78-99% in the batches and 90-98% for the single request in the measured rounds (7% in
  the single request's warm-up round), from four to six one-second samples per window; it is the coarser of the
  two, and an idle server reads 0% there.
- **Memory.** GPU memory in use on the whole machine (the idle server's 17-20 GB included) peaked at 37.6 GB with
  4 requests, 38.3 at 8, 41.4 at 16 and 46.2 at 32 (48.7 in the warm-up round); the side server's footprint peaked
  at 32.6 GB in the 97k-token prefill.
- **Host.** The server uses 0.8-1.0 of a core while decoding (1.2-1.3 on the shared path of 4 requests); the 12 P
  cores together are 7-11% active.
- **Runs.** 0 failed requests; distinct 4-grams 0.90-1.00. The first server logged one engine-pool error while
  shutting down after its run ("Emergency reclaim failed", the model's memory not yet released); nothing during
  the measurement.

**E141: recall at 400k tokens on 24 more prompts per arm, and the remaining quoted figures measured again on the
public model. Over 33 prompts per arm the packed cache recalls 236 of 264 codes against 250 of 264 unpacked; the
whole difference is two packed replies that reasoned to their token limit and never answered, which no unpacked
reply did. On replies that do answer, the two miss alike (4 of 240 packed, 6 of 256 unpacked).** (12 Dec,
00:59-03:15; measurements, nothing in the kernels changed; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp`
alone, no ffmpeg, load 1.4-2.5.) Raw: `research/results/followups-base-e141.txt`.

- **Recall, the open question of E139.** There, one packed reply of nine at 400k spent its whole token limit
  reasoning and gave no answer, and nine prompts could not say whether that belongs to the packed cache.
  `research/kvcore/needle.py --first-round N` gives new prompts (a round's number picks its text and codes); rounds
  6-29 ran six at a time, each block on a fresh server per arm, 4,000 new tokens allowed, both arms with this
  repository's kernels and the packed arm from 8,192 rows.

  | 400k tokens, codes recalled | unpacked | packed |
  |---|---|---|
  | E139, run 1 (3 prompts, limit 1,500 tokens) | 22/24 | 15/24 |
  | E139, run 2 (6 prompts, limit 4,000) | 45/48 | 47/48 |
  | rounds 6-11 | 40/48 | 40/48 |
  | rounds 12-17 | 48/48 | 48/48 |
  | rounds 18-23 | 47/48 | 47/48 |
  | rounds 24-29 | 48/48 | 39/48 |
  | all 33 prompts | 250/264 | 236/264 |
  | replies that reasoned to the token limit and never answered | 0 of 33 | 2 of 33 |
  | replies of no tokens at all | 1 of 33 | 1 of 33 (the same prompt) |
  | single codes missed in replies that answered | 6 of 256 | 4 of 240 |

  Three things come out. (1) One prompt (round 10) got an empty reply in both arms: the server logged 0 new tokens
  and `finish_reason=stop`, so the model ended its turn at once, packed or not. That is the model on that prompt,
  not the cache. (2) A reply that reasons until the limit happened again, packed, in round 26 (4,000 tokens,
  `finish=length`, 3,229 of 3,263 copied drafts accepted: it was copying the document), and never in 33 unpacked
  replies. Two of 33 against none of 33 is not a significant difference by itself (Fisher's exact test, p = 0.49),
  and E139's rerun showed that the same prompt can go either way on a rounding-level change; but both cases are in
  the packed arm, so the fair reading is a small real tendency, somewhere between none and a few percent of
  replies at this length, that this many prompts cannot size. (3) Where a reply answers, packing costs nothing
  measurable: 1.7% of codes missed packed, 2.3% unpacked. In these 24 rounds one unpacked reply and two packed
  replies each lost one code, on three different prompts.
  Every other reply ended by itself after 383-1,044 tokens. At this length the unpacked arm decodes at 61-73 tok/s
  and the packed arm at 133-138, with the same time to the first token (136-164 s).
- **Figures quoted in code comments and in the upstream draft, on the public model.** Most kernel timings in the
  comments were taken on random keys with no model loaded; the ones below came from a loaded model or a server and
  are now from this model. None moved by more than a few percent.

  | | value |
  |---|---|
  | Attention alone, a 3-row block over 211k keys: oMLX's bf16 flash kernel / its 8-bit kernel / 4-bit packed (`bench_attn.py`, random keys) | 1.26 / 1.01 / 0.76 ms |
  | The same over 850k keys | 4.15 / 2.76 / 2.01 ms |
  | A verify block's full-attention visits at 36k tokens: unpacked / packed with 1,024 keys per partial / packed with `INKLING_KV_CHUNK=auto` (`visit_cost.py --ablate`) | 1.99 / 2.28 / 1.01 ms |
  | A 4-row block at 189k tokens, auto / with the tail at 128 keys per partial | 3.34 / 3.73 ms |
  | 16 short requests alone, unpacked / packed server (`mixed_long.py`) | 554 / 547 tok/s |
  | 16 short requests next to one decoding 60k-token request, unpacked / packed | 226 / 509 tok/s |

- **The drafter after a restart, on oMLX as released.** `STOCK=1 research/kvcore/same_reply.sh` asks one 76-token
  prompt on three servers in a row that share a prompt cache, with oMLX's code unpatched (the servers still ran
  with this repository's MLX buffer limits, so read the speeds as ratios). The server that prefilled the prompt
  needs 124-125 cycles for 300 tokens (79.1% of drafts accepted, 161-163 tok/s); the two that restore it need 134
  (72.2%, 150-151 tok/s), with the same text on all three. So a restored prompt drafts 7% slower than a prefilled
  one on stock oMLX too; it is not something this repository adds.


**E143: prefill under MLX's own command-buffer cap, decode under the raised one (`INKLING_PREFILL_BUF_MB=50`,
`prefillbuf.py`; default off; in production since 12 Dec). The caps this repository raises for decoding (600 MB,
1,000 operations) also applied to every prompt's prefill, and that was the whole of two gaps against oMLX as
released: the first token of uncached prompts 5-13% later, and 9-16 GB more at the peak while prompts of 10k-60k
tokens prefill. With the switch the first token comes as soon as the release's or sooner (four prompts of 3,500
tokens together: 2.28 s against 2.30 s for the release and 2.52 s before; one prompt of 59k tokens: 11.2 s against
11.7 and 12.6) and the peak is back within 0.3-3.5 GB of the release's (four workers sending 17k-token prompts: 30.7
GB against 29.1 and 38.7; eight sending 10k: 34.1 against 32.1 and 48.3). Logits are bit-identical and decode speed
is unchanged.** (12 Dec, 11:30-13:15; oMLX 0.8.6rc1, MLX 0.32.5, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, no
ffmpeg, load 1.4-2.9.)
Raw: `research/results/prefill-buf-e143.txt`.

- **Cause.** Five arms, one fresh side server each (`research/upstream-prs/prcmp.sh`): the release; the release
  with nothing of this repository but its two MLX settings; this repository; this repository with MLX's own caps
  (50 MB, 50 operations on this chip) for everything; this repository with the switch. The release under the
  raised caps shows both gaps without a line of this repository's code, and this repository under MLX's own caps
  loses both. E112 had found the same setting behind a larger gap (4,000 MB then) and settled on 600 as the value
  that keeps decode speed; this entry removes the trade instead. Why the raised cap hurts a prefill: a forward
  over hundreds or thousands of tokens is encoded into a few large command buffers, so the GPU starts later and
  every temporary a buffer touched lives until that buffer completes.
- **The switch.** MLX 0.32 reads the caps at every check (`CommandEncoder::needs_commit`) from `mx.config`, which
  can be set for the current thread (`mx.config.scoped_update`). `prefillbuf.py` wraps the text model's forward and
  the layer call: in a forward wider than oMLX's compiled verify width (16 tokens: a prefill chunk, or a short
  prompt's only forward) each visit is evaluated as soon as it is built (`mx.async_eval`), with the 50 MB cap in
  force for that evaluation only. Operations and their order are oMLX's; only the command-buffer boundaries move.
  Decode and verify forwards (16 tokens or fewer, and the shared forward of concurrent requests) never enter it.
  `INKLING_PREFILL_BUF_MB=MB` or `MB,OPS`.
- **What each half does** (`research/kvcore/prefill_arms.py`, one process, the live kernels, one uncached prompt
  per run). The cap gives the memory: MLX's peak for a 23,000-token prompt 28.4 GB as today, 19.4 with the cap
  around one evaluation per chunk, 19.5 with the switch. Evaluating each visit as it is built gives the time on
  short prompts, where building the graph is a visible part of the forward: 24 tokens 51.8 -> 43.6 ms, 96 tokens
  62.9 -> 53.3, 384 tokens 107.3 -> 92.2, 1,536 tokens 249.5 -> 241.4, 12,000 tokens 1,836 -> 1,797. Each visit
  evaluated early *without* the cap is the worst of all (50.2 GB, and 3-47% slower with the buffer pool cleared):
  nothing waits, so the whole chunk is queued at once.
- **First token, uncached prompts started together** (`conc_prefill.py`; mean / slowest in seconds, 3 rounds; the
  last two rows 8 rounds, a second run):

  | Prompts x tokens | Release | Release, raised caps | This repository | This repository, MLX's caps | With the switch |
  |---|---|---|---|---|---|
  | 4 x 470 | 0.68 / 0.93 | 0.71 / 0.95 | 0.74 / 1.10 | 0.70 / 1.04 | 0.68 / 0.93 |
  | 8 x 520 | 1.39 / 1.89 | 1.38 / 2.08 | 1.47 / 1.96 | 1.34 / 1.85 | 1.28 / 1.77 |
  | 4 x 3,500 | 2.30 / 3.10 | 2.40 / 3.32 | 2.52 / 3.39 | 2.38 / 3.20 | 2.28 / 3.07 |
  | 8 x 3,900 | 4.95 / 7.66 | 5.29 / 8.24 | 5.35 / 8.24 | 5.03 / 8.02 | 4.89 / 7.44 |
  | 1 x 4,000 + 3 x 500 | 0.93 / 1.81 | 0.96 / 1.85 | 1.03 / 2.01 | 0.98 / 1.91 | 1.07 / 1.79 |
  | the same, 8 rounds | 0.89 / 1.64 | | 1.01 / 1.90 | | 0.90 / 1.68 |
  | 4 x 475, 8 rounds | 0.67 / 0.87 | | 0.74 / 1.01 | | 0.66 / 0.92 |

  The mixed case's 1.07 in the first run is one round of three (0.91, 0.91, 1.38); eight further rounds read
  0.85-0.97.
- **One uncached prompt, and prompts joining and leaving** (`long_ctx.py`, `conc_churn.py`; first token in seconds,
  peak footprint in GB, wall in seconds; one run each; idle footprint 17.1 GB for the release, 17.8-17.9 for this
  repository):

  | | Release | Release, raised caps | This repository | This repository, MLX's caps | With the switch |
  |---|---|---|---|---|---|
  | 23,058 tokens: first token, peak | 4.2, 19.9 | 4.5, 31.2 | 4.4, 31.9 | 4.1, 21.7 | 3.9, 23.4 |
  | 59,490 tokens: first token, peak | 11.7, 23.4 | 12.7, 33.1 | 12.6, 32.5 | 11.8, 23.0 | 11.2, 23.7 |
  | 4 workers x 3 prompts of 17k: peak (wall) | 29.1 (87) | 44.6 (89) | 38.7 (81) | 31.7 (79) | 30.7 (79) |
  | 8 workers x 2 prompts of 10k: peak (wall) | 32.1 (106) | 42.1 (104) | 48.3 (81) | 34.3 (82) | 34.1 (78) |

  Decode after the long prompts is this repository's in every arm of it (23k: 172-187 tok/s against 107-114 for
  the release; 59k: 157-170 against 94-108).
- **Decode is not touched.** Single requests (chat bench, tok/s without / with the switch; 3 runs per prompt,
  then 4 runs twice more with the arms alternating, 11 per prompt and arm for the first two): code 203.9 / 203.7,
  explain 174.5 / 172.1 (single runs spread 164-187), prose 176.2 / 175.6, an ~11k-token context 166.7 / 165.5. Concurrent short requests,
  aggregate tok/s: 4 at once 241 / 239, 8 at once 426 / 419 (two rounds, one server each), 16 at once 615 / 616 and
  32 at once 747 / 750 (six rounds over three servers per arm). The first pair of servers read 634 / 614 and
  761 / 741 at 16 and 32, the two alternating pairs 606 / 617 and 740 / 754: servers differ by more than the
  switch does. A variant that leaves forwards under 512 tokens alone read the same and was dropped.
- **Dropping the raised caps instead is not the fix**: this repository under MLX's own caps for everything reads
  4-5% lower at 4 and 8 requests (231 and 407 tok/s against 241 and 426), level at 16 and 32 and on single
  requests in this run. The switch keeps the raised caps where they pay.
- **Checks.** `tests/test_prefillbuf.py`: a 9,000-token prompt (20,000 in a second run) prefilled in chunks, then
  eight greedy steps, switch off and on in one process: every logit bit-identical, with the live kernels and with
  oMLX alone; every visit of every chunk evaluated under the cap. All tests: 62 pass, 0 fail. 0 errors in every
  server arm; the prompt cache restores a prompt stored with the switch on (the same prompt again: first token
  after 0.1-0.2 s).
- **In production since 12 Dec 13:22** (owner's word; one line in the launcher, a restart; back: drop the line).
  The server's log shows the switch loaded and 0 errors.
- **Open.** The first token of a second question about a stored document and the cost of a prompt cut before the
  first kept snapshot are separate from this and unchanged.

**E144: a conversation that branches inside its first 16k tokens restored nothing with the snapshots thinned;
`INKLING_SNAP_EARLY=4,5,6,7` (`snapthin.py`; default none) keeps the four boundaries from 8,192 to 14,336 tokens
as well, and such a branch then restores as it does without thinning: first token after 0.2-0.3 s instead of
1.9-2.3 s, for 0.63 GB more per long conversation on disk. A branch under 8,192 tokens restores nothing in any
setting: that is `INKLING_KV_SHORT=exact`, not the thinning.** (12 Dec, 14:50-15:09; oMLX 0.8.6rc1,
`mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, no ffmpeg, load 1.3-2.1.) Raw: `research/results/early-snap-e144.txt`.

- **The gap.** With `INKLING_SNAP_EVERY=8` a stored conversation keeps a sliding-window snapshot at its end, at
  the four block boundaries before it and at every 8th boundary further back (E122). The first of those is at
  16,384 tokens, so once a conversation has grown past about 22k tokens nothing is kept below 16,384 and a prompt
  that leaves it there prefills from its first token: up to 16k tokens, 2-3 s. oMLX as released keeps every
  boundary and prefills at most 2,047.
- **The option.** `INKLING_SNAP_EARLY` names block boundaries that always stay (block numbers; `keep()` in
  `snapthin.py`; two more checks in `tests/test_snapthin.py`, 17 pass). Nothing else changes: the snapshots named
  are captured at the first prefill and never removed.
- **Measured.** Five conversations per arm, each on its own text (`turns.py --turns 20000,12000 --branches`, new
  options `--start` and `--cut`): a first message of 18-23k tokens, a second turn to 29-37k, then the first
  message cut at five depths. Tokens restored from the cache and the first token of the cut prompt:

  | Cut prompt | As production | + block 4 | + blocks 4, 6 | + blocks 4-7 | No thinning |
  |---|---|---|---|---|---|
  | 3,362 tokens | 0, 0.7 s | 0, 0.7 s | 0, 0.7 s | 0, 0.7 s | 0, 0.7 s |
  | 4,963 | 0, 1.0 s | 0, 0.9 s | 0, 0.9 s | 0, 0.9 s | 0, 0.9 s |
  | 7,984 | 0, 1.4 s | 0, 1.4 s | 0, 1.4 s | 0, 1.4 s | 0, 1.4 s |
  | 10,760 | 0, 1.9 s | 8,192, 0.6 s | 8,192, 0.6 s | 10,240, 0.2 s | 10,240, 0.2 s |
  | 13,285 | 0, 2.3 s | 8,192, 1.0 s | 12,288, 0.4 s | 12,288, 0.3 s | 12,288, 0.4 s |
  | Prompt cache, five conversations | 13.08 GB | 13.88 GB | 14.36 GB | 16.23 GB | 18.46 GB |
  | ... per conversation over production | | +0.16 GB | +0.26 GB | +0.63 GB | +1.08 GB |

  One run per arm. Everything else reads the same in all five: the first prefill (3.0-4.0 s; keeping more
  snapshots costs nothing visible there), the second turn, the same turn again, the last message edited (0.2 s)
  and a new message after the first turn (0.1 s). 0 errors.
- **Under 8,192 tokens nothing is restored, with or without thinning.** A request under `INKLING_KV_PACK_MIN`
  tokens stops at the first packed block of a stored conversation and prefills from there (`INKLING_KV_SHORT=exact`,
  E119: a short request never reads quantized rows), and a conversation of 29-37k tokens is packed from its first
  block. So the three shallow cuts cost a prefill of the whole cut prompt (0.7-1.4 s) in every arm, and naming
  blocks 1-3 in `INKLING_SNAP_EARLY` buys nothing (blocks 1 and 2 added no file in the arm that named them). That
  is the price of exact short requests, not of the thinning.
- **Which to use.** Blocks 4-7 give the unthinned behaviour between 8k and 16k tokens for 0.63 GB per conversation
  that grows past about 22k tokens (thinning then still saves 0.45 GB of the 1.08 GB it saves today on a 30k
  conversation, and nearly all of it on long ones: about 6.1 -> 6.7 GB at 179k tokens by E122's figures).
  Blocks 4 and 6 are the cheaper middle (0.26 GB; at most 4,095 tokens prefilled, 0.4-0.6 s). Beyond 16,384
  tokens the rule is unchanged: a branch from an old point prefills at most 16,383 tokens more.
- **In production since 12 Dec 19:46 (owner's word).** Off by default; `INKLING_SNAP_EARLY=4,5,6,7` in the
  launcher. It applies to conversations stored from then on: early snapshots already removed do not come back.



**E146: a request under 8,192 tokens that branches from a stored long conversation prefills its whole prompt
only the first time. The next request under the same point restores from the cache (first token after 0.1-0.5 s
instead of 0.7-1.4 s), and the long conversation itself still restores whole. Nothing was changed: E144's remark
that such a branch "restores nothing" holds for the first request per prefix, not for every one.** (12 Dec,
21:47-22:07; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, this repository's switches as
production runs them, no ffmpeg, load 1.7-2.7.) Raw: `research/results/short-branch-e146.txt`.

- **Why the first one pays.** A long prompt that is prefilled cold is packed from its first block
  (`INKLING_KV_PACK_MIN=8192`), and a request under 8,192 tokens never reads packed blocks
  (`INKLING_KV_SHORT=exact`, E119), so its prefix match stops at token 0. When it stores, its exact blocks replace
  the packed ones of the same tokens, and its own snapshots are written. From then on the prefix is exact on disk.
- **Measured** (`turns.py --branches --recut`: a first message of 18-23k tokens, a second turn to 30-37k, then
  the first message cut, the same cut with another question, a cut three quarters as far):

  | Cut prompt | First request | Same cut, another question | Shorter cut (prompt) |
  |---|---|---|---|
  | 3,362 tokens | 0 cached, 0.7 s | 3,346 cached, 0.1 s | 2,048 cached of 2,644, 0.3 s |
  | 4,963 tokens | 0 cached, 0.9-1.0 s | 4,946 cached, 0.2 s | 2,048 cached of 3,733, 0.4 s |
  | 7,984 tokens | 0 cached, 1.4 s | 7,966 cached, 0.2 s | 4,096 cached of 6,072, 0.5 s |

  Two runs of the second and third row, one of the first; 0 errors. After the cuts the conversation's last turn
  (29,918 and 29,962 tokens) restores all but one token, first token after 0.2 s, as before them: its first
  blocks are now exact rows, the rest packed, and the restore encodes the exact ones once (E119).
- **What it would take to spare the first request too, and why it is not built.** The exact rows of a cold long
  prompt's first three blocks would have to be kept at the store (they exist until the cache is packed at row
  8,192) together with the snapshots at those boundaries, which the thinning drops. By the sizes on disk that is
  about 0.12 GB of rows and 0.17 GB per snapshot kept (one to three), for every long conversation that starts
  with a long prompt, to save at most 1.4 s once per branch point. Estimated from E119's and E122's figures, not
  measured.
- **Tool.** `research/kvcore/turns.py --recut` adds the three probes above to `--branches`.


**E148: `packfill.py` (`INKLING_PACK_PREFILL=1`, default off): the prefill chunks of requests that wait together
share one forward on the oMLX release, and every request's cache comes out bit-identical to its chunk run alone.
Four uncached 500-token prompts started together: the slowest first token 0.82 s against 0.94 s; eight: 1.47 s
against 1.69 s (mean 1.19 against 1.24); four of 200 tokens: mean 0.49 s against 0.56 s. Prompts of 1,000 tokens
and more, single requests and decode read as without the switch.** (12-13 Dec, 22:40-01:10; oMLX 0.8.6rc1,
`mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, no ffmpeg, load 1.2-2.4 from the runs themselves.) Raw:
`research/results/packfill-e148.txt`.

- **Where a short prompt's time goes.** One forward of 470 tokens takes 95-103 ms; four of 3,500 one after the
  other 1.79-1.81 s. That is about 0.116 ms per token and about 40 ms per forward whatever it holds. More than
  half of the fixed part is the routed experts: at these sizes `Inkling2Experts.routes` sorts the routes by
  expert and reads every expert's weights once per layer visit (48 visits), for 64 tokens as for 2,000.
- **What is shared and what is not.** oMLX has a packed prefill for other model families
  (`omlx/prefill/packed.py`: token-wise layers see one sequence of all requests' chunks, stateful steps run per
  request); Inkling 2 is not registered in the release. `packfill.py` adds it without copying oMLX's layer code:
  a packed forward calls oMLX's own `Inkling2Layer.__call__` once per visit over the packed sequence, with
  stand-ins for the requests' caches, and for the length of that forward the steps that carry a request's state
  or pick their kernel by the row count are switched to run per request with exactly the arguments a chunk gets
  alone: `Inkling2Attention.project` (projections, convolutions, clips), `attend`, `output`, `log_tau`,
  `Inkling2MoE.route`, `kernels.moe_short_conv`, `kernels.short_conv` and the loop messages' `_row_matmul`. The
  only code that mirrors oMLX is the visit loop of `Inkling2TextModel.__call__` (about 20 lines, as `overlap.py`
  already has it). Shared by all requests: the embedding, the residual mixes, the norms, the loop-message
  kernels, the readout, and the expert pass for the requests whose routes alone already take the sorted gather.
- **Which steps pay.** Measured while building it, four requests of about 490 tokens, one after the other
  against packed, one process (console output, no raw file kept): every step above per request and no expert
  sharing 383 -> 389 ms (nothing gained: the fixed cost is not in the launches); the attention projections
  shared as well 387 -> 370 ms, but not bit-identical (MLX picks their kernels by shape); the output projection
  shared: identical only from about 256 tokens per request, no gain; the loop-message matmuls shared: identical,
  2%; **the expert pass shared: 387 -> 322 ms, identical.** So only the experts are shared.
- **Exact, and where the limits are.** A per-request step is the chunk's own call, with this repository's
  kernels where they apply. The shared expert pass is one sorted gather over the requests' routes; a request
  takes part when its own routes alone would take that kernel: from 64 tokens (four routes per expert on
  average), and from 129 with this repository's split-K expert block loaded (`expsplit.py` takes blocks up to
  1,024 routes); below, its experts run per request. `tests/test_packfill.py` prefills requests alone and packed
  on fresh caches and on top of a first chunk and compares every array of every layer's cache (328 per
  request) and three captured layers: identical in all seven default cases with the live kernels and the ones
  the server adds by switch (exppad, expsplit, rowsplit, projfuse), and with oMLX's code alone
  (656 to 1,312 arrays per step). oMLX's own floor of 64 tokens per packed row holds here too: a row of 40 or 16 tokens
  is not identical to its chunk alone (other kernels below 64; measured), and the scheduler never packs one.
- **Standalone** (the test with `--time`, live and server kernels, one process, ms; one after the other ->
  packed): 

  | Requests' chunks (tokens) | One after the other | Packed | Experts shared by |
  |---|---|---|---|
  | 500, 480, 510, 470 | 385 | 320 | 4 of 4 |
  | 470, 520, 400 | 280 | 236 | 3 of 3 |
  | 129, 140, 64, 500 | 253 | 195 | 3 of 4 |
  | 257, 255 (on 512 and 769 already there) | 143 | 116 | 2 of 2 |
  | 512, 769 | 223 | 215 | 2 of 2 |
  | 300, 1,100, 64 (on 470, 520, 400) | 292 | 274 | 2 of 3 |
  | 64, 100 | 90 | 84 | none |
  | 100, 900 | 191 | 198 | none |

  From an earlier pass with the same forward (console output): eight of about 300 tokens 598 -> 407, three of
  900, 800 and 700 397 -> 374, two of 1,024 312 -> 326. With oMLX's code alone the expert floor is 64 tokens
  and the short cases gain too (64 and 100: 99 -> 72; 129, 140, 64 and 500: 256 -> 178). A forward where no
  two requests share the experts gains nothing, so the scheduler's floor for a packed row is the expert floor.
- **The scheduler** is oMLX's own packed-prefill scheduler (which requests join, at most four per forward, the
  retry of every row alone when a packed forward fails). `packfill.activate()` changes five things in it for
  this model family only:
  1. The family is registered, and the readiness check passes with a block drafter attached. oMLX keeps such
     models out because a forward's hidden-state capture is one request's; the packed forward here asks for the
     drafter's layers once and seeds the drafter per request with that request's slice at its prompt position,
     as a chunk alone does (`tests/test_packfill_sched.py`).
  2. A request joins whole or not at all. While decodes wait, oMLX shares one capped chunk between the rows
     and cuts them on a 64-token grid, and the cap is 512 tokens until the scheduler has timed a single chunk
     of 256 tokens or more. Cut requests only add forwards here: with the cut, 4 x 500 read 0.74 / 0.99 s (packs
     of 192+320 tokens), worse than without packing.
  3. A request with more than 768 tokens left neither leads nor joins a packed forward
     (`INKLING_PACK_MAX_ROW`): two of 1,024 tokens are 4% slower packed than one after the other.
  4. Packing is ready only while a request that could share a forward is around (waiting for admission, or in
     prefill with at most 768 tokens left). With packing ready, oMLX's scheduler paces every prefill
     differently while decodes wait, long prompts included.
  5. A prompt of more than 768 tokens with no short request around is marked the way oMLX marks a request it
     retries alone, and takes the ordinary path at admission.
  6. (Added after the soak, E149.) The requests that can share a forward lead a step's prefills, and that
     step's first forward does not wait for the decode time an earlier prefill owes.

  Rules 4 and 5 came from measuring (mean / slowest first token, s; in brackets the hook without the switch in
  the same pass):

  | Rule set | 1 of 4,000 with 3 of 500 | 4 of 1,000 | 4 of 3,500 | 8 of 3,900 |
  |---|---|---|---|---|
  | 1-3 | 0.94 / 1.52 (0.91 / 1.62) | 0.97 / 1.25 (0.90 / 1.28) | 2.27 / 3.26 (2.27 / 3.11) | 4.52 / 8.04 (4.95 / 7.39) |
  | 1-4 | 0.98 / 1.48 (0.91 / 1.59) | 0.94 / 1.27 (0.93 / 1.27) | 2.43 / 3.00 (2.28 / 3.06) | 5.45 / 6.75 (5.04 / 7.71) |
  | 1-4, every long prompt marked | 1.14 / 1.42 (0.94 / 1.55) | 0.93 / 1.28 (0.91 / 1.28) | 2.29 / 3.08 (2.31 / 3.12) | 4.92 / 7.64 (5.04 / 7.60) |
  | 1-5 (as built) | 0.95 / 1.47 (0.98 / 1.60) | 0.90 / 1.28 (0.96 / 1.30) | 2.27 / 3.07 (2.29 / 3.08) | 5.07 / 7.35 (5.09 / 7.75) |

  A long prompt marked while short ones wait prefills whole before them (third row, first column); left on the
  resumable path, the scheduler lets the short ones go first.
- **On the server** (`conc_prefill.py`: every prompt its own text, nothing cached; mean / slowest first token,
  s; 8 rounds for the first three cases, 4 for the others):

  | Uncached prompts started together | hook | hook with the switch |
  |---|---|---|
  | 4 of 500 tokens | 0.67 / 0.94 | 0.68 / 0.82 |
  | 8 of 500 | 1.24 / 1.69 | 1.19 / 1.47 |
  | 1 of 4,000 with 3 of 500 | 0.98 / 1.60 | 0.95 / 1.47 |
  | 4 of 200 | 0.56 / 0.65 | 0.49 / 0.60 |
  | 8 of 200 | 0.98 / 1.26 | 0.90 / 1.09 |
  | 4 of 1,000 | 0.96 / 1.30 | 0.90 / 1.28 |
  | 4 of 3,500 | 2.29 / 3.08 | 2.27 / 3.07 |
  | 8 of 3,900 | 5.09 / 7.75 | 5.07 / 7.35 |

  51 packed forwards in that pass (12 of two requests, 27 of three, 12 of four), 0 errors. The three passes
  before it (the rule sets above) read the short cases the same: 4 x 500 0.67-0.68 / 0.82-0.83 against
  0.66-0.68 / 0.94-0.97, 8 x 500 1.19-1.23 / 1.49-1.50 against 1.23-1.25 / 1.64-1.68. The gain at 500 tokens is
  in the slowest request (the requests of a group finish together, so the first of a group waits for the
  others and the mean stays); at 200 tokens it is in the mean too.
- **Everything else is unchanged** (final code, the switch on / off in one pass): single
  requests code 200 / 208, prose 178 / 178, explain 174 / 182, ~11k context 170 / 169 tok/s (two runs each; the
  pass before, on the code before rules 4 and 5, read 211 / 207, 176 / 180, 180 / 168, 169 / 169: the
  differences change sign between passes); 4 / 8 / 16 / 32 requests at once 238 / 427 / 616 / 755 tok/s
  against 239 / 422 / 624 / 740; twelve 17k-token prompts through four workers 77.7 s with a 29.0 GB peak
  against 78.3 s and 29.6 GB; a cold 23k-token prompt 4.0 s both ways. 0 errors.
- **Tests.** `tests/test_packfill.py` (GPU; skipped on an oMLX that packs this model itself),
  `tests/test_packfill_sched.py` (CPU, 19 checks on stand-ins for the scheduler's methods: readiness with a
  drafter, the marks at admission, whole-request planning, the drafter's seeds per request, other families
  untouched). `tests/run_all.sh` on 0.8.6rc1: 66 passed, 0 failed, 5 skipped or tools.
- **Limits, and what is not done.**
  - A chunk under 64 tokens never joins (oMLX's floor, and under 129 a request's experts are not shared with
    the split-K kernel loaded). The commonest chat request, a short new message after a cached conversation,
    is under that; this is for requests that arrive together with a few hundred uncached tokens each.
  - Requests share a forward only if they wait at the same scheduler step, four at most (oMLX's limit).
  - The attention projections stay per request. Sharing them is worth about another 5% standalone but needs
    MLX's kernel choice by shape pinned down per projection; not done.
  - A request whose context is already packed (`kvpack`, from 8,192 tokens) and whose uncached rest is short
    can join; its attention runs per request on its own cache. `tests/test_packfill.py` has that
    case (a 9,000-token context packed as fit4, then 400 tokens together with another request's 350, and two
    contexts of 8,500 and 8,300 with 500 and 300 on top in a separate run): identical. No server run of it.
  - Where oMLX packs this model itself (`Inkling2Layer._packed_call`, or the family in oMLX's registry) the
    module does nothing and says so in the log.
  - Not in production: one launcher line (`export INKLING_PACK_PREFILL=1`) and a restart, on the owner's word.
    The soak that followed (E149) says not to: under a mixed load with long conversations the switch gives
    nothing in the mean and delays the typical request it is for.


**E149: soak with packed prefill on (E148): 2,013 requests in 52 minutes, two restarts and a capped cache, none
failed, no error in the server logs, every turn reusing its whole previous prompt, 123 packed forwards. But under
that load the switch does not pay: against the same soak without it, the requests it is for got their first token
later (median 1.98 s against 1.79 s, mean 3.52 s against 2.18 s, the worst 44 s against 8 s). After a change that
lets them lead a step's prefills the long waits are gone and the mean is level (2.30 s against 2.10-2.51 s in
three runs without the switch), the median still 0.3-0.6 s later. On a quiet server the gain of E148 stands. Left
off.** (The soaks: 13-14 Dec, 22:36-23:29 and 01:16-02:33, a rerun whose figures replace the ones first given
here; those runs, of 13 Dec 01:33-03:46, were not under the conditions stated. The quiet-server runs: 13 Dec,
03:46-04:00. oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, this repository's switches as
production ran them on 13 Dec, no ffmpeg, load 1.5-2.9 from the runs themselves.) Raw:
`research/results/packfill-soak-e149.txt`; data `~/src/inkling-research/base-soaks-2026-12-13/`.

- **The load.** E123's soak (`research/kvcore/soak.sh`: four conversations growing to 76k-255k tokens and
  starting over, three threads of short requests, probes, the server restarted between three phases, the last
  with the cache capped at 60%) has no request packed prefill could take: its short requests are under 64
  uncached tokens and its turns add 2,000 tokens and more. `soak.py --bursts 20` (`BURSTS=20` for `soak.sh`)
  adds what it is for: every 20 s two to six requests started together, each with 150 to 700 tokens of text
  nothing has seen (every other burst behind the cached system prompt) and a planted code to name.
- **Stable.** With the switch on (the code of E148): 805 + 605 + 603 requests, 0 failed; server logs 0 errors
  in all three phases; 123 packed forwards (47 of two requests, 24 of three, 52 of four); every turn that had a
  previous prompt took all of it from the cache (1 token short), after probes, after both restarts and at the
  cap; the bursts named 418 of 419 codes and the conversations 375 of 375 (the one other ran into the reply
  limit, none named a wrong code); the server alone between the phases 209-219 tok/s throughout; footprint at
  most 40.5 GB, cache folder at most 102 GB. The control without the switch: 2,012 requests, 0 failed, 0
  errors, 791 of 807 codes (all 16 others ran into the reply limit while still quoting, 15 of them turns of the
  two longest conversations at 157k-258k tokens), 210-220 tok/s, 39.3 GB, 99 GB.
- **Slower for the requests it is for** (first token, s; the whole run):

  | | Without the switch | With it (E148's code) |
  |---|---|---|
  | Burst requests: median / mean / 90th percentile / worst | 1.79 / 2.18 / 3.91 / 8.0 | 1.98 / 3.52 / 4.25 / 43.9 |
  | Slowest of a burst: median / mean | 2.05 / 2.51 | 2.10 / 3.43 |
  | Conversation turns: median / mean | 2.61 / 3.36 | 2.36 / 3.34 |
  | Short requests: median / mean | 0.69 / 1.19 | 0.68 / 1.00 |

- **Why.** Without the switch a short prompt is prefilled when it is admitted, at once: before the next chunk
  of a long prompt that is in prefill, and without waiting for the decode time that prefill owes
  (`_prefill_gate_open`). A request that may share a forward has to take oMLX's resumable path, and there the
  scheduler advances prefills in arrival order, one forward per step, behind that debt. A burst that arrived
  while a conversation started cold (a prompt of 128k tokens at the start of the run, 107k-109k each time the
  conversation started over) waited for all of its chunks: 20 of the 419 burst requests, in four such moments,
  waited 15-44 s. On a quiet server none of this shows, which is why E148's runs did not find it.
- **Rule 6** (`packfill.py`, `advance` and `gate`): the requests that can share a forward lead the step's
  prefills, and that step's first forward does not wait for the decode debt, as a short prompt at admission
  does not. Phase 1 of the soak again (20 minutes, the same load; first token, s):

  | Phase 1 | Without the switch | E148's code | With rule 6 |
  |---|---|---|---|
  | Burst requests: median / mean / 90th percentile / worst | 1.98 / 2.51 / 5.06 / 8.0 | 2.21 / 3.70 / 3.76 / 43.9 | 2.24 / 2.30 / 3.68 / 5.0 |
  | Slowest of a burst: median / mean | 2.33 / 2.90 | 2.46 / 3.76 | 2.09 / 2.37 |
  | Conversation turns: median / mean / 90th percentile | 2.43 / 3.66 / 6.05 | 2.35 / 3.62 / 5.58 | 2.45 / 3.71 / 6.27 |
  | Short requests: median | 0.74 | 0.68 | 0.66 |
  | Packed forwards | | 51 | 53 |

  794 requests, 0 failed, 0 errors, 324 of 325 codes. The long waits are gone. This control's phase 1 was a
  slow one for bursts: the same phase of two other soaks of that night without the switch read 1.63 / 2.10 /
  4.33 / 7.5 (with E153's module, which lets a request join a step sooner) and 1.71 / 2.10 / 3.96 / 6.7 (the
  hook on the 0.8.6rc2 tree, E152). Against the three, with rule 6 the typical burst request is 0.3-0.6 s
  later, the mean is inside their range, and the tail and the slowest of a burst are a little better (90th
  percentile 3.68 s against 3.96-5.06; mean slowest of a burst 2.37 s against 2.61-2.90). The conversations'
  turns are level with the control. One run per column, each with its own timing of bursts against turns:
  differences of a tenth of a second are not resolved.
- **A quiet server, rule 6 included** (`conc_prefill.py` as in E148; mean / slowest, s; the hook without the
  switch in brackets): 4 of 500 tokens 0.67 / 0.82 (0.69 / 0.98), 8 of 500 1.19 / 1.46 (1.24 / 1.68), 1 of
  4,000 with 3 of 500 0.99 / 1.48 (0.92 / 1.63), 4 of 200 0.48 / 0.58 (0.55 / 0.64), 8 of 200 0.89 / 1.07
  (0.98 / 1.24), 4 of 1,000 0.93 / 1.28 (0.92 / 1.27), 4 of 3,500 2.26 / 3.07 (2.26 / 3.05), 8 of 3,900 4.88 /
  7.66 (5.06 / 7.63). As E148. `tests/test_packfill.py` passes as before; `tests/test_packfill_sched.py` has
  24 checks with the order and the gate.
- **What it means.** The switch helps a burst of short uncached prompts on a server that is doing little else
  (the slowest of a burst 13% sooner). When long conversations are being prefilled at the same time it makes
  the typical burst request a few tenths of a second later, for a slightly shorter tail and no gain in the
  mean. Which of the two a server sees decides it; production serves long
  conversations, so the switch stays off there. The scheduler path it uses is oMLX's own packed-prefill path,
  so an oMLX that packs this model itself may show the same under such a load: not measured.
- **Not done.** One run per arm on this model. The remaining 0.3 s at the median is not traced further
  (candidates: the forward a group waits for is longer than a single request's own; a second forward for a
  burst of more than four). No soak of the quiet-server case alone, which the short runs of E148 cover.


**E150: where the first token of a short request goes when others are decoding. A fully cached request answers
after 0.07 s on an idle server and after 0.30-0.47 s beside two to four running requests (0.51 s median in the
soak; 1.6 s when a long prompt is in prefill). It waits in whole scheduler steps: about one and a half before it
is even admitted (two hand-offs to the model thread, each queued behind a running step), then a step that admits
it and copies every running request's window state, then one more. oMLX as released behaves the same. Three
levers measured: Python's thread switch interval (nothing), one decode cycle per step instead of two for up to
four requests (first token 20% sooner, 2-5% less throughput), and prefill chunks sized for a shorter pause
(`stallcap.py`: short arrivals 35% sooner during a long prefill, long prompts 12-32% later). None is switched
on.** (13 Dec, 04:15-06:30; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone, no ffmpeg, load
1.5-2.7 from the runs themselves. The two soak figures, in the first bullet and under lever 3, are from a rerun
of 13-14 Dec, 22:36-23:29 and 02:33-02:57, and replace the ones first given here, whose runs were not under the
conditions stated.) Raw: `research/results/first-token-load-e150.txt`; data
`~/src/inkling-research/join-ttft-2026-12-13/` and, for the soaks, `~/src/inkling-research/base-soaks-2026-12-13/`.

- **In the soak** (E149's control run, 852 short requests of one uncached token, from its request log): with no
  other request in prefill the first token came after a median 0.51 s (0.29 s at best, whether two or six
  requests were decoding), against 0.05-0.10 s for the server alone. With a prefill of 1,000 tokens or more in
  flight (45% of them; such a prefill was running 53% of the time): 1.63 s, and 2.3 s behind one of 8,000 or
  more.
- **Measured alone** (`research/kvcore/join_ttft.py`: N requests write long replies, then short requests
  arrive one at a time; first token, s; this repository's hook / oMLX as released):

  | Running requests | Same prompt again (1 token) | Cached system prompt, new question (12) | New prompt (34) |
  |---|---|---|---|
  | 0 | 0.07 / 0.07 | 0.10 / 0.11 | 0.10 / 0.14 |
  | 2 | 0.30 / 0.30 | 0.36 / 0.35 | 0.36 / 0.37 |
  | 4 | 0.48 / 0.33 | 0.52 / 0.38 | 0.55 / 0.40 |
  | 8 | 0.39 / 0.51 | 0.41 / 0.54 | 0.43 / 0.59 |
  | 4, each after 20k tokens of context | 0.50 / 0.35 | 0.56 / 0.39 | 0.57 / 0.41 |

  The arrival costs the running requests about one extra pause (2 running: 134 ms against their usual 69 ms
  between deltas; 4: 236 against 133). The hook is slower than the release at four and faster at eight because
  its step is longer up to four requests (two decode cycles per step on the lanes) and shorter from five (the
  batched forward).
- **Step by step** (`INKLING_PROBE=6`, `omlx_hook/cycle_probe.py`: from `Scheduler.add_request` to the first
  text, with the admission step's pieces timed). Two running requests, a fully cached prompt: the step that
  admits it takes 89-99 ms where a step otherwise takes 33-38 (`_schedule_waiting` 3 ms of it: the prompt cache
  restore), and the next step returns its first token: 130 ms after `add_request`, of the 300 ms the client
  sees. Four running: 128-185 ms and 44-59 ms. A prompt with 12-34 uncached tokens adds 45-60 ms of prefill
  (`_do_external_prefill`: one forward's fixed cost, E148) and three pool clears.
  - *Before `add_request`* (the other 130-200 ms): oMLX renders the chat template on the model thread
    (`stream_chat` -> `_process_chat_messages`, because image requests encode there) and then adds the request
    on the model thread too (`engine_core.add_request`, so the prompt-cache restore cannot race a step). The
    thread runs one job at a time and the engine queues the next step as soon as one returns, so the first
    hand-off waits for the rest of the running step and the second for a whole one.
  - *The admission step*: mlx-lm's `BatchGenerator._next` runs the decode step for the running requests, then
    the new request's last prompt token alone, then extends the running batch's caches with the new row, which
    copies every row's state (a sliding-window state is 168 MB per request). 55 ms beyond a plain step with two
    running requests, 80-125 ms with four.
  - Read from the code and the step times, not separated further by measurement. E156 separated it: most of
    it is a batched forward of the running rows that oMLX runs before a row is added (24-38 ms) and the extend
    (21-52 ms), and the step after it is another batched forward of all rows; the copies alone are worth
    0.02 s at four running requests.
- **Behind a long prefill** (`research/kvcore/stall_prefill.py`: four requests decoding, one conversation
  prefills 95k tokens cold, then 5.9k on top): the running requests' pauses reach 0.78-0.81 s with the hook
  (0.15-0.22 s before it; 0.80-0.86 s on the release) and they get 3.1 deltas a second each instead of 7; short requests sent meanwhile get
  their first token after 1.6-1.7 s (slowest 1.9-2.2 s). A chunk of 2,048 tokens takes 0.5 s at that context
  (4,000 tok/s measured), which is oMLX's own target for the pause; a short arrival waits for about two of
  them (the two hand-offs) and the decode steps between.
- **Lever 1: the thread switch interval** (`INKLING_SWITCH_US`, 5 ms by default; 0.5 and 0.1 ms): first token
  at 2 / 4 / 8 running 0.30 / 0.47 / 0.36 s by default, 0.31 / 0.50 / 0.36 and 0.31 / 0.52 / 0.39 s; decode
  unchanged. The wait is for the model thread's job to end, not for the interpreter lock. Closed.
- **Lever 2: one decode cycle per step** (`INKLING_CONC=cycles:8:1`; production runs `cycles:8:2`, which only
  matters up to four requests):

  | | Two cycles per step | One |
  |---|---|---|
  | First token, same prompt again, 1 / 2 / 4 running | 0.28 / 0.31 / 0.47 s | 0.26 / 0.25 / 0.37 s |
  | ... cached system prompt, new question | 0.32 / 0.35 / 0.50 s | 0.31 / 0.29 / 0.39 s |
  | Running requests' pause between deltas, 2 / 4 running | 68 / 132 ms | 53 / 71 ms |
  | 2 / 4 / 8 requests at once, tok/s (two rounds) | 233 / 235 / 429 | 221 / 231 / 431 |
  | Single requests: code / prose / explain / ~11k context | 203 / 179 / 179 / 170 | 203 / 174 / 179 / 167 |

  A second pass in the other order, twelve probes and three rounds: first token 0.26 / 0.24 / 0.35 s against
  0.27 / 0.32 / 0.49 s (same prompt again; 0.29 / 0.28 / 0.42 against 0.33 / 0.37 / 0.53 for the cached system
  prompt); pause between deltas 53 / 70 ms against 68 / 133 ms; 2 / 3 / 4 / 8 at once 220 / 223 / 232 / 423
  tok/s against 232 / 232 / 239 / 425; single requests alike (code 208 / 207, prose 177 / 174, explain 172 /
  172, ~11k context 168 / 167). So both passes: a fifth to a quarter of the wait at two to four running
  requests and twice as smooth a stream at four, for 3-5% of the throughput at two to four, nothing at one or
  from five. A production setting: the owner's call.
- **Lever 3: `stallcap.py`** (`INKLING_STALL_MS`, default off). While requests decode, oMLX cuts a prefill into
  chunks sized for a 500 ms pause at the best prefill rate it has measured. The module sizes a chunk from the
  rate measured at the request's own context (per power-of-two range), for the pause given. At 500 ms it changes
  almost nothing: with the packed KV cache a chunk at 100k tokens runs at 4,000 tok/s, so oMLX's 2,048 tokens
  already cost 0.5 s. At 250 ms (`stall_prefill.py`, 95k cold / 5.9k on top / 29k cold / 6.2k on top):

  | | As it is | 250 ms |
  |---|---|---|
  | Short requests sent during the prefill, first token | 1.62 / 1.58 / 1.53 / 1.90 s | 1.06 / 1.37 / 1.10 / 1.30 s |
  | Running requests' longest pause | 807 / 625 / 587 / 632 ms | 538 / 543 / 488 / 421 ms |
  | ... 90th percentile | 634 / 607 / 489 / 632 ms | 380 / 522 / 408 / 404 ms |
  | The long prompt's own first token | 30.7 / 3.4 / 7.2 / 2.3 s | 39.6 / 4.1 / 9.5 / 2.7 s |

  Twice the chunks means twice the decode steps in between, and a step is longer than the share of time oMLX
  owes the running requests, so they get more of the machine and the prefill less. On the soak's mix (phase 1,
  20 minutes, 762 requests, none failed, against E149's control): short requests' mean first token 0.92 s
  against 1.32 (1.19 without three that waited 15-17 s behind the first cold prompt) and their 90th percentile
  1.53 s against 2.72, the median level (0.68 s against 0.74; 151 of 328 met a prefill of 1,000 tokens or more
  against 153 of 330), and the conversations' turns later: 2.73 s against 2.43 at the median (+12%), 4.41 s
  against 3.66 in the mean (+20%), 7.81 s against 6.05 at the 90th percentile. A knob for a server where a
  stalled stream matters more than a long prompt's start; not for production's mix. `tests/test_stallcap.py`
  (CPU, 11 checks).
  - In that run's short last phase (a restart with the cache capped at 60% of the folder after one phase only)
    one conversation's turn found nothing cached and prefilled 192k tokens cold (101 s): the cap's clean-up at
    start removed 459 blocks (21 GB), the least recently used first, and that conversation was the one that had
    not started over in the phase, so its first blocks were the longest untouched (read from the logs, not
    traced block by block). A correct answer, and what a cap that size does; the three-phase soaks, whose cap
    comes after more turnover, did not meet it, and neither did the other phase-1 run of that night.
- **What would move the rest**, none of it tried: the chat template rendered off the model thread for requests
  without images (saves the first hand-off: up to a step, or a prefill chunk when one is running); the two
  hand-offs as one; a batch that keeps its rows' window states apart, as `INKLING_KV_SPLIT=all` already does for
  the full-attention caches (saves the copy at every join and every finish). The first two are in oMLX's
  request path, the third in its cache classes.
- **Tools.** `research/kvcore/join_ttft.py`, `research/kvcore/stall_prefill.py`, `INKLING_PROBE=6`;
  `research/upstream-prs/prcmp.sh` takes `@` for a `:` inside an environment value.


**E152: oMLX 0.8.6rc2 with the hook. It runs after one port (`draftvec.py`), every test passes, and nothing
measurable changes for this model, with the hook or without it: single requests 201 / 177 / 164 / 171 tok/s on
rc2 against 202 / 173 / 165 / 171 on rc1 (code / explain / ~11k context / prose), 8 at once 422 against 419,
16 at once 620 against 624, a soak of 2,005 requests with none failed.** (13 Dec, 12:11-13:50; the soak 14 Dec,
00:23-01:16, a rerun whose figures replace the ones first given here, whose run was not under the conditions
stated. The tag's source tree on rc1's interpreter and compiled kernels, since the release changes no
dependency and none of the compiled kernel sources; `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side
server.) Raw: `research/results/omlx-086rc2-e152.txt`. Production was not touched and stays on rc1.

- **What the release has** (104 commits since rc1): a new family of quantized weights with their own kernels,
  block drafts whose verify width follows the drafter's confidence, `logit_bias`, a few prompt-cache changes
  (a store can be skipped per request, block tables detached from the cache they index), no realign of a mixed
  batch on plain KV caches. This model's own block drafter is built without the new drafting options, so those
  apply to external drafters only.
- **The hook on it.** `tools/omlx_compat.py`: `storetail`, `snapthin` and `kvpack` find their watched functions
  as on the verified versions. One module refused at start, as it is built to: `draftvec.py` rebuilds
  `DFlashDrafter._draft_batched` from oMLX's source by substitutions that must each match once, and rc2 moved
  the block size and the attention call into methods. A substitution can now have several forms, of which
  exactly one must match; the function builds on both releases. `draftw.py` passes on keyword arguments it does
  not know (rc2 calls with one more). The hook's log has the same 54 kinds of lines on both.
- **Tests on the rc2 tree** (`OMLX_TREE=dir tests/run_all.sh`): 67 passed, 0 failed, 5 skipped or tools, the
  same five as on rc1.
- **Four arms, interleaved** (the hook on rc2, the hook on rc1, oMLX alone on rc2, oMLX alone on rc1):

  | | Hook, rc2 | Hook, rc1 | Alone, rc2 | Alone, rc1 |
  |---|---|---|---|---|
  | Single requests: code / explain / ~11k context / prose, tok/s | 201 / 177 / 164 / 171 | 202 / 173 / 165 / 171 | 134 / 118 / 108 / 107 | 131 / 114 / 111 / 116 |
  | 2 / 4 / 8 / 16 / 32 at once, tok/s (two rounds) | 227 / 238 / 422 / 620 / 747 | 231 / 236 / 419 / 624 / 763 | 143 / 212 / 247 / 289 / 427 | 142 / 205 / 247 / 287 / 418 |
  | First token of a cached request, 2 / 4 running | 0.32 / 0.49 s | 0.32 / 0.48 s | 0.28 / 0.33 s | 0.29 / 0.33 s |
  | Uncached prompts together, mean: 4 of 500 / 8 of 500 / 4,000 and 500 mixed | 0.69 / 1.31 / 0.93 s | 0.70 / 1.30 / 0.88 s | 0.69 / 1.41 / 0.88 s | 0.70 / 1.40 / 0.87 s |
  | 8 short requests beside one at 60k, tok/s | 351 | 344 | 149 | 149 |
  | 23k prompt: cold first token / restored | 4.0 / 0.1 s | 4.0 / 0.1 s | 4.2 / 0.2 s | 4.2 / 0.2 s |
  | Peak footprint | 23.3 GB | 23.4 GB | 20.4 GB | 20.8 GB |

  No error in any arm. The 2% at 32 requests showed in both rounds and is not separated from noise.
- **The soak** (`BURSTS=20 research/kvcore/soak.sh`, three phases, two restarts, the capped cache; against
  the control of the packed-prefill soak on rc1, E149, the same night): 2,005 requests against 2,012, none
  failed, no error in the logs, 768 of 774 planted codes named (791 of 807; the others ran into the reply
  limit, turns of the two longest conversations above 157k tokens and one burst prompt each), every turn took
  its previous prompt from the cache, the server alone between the phases 205-221 tok/s (210-220).

  | First token | rc2 | rc1 |
  |---|---|---|
  | Conversations' turns: median / mean / 90th percentile | 2.37 / 3.26 / 5.23 s | 2.61 / 3.36 / 5.57 s |
  | Short requests | 0.69 / 1.08 / 2.43 s | 0.69 / 1.19 / 2.57 s |
  | Bursts of uncached prompts | 1.69 / 1.95 / 3.17 s | 1.79 / 2.18 / 3.91 s |
  | ... phase 1 alone | 1.71 / 2.10 / 3.96 s | 1.98 / 2.51 / 5.06 s |
  | ... phases 2 and 3 | 1.71 / 1.84 / 2.69 and 1.68 / 1.84 / 3.17 s | 1.63 / 1.69 / 2.24 and 1.85 / 2.22 / 4.28 s |
  | Peak footprint | 40.2 GB | 39.3 GB |

  Nothing separates the two. The bursts' 90th percentile runs from 2.2 to 5.1 s over the six phases with no
  pattern by release: a burst's tail depends on which long turn is in prefill when it lands, and that differs
  from phase to phase and from soak to soak. One soak each.
- Three short requests waited 15.1-16.6 s at the very start of the control's phase 1 (6.0 s at most on rc2).
  They were sent together with the conversations' first turns and admitted after a cold prompt of 69k tokens
  (13.8 s of prefill with nothing decoding, so nothing cut it into chunks); on rc2 the two short first turns
  went before it. The order of the first requests, not the release. Read from the request log, not traced.
- **Harness.** `research/upstream-prs/prcmp.sh` gives each arm on a source tree its own bytecode folder
  (`PYTHONPYCACHEPREFIX`) instead of clearing the tree's, and prints the version it imports;
  `tests/run_all.sh` takes `OMLX_TREE` (and `OMLX_PYC`) to run the tests against a source tree.
- So: nothing to gain for this model from rc2, nothing lost, one port needed and made. Production moves with
  the release, not the candidate.


**E153: a chat request joins the scheduler step that is about to start (`joinfast.py`, `INKLING_JOIN_FAST`,
default off). A fully cached request beside 1 / 2 / 4 / 8 running ones gets its first token after 0.14 / 0.19 /
0.27 / 0.30 s instead of 0.30 / 0.32 / 0.49 / 0.38 s, with throughput, single requests and the running streams
unchanged; on the soak's mix short requests start after a median 0.40 s instead of 0.74 s (mean 0.92 against
1.32 s), bursts and long turns no later, none of 793 requests failed.** (13 Dec, 12:33-15:27; the soak 13 Dec,
23:29, a rerun whose figures replace the ones first given here, whose run was not under the conditions stated.
oMLX 0.8.6rc1 and the 0.8.6rc2 tree, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server.) Raw:
`research/results/join-fast-e153.txt`. In production since 13 Dec 20:16 (owner's word).

- **What it acts on** (E150 found where the wait is; this is that path read again, more closely). The server
  renders the prompt off the event loop; the engine then hands two jobs to the model thread, each queued behind
  whatever runs there: `_process_chat_messages` (the prompt again, through the vision path; 0.6 ms for a short
  prompt, 2.6 ms on average on the soak, 19 ms at most) and `add_request`. The engine loop submits the next
  step the moment one returns, so the second job lands behind a step that started while the request's
  coroutine had not yet run on from the first: a whole step between the two. oMLX closes that gap after a
  prefill chunk (an empty job it waits for before the next chunk), not after a decode step. And with one
  request running it chains decode steps for 100 ms per hand-off, which the first job waits out.
- **The module** replaces the engine's executor with a pass-through that tells those jobs apart by the
  function submitted, and does three things, each a word of the switch:
  - `gate`: a step submitted while a rendered request's `add_request` has not come waits for it on the model
    thread (at most `INKLING_JOIN_GATE_MS`, 20 by default, from the end of the render), runs it there, then
    runs the step. Measured wait 0.1-0.4 ms per step that waited; 1 render of about 2,000 on the soak had no
    `add_request` after it and cost a step 20 ms.
  - `burst`: a chain of decode steps ends at the next step once a prompt is waiting for the thread (the
    scheduler's `has_requests`, which the chain asks between steps, answers no for that one question).
  - `cycle`: the lanes of `INKLING_CONC=cycles:8:2` end a step after the cycle they are in while a request is
    arriving (its prompt is queued or rendered, or it was added less than `INKLING_JOIN_HOLD_MS` = 300 ms ago
    and has shown no text). The steps a new request waits for are half as long and the others stay as they
    are, which is the first-token side of one cycle per step without its 3-5% of throughput.
  Nothing changes in what a request computes: the same calls on the same thread, an `add_request` before a
  step instead of after it. At start the module checks in oMLX's source that the three hand-offs are written
  as it expects and stays off otherwise; rc1 and rc2 both pass.
- **First token of a short request, by part** (`research/kvcore/join_ttft.py`, the same prompt again, 1 / 2 /
  4 / 8 requests running; first pass, twelve probes each):

  | | 1 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | The hook as it is | 0.29 s | 0.31 s | 0.50 s | 0.37 s |
  | `gate` | 0.19 s | 0.27 s | 0.37 s | 0.32 s |
  | `gate,burst` | 0.15 s | 0.22 s | 0.31 s | 0.30 s |
  | `gate,burst,cycle` | 0.16 s | 0.21 s | 0.28 s | 0.31 s |

- **Second pass** (the module first this time, twelve probes, three rounds; all three words against none, on
  rc1 and on the rc2 tree):

  | | As it is, rc1 | All three, rc1 | As it is, rc2 | All three, rc2 |
  |---|---|---|---|---|
  | First token, same prompt again, 1 / 2 / 4 / 8 running | 0.30 / 0.32 / 0.49 / 0.38 s | 0.14 / 0.19 / 0.27 / 0.30 s | 0.31 / 0.30 / 0.50 / 0.40 s | 0.14 / 0.20 / 0.28 / 0.29 s |
  | ... cached system prompt, new question | 0.33 / 0.36 / 0.54 / 0.45 s | 0.19 / 0.25 / 0.32 / 0.34 s | 0.32 / 0.35 / 0.52 / 0.44 s | 0.19 / 0.26 / 0.30 / 0.35 s |
  | Running requests' longest pause while it joins | 162 / 145 / 248 / 223 ms | 162 / 113 / 202 / 218 ms | 162 / 134 / 232 / 219 ms | 164 / 117 / 203 / 218 ms |
  | Their pause between deltas otherwise | 108 / 69 / 134 / 67 ms | 108 / 69 / 132 / 67 ms | 109 / 69 / 134 / 67 ms | 107 / 69 / 133 / 67 ms |
  | 2 / 3 / 4 / 8 / 16 at once, tok/s | 231 / 228 / 239 / 420 / 622 | 220 / 236 / 237 / 420 / 617 | 228 / 229 / 237 / 427 / 622 | 230 / 233 / 239 / 425 / 631 |
  | Short requests sent during a 95k prefill, first token | 1.69 s | 1.65 s | 1.73 s | 1.54 s |

  Single requests in the first pass: code 203 / 205, explain 169 / 182, ~11k context 171 / 169, prose 174 /
  175 tok/s. The 220 at two requests on rc1 was in all three rounds (219-222 against 226-241); the first pass
  read 229 against 220 the other way and rc2 230 against 228, so no cost shows across the passes. Behind a long
  prefill nothing moves: oMLX already lets an arrival in between chunks there, and the chunk is the wait.
- **The soak, phase 1** (`BURSTS=20`, 20 minutes, all three words; against the same phase of the control on
  rc1 and of the soak on rc2 in the entry before this one, all three of the same night): 793 requests, none
  failed, no error in the logs, every turn took its previous prompt from the cache.

  | First token: median / mean / 90th percentile | With the module | Control, rc1 | rc2 |
  |---|---|---|---|
  | Short requests (342 / 330 / 336) | 0.40 / 0.92 / 2.19 s | 0.74 / 1.32 / 2.72 s | 0.70 / 1.15 / 2.77 s |
  | The same prompt again | 0.77 / 1.47 / 2.38 s | 0.96 / 1.17 / 1.78 s | 0.81 / 1.01 / 1.34 s |
  | Last message replaced | 0.89 / 1.15 / 2.40 s | 1.20 / 1.50 / 2.63 s | 0.89 / 1.29 / 2.73 s |
  | Short request on a long one's prefix | 0.50 / 0.91 / 1.87 s | 1.03 / 1.82 / 4.93 s | 1.01 / 1.34 / 2.63 s |
  | Conversations' turns | 2.09 / 3.39 / 5.25 s | 2.43 / 3.66 / 6.05 s | 2.51 / 3.54 / 5.21 s |
  | Bursts of uncached prompts | 1.63 / 2.10 / 4.33 s | 1.98 / 2.51 / 5.06 s | 1.71 / 2.10 / 3.96 s |

  Short requests decode at 30 tok/s (28 and 29), long replies at 32 (32 and 31), the server alone 209-221 tok/s
  as before, peak footprint 44.7 GB (35.7 and 40.2; 32.9-39.3 in the later phases of all three). Of 750
  requests 442 had their `add_request` run before the step it would have queued behind; 428 chains ended for an
  arrival; 749 lane steps ended a cycle early. The probe rows are 20 to 30 requests each: the same prompt again
  has one of 8.0 s with the module, which is its mean. The phase is the first of a three-phase soak; the rest
  is E154.
- **Planted codes**: 293 of 300 named; the 7 others ran into the reply limit: one burst prompt, and six turns
  of the conversation that runs from 107k to 256k tokens, at 201k-251k (the model goes on with the book
  instead of answering, and the next turns follow the one before). The control has 14 of them in the same
  phase, 13 on such turns, and the rc2 soak 1, neither with this module, so the count says nothing about it;
  it is not a wrong code and not a cache miss.
- **What is left of the wait** at four running requests: the admission step itself (the copy of every row's
  window state when a row joins, 55-125 ms over a plain step) and the step after it. Those are in mlx-lm's
  batch and oMLX's cache classes. (E156 timed the pieces: a forward of the running rows before the row is
  added, the extend, and a forward of all rows after it; keeping the states apart gets 0.02 s of it.)
- **Limits.** The module depends on how oMLX 0.8.6 writes three call sites; a release that changes them turns
  it off with a line in the log (as `draftvec.py` did on rc2). It keys on the chat path's prompt step: a
  request that reaches `add_request` another way queues as before. Without `INKLING_CONC=cycles` the word
  `cycle` does nothing.
- **Tests.** `tests/test_joinfast.py` (CPU, 24 checks on a stand-in engine: the order step / prompt / add /
  step, a render without an add holds one step once, a refused add raises at its caller, a cancelled one does
  not run, the arriving states, the chain's end, pass-through). `tests/run_all.sh` on the release with the
  module in the tree: 68 passed, 0 failed,
  5 skipped or tools.
- **In production since 13 Dec 20:16 (owner's word).** Off by default; `INKLING_JOIN_FAST=1` in the launcher
  (all three parts). Back: drop the line and restart.


**E154: the soak's three phases with `INKLING_JOIN_FAST=1` (E153). 2,000 requests over two restarts and a
capped cache, none failed, no error in the logs; short requests start after a median 0.40 s against 0.69 s
without the module (mean 0.84 against 1.19 s), the same in each phase, and nothing else is later.** (13-14 Dec,
22:36-01:16; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server,
`research/kvcore/soak.sh` with `BURSTS=20`, no ffmpeg, load 1.6-2.9 from the runs themselves.) Raw:
`research/results/join-soak3-e154.txt`; data `~/src/inkling-research/base-soaks-2026-12-13/`.

- **Runs.** The module on (`SET=INKLING_JOIN_FAST=1`), against the control of E149 (`UNSET=INKLING_JOIN_FAST`,
  since `tools/live_env.sh` now carries the switch) and the hook on the 0.8.6rc2 tree without the module
  (E152), all three of the same night. All three: 0 failed, 0 errors, every turn took its previous prompt from
  the cache.
- **First token**, median / mean / 90th percentile over the three phases:

  | | Module | Control | rc2, no module |
  |---|---|---|---|
  | Requests | 2,000 | 2,012 | 2,005 |
  | Short requests | 0.40 / 0.84 / 2.09 s | 0.69 / 1.19 / 2.57 s | 0.69 / 1.08 / 2.43 s |
  | The same prompt again | 0.72 / 1.18 / 1.89 s | 0.91 / 1.05 / 1.58 s | 0.81 / 1.03 / 2.00 s |
  | Last message replaced | 0.93 / 1.07 / 1.75 s | 1.28 / 1.77 / 3.88 s | 1.22 / 1.40 / 2.77 s |
  | Short request on a long one's prefix | 0.53 / 1.07 / 2.38 s | 0.78 / 1.43 / 3.24 s | 0.80 / 1.19 / 2.57 s |
  | Conversations' turns | 2.17 / 3.16 / 5.29 s | 2.61 / 3.36 / 5.57 s | 2.37 / 3.26 / 5.23 s |
  | Bursts of uncached prompts | 1.66 / 1.99 / 3.77 s | 1.79 / 2.18 / 3.91 s | 1.69 / 1.95 / 3.17 s |
  | Peak footprint | 44.7 GB | 39.3 GB | 40.2 GB |

  Short requests' median by phase: 0.40 / 0.37 / 0.43 s with the module; 0.74 / 0.61 / 0.75 and 0.70 / 0.66 /
  0.71 s without. Short requests decode at 28-29 tok/s and long replies at 31-32 in all three. The gain is in
  the median and the mean; the 90th percentile moves less (a short request behind a prefill chunk waits as
  before, E153). The same prompt again is sooner at the median only (57 to 61 probes a run). The rows of longer
  prompts are inside what two runs without the module differ by.
- **The module's counters** per phase: `add_request` run before the step it would have queued behind for 442
  of 750, 365 of 600 and 369 of 600 requests; the steps that waited did so 0.3-0.4 ms each; 1 render in the
  three phases had no add within 20 ms. After a restart and with the cache capped it behaves as in phase 1.
- **Bursts.** 90th percentile by phase (mean): module 4.33 / 3.62 / 3.36 s (2.10 / 1.93 / 1.91); control 5.06 /
  2.24 / 4.28 (2.51 / 1.69 / 2.22); rc2 3.96 / 2.69 / 3.17 (2.10 / 1.84 / 1.84). The control alone spans 2.2 to
  5.1 s, so a burst's tail is spread between phases and soaks, and the module's is inside it. What it depends
  on (which long turn is in prefill when a burst lands) was not looked into.
- **Planted codes.** Module 735 of 744, control 791 of 807, rc2 768 of 774. Every one not named ran into the
  700-token reply limit; none is a wrong code. Apart from one burst prompt in each run they are turns of the
  two longest conversations above 157k tokens, in streaks (8 turns with the module; 15 and 5 without). The
  streaks come with and without the module; E153's count for phase 1 is the same thing.
- **The peak footprint** is the module run's phase 1 (38.9 and 32.9 GB in its other phases; the two other runs
  32.9-40.2 GB by phase). One phase, and not seen where a peak would come from in what the module does (an
  `add_request` before a step instead of after it). Looked into in E155: sampled every second the module does
  not move the peak (42.0 GB with it, 43.9 GB without); a sample every 30 seconds sees a peak or not by chance.
- So: the module holds over restarts and a capped cache, its gain for short requests is the same there, and
  nothing else moves outside the spread of the runs without it.


**E155: the soak's memory peak with the footprint sampled every second, with and without `INKLING_JOIN_FAST=1`
(E153). The module does not move it: the highest second is 42.0 GB with it and 43.9 GB without, and second by
second the two runs read alike (median 27.2 / 27.4 GB, 99th percentile 38.9 / 38.4 GB, 7 seconds above 40 GB in
each). E154's 44.7 GB against 39.3 GB was what a sample every 30 seconds happens to catch.** (14 Dec,
03:55-05:31; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server,
`research/kvcore/soak.sh` with `BURSTS=20 P2=0 P3=1`, no ffmpeg, load 1.6-2.3.) Raw:
`research/results/mem-peak-e155.txt`; data `~/src/inkling-research/mem-soaks-2026-12-14/`.

- **Why.** E154 ended with one open point: the module's soak peaked at 44.7 GB in phase 1, the control at 39.3
  and the hook on rc2 at 40.2, and nothing the module does (an `add_request` before a step instead of after it)
  says where a peak would come from.
- **The 30-second samples of the six soaks of 13-14 Dec, read again.** Each run's highest samples sit at the
  same kind of moment. The 44.7 GB one: 814 s into phase 1, 13 requests in flight, two long conversations before
  their first token (148k tokens, and 108k cold after starting over). The other runs' highest (34.6-40.5 GB) are
  at moments like it. With one sample in 30 seconds a peak is seen or not by chance, so the soaks' "peak" could
  not answer the question.
- **Two phase-1 soaks with a sampler beside them** (the module, then the control; `footprint` on the server's
  process once a second; 798 and 809 requests, none failed, one error line each, the known one at shutdown):

  | Footprint, GB | Module | Control |
  |---|---|---|
  | One-second samples | 1,246 | 1,252 |
  | Median / mean | 27.2 / 27.3 | 27.4 / 27.4 |
  | 90th / 99th percentile | 32.7 / 38.9 | 32.9 / 38.4 |
  | Highest second | 42.0 | 43.9 |
  | Seconds above 30 / 33 / 36 / 38 / 40 GB | 302 / 107 / 25 / 17 / 7 | 320 / 116 / 32 / 16 / 7 |
  | The process's own peak (the kernel's `phys_footprint_peak`) | 42.9 | 46.8 |
  | Highest of the soak's 30-second samples | 38.8 | 43.9 |

  The module's run would have been reported 5 GB under the control by the 30-second samples and is 2 GB under
  it by the seconds; in E154 the same sampling put it 5 GB over. The kernel's own peak is above every second
  sampled (by 0.9 and 2.9 GB), so there are spikes shorter than a second on top.
- **What a peak is.** The six highest separate peaks of each run (40.0-43.9 GB) last a few seconds each. In 11
  of the 12 a turn of one of the two long conversations (155k-255k tokens, all but 2k-8k of them cached) is
  before its first token, that is, its state is being read back from the SSD cache and the new tokens
  prefilled, while the other long conversation holds its own state; in the twelfth it is a 46k turn. Eight of
  the twelve have burst requests in flight as well (9-13 requests in all). Grouped by what is in flight, the
  median second is 20-23 GB with up to four requests and no long prompt before its first token, 27 GB with
  five to nine and 30 GB with ten or more; while a prompt of 100k tokens or more is before its first token it
  is 26-27, 28-30 and 30 GB. The groups read alike in the two runs.
- **So** the peak belongs to the load (a long conversation restored while another is held and a burst runs),
  not to the module, and it is 42-47 GB for this mix, not the 39-45 GB the soaks reported. E154's line on it is
  answered. Not looked into: what the restore of a 200k-token state holds for those seconds beyond the state
  itself (the peaks are 13-16 GB over the median).
- **The requests of the two runs**, a third reading of the module on this mix (first token, median / mean /
  90th percentile, module against control): short requests 0.42 / 0.97 / 2.12 s against 0.71 / 1.18 / 2.33;
  short requests on a long one's prefix 0.48 / 1.04 / 2.30 against 1.18 / 1.60 / 3.72; conversations' turns
  2.17 / 3.12 / 4.91 against 2.37 / 3.37 / 4.94; bursts 1.78 / 2.10 / 4.09 against 1.88 / 2.19 / 3.86. Codes
  named 309 of 313 and 326 of 335.
- **Tool.** `research/kvcore/soak.py` now records the process's own peak with every sample and prints it beside
  the highest sample, with the caveat. For a comparison of peaks between runs that is the figure to read (per
  phase: the server restarts between phases).


**E156: what the step that admits a request is made of, and a batch's sliding-window states held apart per
request (`winapart.py`, `INKLING_WIN_APART`, default off, parked). E150 and E153 read the admitting step as the
copy of every row's window state; timed piece by piece it is one forward of the running rows inside oMLX's batch
reconcile (24 ms with two running requests, 38-41 with four), the batch's caches extended with the new row
(21 and 46-52 ms), and the new row's own start (7-13 ms), after the running rows' decode. Holding the states
apart takes the extend to 5 ms, but oMLX's next forward of all rows joins them anyway: a short request's first
token comes 0.02 s sooner beside four or eight running requests (about 7%) and no sooner beside one or two,
throughput and single requests level. It holds on the soak's phase 1 (813 requests, none failed). Parked; not
switched on anywhere.** (14 Dec, 04:19-07:13; oMLX 0.8.6rc1,
`mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server, no ffmpeg, load 1.8-3.0 from the runs
themselves.) Raw: `research/results/win-apart-e156.txt`; data `~/src/inkling-research/winapart-2026-12-14/`.

- **The idea** (E150's third lever, E153's "what is left"). With the lanes every request of a batch of up to
  four decodes from its own cache, so a joined window state (168 MB per request over the sliding visits) is
  only built at a join to be cut apart again. `winapart.py` patches oMLX's inkling2 state class: a merge of
  single-row states, or an extend with one, yields a state that holds its pieces by reference; `extract` hands
  a single row back as it is; the first read of the slots joins the pieces with oMLX's own `_join` and the
  object is an ordinary state from then on. What a forward computes does not change.
- **First version: nothing** (rows by reference only; two passes in both orders, twelve probes each). First
  token of the same prompt again beside 1 / 2 / 4 / 8 running requests 0.14 / 0.19 / 0.27 / 0.30 s against 0.15
  / 0.20 / 0.28 / 0.31 s, then 0.15 / 0.20 / 0.27 / 0.29 against 0.14 / 0.20 / 0.27 / 0.30 s the other way round;
  2-16 requests at once and single requests level. Its counters said why: every state held apart was joined at
  once, none handed out by reference. The callers, logged: oMLX evaluates each layer right after an extend
  (`scheduler._eval_cache_layer`, there so that old and joined banks do not pile up in the lazy graph), and that
  evaluation reads the slots.
- **The admitting step, timed** (`INKLING_PROBE=6`, now with the pieces inside mlx-lm's batch step; a fully
  cached request, medians of eight, the hook as it is; two runs agree to 2 ms):

  | Beside | The step in all | Reconcile | New row's batch | Extend | The rest (the running rows' decode, scheduling) | The next step | First text after `add_request` |
  |---|---|---|---|---|---|---|---|
  | 2 running | 76-78 ms | 24 ms | 11 ms | 21 ms | 20-22 ms | 33 ms | 109-110 ms |
  | 4 running | 140-142 ms | 38 ms | 11 ms | 51-52 ms | 40-41 ms | 53-54 ms | 192-196 ms |

  With 12-34 tokens to prefill the step has 52-54 ms more (`_do_external_prefill`) and the extend reads 21 and
  46 ms. "Reconcile" is `_reconcile_mtp_batch_to_standard`: the hook merges its per-request caches back into the
  batch, and oMLX feeds every running row's last token through the model in one batched forward
  (`_feed_batch_mains_to_standard`) so that the batch is in mlx-lm's plain form when a row is added. The step
  after it starts every row again with one batched forward (`_initial_batch_forward`), which returns the new
  request's first token, and the lanes then cut the rows apart. So a join costs the running requests two plain
  batched steps in place of their own cycles, and the window states are concatenated twice and cut apart once.
  E150's and E153's "copy of every row's window state, 55-125 ms" was read from the code and the step times; the
  copies are the extend's part of it, and a share of that is the evaluation of what the reconcile's forward left
  lazy.
- **Second version** (the module as it is): an extend of a batch a forward has joined keeps that joined state
  as one piece beside the new row, and oMLX's evaluation after a join evaluates the pieces instead of reading
  the slots. The extend falls to 5 ms (5-28 ms beside four); the reconcile reads 4-6 ms more and the next step
  up to 13 ms more, because `_initial_batch_forward` reads the slots and the join happens there. Both orders,
  twelve probes each (hook as it is / with the switch; first run, then the other order):

  | First token, 1 / 2 / 4 / 8 running | As it is | With the switch | With the switch (second pair, run first) | As it is (second pair) |
  |---|---|---|---|---|
  | Same prompt again | 0.14 / 0.19 / 0.26 / 0.30 s | 0.15 / 0.19 / 0.26 / 0.29 s | 0.13 / 0.18 / 0.24 / 0.28 s | 0.15 / 0.20 / 0.28 / 0.31 s |
  | Cached system prompt, new question | 0.18 / 0.24 / 0.31 / 0.35 s | 0.19 / 0.25 / 0.28 / 0.32 s | 0.17 / 0.23 / 0.28 / 0.32 s | 0.19 / 0.26 / 0.29 / 0.34 s |
  | New prompt | 0.19 / 0.26 / 0.31 / 0.35 s | 0.19 / 0.25 / 0.29 / 0.33 s | 0.19 / 0.24 / 0.28 / 0.33 s | 0.20 / 0.26 / 0.30 / 0.35 s |
  | Running requests' longest pause while it joins (new prompt), 2 / 4 / 8 | 175 / 230 / 267 ms | 169 / 218 / 252 ms | 160 / 209 / 245 ms | 180 / 233 / 271 ms |
  | 2 / 4 / 8 at once, tok/s (two rounds) | 234 / 239 / 433 | 227 / 236 / 418 | 230 / 240 / 425 | 229 / 239 / 422 |
  | Single: code / explain / ~11k context / prose, tok/s | 209 / 169 / 167 / 180 | 216 / 186 / 173 / 173 | 204 / 170 / 177 / 178 | 209 / 172 / 172 / 175 |

  Over the two pairs: 0.00-0.01 s at one and two running requests, 0.02 s at four and at eight (7% of 0.30 s),
  the running requests' pause while a request joins 10-25 ms shorter at four and eight, nothing else moved. No
  error in any log.
- **The soak, phase 1, with the switch** (`BURSTS=20`, 20 minutes, against the run of the same morning without
  it, E155's): 813 requests, none failed, no error in the log but the known one at shutdown, planted codes
  named 308 of 309 (the other ran into the reply limit, the burst prompt that does so in every run), every turn
  took its previous prompt from the cache. First token, median / mean / 90th percentile: short requests 0.36 /
  0.90 / 1.98 s against 0.42 / 0.97 / 2.12; bursts 1.64 / 2.06 / 3.97 against 1.78 / 2.10 / 4.09; turns 2.23 /
  3.24 / 5.44 against 2.17 / 3.12 / 4.91; short requests on a long one's prefix 0.57 / 1.42 / 3.72 against 0.48
  / 1.04 / 2.30 (30 requests each). Footprint by the second: median 26.9 GB against 27.2, highest 42.9 against
  42.0. 32,000 extends by reference in the run, each evaluated in pieces. So it is correct on this mix and
  moves nothing there beyond what two runs differ by (short requests' median was 0.40-0.42 s in three runs
  without it).
- **Why it stops there.** The two batched forwards around a join are oMLX's way of adding a row to a batch that
  runs MTP: they need the joined state, and they are where the admitting step and the one after it go (24-38 ms
  and 33-54 ms). Taking a row into the lanes without them (the running rows keep their own states and cycles,
  the new row starts beside them) would remove the reconcile, the extend and most of the pause the running
  requests see at a join; that is a change to how oMLX's batch generator admits a row, not a cache trick, and it
  was not tried. (Tried in E158: it works for joins below five requests.)
- **Parked.** `winapart.py` is in `experiments/`, the switch stays in `omlx_hook/sitecustomize.py` (off unless
  `INKLING_WIN_APART=1`), `tests/test_winapart.py` (CPU, 34 checks: every result against oMLX's own merge,
  extend, filter and extract for the same rows) runs with the suite; `tests/run_all.sh`: 69 passed, 0 failed, 5
  skipped or tools. `INKLING_WIN_APART_TRACE=N` logs the callers of the first N merges, extends and joins. Not
  in the launcher, not in production: 0.02 s at four or more running requests does not pay for a patch on three
  of oMLX's internals (the state class's merge, extend and extract, the scheduler's evaluation after a join,
  the batch reconcile).
- **The join module alone on oMLX as released** (for a report to oMLX; `PYTHONPATH=omlx_hook` with
  `INKLING_JOIN_FAST=gate,burst` and nothing else of the hook; twelve probes; with the module / the release):

  | Running requests | Same prompt again | Cached system prompt, new question | New prompt |
  |---|---|---|---|
  | 1 | 0.13 / 0.33 s | 0.18 / 0.33 s | 0.20 / 0.37 s |
  | 2 | 0.18 / 0.28 s | 0.22 / 0.31 s | 0.25 / 0.36 s |
  | 4 | 0.24 / 0.31 s | 0.28 / 0.37 s | 0.32 / 0.39 s |
  | 8 | 0.36 / 0.49 s | 0.40 / 0.54 s | 0.43 / 0.57 s |

  Single requests 138 / 117 / 111 / 111 tok/s against 138 / 117 / 108 / 110 (code, explain, ~11k context,
  prose); 2 / 3 / 4 / 8 / 16 at once 145 / 179 / 208 / 247 / 289 against 147 / 182 / 206 / 249 / 287; the
  running requests' longest pause at a join 347 ms at most against 617 (E159: maxima from this tool may be a
  background reply's restart, not a pause). So the gate and the chain's end are
  worth the same on the release as with the hook, and they do not depend on the rest of it. oMLX's main
  (ac1c1889, 14 Dec) has the same request path as rc1 and rc2 and no open issue or pull request on it
  (measured on main in E157).
- **Tools.** `INKLING_PROBE=6` times `reconcile`, `prepare_next`, `prompt_split`, `prompt_generate` and
  `extend_cache` inside the batch step (wrapped at the first step, so every patch is in place).

**E157: the join module's two parts on oMLX main. On main at d1fe085c (14 Dec, 123 commits after 0.8.6rc1) a
cached short request starts after 0.34 / 0.28 / 0.33 / 0.51 s beside 1 / 2 / 4 / 8 running requests, and after
0.14 / 0.19 / 0.24 / 0.35 s with `INKLING_JOIN_FAST=gate,burst` and nothing else of the hook: the same as on the
release (E156), in both run orders, with throughput, single requests and the running requests' pauses level and no
error.** (14 Dec, 11:40-12:35; main's Python source on the interpreter and compiled kernels of the 0.8.6rc1
install, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server, `research/upstream-prs/prcmp.sh` with
the test tree at d1fe085c, arms in the order main, module, module, main; no ffmpeg, load 1.6-2.9 from the runs
themselves.) Raw: `research/results/omlx-main-e157.txt`; data `~/src/inkling-research/omlx-main-2026-12-14/`.

- **Why.** E156 measured the module's two parts on the release. A report to oMLX, and any pull request after it,
  needs the figures on main, and main had moved 123 commits (the scheduler and the batch generator among the
  files changed).
- **What "main" is here.** The source tree on `PYTHONPATH` with the release's interpreter (MLX 0.32.5) and the
  release's compiled kernels. Between 0.8.6rc1 and d1fe085c the native sources changed only under
  `quant_matmul/csrc/ane/` and in its bindings (the Neural Engine path, which this model does not use), and the
  dependency pins did not change; the server started and ran without an error. It is not a build of main.
- **The module starts on main.** It checks at start that the three places it wraps (`EngineCore.add_request`
  handing `Scheduler.add_request` to the executor, the engine loop submitting `_step_burst`, the chat path
  handing `_process_chat_messages` to the executor) still read as on 0.8.6, and stays off otherwise. On this
  main all three do (`engine_core.py` differs from the release by one new keyword of `add_request`).
- **First token of a short request while N requests write long replies** (twelve probes of each kind per row,
  median, seconds; main / with the module, first pass then second):

  | Running requests | Same prompt again | Cached system prompt, new question | New prompt |
  |---|---|---|---|
  | 1 | 0.34, 0.31 / 0.14, 0.14 | 0.35, 0.38 / 0.18, 0.18 | 0.39, 0.32 / 0.21, 0.20 |
  | 2 | 0.28, 0.28 / 0.19, 0.19 | 0.31, 0.31 / 0.22, 0.21 | 0.36, 0.35 / 0.25, 0.26 |
  | 4 | 0.33, 0.33 / 0.24, 0.23 | 0.39, 0.37 / 0.27, 0.28 | 0.41, 0.40 / 0.31, 0.31 |
  | 8 | 0.51, 0.52 / 0.35, 0.36 | 0.58, 0.56 / 0.40, 0.40 | 0.61, 0.60 / 0.43, 0.44 |

- **Nothing else moves** (main first and second pass / with the module first and second pass): single requests
  132 / 119 / 112 / 113 and 138 / 116 / 111 / 113 tok/s against 140 / 117 / 110 / 114 and 137 / 119 / 110 / 116
  (code, explain, ~11k context, prose); 2 / 3 / 4 / 8 / 16 requests at once 149 / 186 / 216 / 264 / 307 and 141 /
  186 / 214 / 262 / 308 against 147 / 186 / 216 / 261 / 305 and 149 / 188 / 218 / 262 / 310 (mean of three
  rounds); the running requests' pause between deltas 114 / 78 / 69 / 116 ms either way, their longest pause
  while a request joins 172 / 134 / 169 / 253 ms against 173 / 129 / 167 / 252 (median, 1 / 2 / 4 / 8 running),
  the longest seen 654 and 1,053 ms against 488 and 519 (E159: such maxima may be a background reply's
  restart); server errors 0 in all four runs.
- **Main against the release, stock.** The same within what two runs differ by: first token 0.34 / 0.28 / 0.33 /
  0.51 s on main, 0.33 / 0.28 / 0.31 / 0.49 on 0.8.6rc1 (E156); single requests 132-138 tok/s on code against
  138; 16 requests at once 307 against 287.

**E158: a request that joins requests decoding in the lanes is taken as it is (`joindirect.py`,
`INKLING_JOIN_DIRECT`, default off). The two forwards of every row that oMLX runs around a join (E156) are not
needed while each request decodes from its own cache: the running rows keep their draft state and caches, the
new row is filed beside them and starts with one forward of its own. A cached short request's first token comes
after 0.11 / 0.15 / 0.18 s beside 1 / 2 / 3 running requests instead of 0.14 / 0.19 / 0.27 s, the running
requests' pause at a join is 10-45 ms shorter, and replies stay closer to what a request writes alone (48 of 54
identical against 16 of 54). A join that takes the batch to five or more requests goes the old way, so beside
four or more running requests nothing changes; under the soak's load, where nine joins in ten are of that kind,
first-token times read as without it (2,016 requests over three phases, none failed).** **Corrected in
E160: under one long request with short requests arriving all the time the switch failed decode steps, through a
defect in `preproj.py` that is fixed there; do not set it on a tree without that fix.** (14 Dec, 12:35-15:54; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a
side server, no ffmpeg, load 1.5-2.9 from the runs themselves.) Raw: `research/results/join-direct-e158.txt`;
data `~/src/inkling-research/joindirect-2026-12-14/`.

- **The idea** (E156's "why it stops there"). oMLX adds a row to a batch that runs MTP by bringing the batch
  back to its ordinary step (one forward of every running row, sampled the ordinary way), dropping the batch's
  draft state, joining the caches, and starting every row again at the next step with one more forward of all
  rows. With `INKLING_CONC=cycles` below `INKLING_CONC_BATCH` requests every row already decodes from its own
  cache with its own draft state, so the join needs none of it. And oMLX's own code has the other half:
  `_prepare_mtp_batch_state_for_next` starts a row that has no state on its own (one forward of that row, then
  its first draft) when the batch state already holds the other rows. Nothing reaches that branch in oMLX,
  because its `GenerationBatch.extend` always drops the state first.
- **What the module does** (wrappers on top of conc's, installed once oMLX's batch generator is patched):
  - `rows`: in `GenerationBatch.extend`, for a batch of two or more rows that all have a draft state and their
    own caches, oMLX's reconcile and its drop of the batch state are skipped, the batch's joined cache is let go
    (it is stale in the lanes and nothing reads it while every row has its own; conc rebuilds it from the rows
    whenever oMLX needs it), and the new row's cache is filed with the others. mlx-lm's extend then only appends
    the per-row fields. At the next step oMLX's per-row start runs for the new row alone.
  - `lanes`: at that step the new row has its first two tokens queued and no cycle to run; the lanes run the
    other rows (one cycle) and the new row sits the step out. Without it the step falls back to oMLX's
    row-by-row verify, as any step does whose rows differ.
  - `single`: one running request. oMLX hands a single request back to its ordinary step once another prompt
    is waiting (`_handoff_mtp_for_late_join`; read from the code, the step in between was not timed). Here it
    keeps decoding with its draft state, and at the join that state becomes a batch state of one row and its
    cache that row's own.
  - A request removed between a direct join and the next step (a cancel) leaves the other rows' state in place;
    oMLX alone would drop it there without a reconcile, since without this module a batch state never has a row
    missing. A drop that no reconcile precedes runs the reconcile first when a row is still to start.
  - Taken the ordinary way, counted by reason: a batch in oMLX's batched mode or about to enter it (five or more
    requests with `INKLING_CONC_BATCH=5`), a batch without a draft state (parked), rows not held per request, a
    donor that already decodes, grammar-constrained rows.
- **First token of a short request while N requests write long replies** (twelve probes of each kind per row,
  median, seconds; the hook as it is / with the switch, first pass then second, run in the order hook, switch,
  switch, hook):

  | Running requests | Same prompt again | Cached system prompt, new question | New prompt |
  |---|---|---|---|
  | 1 | 0.14, 0.14 / 0.11, 0.11 | 0.19, 0.19 / 0.16, 0.16 | 0.19, 0.19 / 0.16, 0.16 |
  | 2 | 0.19, 0.20 / 0.15, 0.14 | 0.25, 0.25 / 0.20, 0.20 | 0.26, 0.25 / 0.20, 0.20 |
  | 3 | 0.27, 0.27 / 0.18, 0.18 | 0.31, 0.32 / 0.24, 0.24 | 0.33, 0.33 / 0.24, 0.25 |
  | 4 | 0.27, 0.27 / 0.27, 0.28 | 0.29, 0.33 / 0.30, 0.30 | 0.30, 0.33 / 0.31, 0.32 |
  | 8 | 0.29, 0.29 / 0.29, 0.29 | 0.34, 0.35 / 0.35, 0.35 | 0.34, 0.35 / 0.36, 0.34 |

  Beside four running requests the join makes five, which is oMLX's batched mode: the ordinary join, as beside
  eight.
- **The running requests.** Their longest pause while a request joins (median, same prompt again): 165, 159 /
  145, 145 ms beside one running request, 117, 114 / 106, 103 beside two, 183, 180 / 136, 138 beside three; 99th
  percentile of all pauses between deltas 172, 170 / 150, 148 ms, 175, 174 / 135, 137 and 206, 208 / 181, 181.
  Beside four and eight: level (201-204 and 217-221 ms).
- **Do joined requests write what they write alone?** (`research/kvcore/join_same.py`, temperature 0: 54
  requests, half of them a forced count of sixty integers, half a short free answer; each first alone, then in
  groups of 2, 3 and 4 where each request arrives once the one before it is decoding.) Every count is exact in
  every run, alone and joined, with and without the switch. Replies equal to the reply the request gave alone:

  | Groups of | Hook as it is (two runs) | With the switch (two runs) |
  |---|---|---|
  | 2 | 2 and 2 of 12 | 10 and 10 of 12 |
  | 3 | 6 and 6 of 18 | 18 and 18 of 18 |
  | 4 | 8 and 7 of 24 | 20 and 20 of 24 |

  Without the switch a reply parts from the reply alone as early as character 13; with it the six that differ do
  so after character 348. The ordinary join pushes every running row through a batched forward and samples its
  next token the ordinary way, and starts the new row in a batched forward; both differ from the single-request
  forward in the last bits, and at a near tie that changes a token. With the switch neither happens. The two
  runs with the switch gave the same 54 replies; the two without agree on 51.
  With a text of its own before each task (`--context 20000`: 16-18k prompt tokens, so packed caches; 18
  requests, all joins direct): the nine counts exact either way, 11 of 18 replies equal to the reply alone with
  the switch against 3 of 18 without.
- **Step by step** (`INKLING_PROBE=6`, fully cached request, median ms; the hook as it is / with the switch):

  | Running requests | 1 | 2 | 3 |
  |---|---|---|---|
  | `add_request` to first text | 82 / 60 | 114 / 74 | 142 / 92 |
  | Admitting step | 53 / 28 | 79 / 32 | 102 / 40 |
  | ... the running rows' own decode | not timed | 18 / 18 | 27 / 26 |
  | ... reconcile (a forward of the running rows) | 0 / 0 | 25 / 0 | 33 / 0 |
  | ... the new row's last prompt token | 13 / 13 | 13 / 11 | 12 / 11 |
  | ... the caches extended | 26 / 0 | 21 / 0 | 24 / 0 |
  | Step that gives the first text | 29 / 44 | 34 / 42 | 42 / 51 |
  | ... start of all rows (one forward, then each row's draft) | 28 / - | 34 / - | 42 / - |
  | ... start of the new row alone | - / 23 | - / 23 | - / 24 |
  | ... the running rows' cycle in the lanes | - / 21 | - / 18 | - / 27 |

  The admitting step loses the reconcile and the extend. The step after it is longer than before, because the
  new row's start and the running rows' cycle run one after the other; running them at the same time (the
  start on the generation thread while the lanes work) would take about 20 ms more off the first token and was
  not tried: it splits the lanes' step in two.
- **Nothing else moves** (hook first and second pass / switch first and second pass): single requests 199 / 164
  / 167 / 180 and 211 / 177 / 166 / 177 tok/s against 203 / 173 / 170 / 171 and 203 / 174 / 169 / 179 (code,
  explain, ~11k context, prose); 2 / 3 / 4 / 8 / 16 requests started together 231 / 233 / 236 / 418 / 633 and
  225 / 236 / 235 / 423 / 615 against 225 / 231 / 236 / 427 / 630 and 226 / 227 / 234 / 422 / 623; server errors
  0 in all four runs. Lanes steps that fell back to oMLX's row-by-row verify: 163 in 7,000 without the switch,
  24 with it.
- **Under the soak's load** (`research/kvcore/soak.sh`, three phases, `BURSTS=20`, `SET=INKLING_JOIN_DIRECT=1`,
  against the soak of 13-14 Dec with the same switches without this one, E154): 2,016 requests over two restarts
  and a capped cache, none failed, no error in the logs, every turn took its previous prompt from the cache. Of
  about 1,600 joins 144 were direct (50, 59 and 35 by phase; 9 of them beside one running request); 713 found
  the batch in oMLX's batched mode and 731 took it there, since with four conversations, short requests and
  bursts the batch is at four or more most of the time. So the first token reads as without the switch (median
  / mean / 90th percentile; with / without):

  | | With the switch | Without (E154) |
  |---|---|---|
  | Requests | 2,016 | 2,000 |
  | Short requests | 0.39 / 0.82 / 1.81 s | 0.40 / 0.84 / 2.09 s |
  | The same prompt again | 0.66 / 1.03 / 2.15 s | 0.72 / 1.18 / 1.89 s |
  | Last message replaced | 0.89 / 1.09 / 1.74 s | 0.93 / 1.07 / 1.75 s |
  | Short request on a long one's prefix | 0.39 / 0.94 / 2.46 s | 0.53 / 1.07 / 2.38 s |
  | Conversations' turns | 2.08 / 3.09 / 5.51 s | 2.17 / 3.16 / 5.29 s |
  | Bursts of uncached prompts | 1.62 / 1.82 / 3.10 s | 1.66 / 1.99 / 3.77 s |

  One row is sooner in each phase: a short request on a long one's prefix, a median 0.40 / 0.37 / 0.43 s by
  phase against 0.50 / 0.54 / 0.60 (77 and 75 requests); why that kind and not the others was not looked into.
  Short requests' median by phase 0.39 / 0.37 / 0.42 s against 0.40 / 0.37 / 0.43. Planted codes 741 of 753
  against 735 of 744; every one not named ran into the reply limit and none is a wrong code: the usual burst
  prompt, nine turns of the longest conversation above 180k tokens that went on with the text (the streaks of
  E154), and two in phase 2 outside that pattern, a turn at 125k and one at 59k tokens that listed the parts and
  their notes until the limit. The earlier soaks had none below 157k tokens (none counted as missed: E160
  counts replies at the limit and asks these turns again); the repeat of phase 1 below named
  302 of 303 (the burst prompt). Replies to these questions that run to the limit come in every soak (13 of
  1,021 such turns under 157k tokens in the six earlier runs, 7 of 223 here, 1 of 95 in the repeat of phase 1)
  and so far always named the code on the way; two that did not, in one run, do not say whether the switch has a part in it, and the comparison
  with long texts above does not point at it.
- **Memory.** Phase 1 again with the footprint sampled every second (801 requests, none failed): median 27.3 GB,
  99th percentile 39.1, highest second 42.5, the process's own peak 43.1 GB, as the two runs of E155 without the
  switch (27.2 / 38.9 / 42.0 with a peak of 42.9, and 27.4 / 38.4 / 43.9 with 46.8). The three-phase soak's own
  peaks were 49.1 / 43.6 / 46.1 GB by phase (`soak.py` records the figure since E155; these are its first runs):
  one phase above the earlier range, the repeat of that phase inside it.
- **Where it lives.** `joindirect.py` at the top level (first in `experiments/`), switched on by the hook like
  the join module; it registers with conc and is installed once conc has patched oMLX's batch generator. Before
  it patches anything it checks that the batch generator has the eleven names it leans on and that
  `_prepare_mtp_batch_state_for_next` still starts a row beside rows that have a state; otherwise it stays off
  and conc logs "joindirect disabled". `tools/live_env.sh` carries the switch since 14 Dec, so side servers,
  soaks and the "ours" arms run with it (`UNSET=INKLING_JOIN_DIRECT` for a control); the example launcher has
  it as a commented line.
- **Tests.** `tests/test_joindirect.py` (CPU, no model: oMLX's own batch generator patches and conc's
  per-request caches over stand-in cache layers; 20 checks: a direct join keeps the state and the rows and joins
  nothing, a flush rebuilds the joined cache in the batch's order, one running request, a row removed before the
  next step in each of four ways, the five cases taken the ordinary way, and an oMLX without one of the names).
  `tests/run_all.sh` on the tree
  with the module: 70 passed, 0 failed, 5 skipped or tools.
- **What it leaves.** (1) Joins in oMLX's batched mode (five or more requests): there the rows share the joined
  cache, so the join itself stays, but the reconcile before it and the restart of every row after it could go
  the same way (the new row started alone before the join, the running rows left as they are); under a busy
  load that is where most joins are. (2) The 20 ms above. (3) It patches oMLX's `GenerationBatch.extend` path at
  four names (`_reconcile_mtp_batch_to_standard`, `_drop_mtp_batch_state`, `_drop_invalid_mtp_batch_state`,
  `_handoff_mtp_for_late_join`) and conc's lanes at one place; `tests/test_joindirect.py` runs against the
  installed oMLX and fails when one of them changes shape.
- **Tools.** `research/kvcore/join_same.py MODEL [--groups 2,3,4] [--rounds 6] [--context 0] [--out FILE] [--ref FILE]`;
  `INKLING_PROBE=6` also times the step that gives a request its first text (`row_start`, `start_forward`,
  `batch_cycle`); `INKLING_JOIN_DIRECT_LOG=N` logs the module's counters every N joins.

**E159: the join probe counted a background reply's restart as a pause, and what a join beside four, eight and
twelve running requests is made of. `join_ttft.py` keeps its background requests going by starting a new one
when a reply ends, and it kept one list of token times per thread: the gap from a reply's last token to its
successor's first, 0.45-0.84 s of queueing and prefill, was reported as the running request's longest pause.
With one list per reply the longest pause while a short request joins is 283 / 317 / 434 ms beside 4 / 8 / 12
running requests, and the medians of the earlier entries stand. Step by step, a join there spends 78 / 86 / 114 ms
on two forwards of every row, the ones the direct join of E158 does without below five requests.** (14 Dec,
21:32-21:38; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server, no ffmpeg, load
1.3-2.4 from the run itself.) Raw: `research/results/stream-fix-e160.txt` (section 1); data
`~/src/inkling-research/joinbatch-2026-12-14/probe1`.

- **The artifact.** The tool's background threads each write one long reply after another. A reply that ends on
  its own while a probe is in flight is followed by a new request of the same thread, which queues, prefills
  and takes a step before its first token; the thread's token times went into one list, so that gap counted as
  a pause of a running request. In the run above 1 / 3 / 5 of 40 probes beside 4 / 8 / 12 running requests saw
  such a restart, 446-836 ms each. The tool now keeps one list per reply, reports restarts apart
  (`restart_ms`), takes `--kinds repeat,cached,fresh` and writes one JSON line per probe with `--out FILE`.
- **With the tool as it is now** (the hook as in production, no direct join at these sizes; 20 probes of each
  kind per size; first token of a short request / the running requests' longest pause meanwhile, median and
  most):

  | Running requests | Same prompt again | Cached system prompt, new question | Longest pause |
  |---|---|---|---|
  | 4 | 0.27 s | 0.30 s | 198-229 ms, most 283 |
  | 8 | 0.30 s | 0.34 s | 217-263 ms, most 317 |
  | 12 | 0.39 s | 0.44 s | 289-337 ms, most 434 |

- **What this changes in earlier entries.** Medians are not touched: a restart falls into a few probes of a
  run. Maxima from the old tool may be a restart: E156's "347 ms at most against 617" and E157's "the longest
  seen 654 and 1,053 ms against 488 and 519" say nothing about the code compared there, and no conclusion was
  drawn from them.
- **A join at these sizes, step by step** (`INKLING_PROBE=6`, fully cached request, median ms; five and more
  requests decode in oMLX's batched mode, where a join goes oMLX's way):

  | Running requests | 4 | 8 | 12 |
  |---|---|---|---|
  | `add_request` to the first text | 196 | 216 | 287 |
  | The step that admits it | 142 | 134 | 174 |
  | of it: the running rows brought back to an ordinary step (one forward of all of them) | 39 | 28 | 35 |
  | of it: the caches joined | 54 | 57 | 82 |
  | of it: the running rows' own cycle | 35 | 32 | 38 |
  | of it: the new request's prefill and first step | 11-14 | 11-14 | 11-14 |
  | The step that gives the first text | 54 | 81 | 114 |
  | of it: one forward of all rows | 39 | 58 | 79 |
  | of it: every row started again (drafts) | 13 | 23 | 33 |

  The first forward and most of the last two lines are what E158 removes below five requests: the running rows
  could keep their state and the new row could start alone before its cache is joined. That would leave about
  126 / 130 / 161 ms, 70-125 ms less; the join of the caches itself stays, because the rows of a batch share
  one cache. Built and measured in E161.

**E160: the direct join of E158 failed decode steps under one long request with short requests arriving all
the time, and the cause was a cache of this repository's own that kept unevaluated arrays (`preproj.py`),
fixed. A replay of saved soak conversations, made to see whether the switch has a part in replies that run to
the reply limit, lost 38 of 147 long turns and 94 of 462 short requests to "There is no Stream(gpu, 4) in
current thread" with the switch and none without. MLX gives each thread its own GPU stream; `preproj.py` kept
two slices of the loop controller weights per layer that were built inside oMLX's compiled layer function by
whichever thread took the layer first and never evaluated there, and a compiled trace that a lane takes while
such a slice is lazy fails on that lane for good. With the slices evaluated where they are built the same
replay has no error (147 turns, 531 short requests, 579 direct joins). The replies at the limit are not the
switch's doing: 1 / 2 / 3 of the 147 turns alone / with the switch / without.** (14 Dec 21:38 to 15 Dec 03:24;
oMLX 0.8.6rc1 on MLX 0.32.5, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server, no ffmpeg, load
1.3-2.6 from the runs themselves.) Raw: `research/results/stream-fix-e160.txt`; data
`~/src/inkling-research/joinbatch-2026-12-14/` (`replay1`, `replay2`, `repro-dbg*`, `fix1`-`fix8`).

- **Why the replay.** E158's soak had two recall replies that listed their notes until the reply limit without
  naming the code. Counted over the soaks on this model: a recall reply reaches the 700-token limit at prompts
  of 30-150k tokens in 19 of 692 turns in nine soaks without the switch and in 7 of 144 in the two with it; it
  usually names the code on the way and so counted as recalled. (E158 said the earlier soaks had none below
  157k tokens; that holds for replies counted as missed, not for replies at the limit.)
  `research/kvcore/recall_replay.py` asks the recall turns of saved soak conversations again at temperature 0,
  alone or with N threads of short requests alongside, and reports per turn the reply's length, whether it
  reached the limit, whether it named the code and whether it is the reply the soak got.
- **The replies at the limit** (147 recall turns at 30-150k prompt tokens from eleven saved soaks; alone / three
  threads of short requests with the direct join, fixed / the same without it):

  | | Alone | Direct join | No direct join |
  |---|---|---|---|
  | Reply at the limit of 700 tokens | 1 | 2 | 3 |
  | Code not named | 0 | 0 | 0 |
  | The reply the soak got, word for word | 144 | 143 | 142 |
  | Short requests alongside (errors) | - | 531 (0) | 530 (0) |

  All at the limit are prompts of 80-150k tokens. Replies with and without the switch are equal in 143 of 147.
  So a long recall answer now and then runs on at these sizes whatever the server does beside it; the switch
  has no part in it.
- **The failure.** The first replay's arm with the switch (as E158 shipped it): 38 steps failed with "Error in
  batch generation step: There is no Stream(gpu, 4) in current thread", every request in such a step got an
  error: 38 of 147 recall turns and 94 of 462 short requests in 16 minutes. The same load without the switch
  and the turns alone: no error. E158's own runs never had one long request with short ones arriving all the
  time: its A/B, its soak (2,016 requests, none failed, which stands for that load) and its join probes all
  missed it. A 45-second form (`recall_replay.py --states ONE --hi 100000 --load 3`: one conversation's recall
  turns at 56-87k tokens) fails in about every second run.
- **The cause.** `research/kvcore/thread_streams.py` shows the MLX side without a model:
  1. a compiled function is traced per thread, so one thread's trace never runs on another's stream;
  2. a lazy array made on one thread cannot be evaluated on another; once evaluated, any thread can use it;
  3. a compiled function traced while it reads such a lazy array keeps the lazy node: on that thread and for
     that input shape it fails for good, also after the array itself has been evaluated elsewhere;
  4. `mx.eval` of an array that does not depend on the trace's inputs is allowed inside a trace.

  `preproj.attn_inputs` keeps, per layer, the query, the norm scale and two slices of the loop controller
  weights (`_pp_ai_fast`; 3 x 64 x 2 x 2304 and 3 x 64 x 4608), built on first use. First use is usually inside
  oMLX's compiled `_pre` (blocks of up to 16 tokens), on whichever thread takes the layer first: at a cold
  start the engine thread, on the 11-token tail of the first prefill, with no loop pass in that visit, so the
  slices stayed lazy on the engine thread's stream. A lane that then read them failed (fact 2: found by walking
  every array the failing forward could reach), and a lane that traced a block shape for the first time while
  they were lazy kept failing on that shape after they had been evaluated (fact 3: later failures had no stray
  array anywhere on the request, the layer, the model or any module, which is what made it look like a second
  cause). Every failure was the first loop pass of a 4-token block on a lane in the step after a direct join:
  the new row's first cycle, a shape the lanes do not otherwise run.
- **The fix.** The two slices are evaluated where they are built (`mx.eval` in `attn_inputs`, one time per
  layer). Same reproduction, old behavior and fix in turn, eight rounds: failed steps 3 / 0 / 5 / 0 / 3 / 0 / 3 / 0
  against 0 in all eight. The replay's arm again: 147 of 147 turns, 531 short requests, 579 direct joins, no
  error. Speed is not touched (one evaluation per layer and server start).
- **Is it only the direct join?** The cache is in the tree since E25 and in every published update. Without the
  direct join it was never seen: none in the replay's arm without the switch, none in any soak. The lanes'
  usual verify blocks go through `attnfuse`'s own layer call, which calls `attn_inputs` outside a compiled
  function, so the slices are evaluated with the first forward that reads them; a new row's first cycle after
  a direct join went through oMLX's compiled `_pre` instead (whether for the block's width or for its fresh
  window state was not looked into). It was a defect waiting for a caller all the same. The other caches the
  kernels fill on first use (`projfuse`, `moe`) evaluate what they keep, and those filled at install are
  evaluated there.
- **Test.** `tests/test_threadcache.py` (model, 20 s): an 11-token block on one thread, then on a second thread
  every array found in a layer's own attributes (608) and blocks of 4, 3, 2 and 1 tokens on a cache filled
  there, logits equal to the first thread's. `INKLING_PP_LAZY_DEBUG=1` gives the old behavior: 20 arrays in
  ten layers unusable from the second thread and the forward fails. `tests/run_all.sh`: 71 passed, 0 failed, 5
  skipped or tools.
- **What it means for E158.** The switch's figures stand; its "none failed" covered loads without this
  pattern. An update that has `joindirect.py` without this fix (update 13) should not run with
  `INKLING_JOIN_DIRECT` set; the switch is off by default and commented out in the example launcher.
- **Tools.** `research/kvcore/recall_replay.py MODEL --states DIR/state.json ... --out FILE.jsonl [--lo 30000]
  [--hi 150000] [--load N]`, `--report A.jsonl B.jsonl [C.jsonl]`; `research/kvcore/thread_streams.py` (no
  model; exits 1 when the installed MLX behaves otherwise).

**E161: the direct join of E158 for five and more requests (`joindirect.py`, words `batched` and `enter`, or
`INKLING_JOIN_DIRECT=all` for all five words; off unless named, `INKLING_JOIN_DIRECT=1` means what it meant).
A request that joins requests decoding in oMLX's batched step is started alone with one forward of its own,
its cache is joined to the batch's, and the running rows keep their draft state: oMLX's forward of every row
before the join and its restart of every row after it are not run. A cached short request's first token comes
after 0.25 / 0.29 / 0.36 s beside 4 / 8 / 12 running requests instead of 0.32 / 0.34 / 0.42 s, the running
requests' longest pause at a join is 170 / 183 / 220 ms instead of 244 / 260 / 337 ms, and in a burst of five
new requests beside 4 / 8 running ones the median request has its first token after 1.04 / 1.20 s instead of
1.32 / 1.56 s. Throughput is level. Replies stay closer to what a request writes alone (14 of 15 and 13 of 24
identical in groups of 5 and 8, against 5 of 15 and 5 of 24). Soak with all five words: 1,933 requests over
three phases, none failed, no error in the server logs. The first version made bursts 0.3-0.4 s slower; the
cause (one row entering oMLX's step with tokens still queued) is found and fixed here, and the figures above
are with the fix.** (15 Dec, 03:24-09:21; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a
side server, no ffmpeg, load 1.4-2.9 from the runs themselves, up to 4.7 in one burst run before the fix.)
Raw: `research/results/join-batched-e161.txt`; data `~/src/inkling-research/joinbatch-2026-12-14/`.

- **What oMLX does at such a join** (E156, measured again with probe 6 beside 4 / 8 / 12 running requests, fully
  cached joins): the admitting step is a batch cycle of the running rows (35 / 32 / 38 ms), a forward of every
  running row to bring the batch back to its ordinary step (39 / 28 / 35 ms), and the caches extended
  (54 / 57 / 82 ms); the next step starts every row again (a forward of all, 39 / 58 / 79 ms, and the first
  draft of each row, 13 / 23 / 33 ms). From `add_request` to the first text: 196 / 216 / 287 ms.
- **The direct join there.** `extend_batched` starts the new row alone with oMLX's own row start (one forward,
  27-29 ms: two tokens queued and the first block drafted), merges its cache into the batch's and lets oMLX's
  extend run with the reconcile and the drop of the draft state held back. The next step hands out the new
  row's two queued tokens without a cycle ("first tokens alone"); the running rows go on from the draft state
  they had. `enter` is the same for the join that takes four lane requests to five (the batch enters oMLX's
  batched step with its rows as they are). Admitting step 138 / 134 / 170 ms, with the first text in it.
- **One request at a time, both orders, 24 per cell** (`join_ttft.py`, with the fix; the run before the fix and
  the first A/B agree within 0.02 s):

  | Running requests | 4 | 8 | 12 |
  |---|---|---|---|
  | First token, cached prompt, no direct join | 0.32 s | 0.34 s | 0.42 s |
  | First token, cached prompt, all words | 0.25 s | 0.29 s | 0.36 s |
  | First token, same prompt again, no direct join | 0.28 s | 0.29 s | 0.38 s |
  | First token, same prompt again, all words | 0.23 s | 0.24 s | 0.32 s |
  | Running requests' longest pause, cached, no direct join | 244 ms | 260 ms | 337 ms |
  | Running requests' longest pause, cached, all words | 170 ms | 183 ms | 220 ms |
  | The whole short request, cached, no direct join | 0.84 s | 0.89 s | 1.11 s |
  | The whole short request, cached, all words | 0.79 s | 0.85 s | 1.06 s |

  Throughput in the first A/B (two rounds per arm): single requests 205 / 177 / 164 / 177 tok/s without and
  204 / 176 / 171 / 179 with (code, explain, ~11k context, prose); 4 / 8 / 16 requests started together 240 /
  427 / 624 tok/s without and 236 / 425 / 620 with.
- **Replies** (`join_same.py`, temperature 0, the same requests alone and in groups): counts exact in every
  group in both arms; replies equal to the request alone 14 of 15 (groups of 5) and 13 of 24 (groups of 8)
  with the words, 5 of 15 and 5 of 24 without. A running row that is not sent through an ordinary step and a
  restart at each join keeps its own draft sequence.
- **The burst regression.** The first soak with all words (no failure, no error) had bursts of uncached prompts
  at a median first token of 2.12 / 2.35 / 1.91 s per phase against 1.62 / 1.66 / 1.67 s in the soak without the
  switch run right after it. `research/kvcore/burst_ttft.py` (new: N essay requests running, then bursts of five
  uncached prompts of about 450 tokens started together) confirmed it, 20 bursts per cell over both orders:

  | Running requests | 0 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | Median first token of a burst, no direct join | 0.95 s | 1.24 s | 1.33 s | 1.56 s |
  | Median first token, all words, first version | 0.94 s | 1.24 s | 1.62 s | 1.95 s |
  | Last first token, no direct join | | | 1.38 s | 1.63 s |
  | Last first token, all words, first version | | | 1.72 s | 2.09 s |
  | The whole burst done, no direct join | | | 3.26 s | 4.00 s |
  | The whole burst done, all words, first version | | | 3.56 s | 4.45 s |

- **How a burst reaches the batch.** oMLX's scheduler prefills each waiting request by itself (110-130 ms for
  450 tokens) and inserts one per scheduler step; the others wait in the scheduler's queue, not in mlx-lm's
  batch generator (its queues are empty at every join). Without the direct join the first of five gets the
  usual join (a 247 ms step, then the restart of 9 rows); requests 2 to 5 are admitted in steps of 218-267 ms
  that prefill, extend the caches and decode one ordinary token per running row, with no draft cycle, and all
  13 rows are restarted one time at the end (111 ms). So oMLX's reconcile and restart are paid twice for a burst
  of five, not five times, and requests 2 to 5 get their first text together.
- **The cause.** With the direct join the steps of one burst beside 8 running requests were 290, 189, 511, 211
  and 320 ms: two cycles of about 300 ms where 55 is usual for 11-13 rows. Row states logged at each cycle: the
  slow ones (274, 306, 309 ms) are exactly those in which one row has its two first tokens still queued. The
  rule for two joins in two successive steps sent the second one through oMLX's step so that the running rows
  would not wait through two steps without a cycle; but oMLX's shared forward wants every row with an empty
  queue, a next token and a draft of one depth, and with one row otherwise it verifies every row on a cache of
  its own. Rows with drafts of different lengths (2 and 3) are not the trigger; the depth policy clips them.
- **A wrong turn.** A first rule left a join to oMLX whenever other prompts were waiting in the batch
  generator. It changed nothing for bursts (1.32 -> 1.61 s, 1.56 -> 1.96 s), because nothing waits there. Taken
  out again.
- **The fix.** When the step before only handed out first tokens and another new row has tokens queued, those
  are handed out first and oMLX's step runs in the same scheduler step, with every queue empty (counter "first
  tokens ahead of a cycle"). Bursts again, 20 per cell over both orders:

  | Running requests | 0 | 2 | 4 | 8 |
  |---|---|---|---|---|
  | First of the five, no direct join | 0.33 s | 0.55 s | 0.59 s | 0.66 s |
  | First of the five, all words | 0.35 s | 0.42 s | 0.55 s | 0.63 s |
  | Median first token, no direct join | 0.96 s | 1.23 s | 1.32 s | 1.56 s |
  | Median first token, all words | 0.95 s | 1.17 s | 1.04 s | 1.20 s |
  | Last first token, no direct join | 0.99 s | 1.28 s | 1.38 s | 1.63 s |
  | Last first token, all words | 0.99 s | 1.24 s | 1.33 s | 1.53 s |
  | The whole burst done, no direct join | 2.02 s | 2.75 s | 3.26 s | 4.04 s |
  | The whole burst done, all words | 2.01 s | 2.69 s | 3.15 s | 3.96 s |

  The running requests' rate over the whole level is the same in both arms (11 / 7 / 9 deltas per second
  beside 2 / 4 / 8). The median gains most because each request now gets its first tokens in the step that
  admits it, where oMLX gives requests 2 to 5 theirs together at the end.
- **Soak with the fix** (three phases, 53 minutes, `INKLING_JOIN_DIRECT=all`) against the soak without the
  switch from the same morning and the first version's:

  | | No direct join | All words, first version | All words, with the fix |
  |---|---|---|---|
  | Requests (failed) | 1,987 (0) | 1,888 (0) | 1,933 (0) |
  | Tokens out | 480,238 | 464,650 | 472,723 |
  | Errors in the server logs, failed steps | 0, 0 | 0, 0 | 0, 0 |
  | Bursts of uncached prompts, first token per phase | 1.62 / 1.66 / 1.67 s | 2.12 / 2.35 / 1.91 s | 1.52 / 1.45 / 1.44 s |
  | Short requests, first token | 0.39 s | 0.39 s | 0.34 s |
  | Turns of the long conversations, first token | 2.15 s | 2.37 s | 2.08 s |
  | Short requests, reply tok/s per request | 27.9 | 25.8 | 27.1 |
  | Turns, reply tok/s per request | 32.1 | 30.5 | 30.5 |
  | Planted codes recalled | 745 of 756 | 730 of 736 | 726 of 730 |
  | Footprint, most per phase | 39.7 / 32.5 / 34.1 GB | 36.3 / 37.4 / 36.4 GB | 40.3 / 34.1 / 41.3 GB |

  Every code not recalled is a reply that ran into the reply limit (E160). Counters of phase 1 with the fix:
  direct 74, batched 521, entering 96, first tokens alone 489, first tokens ahead of a cycle 127, rows added
  691. The soak's tokens out are 1.6% under the soak without the switch and per-request reply speed is 0-5%
  lower in two of three kinds; the A/B's throughput is level, and one soak pair does not resolve 2% (bursts
  across earlier soaks: 1.56-2.21 s per phase). Read as: no loss shown, none ruled out below a few percent.
- **The recall replay of E160 under six threads of short requests, all words** (first version; the fix does not
  touch what it tests): 147 of 147 turns, 1,141 short requests, no error, no stream error, no failed step; 143
  replies word for word as the soak's; at the limit 2, code not named 0.
- **Tests.** `tests/test_joindirect.py` 38 of 38 (no model): two joins in two successive steps give the second
  row's first tokens and then oMLX's step with no token queued, the step after it is oMLX's alone, and a second
  row that ends on its first token leaves before the step. `tests/run_all.sh` on the branch: 71 passed, 0
  failed, 5 skipped or tools.
- **Left.** The first cycle after any join costs 89-114 ms where 55 is usual (the new row's first verify block
  has another shape than the others'). Cycles of 157-185 ms were also seen while rows of a finished burst leave
  one after another, with no row queued; not looked into, and not compared with oMLX's own. Starting the new row
  while the batch cycle runs would take the 27-29 ms of its forward out of the admitting step.
- **What to set.** `INKLING_JOIN_DIRECT=1` is E158 as it was (joins up to four requests). `all` adds this
  entry. Both need the `preproj.py` fix of E160.
- **Tools.** `research/kvcore/burst_ttft.py MODEL [--background 0,2,4,8] [--size 5] [--bursts 10] [--tokens 450]
  [--reply 60] [--gap 2] [--out FILE]`.

**E162: a request that joins a decoding batch or leaves it makes MLX allocate every sliding-window buffer of the
batch afresh, up to three times, and oMLX empties the buffer pool around it; written once into a buffer with room
and with the pool kept (`joinsettle.py`, `INKLING_JOIN_SETTLE=1`, default off), a leaving row holds the others up
for 105 ms instead of 164, the cycle after it takes 36 ms instead of 73, a short request's first token comes
0.05-0.08 s sooner and a burst of five beside eight running requests is done 13% sooner.** (15 Dec, 13:19-16:15;
oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server with the author's switches,
`INKLING_JOIN_DIRECT=all` among them; no ffmpeg, load 1.1-2.6 from the runs themselves.) Raw:
`research/results/join-settle-e162.txt`; data `~/src/inkling-research/joinstep-2026-12-15`.

- **What was asked.** E161 left three things: the first cycle after a join costs about 100 ms where 55 is usual,
  cycles of 157-185 ms while the rows of a finished burst leave, and the new row's start (27-29 ms) could run while
  the batch decodes. A step trace (`INKLING_PROBE=7`: one line per scheduler step with the pieces inside it) shows
  where the time is. E161's reading of the first ("the new row's first verify block has another shape") was
  wrong: the rows' blocks are equal and the forward is one shared forward.
- **Steps around a change, no switch** (8 running requests, single joins and bursts of five; medians):

  | Step | Time | Of which |
  |---|---|---|
  | Decode cycle, nothing changing | 33 ms | forward and acceptance 32 |
  | A row finishes | 164 ms | the cycle 54, the batch's `filter` 91 |
  | The cycle after it | 73 ms | 60 ms of host time inside the forward call, where 14 is usual |
  | A request is admitted (single join) | 173 ms | the cycle 34, the new row's start 28, `_extend_cache` 57, prompt-cache restore, the new tokens' prefill and the last prompt token 55 (16 for the cheaper half) |
  | The first cycle after it | 88 ms | the forward, and the batch's drafts made anew (17 ms where adopting them takes 2) |

  A running request's longest pause at a join is the admitting step: its cycle's tokens go out when the step ends.
- **The cause: memory, not work.** Each of the 40 sliding layer visits keeps its keys and values as one array per
  batch, [rows, 8 heads, keys, 128], in a buffer with room to grow: 80 arrays, 1.2 GB for 13 requests of 570
  tokens (the window is 1,024 keys, so up to 2.2 GB of keys and 4.4 GB with the room at longer contexts). The
  full-attention layers are held row by row (`INKLING_KV_SPLIT=all`) and cost nothing here. When a row leaves, oMLX
  1. moves every row's ragged end back into line when the finished row is handed out (`extract` calls `realign`:
     a new buffer for all rows; rows are ragged after almost every cycle, each having accepted another number of
     drafts),
  2. gathers the rows that stay (`filter`: another new buffer, without room), and
  3. at the next decode step finds no room and cuts a third (`append`: the keys plus 1,024).

  A join does the same with a concatenation in place of the gather. None of these buffers has a size MLX's pool
  holds (the size changes with the row count and with every token of context), so each is fresh memory. MLX 0.32.5 alone, 80 arrays of that
  shape: the gather takes 2.5 ms when the pool has the size and 17 ms when not; writing them into buffers with
  room 6.4 ms against 48. The copy is cheap; the first touch of new memory is what costs.
- **And the pool is kept empty.** oMLX clears MLX's buffer pool after every layer of a join or a filter once the
  pool holds more than 4 GB (and waits for the GPU at each of the 112 layers: 0.47 ms each); the same flush runs
  through a prompt-cache restore; eight steps after every finished request ("fast enough to prevent TTFT spikes
  from pool bloat"); after each cache the prefill reserve grows, around the prefill and at the insert while a
  request is admitted; and every 1,024 generated tokens (its guard against the system's limit on pooled buffers:
  the sampler leaves a scalar per token). The cycle after a clear allocates its own temporaries afresh as well.
- **The switch, by word** (`INKLING_JOIN_SETTLE=1` is all four):
  - `room`: the window states are written once, straight into a buffer with room for the next 1,024 keys, its
    length rounded so that the size comes back (steps of 256 keys; a window that is just full stays in one
    size). The rows keep their ragged ends, as they do between two decode steps, and a finished row is cut out
    without moving the others. One allocation instead of three. The module follows oMLX's window buffer field
    by field, checks that code's text at start and leaves the word off where it differs.
  - `pool`: oMLX's flush waits until the pool holds 16 GB (`INKLING_JOIN_SETTLE_POOL_MB`), also during a
    prompt-cache restore, which runs before every join of a request with a cached prefix.
  - `once`: the layers are evaluated together at the end of the filter or extend (while it copies under 4 GB).
  - `clear`: the clears after a finished request and while a request is admitted wait while other requests are
    decoding, the pool is under that limit and MLX's memory is under half of oMLX's prefill target (the prefill
    reserve's only for up to 4,096 tokens). A clear made because memory is needed, the one every 1,024 generated
    tokens and the periodic one run as before.
- **The words apart** (same trace, medians, ms):

  | | `filter` | Cycle after a leave | `_extend_cache` | First cycle after a join |
  |---|---|---|---|---|
  | No switch (three runs) | 90-93 | 73-75 | 54-56 | 87-88 |
  | `room` | 83 | 40 | 66 | 56 |
  | `room,pool` | 54 | 36 | 65 | 57 |
  | `room,pool,once` | 46 | 35 | 51 | 57 |
  | All four (three runs) | 42-43 | 36 | 51-53 | 56 |

  The steady cycle is 32.5-32.8 ms in every arm. `filter` is 12-14 ms when the pool has the size (a third of the
  leaves) and 40-55 ms when not; `_extend_cache` is 6-9 ms with the size in the pool, which a join rarely finds:
  oMLX's clear every 1,024 generated tokens empties the pool every second or two under eight requests.
- **End to end, both orders** (two servers per arm; bursts of five uncached prompts of about 450 tokens, and one
  short request at a time; no switch → all four):

  | Running requests | 0 | 2 | 4 | 8 | 12 |
  |---|---|---|---|---|---|
  | Burst of five: median first token | 0.91-0.94 → 0.87-0.88 s | 1.16-1.17 → 1.05-1.06 | 1.04-1.05 → 0.92-0.94 | 1.19-1.20 → 1.07-1.08 | |
  | Burst of five: all done | 2.01-2.02 → 1.91-1.93 s | 2.71-2.73 → 2.41-2.42 | 3.12-3.15 → 2.80 | 3.84-3.91 → 3.36-3.39 | |
  | Short request, cached system prompt: first token | | | 0.25 → 0.19-0.20 s | 0.29-0.30 → 0.23 | 0.35-0.36 → 0.28 |
  | Short request, same prompt again: first token | | | 0.22 → 0.17 s | 0.25 → 0.19-0.21 | 0.32 → 0.25-0.27 |
  | Running requests' longest pause meanwhile (cached) | | | 171 → 137-140 ms | 181-183 → 154-158 | 213-220 → 193-226 |
  | Running requests' pauses, 99th percentile | | | 265-273 → 218-220 ms | 244-249 → 159-171 | 333-340 → 222-238 |

  The running requests' rate is the same or one delta per second higher. Counters of one arm: 244 filters and 256
  extends, 22,280 window states written with room and none the old way, 989 clears at a join and 413 after a
  finished request held back, 64 not, the pool cleared by the raised flush 26 times; 0 failed steps.
- **Soak** (three phases, 53 minutes, the load of E161's; `INKLING_JOIN_SETTLE=1` on top of
  `INKLING_JOIN_DIRECT=all`, against E161's soak of the same morning, which had the direct join alone):

  | | Direct join alone (E161) | With this switch |
  |---|---|---|
  | Requests (failed) | 1,933 (0) | 2,062 (0) |
  | Errors in the server logs, failed steps | 0, 0 | 0, 0 |
  | Bursts of uncached prompts, first token per phase | 1.52 / 1.45 / 1.44 s | 1.35 / 1.35 / 1.23 s |
  | Short requests, first token per phase | 0.33 / 0.34 / 0.36 s | 0.29 / 0.27 / 0.30 s |
  | Short requests, slowest first token per phase | 16.4 / 14.7 / 5.5 s | 5.1 / 4.8 / 4.3 s |
  | Short requests, reply tok/s per request | 27 / 26 / 27 | 28 / 30 / 28 |
  | Planted codes recalled | 726 of 730 | 779 of 784 |
  | Footprint, most per phase (a sample every 30 s) | 40.3 / 34.1 / 41.3 GB | 41.9 / 43.6 / 42.0 GB |
  | The process's own peak per phase | 45.1 / 46.4 / 46.2 GB | 51.9 / 53.2 / 53.8 GB |
  | The server alone between the loads: footprint, a fixed request | 17.0-18.2 GB, 210-221 tok/s | 17.0-18.3 GB, 210-220 tok/s |

  Every code not recalled is a reply that ran into the reply limit (E160). The two soaks are six hours apart
  and one pair: the direction agrees with the A/B, the sizes are the A/B's to quote. Counters of phase 1: 766
  filters and 734 extends, 65,320 window states written with room and none the old way, 2,185 clears at a join
  and 1,072 after a finished request held back, 126 not, the pool cleared by the raised flush 109 times.
- **Memory.** MLX's pool may hold up to 16 GB where oMLX keeps it under 4 (`INKLING_JOIN_SETTLE_POOL_MB`), and
  `once` holds the old and the new window buffers of a batch together for the length of one evaluation (up to
  twice 4 GB). In the soak the process's peak is 7 GB higher (52-54 GB against 45-46) and the
  server alone between the loads holds what it held (the pool is emptied when the batch empties).
- **Tests.** `tests/test_joinsettle.py` (no model, 1,304 checks): for 120 random batches with ragged ends and rows
  longer than the window, the rows after the module's filter, extend, merge and extract equal the rows after
  oMLX's own, right away and after further decode steps with ragged trims on both; the state written has room and
  the steps after it write into the same buffer; a ragged state that joins, a state without keys and mlx-lm's own
  class are left to oMLX; another text of oMLX's window buffer leaves `room` off. `tests/run_all.sh` with the switch set: 72
  passed, 0 failed, 5 skipped or tools.
- **Not built: the new row's start beside the batch's cycle.** The start is one forward of one row, 25 ms of the
  28: nearly as long as a whole batch cycle, because 48 layer visits take their time whatever the row count. On a
  second thread it would share the GPU with the batch's forward, so part of 28 ms out of a 170 ms step at best,
  for a thread handing MLX arrays to another (the kind of fault E160 was). Measured, not built.
  What would take the 28 ms out whole is the new row riding in the batch's own forward as a row whose drafts are
  placeholders with a one-token proposal (speculative sampling stays exact; the drafter's context for the row
  would have to be seeded from that forward): a change inside oMLX's row start and drafter, not tried.
- **Left.** A join's `_extend_cache` still allocates in most cases (51 ms beside 8 requests, 6-9 ms with the
  size in the pool): less room at a join (256 keys: about 30 ms, and a re-cut 100 cycles later if nothing changes
  until then) was not tried. What is left of the admitting step beside 8 requests: the cycle 34, the start 28,
  the extend 51, restore and prefill 16-56; the first cycle after it 56 (drafts made anew 17).
- **What to set.** `INKLING_JOIN_SETTLE=1`, with `INKLING_CONC` (the module registers with it). It does nothing
  for a single request. Single words can be named (`room,pool`).
- **Tools.** `INKLING_PROBE=7` with `INKLING_PROBE_OUT=FILE` (`INKLING_PROBE_SYNC=1`: settled parts;
  `INKLING_PROBE_PROFILE=PREFIX`: cProfile of filter and of the cycle after a change), read with
  `research/kvcore/step_trace.py FILE [MIN_ROWS] [KIND N]`; `research/kvcore/alloc_timing.py` (MLX alone);
  `INKLING_JOIN_SETTLE_DEBUG=1` (one line per join and leaving row with the pool before and after, and who clears
  the pool).

**E163: two things were left of a join: its cache extend (51 ms) and the slow cycles after it (56 ms where 33 is
usual). The extend allocates because oMLX has to empty the buffer pool every 1,024 generated tokens; with the retired
window buffers kept by the module and written again in place it takes 6.5 ms (`INKLING_JOIN_SETTLE=all`, word
`keep`, default off). The slow cycles were not the join: a batch that holds greedy and sampled requests together
takes neither of oMLX's batched branches and runs row by row, 49-56 ms a cycle for as long as it lasts; with one
branch for both kinds (`INKLING_NATIVE_MIXED=1`, default off) it takes 36. Together: a short request's first token
beside 8 / 12 others 0.18-0.19 / 0.20-0.21 s instead of 0.23-0.25 / 0.28, a burst of five beside eight done in 2.6 s
instead of 3.3-3.4, and the soak's replies 20% faster.** (15 Dec, 18:50-21:08; oMLX 0.8.6rc1,
`mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server with the author's switches, `INKLING_JOIN_DIRECT=all`
and `INKLING_JOIN_SETTLE=1` among them; no ffmpeg, load 1.6-3.1 from the runs themselves.) Raw:
`research/results/join-keep-mixed-e163.txt`; data `~/src/inkling-research/joinkeep-2026-12-15`.

- **What was asked.** E162 left a join's `_extend_cache` (51 ms beside 8 requests, 6-9 ms when the pool has the
  size) and the first cycle after a join (56 ms, read there as "drafts made anew").
- **The extend: why the pool is empty.** With E162's switch a join's extend is one write into a buffer with room,
  and a third of the joins find that size in MLX's pool (8 of 24: 6-11 ms; the rest 38-60). What empties the pool
  in between is oMLX's clear every 1,024 generated tokens, every second or two under eight requests (24 times in a
  trace of 24 joins). That clear cannot be held back: it is oMLX's guard against the system's limit on the number
  of pooled buffers (the sampler leaves a scalar buffer per token), and it takes the window buffers with it.
- **`keep`.** So the module holds the retired buffers itself. When a join or a leaving row has written the new
  window states, the old buffer's keys and values are kept by shape (per thread, up to 8 GB,
  `INKLING_JOIN_SETTLE_KEEP_MB`; the least recently used shape goes first), and the next join or leaving row that
  needs that shape writes into them in place: no allocation, no fill. A batch that changes between N and N + 1
  requests swaps two sets of buffers. MLX 0.32.5 writes a slice assignment in place when nothing else holds the
  array (0.3 ms and no new memory for a 28 MB array, against 1.1 ms and 28 MB for zeros and the same writes); when
  a wrapper, an evaluated slice or a pending copy of a slice holds it, MLX writes a copy and leaves the old
  contents whole; a second python name for the same object would see the new contents. So an array is kept only
  when nothing but the retiring buffer held it (reference count) and it is not the slot the cache has published;
  a kept buffer's keys to the left of the rows written are zeroed, as a fresh buffer's are. Kept buffers are
  dropped when their shape was neither asked for nor retired again within 30 s (`INKLING_JOIN_SETTLE_KEEP_S`: a
  batch whose contexts grew has other shapes), when the batch empties, when oMLX frees memory because it needs
  it, and while MLX's active and pooled memory is over half of oMLX's prefill target.
  `INKLING_JOIN_SETTLE=1` stays the four words of E162; `keep` comes with `all` or by name and needs `room`.
- **The cycles after a join: not the join.** The probes of E156-E162 are requests at temperature 0 beside running
  requests sampled at temperature 1.0. oMLX's batched step has one branch for a block of greedy requests and one
  for a block of sampled ones; a block of both falls to the row path: each request's acceptance read by the host on
  its own, no batched predraft, the drafts made after the last read with the GPU idle meanwhile. Same trace, the
  probe at temperature 0 and sampled like the others:

  | Cycles after a join, 9 requests | 1st | 2nd | 3rd | The leaving step's cycle |
  |---|---|---|---|---|
  | Probe at temperature 0 | 54.4 ms | 49.1 | 54.0 | 51.6 |
  | Probe sampled like the others | 36.3 ms | 36.2 | 35.7 | 37.4 |

  So one request at temperature 0 among eight sampled ones costs every one of them 49-56 ms a cycle instead of 36
  for as long as it is there, and the other way round. E162's "first cycle after a join 56 ms, drafts made anew"
  was this; the tables of E156-E162 hold as comparisons (both arms had it), and their times after a join include
  it.
- **`INKLING_NATIVE_MIXED=1`**, two parts. `nativepre.py` adds a third branch to oMLX's batched step (a rewrite of
  that function's text, refused when the text differs): each row's packet is built by its own rule (the greedy
  packet of oMLX's greedy branch; `_verify_stochastic` for a sampled row), all rows are read by the host at once,
  and the batched predraft is queued before the read with each row's committed count and last emitted token; a
  sampled row that has to be drawn again from the exact head discards the predraft, as in oMLX's sampled branch.
  `draftbatch.py` takes such a block in the batched draft tail: every row is drawn with the candidate kernels and
  a greedy row takes the argmax instead (it returns no proposal distribution). Without the second part the
  drafter's selection fell to oMLX's dense path and the cycles stayed at 40-46 ms. Rows with logits processors
  keep the row path, as in oMLX's own branches.
- **Steps by kind** (8 running requests sampled, 24 single joins of a probe at temperature 0; medians, ms):

  | | Join step | of it `_extend_cache` | Cycles after it | Leave step | Steady cycle |
  |---|---|---|---|---|---|
  | `INKLING_JOIN_SETTLE=1` (three runs) | 129-133 | 50.2-50.4 | 55-56 / 49-51 / 54 | 82-92 | 32.5-32.6 |
  | `=all` (`keep`) | 107 | 6.5 | 55 / 50 / 54 | 69 | 32.5 |
  | `=1` and `INKLING_NATIVE_MIXED=1` | 131 | 50.1 | 36.4 / 35.9 / 35.7 | 53 | 32.5 |
  | Both | 109 | 6.6 | 36.6 / 36.0 / 35.9 | 48 | 32.6 |

  With `keep` 18 of 24 extends take 5-7 ms. `filter` is two-peaked in every arm (5-14 ms when the pool or a kept
  buffer has the size, 33-53 when not) and its median moves between the peaks from run to run (14, 36 and 36 ms
  in three runs of the first row; 5.6 with both).
- **End to end, both orders** (two servers per arm; `INKLING_JOIN_SETTLE=1` → both switches):

  | Running requests | 0 | 2 | 4 | 8 | 12 |
  |---|---|---|---|---|---|
  | Burst of five: median first token | 0.90 → 0.90-0.91 s | 1.05-1.06 → 0.95-0.99 | 0.94 → 0.79-0.83 | 1.06 → 0.87 | |
  | Burst of five: all done | 1.90-1.91 → 1.93-1.94 s | 2.40-2.41 → 2.03-2.05 | 2.82 → 2.25-2.26 | 3.31-3.38 → 2.60 | |
  | Short request, cached system prompt: first token | | | 0.19-0.20 → 0.18 s | 0.23-0.25 → 0.18-0.19 | 0.28 → 0.20-0.21 |
  | Short request, same prompt again: first token | | | 0.17-0.19 → 0.15-0.16 s | 0.19-0.20 → 0.15 | 0.24-0.26 → 0.19 |
  | Running requests' longest pause meanwhile (cached) | | | 137-143 → 118-125 ms | 158-159 → 114-148 | 191-194 → 127-160 |
  | Running requests' pauses, 99th percentile | | | 216-226 → 217-221 ms | 163-174 → 149-152 | 251-258 → 175-210 |

  The bursts and probes are greedy requests beside sampled ones, so both switches act. With the probes sampled
  like the others only `keep` does: beside 8, first token 0.21 → 0.18-0.19 s (cached) and 0.18-0.19 → 0.15 (same
  prompt again), the running requests' longest pause 155-158 → 119-133 ms. Requests of one kind, all at once: 8
  requests 427-430 → 422-424 tok/s, 16 requests 642-647 → 648-650 (one round per server; within about 1% either
  way). Counters of one arm: 292 filters and 308 extends, 26,560 window states written with room, 11,532 of them
  into a kept buffer, 8,192 MB kept at most, kept buffers dropped 18 times; the batched draft tail took 6,000
  drafts with 0 fallbacks, where the arms without the switch show 4,000 with 1,392-1,398 fallbacks; 0 failed
  steps.
- **Soak** (three phases, 53 minutes, the load of E162's, which mixes requests at temperature 0 with sampled ones;
  both switches, against E162's soak of the same afternoon):

  | | `INKLING_JOIN_SETTLE=1` (E162) | Both switches |
  |---|---|---|
  | Requests (failed) | 2,062 (0) | 2,328 (0) |
  | Errors in the server logs, failed steps | 0, 0 | 0, 0 |
  | Bursts of uncached prompts, first token per phase | 1.35 / 1.35 / 1.23 s | 1.35 / 1.51 / 1.15 s |
  | Short requests, first token per phase | 0.29 / 0.27 / 0.30 s | 0.27 / 0.26 / 0.25 s |
  | Short requests, reply tok/s per request | 28 / 30 / 28 | 34 / 36 / 34 |
  | Long replies at 0-32k tokens, tok/s per request | 36 / 34 / 33 | 42 / 40 / 38 |
  | Planted codes recalled | 779 of 784 | 895 of 897 |
  | Footprint, most per phase (a sample every 30 s) | 41.9 / 43.6 / 42.0 GB | 54.1 / 48.5 / 52.8 GB |
  | The process's own peak per phase | 51.9 / 53.2 / 53.8 GB | 58.1 / 63.2 / 62.7 GB |
  | The server alone between the loads: footprint, a fixed request | 17.0-18.3 GB, 210-220 tok/s | 17.0-18.2 GB, 209-220 tok/s |

  Every code not recalled is a reply that ran into the reply limit (E160). The load is fixed in time, so the 13%
  more requests are the faster replies. In phase 1 three short requests waited 15-16 s for their first token: the
  first seconds of the soak, behind a 69k-token prompt that happened to arrive first (eight of the earlier soaks
  show the same, controls among them). The two soaks are five hours apart and one pair: the sizes are the A/B's
  to quote. Counters of phase 1: 831 filters and 769 extends, 70,360 window states written with room, 40,698 of
  them into a kept buffer, kept buffers dropped 4 times; the batched draft tail took 12,000 drafts with 0
  fallbacks, where E162's soak logged no count (under 2,000 per phase).
- **Memory.** The kept buffers reach their limit of 8 GB in both runs, on top of E162's pool of up to 16 GB: the
  process's peak in the soak is 6-10 GB higher than E162's (58-63 GB against 52-54) and the 30 s samples 5-12 GB
  higher; the server alone between the loads holds what it held (kept buffers go when the batch empties). A
  smaller `INKLING_JOIN_SETTLE_KEEP_MB` was not measured. The mixed branch holds nothing.
- **Tests.** `tests/test_joinsettle.py` (no model, 2,162 checks; 858 of them new): 12 runs of 14 alternating joins
  and leaving rows with decode steps between, against oMLX's own methods, the rows equal after each; a slot held
  outside keeps its contents; the limit and the order of dropping; the published slot is not kept; another thread
  gets nothing; expiry; the memory check. `tests/test_nativemixed.py` (no model, 320 checks): the rewrite applies
  to this oMLX's text and is refused for another; a greedy row's result is the row path's; a sampled row's is the
  one `_verify_stochastic` gives, draw for draw from the same seed; the counts and anchors handed to the
  predraft; a forced dense redraw discards it. `tests/test_draftmixed.py` (the model's drafter, 105 checks): in a
  batched predraft of both kinds, for 8, 9 and 13 rows and three mixes, a sampled row's drafts and proposal
  distribution are bit-identical to those in a batch of sampled requests and a greedy row's drafts to those in a
  batch of greedy ones. `tests/run_all.sh` with both switches set (`RUN_ALL_SET`, new): 74 passed, 0 failed, 5
  skipped or tools.
- **Left.** The admitting step beside 8 requests is 107-109 ms: the batch's cycle 32, the new row's start 28
  (E162: one forward of one row; not built), the extend 7, restore, the new tokens' prefill and the last prompt
  token the rest. A batch whose contexts grow asks for a new shape every 256 keys and finds no kept buffer then.
  The row path for a block of both kinds is oMLX's own and worth an issue there (nothing posted).
- **What to set.** `INKLING_JOIN_SETTLE=all` (or `room,pool,once,clear,keep`) and `INKLING_NATIVE_MIXED=1`, the
  second with `INKLING_NATIVE_PREDRAFT=1` and `INKLING_DRAFT_BATCH=1`. Neither does anything for a single request.
- **Tools.** `research/kvcore/join_ttft.py --probe-temp T --probe-tokens N` (the probe's sampler and length; the
  default is the old probe: temperature 0, 24 tokens); `tests/run_all.sh` takes `RUN_ALL_SET="A=1 B=2"` for
  switches that are not in production.

**E164: three follow-ups of E163. Eight uniform requests at once are not slower with the two switches (424 tok/s
without, 427-430 with either or both, eight rounds each: the 1% of E163 was one round's scatter). A lower limit for
the kept buffers gives less: 4 GB keeps most of the gain at single joins, a burst of five needs the 8. And the row
path for a block of greedy and sampled requests is in oMLX main as it is in the release: one odd request among nine
costs stock oMLX 10-12% of every request's rate, and this repository's hook 19-36% without
`INKLING_NATIVE_MIXED`.** (15 Dec 23:12 - 16 Dec 00:31; oMLX 0.8.6rc1, `mlx-community--Inkling-2-Mini-oQ4e-mtp`
alone on a side server, one fresh server per arm; no ffmpeg, load 1.3-2.8 from the runs themselves.) Raw:
`research/results/join-recheck-e164.txt`; data `~/src/inkling-research/recheck-2026-12-15`.

- **Uniform requests at once** (`tools/concurrency_bench.py`, four rounds per server, two servers per setting in
  both orders; median of the eight rounds and their range, tok/s):

  | | `INKLING_JOIN_SETTLE=1` | `=all` | `=1`, `INKLING_NATIVE_MIXED=1` | Both |
  |---|---|---|---|---|
  | 8 requests | 424.2 (418-445) | 427.0 (416-438) | 430.3 (416-440) | 427.6 (422-435) |
  | 16 requests | 648.0 (642-655) | 647.5 (641-654) | 651.5 (640-660) | 648.4 (634-661) |

  A round scatters by 2-3% around its median, so E163's one round per server (422-424 against 427-430) could not
  show a 1% difference. In this load no retired shape comes back (all requests start together and end one by one
  with grown contexts): the `keep` arms wrote nothing into a kept buffer and held their 8 GB for nothing, at no
  measurable cost.
- **The kept buffers' limit** (`INKLING_JOIN_SETTLE_KEEP_MB`; both switches on, two servers per limit in both
  orders; none = `INKLING_JOIN_SETTLE=1`):

  | Limit | none | 2 GB | 4 GB | 8 GB |
  |---|---|---|---|---|
  | Short request beside 8, same prompt again: first token | 0.18 s | 0.15-0.16 | 0.15 | 0.15 |
  | Short request beside 8, cached system prompt: first token | 0.21-0.22 s | 0.20-0.22 | 0.17-0.20 | 0.18-0.21 |
  | Short request beside 12, same prompt again: first token | 0.22-0.23 s | 0.20-0.21 | 0.18 | 0.18 |
  | Short request beside 12, cached system prompt: first token | 0.24-0.27 s | 0.24 | 0.21-0.23 | 0.20-0.21 |
  | Running requests' longest pause beside 8 (same prompt again) | 127-133 ms | 108 | 99-114 | 88-100 |
  | Running requests' longest pause beside 12 (same prompt again) | 159-162 ms | 136-137 | 112 | 105-134 |
  | Burst of five beside 4: all done | 2.41-2.43 s | 2.39-2.43 | 2.35-2.39 | 2.20-2.27 |
  | Burst of five beside 8: all done | 2.66-2.68 s | 2.60-2.65 | 2.60-2.64 | 2.55-2.62 |
  | Window states written into a kept buffer, of about 16,900 | 0 | 3,153-3,476 | 5,800-5,905 | 7,322-8,114 |

  The gain grows with the limit and every limit is used up. 8 GB stays the default; more than 8 was not tried.
- **Mixed blocks on oMLX main** (`research/kvcore/mixed_temp.py`, new: nine requests start together and write
  400 tokens each, the rate is taken over the stretch in which all nine decode; two rounds per server, two servers
  per arm in both orders; tok/s of the nine together). Main is at 21d750ab, 134 commits after 0.8.6rc1, its
  Python source on the release's interpreter and compiled kernels (as in E157); its `_advance_group` has the same
  three branches as the release's.

  | | 9 sampled | 8 sampled, 1 at temperature 0 | 9 at temperature 0 | 8 at temperature 0, 1 sampled |
  |---|---|---|---|---|
  | oMLX main, stock | 258-268 | 230-235 | 286-290 | 256-264 |
  | oMLX 0.8.6rc1, stock | 244-250 | 234-238 | 285-292 | 257-264 |
  | This repository, `INKLING_NATIVE_MIXED=0` | 508-528 | 323-341 | 531-536 | 426-448 |
  | This repository, `INKLING_NATIVE_MIXED=1` | 515-522 | 523-529 | 527-536 | 508-543 |

  On stock oMLX one request of the other kind costs each of the nine 10-12% on main (4-5% and 10% on the release,
  whose block of sampled requests is slower to begin with). With this repository's batched path the same block
  loses 36% and 19%, because what it falls off is what that path speeds up; with the switch a mixed block runs
  like a uniform one. 0 errors in every server log. The fix belongs in oMLX's `_advance_group` (one branch that
  builds each row's packet by its own rule, as `nativepre._mixed_verify` does): an issue or a pull request there
  is the owner's to open; nothing is posted.

**E165: a request's first block is drafted from its prompt, without the one-token forward oMLX starts every
request with (`INKLING_START_DIRECT=1`, `startdirect.py`, default off). A short request's first token beside one
to three running requests comes after 0.07-0.13 s instead of 0.11-0.26, beside twelve after 0.15 s instead of
0.16-0.20; the new row's start in the step that admits it takes 2.6 ms instead of 28.5. A first soak with the
switch missed 20 planted codes where the soak before missed 2, all but one in the longest conversation above 165k
tokens. The same questions asked again, the log probabilities and a second soak did not show the switch, but three
more soaks with it missed 10, 10 and 15 codes on long prompts and three controls without it 5, 2 and 15: over all
soaks 14% of the long recall turns missed with the switch and 8.5% without. Not settled; the switch stays off.**
(16 Dec 00:31 - 15:56; oMLX 0.8.6rc1,
`mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server, one fresh server per arm; no ffmpeg, load 1.0-3.0
from the runs themselves.) Raw: `research/results/start-direct-e165.txt`; data
`~/src/inkling-research/startdirect-2026-12-16`.

- **What oMLX's start is for.** `_post_init_mtp` starts a request's speculative decoding: the token sampled from
  the last prompt position (`main`) is run through the model alone, the next token is sampled from that forward,
  both are queued, and the first block is drafted behind the second. The forward exists for the MTP head, which
  drafts from the hidden state of the newest token. The block drafter this model runs with does not need it: it
  drafts from the hidden states of the positions before its anchor, and the prompt's positions are already queued
  as its context, from the prefill and from the step that samples `main` (the model hands that step's captures to
  the drafter as it does for every decode step). E162 and E164 left that forward as the largest piece of the
  admitting step after the batch's own cycle: 28 ms beside eight requests, which every running request waits
  through.
- **The switch.** `startdirect.py` wraps `_post_init_mtp` (registered with `conc.POST_PATCH`, so it is installed
  once oMLX's batch generator is patched) and leaves the state a cycle that emitted one token leaves: `main`
  queued and not in the cache, `next_main = main`, the block drafted with `main` as the anchor
  (`drafter.draft([(gen_batch, state, None, main, None)])`). The request's first verify cycle is then
  `[main, d1, .., dk]` like every later one, and everything oMLX does with a request state (the queue handed out
  before a cycle, the hand back to the ordinary step, the lanes' and the batched steps, the direct join of E158)
  takes it as it is. Left to oMLX's start, counted by reason in the log ("start direct: direct N, stock: ..."):
  a forward already made for the row (oMLX's shared start of a whole batch), no block drafter, a depth
  controller, logits processors, a cluster, a first token on a commit boundary (the boundary's snapshot needs it
  in the cache), and a prompt that left the drafter no context or one that does not end at the prompt's last
  position. The install is refused (the log says why) on an oMLX whose `_post_init_mtp` lacks one of two lines of
  text the start leans on, or whose drafter lacks the fields it reads.
- **Where the time goes** (`INKLING_PROBE=7` with `research/kvcore/step_trace.py`, one server each; the step
  that admits a short request beside eight running ones, medians):

  | | Off | On |
  |---|---|---|
  | The new row's start | 28.5 ms | 2.6 ms |
  | Forwards in the admitting step | 2 | 1 |
  | The admitting step | 108.1 ms | 90.8 ms |
  | The rows' merge in it | 0.7 ms | 7.8 ms |
  | The three cycles after it | 36.7 / 35.9 / 35.8 ms | the same |

  The step loses 17 ms, not 26: the merge now evaluates what the forward used to (the new row's cache arrives
  lazy).
- **A/B** (`research/upstream-prs/prcmp.sh`, arms off, on, on, off; `join_ttft.py` with 12 probes of each kind per
  level, `burst_ttft.py` with 10 bursts of five; the two servers of a setting side by side):

  | Short request's first token, same prompt again / cached system prompt | Off | On |
  |---|---|---|
  | Alone | 0.07 / 0.10 s (both) | 0.06 / 0.09 (both) |
  | Beside 1 | 0.11 / 0.14 (both) | 0.07 / 0.10 (both) |
  | Beside 2 | 0.14 / 0.17, 0.13 / 0.17 | 0.09 / 0.12 (both) |
  | Beside 3 | 0.26 / 0.22, 0.19 / 0.21 | 0.13 / 0.16 (both) |
  | Beside 4 | 0.15 / 0.18, 0.16 / 0.19 | 0.15 / 0.16, 0.14 / 0.18 |
  | Beside 8 | 0.15 / 0.18, 0.14 / 0.19 | 0.12 / 0.16, 0.13 / 0.17 |
  | Beside 12 | 0.20 / 0.21, 0.16 / 0.21 | 0.15 / 0.18 (both) |
  | Beside 2, probes sampled | 0.15 / 0.18, 0.14 / 0.17 | 0.10 / 0.13 (both) |
  | Beside 8, probes sampled | 0.15 / 0.19, 0.15 / 0.18 | 0.13 / 0.17, 0.14 / 0.16 |

  | | Off | On |
  |---|---|---|
  | Running request's longest pause at a join beside 1 (same prompt again) | 141, 141 ms | 77, 109 |
  | ... beside 4 | 133, 117 ms | 88, 106 |
  | ... beside 8 | 100, 87 ms | 74, 100 |
  | ... beside 12 | 132, 114 ms | 102, 84 |
  | Running requests' p99 pause beside 8 / 12 | 154, 125 / 220, 198 ms | 138, 142 / 176, 200 |
  | Burst of five alone: all done | 1.89, 1.93 s | 1.88, 1.89 |
  | Burst of five beside 2 | 2.03, 2.03 s | 1.91, 1.94 |
  | Burst of five beside 4 | 2.23, 2.24 s | 2.10, 2.09 |
  | Burst of five beside 8 | 2.60, 2.57 s | 2.55, 2.49 |
  | 8 uniform requests at once (two rounds each) | 427-428, 425-437 tok/s | 435-448, 428-434 |
  | 16 uniform requests at once | 651-652, 647-652 tok/s | 641-652, 646-657 |
  | Single requests: code / prose / explain / ~11k context | 202, 202 / 175, 181 / 177, 181 / 169, 162 tok/s | 212, 206 / 178, 180 / 179, 180 / 164, 167 |
  | Tokens per cycle, drafts accepted | 2.377, 73.4-73.5% | 2.371-2.374, 73.8-73.9% |

  The gain is 0.04-0.06 s beside one to three requests and 0.01-0.03 s from four on, where the start is one
  forward of one row inside the batched step; beside four it is inside the scatter. Beside one to three it is more
  than the forward alone, and what else goes with it there was not traced. A request alone starts 0.01 s sooner.
  Throughput and single requests are level. 0 failed steps and no traceback in any server log; of 800 starts per
  server with the switch 681 and 679 were direct, the others whole batches that oMLX starts with one shared
  forward (the concurrency bench, the bursts).
- **Replies.** `join_same.py` (requests at temperature 0 that count, alone and in groups of 2 to 9): every count
  exact in all four servers (72 alone and 72 in groups each). Replies in a group equal to the reply alone: 86 and
  88 of 144 off, 79 and 80 on. A reply alone is not the same text with the switch as without (the replies alone
  are 642-1,675 characters off and 626-1,679 on): the cycles fall one token differently, which moves the rounding
  as a batch-mate does.
- **Tests.** `tests/test_startdirect.py` (new, 83 checks: the state against oMLX's start and against a cycle that
  emitted one token, each reason for oMLX's start, the install's refusals). `tests/run_all.sh` with the switch
  set: 75 passed, 0 failed, 5 skipped or tools.
- **Soak 1** (`research/kvcore/soak.sh`, 02:31-03:25, three servers in a row): 2,294 requests, 0 failed, 0 failed
  steps, 0 server errors; short replies 34 / 34 / 34 tok/s, short requests' first token 0.22 / 0.23 / 0.22 s
  (E163's soak 0.27 / 0.26 / 0.25, soak 2 below 0.27 / 0.24 / 0.23: inside the scatter between soaks); the
  server's peak 62.6 / 58.6 / 58.4 GB; direct starts 795 of 800, 590 of 600 and 583 of 600. **Planted codes 854
  of 874: 20 missed, 19 of them in conversation B above 165k tokens** (17 turns and 2 probes, in all four of its
  generations) and one the usual burst prompt. E163's soak missed 2 of 897.
- **Was it the switch?** The soaks before this one missed 0, 0, 1, 0, 10, 5 and 9 codes in conversation B
  (E154-E163; the 10 in a control soak): at 150k tokens and more the model often lists the parts in its reasoning
  until the reply limit of 700 tokens, and once a history holds such replies the next ones follow (E160). So a
  streak alone says little, and the switch changes the first cycle of every reply. Four checks:
  - *The same history, asked again* (`research/kvcore/recall_lp.py`, new: a saved soak conversation as it stands,
    every part's code asked at temperature 0, alone and beside two running requests). E163's conversation B at
    208k tokens, 18 parts, servers off, on, on, off: the code named in 18 of 18 replies in every run. The two
    servers of a setting write the same replies; off against on 13 of 18 replies alone and 14 of 18 beside two are
    the same text. One reply with the switch ran to the limit (code named).
  - *Log probabilities* (`recall_lp.py --logprobs 5`, conversations B at 208k tokens and D at 14k, a second
    question after each reply: its prompt is restored from the cache the first reply left, up to the last 1-30
    tokens, so its first token shows that state). That token's five likeliest tokens have the same log
    probabilities off and on, to four decimals, in all 63 second questions whose prompt was the same (the 64th
    followed the one reply that ran to the limit); a batch-mate alone moves them by 0.3-1.0. Later tokens differ
    off against on as they do between a request alone and the same request beside two others with the switch off:
    the written token's log probability by under 0.06-0.09 in 99% of tokens, the likeliest tokens' by a median
    0.06, under 1.0-1.4 in 99% and 2.9-6.7 at most (off, alone against beside two, conversation D: 0.07, 0.06,
    1.4, 4.5). Replies part where the two likeliest tokens are 0.0-0.2 apart. Two servers of one setting agree to
    the last digit.
  - *Soak 2* (03:56-04:49): 2,301 requests, 0 failed, 0 failed steps, 0 server errors; **codes 875 of 877**
    (one turn of B at 251k tokens, one burst prompt); short replies 33 / 34 / 35 tok/s; peak 61.5 / 64.1 / 61.1
    GB; direct starts 784, 589 and 588 of 800, 600 and 600.

    | Code asked on a prompt of 150k tokens or more | Asked | Reply at the limit | Code not named |
    |---|---|---|---|
    | E163's soak, switch off | 72 | 32 | 1 |
    | Soak 1, switch on | 74 | 25 | 19 |
    | Soak 2, switch on | 85 | 20 | 1 |

  - *Saved recall turns asked again under load* (`research/kvcore/recall_replay.py`, E160's tool: each turn on
    the history its soak had, three threads of short requests alongside; servers off, on, on, off).

    | | Off | Off, second server | On | On, second server |
    |---|---|---|---|---|
    | 40 turns of 140-260k tokens, six soaks: code not named | 7 | 7 | 7 | 7 |
    | ... reply at the limit | 12 | 13 | 16 | 15 |
    | ... the reply the soak got, word for word | 30 | 29 | 27 | 28 |
    | 214 turns of 30-150k tokens, thirteen soaks: code not named | 0 | 0 | 0 | 0 |
    | ... reply at the limit | 3 | 3 | 1 | 3 |
    | ... the reply the soak got, word for word | 211 | 211 | 213 | 211 |

    Six of the seven missed turns are the same in every run: one control soak's conversation B, whose history
    has the streak. The others flip both ways: one turn is missed only with the switch (and its 700-token reply is
    the one its soak got, without the switch), one only without. Three or four more replies at the limit with the
    switch among the 40 long turns, none more among the 214, and fewer in the soaks; between the two servers of
    one setting a turn goes from 101 tokens to 700. 0 failed steps, 0 errors in the short requests.

  The stored state is the same, the paired replays miss the same number of codes, and a second soak is clean.
  Soak 1's 20 read as the known streak of a 150k-260k-token conversation, which two soaks cannot tell from a
  small effect on how often a streak starts.
- **Six more soaks** (16 Dec 10:34-15:56, on the owner's word to soak it again; three with the switch, then three
  controls with `INKLING_START_DIRECT=0` on the same tree). Every soak: 2,261-2,300 requests, 0 failed, 0 failed
  steps, 0 server errors, the process's peak 57-64 GB in both settings. Short requests' first token, median of each
  of the nine phases: 0.20-0.26 s with the switch (mean 0.23), 0.25-0.30 without (mean 0.27). Planted codes: 844
  of 855, 867 of 878 and 827 of 843 with the switch, 837 of 843, 873 of 876 and 851 of 867 without. Codes asked on
  a prompt of 150k tokens or more (turns and edited-turn probes; a conversation's round is one pass from its
  restart to 260k tokens), over every saved soak of this model:

  | | Soaks | Missed per soak | Missed of asked | Reply at the limit | Rounds with 3 or more missed |
  |---|---|---|---|---|---|
  | Switch off, 14-15 Dec (E154-E163) | 11 | 3, 10, 0, 9, 0, 5, 9, 1, 3, 3, 1 | 44 of 534 | 169 | 8 of 60 |
  | Switch off, 16 Dec, controls | 3 | 5, 2, 15 | 22 of 243 | 66 | 3 of 22 |
  | Switch on, 16 Dec | 5 | 19, 1, 10, 10, 15 | 55 of 404 | 131 | 11 of 38 |

  With the switch 13.6% of the long recall turns missed and 29% of the rounds had a streak; without it 8.5% and
  13% (66 of 777, 11 of 82). Replies at the limit are as common in both (32% and 30%). The misses come in streaks,
  so the turns are not independent samples: by soak the difference is p = 0.03 against all fourteen soaks without
  the switch (a permutation test; eleven of them on older trees and other days) and p = 0.5 against the day's
  three controls, one of which missed 15; by round p = 0.07 and 0.22 (Fisher). No mechanism is known: the switch
  changes no stored state (the log probabilities above) and the paired replays miss the same turns. Not shown to
  be the switch and not cleared: it stays off. What would settle it is the paired replay at scale: the 150k+
  recall turns of all nineteen saved soaks asked again on their own histories, off and on (about 1,180 turns, some
  nine hours for one server of each setting, twice that with a second pair for the flips between two servers of
  one setting), counting the turns that miss in one setting only.
- **Left.** The start of a whole batch (`_initial_batch_forward`, one shared forward, already one per batch), the
  admission work before the start (restore, prefill, the last prompt token) and the batch's own cycle in the
  admitting step. Not in production, and not recommended for it while the soaks' recall count is open.

**E166: where a joining request's time to its first visible text goes, with the switches production runs. Beside
eight requests it is 140-155 ms: 12-29 before the scheduler has the request, 85 in the step that admits it, and 37
for one more decode cycle, because the reply's first two tokens are a header the client never sees. This model's
chat template ends the prompt at the user's message and the model writes `<|message_model|><|content_thinking|>`
itself: the first with log probability 0.0 in 121 of 121 varied prompts, both at the head of all 121 replies and
of 400 of 400 replies of a mixed load. Nothing is lost on the way out (hand-over, read and HTTP write take under 2 ms). No switch changed:
a profile, with three candidates.** (16 Dec 17:38 - 18:36; oMLX 0.8.6rc1,
`mlx-community--Inkling-2-Mini-oQ4e-mtp` alone on a side server, one fresh server per run; no ffmpeg, load 1.7-2.9
from the runs themselves.) Raw: `research/results/join-path-e166.txt`; data
`~/src/inkling-research/admit-2026-12-16`.

- **How.** `join_ttft.py` (16 probes of each kind per level, at temperature 0, beside requests that sample) with
  the join probe (`INKLING_PROBE=6`), which now also follows a request's first text out of the scheduler: the
  engine loop's hand-over to the request's stream, the stream's read, the chunk leaving oMLX's generator, its
  HTTP write, and the first outputs' text. `research/kvcore/join_path.py` (new) matches the client's probes with
  the server's lines by time. Servers run `tools/live_env.sh` as it is (`INKLING_JOIN_DIRECT=all`,
  `INKLING_JOIN_SETTLE=all`, `INKLING_NATIVE_MIXED=1`, `INKLING_JOIN_FAST=1`; `INKLING_START_DIRECT` off).
- **The path of a short request** (the same prompt again: one token to prefill; medians in ms):

  | | Alone | Beside 2 | Beside 8 |
  |---|---|---|---|
  | Client: first visible text | 68 | 139 | 140 (145-163 in four other runs) |
  | Before `add_request` (HTTP, the prompt rendered, the wait for the running step) | 6 | 11 | 12 (13-29 in the others) |
  | `add_request` to the reply's header handed out | 49 | 73 | 85 |
  | Header handed out to the client's first visible text | 13 | 53 | 38 |
  | ... of which the next scheduler step | 11.8 | 51.8 | 36.7 |

  The steps of that middle stretch:

  | | Alone | Beside 2 (lanes) | Beside 8 (batched) |
  |---|---|---|---|
  | Step that admits the request | 34: restore 9, last prompt token 23 | about 30: restore 2, last prompt token 8, the batch's cycle 18 | 85: restore 2-3, last prompt token 12, cache extend 2, the batch's cycle 32, the row's start 28 |
  | Next step | 18: the row's start 12 | 42: the row's start 23, the batch's cycle 18 | 0.2: the header handed out |
  | Reply tokens out so far | `<\|message_model\|>` after the first step, `<\|content_thinking\|>` after the second | both after the second | both after the second |
  | Step that makes the first visible token | 11.8 | 51.8 | 36.7 |

  With a cached system prompt and a new question (12 tokens to prefill) oMLX's prefill adds 30-33 ms beside two
  and eight and 50 alone, and the last prompt token's forward then takes 6-10; with a prompt that shares nothing
  (34 tokens) the prefill is 42 and 56. Client: 102 / 170 / 173 ms and 97 / 181 / 181 ms.
- **The way out is not where time goes.** The output is handed to the request's stream 0.1-0.2 ms after its step
  ends and read 0.0-0.1 ms later. The client's first delta still comes 13 / 53 / 38 ms after the step the probe
  had called the request's first text, which looked like a chunk held back for a whole step. It is not: that
  step's outputs are two tokens with the texts `''` and `'<think>'`, and the API shows neither. The first visible
  token (`The`) is in the next step's output and its chunk is written within 2 ms of that step's end. The
  interpreter's thread switch interval at 200 us instead of 5 ms changes none of it (38.3-39.6 ms beside eight):
  the event loop is not waiting for the model thread.
- **The header.** The template (`chat_template.jinja`) renders a model turn as messages that each begin with
  `<|message_model|>` and a content marker, and has no branch for `add_generation_prompt`: the prompt ends with
  the user's `<|end_message|>` and the model generates its own header. `research/kvcore/first_tokens.py` (new;
  121 prompts: twelve questions at four thinking efforts with and without a system prompt, in a second turn, with
  a tool declared, after a tool result; temperature 0, log probabilities): the first token is `<|message_model|>`
  with log probability 0.0 in all 121 (the next candidate at -21 to -25 in the six cases printed) and the second
  is `<|content_thinking|>` in all 121 (log probability 0.0 and `<|content_text|>` at -18 to -25 in those six),
  thinking effort "none" included. Under a mixed load
  (single requests, 8 at once, joins beside 2 and 8 with sampled probes, bursts of five, counting requests in
  groups) all 400 replies begin with the same three tokens, `<|message_model|><|content_thinking|>The`. So every
  reply spends two forwards on tokens that could not have come out otherwise: the last prompt token's forward
  yields `<|message_model|>`, the row's start yields `<|content_thinking|>`, and the first visible token needs a
  third forward, the row's first decode cycle together with the batch.
- **What the earlier entries called first text.** The join probe's "first text" (E156, E158, E161-E165: 110 ms
  beside two in E156, the 0.2 ms step of E158) is the scheduler's, and `<think>` counts there. The first-token
  times of `join_ttft.py` and `burst_ttft.py` were always the client's first visible delta, so the A/B figures of
  those entries stand; the probe's lines were one decode step short of them.
- **`joinfast.py` ends its hold one step early.** Its word `cycle` has the lanes run one decode cycle per step
  while a request "has shown no text yet", and its test for text is a non-blank string: `<think>` passes. Beside
  two requests the step that makes the first visible token is 51.8 ms, which fits two cycles of three rows (one
  is 18-26 ms; the step's cycles were not counted). oMLX's own test for a request's first text (`_BLANK_TEXT` in `engine_core.py`) takes tags for blank.
  Not changed here: the module runs in production.
- **Candidates**, none built:
  1. *A generation prompt.* `<|message_model|>` appended to the rendered prompt is what the template's
     `add_generation_prompt` would be for, and the format allows nothing else there. The last prompt token's
     forward would then yield `<|content_thinking|>` and the row's start the first visible token, which the step
     that hands out the header already hands out: the client's first visible text one decode step sooner, by the
     table 12 ms alone, about 50 beside two and 37 beside eight, for every request and with nothing computed
     differently after the header. Appending `<|content_thinking|>` as well takes one more forward out (the row's
     start or the last prompt token's, 12-28 ms), but that token is this model's habit and not the format's (a
     turn may open with `<|content_text|>` or a tool call), a fine-tune may differ, and oMLX would have to be
     told that the reply begins inside thinking. To check before either: oMLX renders the template in several
     places (thinking detection, its own generation-prompt and cache-reuse logic, partial replies), stored
     prompt caches end where the old prompts ended, and a reply's token count drops by the appended tokens.
  2. *`joinfast.py`'s hold until visible text*: one cycle instead of two in the step that makes the first
     visible token beside one to four requests, about 25 ms there. With candidate 1 the header and the first
     visible token come out together and the hold ends where it should.
  3. *The prefill of a short suffix*: 30-33 ms for 12 tokens (50 alone) where a forward of one token and one
     row takes 6-12. Not looked into.

  The row's start (28 ms beside eight) is E165's switch, parked. The batch's own cycle in the admitting step
  (32 ms) is the running requests' work.
- **Checks.** 0 failed steps and no traceback in any of the ten server logs; the one ERROR line each ends with is
  oMLX's "Emergency reclaim failed" at shutdown. The probe's additions are diagnostics inside `INKLING_PROBE=6`
  (`omlx_hook/cycle_probe.py`): they wrap oMLX's output collector, its stream generator's step and uvicorn's
  send, and are not for a production server.

## Next candidates

State on 5 Dec 2026 (after E88). Production check (prefill included): 1 request ~200 tok/s, 6 ~320, 8 ~400, 16
~580, 32 ~735. Batched from 5 requests (E88). Single requests run the MTP cycle on lanes (verify ~11 ms of a cycle, E1-E61); from 8 requests oMLX's
batched MTP runs with this repo's batched path (E62-E85).

Where a batched step's time goes at 32 requests (synced phases, `INKLING_PREDRAFT_PROF=1`, E85): forward 55-60 ms,
drafting ~11.7 (host graph ~5), acceptance ~2.3, rollback and row cycles ~2.2, adopt ~0.9. At 8 requests: forward
~36, drafting ~4.7, the rest ~3. Inside the forward the experts (~27 ms at 32 requests) read near their floor (E64,
E70); attention ~10 ms (E80, E81) and the projections ~6 (E77, E79) are the next largest.

Open (after E87; each well under 2%):
- **Host time at 5-12 requests**: bounded at ~2-4% (E91: the forward is GPU-bound with 14-24 ms of host slack; the
  exposed part is the ~1.5 ms per-request window after acceptance, E90).
- **Single-request decode** (~185-200 tok/s, E92): GPU-bound, each piece near its limit; the lever left is a better
  drafter (tokens per cycle 2.1), a training project. E109, E110: the instruments for that exist (live acceptance to ±0.4%
  in 35 minutes per drafter; the offline cycle walk, which matches it, in 6). The live path loses nothing against the
  offline model (E110), so the whole gain has to come from training. E111: a run with the loss weighted to count
  cycles gave +0.5%; the drafter is at its capacity on this data (no gap between training and held-out text). Closed
  unless the drafter itself changes.
- **A request joining a running batch** (E156): the step that admits it is a batched forward of the running
  rows, the caches extended with the new row and, one step on, a batched forward of all rows; 110 ms from
  `add_request` to the first text beside two running requests, 190 ms beside four. Holding the window states
  apart gets 0.02 s of it (`winapart.py`, parked). Taking a row into the lanes without reconciling the batch
  (E158, `joindirect.py`, `INKLING_JOIN_DIRECT`, default off) gets 0.03-0.09 s beside one to three
  running requests and leaves the replies closer to a single request's. The same for a join in oMLX's
  batched mode, five or more requests, where most joins of a busy server are (E161, words `batched` and
  `enter`, or `INKLING_JOIN_DIRECT=all`, default off): 0.05-0.07 s beside 4 to 12 running requests, and a burst
  of five new requests reaches its median first token 0.3 s sooner. What E161 left turned out to be memory
  (E162): a join or a leaving row has every sliding-window buffer of the batch allocated afresh up to three
  times while oMLX keeps the buffer pool empty; `INKLING_JOIN_SETTLE=1` (`joinsettle.py`, default off) writes
  them once and keeps the pool: 0.05-0.08 s sooner again for a short request, a burst of five done 13% sooner
  beside eight requests. The join's cache extend that still allocated (51 ms beside 8 requests) takes 6.5 ms
  with the retired buffers kept and written in place (E163, `INKLING_JOIN_SETTLE=all`, default off), and the
  slow cycles after a join were a batch of greedy and sampled requests on oMLX's row path (49-56 ms a cycle
  instead of 36; `INKLING_NATIVE_MIXED=1`, default off). The new row's start was one forward of one row
  (28 ms); its first block drafted from the prompt instead takes 2.6 ms and brings the first token 0.04-0.06 s
  sooner beside one to three requests, 0.01-0.03 s from four on (E165, `INKLING_START_DIRECT=1`, default off;
  parked on 16 Dec with the soaks' long-prompt recall count open, the paired replay not run).
  The whole path traced (E166): beside eight a short request's first visible text takes 140-155 ms, 12-29 before
  the scheduler has it, 85 in the admitting step (the batch's cycle 32, the row's start 28, the last prompt token
  12, restore 2-3) and 37 for one more decode cycle, because the reply's first two tokens are a header the
  template leaves to the model (`<|message_model|><|content_thinking|>`, certain in 121 of 121 prompts).
  Left, none built: a generation prompt (the first visible text one decode step sooner: 12 ms alone, about 50
  beside two, 37 beside eight), `joinfast.py`'s hold ending at visible text instead of at `<think>` (about 25 ms
  beside one to four), the prefill of a short suffix (30-33 ms for 12 tokens).
Closed (measured, no gain or no headroom): a second candidate in the verify block for single requests (E138: at most +2% with a perfect gate), compiling or trimming the batched forward's graph build (E91: GPU-bound,
host has slack), the draft's remaining GPU work (E89: count trim and a shorter block, noise), a real third draft in batched steps (E87: -2% at 32 requests),
deferred ring writes (E87, noise), sliding-attention chunk and stager knobs (E82), a concurrency cap above
32 (E86: ~690 tok/s plateau), two half-batches overlapped (E67), batched depth 3 as a switch (E67, E86), oMLX's
skinny qmm for the projections (E77), the drafter shortlist for batched drafts (per-request history slots; the
batched head is 0.7 ms since E84).

## Tools

Added for the batched path (E77-E86):
- `research/batched/proj_bw.py`, `proj_alt.py` (E77): projection and controller matmul bandwidth in oMLX's batched
  forward, and alternatives; `research/batched/attn_bw.py` (E80), `attn_knobs.py` (E82): attention bandwidth and
  chunk / stager sweeps; `research/batched/accept_bench.py` (E82), `draft_cost.py` (E83): acceptance and one
  batched predraft timed alone; `research/batched/server_arms.sh`: interleaved side-server arms on production
  settings.
- `INKLING_PREDRAFT_PROF=1` (bpredraft.py, diagnostic): GPU-synced phases of a batched step (forward, acceptance,
  drafting, row cycles, rollback, adopt) with host graph time split out; `INKLING_CONC_BATCH_PROF=1` (conc.py):
  whole step vs forward.
- Unit tests: `test_rowsplit.py`, `test_projfuse.py`, `test_projwide.py`, `test_rowmm.py` (float64 reference),
  `test_draftbatch.py`, `test_draftvec.py` (oMLX's and draftvec's drafters side by side), `test_draftattn.py`,
  `test_acceptb.py`; `test_bpredraft.py` installs draftvec when `INKLING_DRAFT_VEC` is set;
  `TEST_SWITCH=NAME=VALUE test_expsplit_logits.py`: teacher-forced logits of a batched-path switch against the
  same requests alone.

Added in wave beta (E24-E29):
- `native/` + `tools/build_native.sh [name]`: native MLX extensions (nanobind + metallib, built
  against the production venv's MLX in a separate venv; `native/README.md` has the recipe, the
  three things that must match and how to write one). `test_vfa.py`: E28's kernel, both
  implementations, bit for bit.
- `tools/ab_adjust.py` (cycle-shape-adjusted A/B analysis), `tools/check_prefix_gate.py`
  (exactness of gates reading earlier draws), `tools/gate_fit.py` `lpq` / `lin` families,
  `chaincost.py` `cold`, `alt`, `CHAIN_CTX`, `oproj`, `vfull`, `CHAIN_ALT=nomask`.

Added in rounds 12-14 (E11-E22):
- `tools/live_env.sh`: the production environment for benches and side servers (keep in step with
  `examples/omlx-inkling.sh`). `tools/inmodel_ab.sh` (`ROWS=2|3|4`, interleaved in-model A/B),
  `tools/chain_live.sh ROWS TARGETS` (chaincost under the live environment), `tools/ab_host.sh`
  (side-server chat A/B, every arm = production + overrides) and `tools/ab_analyze.py OUT [base]`
  (tok/s, tokens per cycle, ms per cycle per arm and prompt, and the gate's depth mix).
- `chaincost.py`: `cold:f` next to `dup:f` (the extra run reads another layer's weights; `dup`
  re-reads warm ones and prices compute only). Targets for the live stack: `projA2`, `fpA2`
  (kernel factories), `k1g`, `k1n`, `k2e`, `k2f`, `ks`, `sdpad` (oMLX `sdpa_decode`), `pr`, `p1`,
  `attnres`, `lmdown`, `lmup`, `fpB`, `projB`, `lmhead`.
- Cost probes that keep values (do a part twice, fold the copy into a dummy):
  `INKLING_MOE_K1_PROBE` (bits: 1 decode, 2 activation loads, 4 multiply-adds, 8 path only,
  16 scale lookup, 32 SwiGLU tail, 64 weight load, 128 simd_sum), `INKLING_MOE_K2E_PROBE` (1 decode,
  2 activation loads, 4 scale, 8 weight load, 16 multiply-adds), `INKLING_ATTNRES_PROBE=1` (the
  sum / conv work of E22). Experiments that change values are invalid for timing: routing changes.
- `routehack.py` (`INKLING_ROUTEHACK=same|pair2|distinct`, as a kernel name after moe): fixes the
  number of distinct experts per block; timing only, the output is wrong.
- `scratch/mac_rate.py`, `scratch/mac_rate2.py`: multiply-add throughput by register type and
  arithmetic (microbenchmark; its ranking of arithmetic types did not carry into the block).
- `test_k1n.py`: K1N, K1G (nvfp4 and affine layers) and K2F + KS against K1 / K2E, bit for bit.
- `depthgate.py` (`INKLING_GATE=full`, `INKLING_GATE_HMAX`, `_H3MAX`, `_VISIT`, `_FORCE=1|2|3`),
  `test_depthgate.py [--time]`, `test_depthgate_unit.py`, `tools/check_variable_depth.py`,
  `tools/gate_sim.py`, `tools/gate_fit.py CAP --costs JSON --check a,b` (default costs: E21's, also
  `data/gate-costs-e21.json`).
- `replaycap.py` + `tools/capture_depth3.sh CAPDIR` (`SFX=1`, `SHORTLIST=`, `CTX=1`, `MASS=1`,
  `PROMPT_FILE=`), `tools/replay_drive.py`, `tools/replay_table.py`, `tools/sfx_price.py`,
  `tools/short_price.py`, `tools/make_shortlist.py`, `tools/vocab_prompts.json`.
- `draftshort.py` + `test_draftshort.py`; lists `data/draft-shortlist-{16384,32768,49152}.npy`.
- `research/`: the wave-alpha reports, what became of each idea (`research/wave-alpha/OUTCOMES.md`),
  A/B tables (`research/results/`), the on-disk data manifest (`research/DATA.md`) and the brief
  for the next research wave (`research/wave-beta/BRIEF.md`).

- `decode_bench.py [--async-eval] [--kernels ...] [--rows N [--plain] [--text]]`: standalone ms/step,
  or an N-row verify block through oMLX's verify wrapper (`--text`: consecutive real-text tokens,
  needed for anything whose cost depends on expert routing).
- `moe_fused.py` (`INKLING_KERNELS=...,moe,moe_fused`, not live): dedup expert pair and the round-2
  experiments; `INKLING_MOE_IMPL=name@k=v+...` swaps the multi-row expert function for A/Bs.
  `test_moe_fused.py [spec ...]` (unit, real weights) and `test_moe_fused.py model` (verify logits KL).
- `chaincost.py [--kernels ...] [--targets ...]`: in-chain cost of each piece of a 3-row verify
  block (duplicate-with-dependency minus dependency-only), all variants in one process. Live-stack
  targets: attnres, projA, epi2, sdpa, output, pr, p1, k1, k2c, lmdown, lmup, fpA, fpB.
- `chain.py`: dispatch count and longest dependent chain of a verify block (DOT export).
- `test_k2c.py [ctx] [blocks]`: K2C / K2E against K2 + stock short conv (unit and verify logits, bit for bit).
- `loopfuse.py` (not enabled, `INKLING_LOOPFUSE=1`, `INKLING_LOOPFUSE_SIDES=ad,pd`; `INKLING_LOOPMIX_INPLACE=1`) and
  `test_loopfuse.py`; `mixa.py` (not enabled, `INKLING_MIXA=1`).
- `draftw.py` (`INKLING_DSPARK_WEIGHTS="<substring>=<mtp.safetensors>"`, live): another DSpark drafter checkpoint.
- `copyk.py` (`INKLING_COPY_K=7`, live): copy-aware draft depth; logs copy cycles by length.
- `INKLING_WIDE_ROWS` (default 16, 4 = old limits): row cap of the fast paths. `test_env.py` takes `TEST_ROWS`.
- `test_toggle.py module.ATTR [ctx] [blocks]`: a runtime switch on vs off in real verify blocks (bit-identity or KL).
- `test_env.py "ENV=a" "ENV=b" [ctx] [blocks]`: verify logits under two environments (compile-time switches).
- `prefetch.py` (not enabled; `INKLING_PREFETCH_AT=k1|k2`, `_NTG`, `_WHAT=a|ao`): next-visit weight touch
  through `moe.K1_HOOK` / `K2_HOOK`.
- `attnfuse.py` (live) and `test_attnfuse.py [ctx] [blocks]` (bit-exact vs the live path); `gqattn.py`
  (not enabled, `INKLING_ATTNFUSE_ATTN=gqa`, knobs `INKLING_GQA_KPS` / `_NSG` / `_MERGE`).
- `fullproj.py` (full-attention input stage) and `test_fullproj.py`; `vattn2.py` and
  `test_vattn2.py [unit|model]` (not enabled).
- `postmix.py` (live) and `test_postmix.py` (per call on real visits + verify logits KL).
  Knobs: `INKLING_POSTMIX_MODE=split`, `INKLING_POSTMIX_TG`, `INKLING_POSTMIX_G`,
  `INKLING_ATTNRES_TG`, `INKLING_LOOPMIX_DTG` / `INKLING_LOOPMIX_SPLIT`.
- `ablate.py --rows 3 --remove X`: component costs of a verify block through oMLX's wrapper.
- `draftq.py` (`INKLING_DRAFT=head4,fold8,layers4`): lighter DSpark drafter weights.
- `draft_bench.py [--draft OPTS] [--stub sample,markov,head] [--temp 0 --dump F]`: the drafter's
  predraft alone at the server's MTP shape (build, synced, GPU).
- `test_draftfuse.py`: sparse draft sampling q is exact, and end to end through oMLX's acceptance.
- `test_vattn.py [sdpa] [model]`: verify attention against oMLX's per-row path (unit) and inside
  the real verify forward (per call, plus logits KL).
- `test_accept.py`: acceptance kernels against a float64 top-p reference (synthetic and real
  rows) and end to end through oMLX's settle path.
- `test_overlap.py`: overlap is bit-identical (verify blocks with captures, decode steps).
- `omlx_hook/cycle_probe.py` `INKLING_PROBE=4` + `INKLING_PROBE_EVENTS=dir`: raw host event log
  (CLOCK_UPTIME_RAW + thread CPU time) for joining with a Metal trace. `tools/trace_prod.sh` (traced
  side server, production env), `tools/gpu_gaps.py` (gaps vs commits, host phase per gap),
  `tools/gpu_idle.py` (idle by gap size), `tools/ab_host.sh` + `tools/ab_sum.py` (untraced A/B with
  probe3 sync-to-sync and tokens per cycle). E10.
- `omlx_hook/cycle_probe.py` `INKLING_PROBE=3` (side servers only): sync-free cycle timeline
  (including rollback time), `INKLING_PROBE_DELAY_US` slack test. `INKLING_PROBE_GC=1`: Python GC
  pause counts and durations per generation.
- Experiment knobs: `INKLING_OVERLAP_EARLY=1,2` (extra early submits in overlap),
  `INKLING_SWITCH_US` (GIL switch interval, set in sitecustomize). Neither is a win.
- `omlx_hook/cycle_probe.py` (side servers only): `INKLING_PROBE=1` GPU-synchronized split of
  the MTP cycle (verify forward, graph build, drafter `predraft`); `INKLING_PROBE=2` light split
  (build / GPU wait / post-sync host) and `INKLING_PROBE_PROFILE=file` cProfile of the
  post-sync window. fastpath logs its fast/fallback counts.
- `ablate.py --remove X [--kernels ...]`: subtractive profiling.
- `check_logits.py --kernels X`: teacher-forced fidelity against stock. `check_greedy.py`.
- `count_ops.py --kernels X`: primitive inventory of one decode step.
- `moe_bench.py [--chain] --impl ...`: expert kernels on recorded real verify routing; distinct
  experts per visit; marginal us/visit; `glue` and `qmvN` references. `test_moe_w.py`: row-exactness
  and accuracy of the experimental layouts in `moe_wide.py`.
- `trace_gpu.py`: summarize an exported xctrace `metal-gpu-intervals` table.
- Per-kernel correctness on real weights: `test_loopmix.py`, `test_moe.py`, `test_preproj.py`,
  `test_attn.py`, `test_postproj.py`, `test_route.py`, `test_attnres.py`, `test_fastpath.py`
  (`FPK=persist`), `test_persist.py`, `test_full.py`.
- `skeleton_bench.py`, `skeleton_persistent.py`: model-free chain-length / persistent-kernel models.
- Profiling knobs: `FP_DUP=k1,...` (fastpath: run a kernel twice to get its in-chain cost),
  `PS_STOP=n`, `PS_NTG`, `PS_CORE_KB`, `PS_FULL=0` (persist).

## K2E threadgroup composition at fixed MTP depth 2

Starting from `101adab`, tested 384 threads for three rows and eight expert slots.
Each row uses four SIMD groups. Group k computes slot k and then slot k+4. Both
variants use eight output channels per threadgroup, two interleaved dots, and the
same slot-order weighted sum. `test_k2c.py 3000 40` passed on real weights for
one through four rows and found zero differing logits across 120 verify rows with rollback.

Full live kernel stack, `MLX_MAX_OPS_PER_BUFFER=200`, 200 real-text three-row
blocks per run through the oMLX verify wrapper. Each value is the median
synchronized time for one run, in ms/block.

| K2E threads | Pair 1 (768 first) | Pair 2 (384 first) | Pair 3 (768 first) |
|---|---:|---:|---:|
| 768 | 12.49 | 12.46 | 12.49 |
| 384 | 12.54 | 12.52 | 12.53 |

The smaller group cost 0.05 ms/block on average (+0.4%). Stopped before chat A/B
and kept the production geometry.
