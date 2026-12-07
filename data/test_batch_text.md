# Inkling 2 Mini custom kernels: notes

Goal: close the gap between oMLX's Inkling 2 Mini decode on the M5 Ultra and EXO's claimed
210 tok/s. Model: `mlx-community/Inkling-2-Mini-oQ4e-mtp` on oMLX 0.8.3, MLX 0.32.4.

**Production configuration is MTP fixed depth 2** (each decode step verifies a 3-row block).
Changes are judged there; wins that only show with MTP off are parked.

## Status

| Real chat (`bench/chat_bench.py`) | Stock | Live kernels |
|---|---|---|
| MTP fixed depth 2 | 81.7 tok/s | **~180** (code ~200, prose ~178, 11k context ~158) |
| MTP off | 62.7 | 87.6 (before overlap) |

Live: `MLX_MAX_OPS_PER_BUFFER=1000` + `MLX_MAX_MB_PER_BUFFER=4000` (E10) + `INKLING_ATTNFUSE_ATTN=omlx` + `INKLING_VATTN_ATTN=omlx` (E11) + `INKLING_MOE_FAST=1` + `INKLING_MOE_DD_FAST=1` (E12) + `INKLING_GATE=full` (E13) + `INKLING_DRAFT_SHORTLIST=data/draft-shortlist-32768.npy` (E16) + `INKLING_PREPROJ_A2=1` + `INKLING_MOE_K1N=1` (E18) + `INKLING_MOE_K1G=2` (E19) + `INKLING_FULLPROJ_A2=3` (E20) + `INKLING_POSTMIX_OPROJ=1` + `INKLING_POSTMIX_PR_BF16=1` + `INKLING_MOE_K2E_HALF=4` + `INKLING_HOST_DIET=1` + `INKLING_LAYER0_FUSE=1` + `INKLING_HEAD2=4096` (E25) + `INKLING_GATE_SCORE=lpq INKLING_GATE_HMAX=2.78 INKLING_GATE_H3MAX=2.23` (E26) + `INKLING_KERNELS=loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap` +
`INKLING_DRAFT=fuse,head4,fold8,layers4,accept` (set in `examples/omlx-inkling.sh`), Mini pinned,
`just omlx-tune-mini` (fixed depth 2).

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

## Next candidates

- The cycle is GPU-bound: verify ~13.9 ms at 1k context, drafter ~1.0, acceptance ~0.09.
- Done: draft sampling runs as two kernels (`draftfuse._sample`):
  - K_a: per-thread best 2, per-threadgroup sorted top-32 over 48 slices.
  - K_b: sort 1536 survivors, then oMLX's candidate rule (top-k <= 32, top-p, temperature,
    inverse CDF) with a host-seeded counter RNG.
  - The candidate set is the exact top-32 unless one thread holds 3+ of them; q is always
    exactly what is sampled (`test_draftfuse.py`, including end to end at V=32768).
  - 88 -> 22 us per step chained, but the drafter's GPU time only drops 1.06 -> 1.02 ms (the
    old sampler partly overlapped other drafter work).
  - Chat A/B within noise (old 124.0 / 122.3, new 123.4 / 124.9); production 122.4. Kept as a
    component-level win, ~0.25% of a cycle.
- Remaining: the verify forward (~14 ms GPU) is essentially the whole cycle; the drafter is
  ~1.0 ms, acceptance ~0.09 ms.
- 8-row draft MLP kernel runs at ~500 GB/s (~0.36 ms over 3 layers).
- The verify forward itself (experts 4.8 ms, projections/norms/controllers ~6 ms) remains the bulk.

- The remaining host build (~2 ms) now overlaps all but the first ~4 visits; what is left on the
  critical path is the first chunk's build plus the post-sync host work (acceptance, rollback).
- MTP-off chat with overlap is not measured yet (production runs MTP).
- Fewer serial kernels per visit is what helps now (per-kernel ramp/drain ~8-10 us, 48 visits).
- Full-attention visits still use the stock input stage; layer 0 and the LM head run stock
  (~0.5 ms together).

## Tools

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
