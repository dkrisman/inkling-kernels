# Research wave beta: FABLE

Written 28 November 2026 against `this repository` at `ab68831`, on the brief's setup
(Mac Studio M5 Ultra, oMLX 0.8.3, MLX 0.32.4, production settings from `tools/live_env.sh`).
Scratch, raw outputs and code are in `~/src/inkling-research/wave-beta/fable-scratch/` (called
`$S` below). Every number marked *measured* comes from a command in section 8 and a folder
named next to it; the rest are estimates and say so. The agent applying the two-stage LM head
patch should start at the "Handoff" section that follows.

## Handoff: applying the two-stage LM head patch

For the agent that manages the models. The owner's words on 28 November were that this agent can
apply the patch. Whether that includes setting the switch in production is theirs to confirm:
step 3 changes what production samples from.

Every step below was followed once on a fresh clone of `ab68831` with only the patch applied
(`$S/handoff-check`): both tests passed, and a side server with nothing but the repo's own hook
ran the head.

**What it is.** One switch, `INKLING_HEAD2=M`. Verify blocks of 2 to 4 rows score the vocabulary
with the drafter's 4-bit copy of the LM head and rescore about M tokens per row with the exact
head. Measured on the side server: -0.156 ±0.009 ms per cycle (+1.3%) at M = 4,096, +0.8% at
16,384. It is not exact; section 3.1 says what can differ and what was measured. With the
switch unset nothing changes.

**1. Apply.**

```bash
S=~/src/inkling-research/wave-beta/fable-scratch
cd this repository && git apply --check $S/patches/head2-two-stage.patch && git apply $S/patches/head2-two-stage.patch
```

The patch was made against `ab68831`. It adds `head2.py`, `test_head2.py` and
`test_head2_guard.py`, one line to `draftq.py` and one block to `omlx_hook/sitecustomize.py`.
A running server is not affected: the two changed files are already imported, and the new ones
are imported only when the switch is set.

**2. Test.** The second test loads the model and takes about two minutes of GPU, so do not run
it during a benchmark.

```bash
cd this repository && source tools/live_env.sh
~/.local/share/uv/tools/omlx/bin/python -I test_head2_guard.py
~/.local/share/uv/tools/omlx/bin/python -I test_head2.py 60
```

Both end with `PASS`. `test_head2.py` prints one line per block width that must read
`rescored values differing from the live head 0`, and one per certificate size that must read
`of them not flagged 0`. My output is `$S/tests/test_head2.out`.

**3. Turn it on.** Add `export INKLING_HEAD2=4096` next to `INKLING_GATE` in
`examples/omlx-inkling.sh`, mirror it in `tools/live_env.sh`, and restart the server. It
needs `accept` in `INKLING_DRAFT`, which production has.

**4. Check the log after the restart.**
- At start: `inkling-kernels: two-stage LM head on 2-4 row verify blocks (about 4096 exact
  tokens per row, 4-bit screen, sampled top-p-only requests, certified)`.
- At the first request: `head2 screens with the drafter's 4-bit head copy (no extra memory)`.
- After every request: `head2 request: two-stage on N blocks (2/3/4 rows: ...), exact head on E
  calls (F of them for the sampler or logits processors); redrawn from the exact head R
  (acceptance overflow, nucleus past the exact set, no certificate), next block drafted again D`.
- What to expect on chat: E about 1% of N (first tokens, copy blocks), F zero, R about 2 in
  100,000 cycles, and `no certificate` always 0.
- If F is large, the client sends a sampler this head does not take (greedy, top-k, min-p, a
  logits processor). Those requests keep the exact head: no gain, nothing wrong.
- `two-stage LM head NOT active: it needs the acceptance kernels` means `accept` is missing from
  `INKLING_DRAFT`.

**5. Confirm the speed** (optional, 17 minutes, side server only). With the patch in the repo:

```bash
OUT=$S/ab-twostage-confirm RUNS=2 PROBE= $S/tools/ab_fable.sh 4 'base:FABLE_HEADLOG=1' 'h2:FABLE_HEADLOG=1 INKLING_HEAD2=4096'
~/.local/share/uv/tools/omlx/bin/python -I $S/analysis/ab_adjust.py $S/ab-twostage-confirm base
```

Expect about -0.15 ±0.01 ms per cycle. Do not judge it by tok/s or by `tools/ab_analyze.py`
alone: tok/s moves ±0.9% with the text an arm happens to sample (section 6).

**6. Turn it off.** Remove the line and restart. `git apply -R` on the same patch removes the code.

**Repo documents the patch does not touch**, yours to update if the switch stays on:
- `HANDOFF.md`: the switch; the LM head row of the cost table (stock 464 and 489 us at 3 and 4
  rows; the two-stage head is 140 and 120 us less); the dead ends in 3.1 and section 5.
- `NOTES.md`: an entry for it.
- `research/DATA.md`: the folders behind the numbers, all under `$S`: `ab-twostage-3`,
  `ab-twostage-edit`, `shadow-live`, `shadow-top99`, `shadow-cert`, `shadow-cert99`,
  `handoff-check`, `tests/test_head2.out`.

**Limits to carry into those documents** (3.1, "What the patch does not cover"): the top-p line
can land one group of tied tokens off, in 0.02% of live rows; returned log-probabilities differ
by at most 1.3e-3 nats; blocks wider than 4 rows keep the exact head; the measurements are
English chat and code at temperature 1.0 and top-p 0.95 and 0.99.

**Not in the patch, worth a look** (section 6): `analysis/ab_adjust.py`,
`patches/chaincost-alt-ctx.patch`, `hook/fable_shadow.py`, `tests/head2_price.py`, and the stale
next-block draft after an acceptance overflow in `accept.py`.

## 1. Bottom line

- **The host is not where the time is (question E).** Untraced, the GPU paces the cycle. Seven
  host-side variants that should have recovered idle time recovered none, at a resolution of
  0.014 to 0.03 ms per cycle. The 5 to 7% GPU idle in a Metal trace is produced by the trace
  (it slows the host by about 30%), and the 1.7 ms gap between a synced and a pipelined block is
  consecutive blocks overlapping on the GPU, which one stream with a sync per cycle cannot use.
- **Host time is exactly sufficient, not spare.** Extra host work costs 1:1 from the sync until
  about layer visit 8 (+200 us after visit 3 or 6 is +0.21 ms per cycle) and nothing after
  visit 12. So nothing may be added to the first part of the cycle, and nothing is gained by
  shortening it.
- **Nothing I tested in the layer kernels paid.** The untested attention reshape from wave alpha
  is 7x slower than the live kernel, and two expert-kernel variants of mine lost 0.45 to 0.75 ms
  per block.
- **The depth gate's signal is nearly exhausted.** With every legal input the capture holds, a
  learned rule earns +0.5% over the live rule. A signal that knew the target's rows would earn
  +3.3%.
- **The one idea that paid is the verify LM head.** A two-stage head (4-bit screen, exact
  logits for about 4,096 tokens per row) is a finished patch behind a switch, measured on the
  side server at -0.156 ±0.009 ms per cycle, +1.3% (+1.1% on the edit prompt). With the same
  seed on 94,708 live cycles (194,000 tokens) it emitted exactly what the exact head emitted.
  Every token top-p keeps carries the exact head's logit; only the position of the top-p line
  can differ, in 0.02% of rows. It is still not exact in principle, so turning it on is your
  call. (Added on 28 November after delivery, with a correction to the first fidelity figures;
  see 3.1.)

### Ranked ideas

Gain is throughput on the four chat prompts; effort is working days here; ranking is by gain per
day.

| # | Idea | Expected gain | Effort | Fidelity class | How sure, and why |
|---|---|---|---|---|---|
| 1 | Two-stage verify LM head: 4-bit screen over the vocabulary, exact 8-bit logits for about 4,096 tokens per row (3.1) | +1.3% measured: -0.156 ±0.009 ms per cycle on the side server; +1.1% on the edit prompt; +0.8% at 16,384 tokens | Done: patch ready, tests pass; turning it on is one line | Numeric noise, well inside it. Each token top-p keeps carries the exact head's logit (certified per cycle; a cycle that cannot be certified is redrawn from the exact head). Measured with the same seed on 94,708 live cycles: no cycle's outcome differs; the top-p line moves in 0.02% of rows. Not exact: your call | High for the speed: four A/Bs agree with each other and with the in-model price. High for the fidelity on these prompts; other languages and temperatures are not covered |
| 2 | Learned gate rule on legal inputs, including the probability of earlier draws (3.2) | +0.5% modeled (prose +1.0) | 1.5 | Exact in distribution | Low-medium. Held out by request on 30k cycles, but E21's +0.16% modeled gain measured as -0.7 ±0.7 |
| 3 | First layer visit on the fast input path (3.3) | at most +0.3% (38 us of one visit, traced) | 1 | Bit-identical target | Low. One trace number, not decomposed |
| 4 | Shorter draft block, anchor + 2 or 3 masks (3.4) | +0.6% of GPU time, minus an unmeasured acceptance change | 0.5 to test | Exact in distribution | Low. The GPU saving is measured (0.07 ms); proposals change |
| 5 | Host reordering: rollback slices built before the sync, first verify visit before the token emits (3.5) | 0 today: measured -0.5%, 0.0% and (both) -0.8% | built and tested | Bit-identical (158 of 158 arrays, every block shape) | High that it does not pay now. Keep only for a future in which the drafter gets more than 0.2 ms shorter |

Ranked separately, as the brief asks:

| Idea | What I can say |
|---|---|
| Distilling the drafter (parked) | I think parking it is the wrong call if more than about 2% is wanted. Reasons in 3.6 |
| A gate signal taken from the target (probe on an early hidden state) | Bound +3.3% over the live rule; realistically under +1% after the extra wide visits it needs, and the probe must be fitted (3.6) |

Not a speed idea, but the most useful thing to adopt: a regression that adjusts ms per cycle for
the mix of cycle shapes a run happened to draw (section 6). It resolves an arm to ±0.014 ms
(0.11%) in three rounds, where `tools/ab_analyze.py` gives ±0.3%.

## 2. The host (question E), measured

### 2.1 The trace says 5 to 7% idle, and the trace is why

`tools/trace_prod.sh` on a side server with today's settings (gate, shortlist, K1G, A2), host
events from probe 4. Output in `$S/trace-live/`; analysis `$S/analysis/gap_timeline.py`.

| Prompt | Traced cycle | GPU busy per cycle | GPU idle per cycle | Untraced cycle (base arms of my A/Bs) |
|---|---|---|---|---|
| code | 13.21 ms | 12.56 ms | 642 us (4.9%) | 12.33 to 12.35 ms |
| prose | 12.51 | 11.71 | 805 us (6.4%) | 11.71 to 11.75 |
| explain | 12.53 | 11.70 | 825 us (6.6%) | 11.73 to 11.83 |
| 11k context | 13.59 | 12.86 | 723 us (5.3%) | 12.62 to 12.78 |

- **GPU busy time in the traced run equals the untraced cycle time** on three of four prompts
  (code varies with its copy cycles). Untraced, there is no room for 0.7 ms of idle.
- Under the trace the verify call takes 8.6 to 8.9 ms of thread CPU; untraced it is 6.7 (E23).
  The host falls behind only because it is traced.
- Where the traced idle sits (code): 236 us in the first 0.75 ms of the verify call, about 150 us
  just before it, 158 us between 1.25 and 2.5 ms, the rest scattered. Almost every gap begins
  while the host is inside an `mx.async_eval`. Of the prose cycle's 805 us, 174 is waiting for
  the commit and 429 is the time from commit to GPU start (median 349 us per drained queue; E10
  had 240).
- The verify call spends 5.3 of its 8.6 traced ms inside `mx.async_eval` (encoding), 3.3 in
  Python.

### 2.2 The untraced cycle head

`$S/hook/fable_probe.py` (`FABLE_HEADLOG=1`) logs medians without extra syncs. Base arms of five
A/Bs, median / p90 in us:

| Stretch | Median | p90 |
|---|---|---|
| Predraft queued until the sync returns (the host waits for the GPU) | 3,570 to 3,780 | 5,010 to 5,390 |
| Sync until the cycle function returns (settle, rollback, adopt predraft) | 301 to 320 | 344 to 377 |
| of which the cache rollback | 267 to 283 | 300 to 333 |
| Token emits, until the next cycle starts | 155 to 170 | 356 to 369 |
| Cycle entry until the verify call | 38 to 39 | 47 to 50 |
| Verify call until its first commit | 250 to 256 | 304 to 331 |
| **Sync until the first verify commit** | **712 to 745** | **934 to 1,000** |

The host builds the whole cycle about 3.6 ms before the GPU finishes it. The predraft that the
GPU runs after the sync takes 0.97 to 0.99 ms (its command buffer in the trace).

### 2.3 Where host time is critical

Side-server A/Bs, 3 rounds x 2 runs per arm, ms per cycle against the base arm, adjusted as in
section 6. Folders `$S/ab-head1`, `$S/ab-vdelay`.

| Host work added on every cycle | Effect on the cycle | Share exposed |
|---|---|---|
| 300 us right after the sync | +0.268 ±0.024 ms | 89% |
| 300 us before the sync (control) | +0.023 ±0.024 | 8% |
| 200 us after layer visit 3 | +0.207 ±0.014 | 104% |
| 200 us after visit 6 | +0.211 ±0.014 | 105% |
| 200 us after visit 12 | +0.034 ±0.014 | 17% |
| 200 us after visit 24 | +0.017 ±0.014 | 8% |

E10 found 18% exposure for +300 us after the sync; it is now about 90%. The repo's own switch
(`INKLING_PROBE_DELAY_US`) cannot show this with the gate on: it sits in `_settled_verify`, which
the gate bypasses on narrowed cycles, so it fires on about a quarter of cycles (1,096 `sync`
events for 4,937 cycles in my trace). For the same reason `tools/gpu_gaps.py` counts 13
"cycles" of 155 ms.

### 2.4 Removing host work gains nothing

Folders `$S/ab-head1`, `$S/ab-head3` to `$S/ab-head5` and `$S/ab-gatevisit`. "Head" is the
median time from sync to first verify commit.

| Change | Head | Effect on the cycle |
|---|---|---|
| Rollback slices precomputed before the sync (`FABLE_PRERB=1`) | 720 to 567 us | +0.065 ±0.014 ms |
| First verify visit before the token emits (`FABLE_PRESTART=1`) | 722 to 584 us | +0.008 ±0.009 |
| Both | 720 to 385 us | +0.101 ±0.013 |
| Both, with `gc.freeze()` and rare young collections | 390 us | +0.051 ±0.013 |
| `gc.freeze()` alone (`FABLE_GC=freeze`) | 716 us | +0.025 ±0.013 |
| Two more early submits (`INKLING_OVERLAP_EARLY=1,2,6,10`) | | +0.065 ±0.024 |
| Gate read after visit 3 (`INKLING_GATE_VISIT=3`, submit at 3) | | +0.065 ±0.007 |
| Gate read after visit 4 | | +0.090 ±0.007 |

- The two gate-visit rows are a re-run (`$S/ab-gatevisit`, 3 rounds, 72 requests). Their first
  run read +0.064 and +0.101 ±0.020; I deleted its raw files by mistake (section 7), and
  `$S/ab-head2` holds what survives of it.
- The prestart row is from `$S/ab-head5` (prestart on 1,979 of 2,000 cycles, none aborted). An
  earlier prestart-only arm (`pre1` in `$S/ab-head3`) never ran it: a model lookup failed
  without the rollback module, since fixed. That arm is a second baseline, +0.012 ±0.030 ms.
- Halving the head buys nothing because the GPU was not waiting for it. The first verify commit
  arrives 745 us after the sync and the predraft runs for about 1 ms, so the commit is queued
  before the GPU needs it. The verify cannot pass visit 2 before the predraft ends in any case:
  the gate reads the drafts' entropies there.
- My reading of 2.3 (inference, not measured): the slack at the head is about 0.25 ms, and
  past it the cycle pays the GPU's restart latency in one step. The p90 head (934 to 1,000 us)
  is at that edge, so about a tenth of cycles fall off it today. That is at most 0.03 ms per
  cycle to recover, less than the two changes cost.
- After the gate read the host has to build about eight visits before it is ahead of the GPU.
  It is just in time there: added work shows 1:1 (2.3), and splitting the first four-visit
  chunk or moving the read later costs what it adds.
- Arms that should be neutral read +0.02 to +0.03 ms in the A/Bs where the base arm ran first,
  and +0.008 ±0.009 in the one where it ran second. Treat effects of that size as zero.

### 2.5 What the "host-free" block is

`$S/tools/trace_blocks.sh`: the block benchmark in three submission modes under a Metal trace
(3 rows; `$S/trace-blocks3/`).

| Mode | ms per block | GPU busy | Sum of command-buffer durations | Idle | Buffers |
|---|---|---|---|---|---|
| Synced (what `inmodel_ab.sh` times) | 13.02 (traced; 11.7 untraced) | 11.84 | 11.84 | 1.18 | 15.7 |
| Whole block built, then one `mx.eval` | 22.05 | 14.12 | 14.12 | 7.93 | 2.0 |
| Pipelined (`chaincost.py`'s `pipe`) | 9.98 | 9.97 | **15.00** | 0.00 | 13.1 |

- In pipelined mode the command buffers of one block last 15.0 ms in total while the GPU is busy
  9.97 ms per block: consecutive blocks run on the GPU at the same time. Block s+1's visit v
  needs only block s's visit v, so two blocks' chains interleave and one block's small
  single-threadgroup kernels overlap the other's weight kernels.
- So 9.96 ms is not what one block costs with the host out of the way, and the 1.7 ms is not
  GPU time waiting for the host. A cycle that must sync before it can build the next verify
  cannot overlap cycles this way.
- The middle row is probably the GPU clock trap from the notes: at a 64% duty cycle the same
  kernels take 14.1 ms. I did not read the performance state.
- Closing the accounts (question D) for the server's two-draft cycle of 11.95 ms: the predraft
  is about 1.0 ms and the LM head plus acceptance buffer 0.63 (both from the trace), which
  leaves about 10.3 ms for the 48 visits. The hooked kernels other than the LM head sum to 9.0
  (cold, E23). The gate + output projection adds 0.45 (9.3 us per call, measured,
  `$S/chain/unhooked-3rows.txt`). About 0.8 ms is left for the attention epilogue (0.3 ms when
  last measured), layer 0's stock path and the two wide visits; I did not split it, because
  `chaincost.py`'s `epi2` target no longer hooks the epilogue (0 calls counted).
- The block benchmark adds about 0.85 ms that the server does not have. With no predraft
  queued, the GPU waits for the rollback (0.27 ms), the first visit (0.25) and its own start
  latency (0.3) at the head of every block.

## 3. Ideas

### 3.1 Two-stage verify LM head (built, measured, patch ready)

**Status, 28 November, after delivery.** You asked for stage 2 to be priced, then for the
same-seed check, then for the remaining work. The head is now a finished patch behind a switch
(`$S/patches/head2-two-stage.patch`, `INKLING_HEAD2=M`; it applies to `ab68831` and its two
tests pass). On the side server it shortens the cycle by 0.156 ±0.009 ms (1.29% ±0.07) at
M = 4,096. With the same seed on 94,708 live cycles it emitted exactly what the exact head
emitted. In every cycle whose packet is used, each token top-p keeps carries the exact head's
logit; what can still differ is where the top-p line falls, by one group of equal logits.
Production and the repo are unchanged: applying the patch and setting the switch is your step.

**Mechanism.** The head is bandwidth-bound, not compute-bound: 464 us at 3 rows and 489 at 4
(E23), so a row costs 25 us and the 463 MB cost the rest. Kernel A2's structure cannot help;
only fewer bytes can. A verify block of 2 to 4 rows now runs:
- *Screen*: a 4-bit copy of the head over all 201k tokens, with stock `quantized_matmul`. It is
  the copy draftq.py's `head4` already holds for the drafter, so it adds no memory.
- *K-thr*: one threadgroup per row makes a histogram of every 16th screen logit and returns the
  value above which about M of the row's tokens lie.
- *K-res*: the live head's own tile (oMLX's `row_exact_tile`, 4 tokens per simdgroup). A token
  whose screen logit reaches the threshold in any row gets its exact 8-bit logit in every row;
  the others keep the screen logit, and a simdgroup without such a token returns at once.
- *K-cert*: one tiny kernel behind the acceptance kernels. A token still on a screen logit has a
  log-probability below that of a token at the threshold. If that bound is below the acceptance
  kernel's top-p cutoff in every row, no such token is kept. Otherwise the packet is marked not
  valid, as the acceptance kernel marks an overflow.
- *Redraw*: a cycle whose packet is not valid is redrawn densely by oMLX, as today, but from the
  exact head's logits (built lazily every cycle, evaluated only then), and its next block is
  drafted again from what was committed. The verdict reads logits only, never a draw, so the
  redraw keeps the distribution.

**Speed, measured.**
- Side server, `ab_fable.sh` and `ab_adjust.py`, the final code, 4 rounds x 2 runs per arm
  (`$S/ab-twostage-3`, 96 requests): against the stock head, M = 4,096 is -0.156 ±0.009 ms per
  cycle (-1.29% ±0.07) and M = 16,384 is -0.099 ±0.009 ms (-0.82% ±0.07).
- The edit prompt at 4,096 tokens (`$S/ab-twostage-edit`, 4 rounds x 4 runs, 32 requests):
  -0.151 ±0.012 ms per cycle (-1.09% ±0.09). Its copy blocks, 7% of head calls, keep the exact
  head.
- Two earlier A/Bs of the same kernels, before the certificate: -0.145 ±0.013 ms
  (`$S/ab-twostage-2`) and -0.142 ±0.010 (`$S/ab-twostage-1`). The certificate and the lazy
  exact logits cost nothing measurable.
- Raw tok/s in these A/Bs is dominated by which text an arm happened to sample. Tokens per
  cycle against base read -1.0% ±0.9, +0.5% ±1.2 and -3.0% ±1.2 at 4,096, +1.5% ±1.0 and -2.4%
  ±1.2 at 16,384, and -1.3% ±3.0 on the edit prompt; the share of cycles that keep three drafts
  is 22 to 25 ±2% per request in every arm of the chat A/Bs. The same-seed run below is the
  evidence that the head does not change what a cycle emits, so throughput follows the cycle.
- The head saw 2, 3 and 4 rows in 35, 44 and 21% of cycles. About 1% of head calls (copy
  blocks, first tokens) kept the exact head.
- In the model, with the head swapped inside real verify blocks and every variant on the same
  tokens (`$S/tests/head2_price.py`, `$S/chain/head2-price-*.txt`; us per block against the
  live head, 8 rounds x 100 blocks, before K-cert existed):

| Rows | Screen alone | Screen and K-thr | Two-stage, M = 4,096 |
|---|---|---|---|
| 2 | -239 ±6 | -217 ±8 | -170 ±8 |
| 3 | -221 ±5 | -209 ±6 | -140 ±3 (-137 to -147 in four runs) |
| 4 | -202 ±5 | -188 ±7 | -120 ±5 |

- By M at 3 rows: -154 ±8 at 1,024, -153 ±6 at 2,048, -140 at 4,096, -120 ±6 at 8,192 and
  -84 ±7 at 16,384.
- Where stage 2's 70 to 80 us go at 3 rows: K-thr 3 to 12; launching K-res's grid 29 to 44 (an
  empty grid of that size costs the same and one of an eighth the size about half; reading the
  screen in it, writing a second output array and binding the head's weights are free);
  rescoring a median of 9,600 tokens 20 to 30 (22 MB, at bandwidth).

**Correctness, measured** (`test_head2.py` in the patch, 60 blocks each of 2, 3 and 4 rows of
NOTES.md, output in `$S/tests/test_head2.out`).
- All 4.9 million rescored values carry the live head's bits, and every other value carries the
  screen's. For a target of 4,096 the threshold selects 3,581 to 4,845 tokens per row (median
  4,150); the union over a block's rows has a median of 7,000, 9,600 and 10,400 tokens at 2, 3
  and 4 rows.
- K-cert against the real acceptance kernels on those rows: at 256 exact tokens top-p keeps a
  token off the exact logit in 51 rows of 540, and the certificate fails all 51 (and one more);
  at 1,024 it fails the 2 such rows and no other; at 4,096 there is none and it fails none. The
  kernel's verdict equals the host's in every block, and the acceptance kernel's kept set
  equals the ties rule in every row.
- `test_head2_guard.py`: which requests take the head (10 cases).
- `check_logits.py` does not apply: it runs one-row steps, which this head leaves to the exact
  head.

**Same seed on live cycles, measured** (`$S/hook/fable_shadow.py`,
`$S/analysis/shadow_summary.py`, `$S/shadow-live/summary.txt`). The exact head stays live. In
every cycle the two-stage head would take, the same final hidden rows also go through each
shadow head, and the acceptance kernel draws a second packet from the shadow's log-probabilities
with the cycle's own seed. The run is 94,708 cycles (272,649 rows, 194,388 emitted tokens) of the
four chat prompts at temperature 1.0 and top-p 0.95, all of it text the model generated.

| Shadow head | Cycles whose outcome differs | Cycles where any packet field differs | Rows whose nucleus changes | Rows with a kept token off the exact logit |
|---|---|---|---|---|
| Exact head again (control) | 0 | 0 | 0 | 0 |
| Two-stage, 256 tokens (stress) | 0 | 8 | 1,734 (0.64%) | 271 |
| Two-stage, 1,024 tokens (stress) | 0 | 1 | 290 (0.11%) | 33 |
| Two-stage, 4,096 tokens | 0 | 0 | 58 (0.02%) | 4 |
| Two-stage, 16,384 tokens | 0 | 0 | 8 (0.003%) | 2 |

- The outcome is the accepted count and the token emitted after the accepted drafts. None in
  94,708 cycles puts the rate below 3.9e-5 per cycle at 95%, or 1.9e-5 per token.
- The control shows the comparison has no floor of its own. The stress settings show it can see
  a difference: at 256 tokens eight packets differ, each in a draw its cycle did not use.
- Live text is easier than my test text. At 4,096 the nucleus changes in 0.02% of rows, against
  1.3% on teacher-forced NOTES.md, and the mass that moves averages 4.1e-7 per row. A differing
  draw is then expected about once in 2.4 million rows, and a cycle uses about one draw in three.
- Rows whose nucleus changes at 4,096, by prompt: code 1 of 64,308, prose 6 of 67,518, explain 14
  of 69,330, long context 37 of 71,411.
- The four rows with a kept token off the exact logit are each the last row of a 2-row cycle,
  where the nucleus reaches past the exact set. Two of those cycles also overflowed the
  acceptance kernel under the exact head, so oMLX redrew them densely; at 16,384 they are the
  only two. The patch now hands that redraw the exact head's logits, and K-cert sends the other
  two cycles the same way.
- At top-p 0.99 (`$S/shadow-top99`, 15,948 cycles, 44,506 rows) no outcome and no packet
  differed either. The nucleus changed in 53 rows (0.12%) at 4,096 and in 6 at 16,384; a kept
  token was off the exact logit in 13 rows and in 1.
- K-cert on live cycles (`$S/shadow-cert`, `$S/shadow-cert99`; 23,901 cycles at top-p 0.95 and
  0.99, each with the four exact-set sizes). The shadow's own top-p kept a token off the exact
  logit in 530 cycle and size combinations; the certificate failed every one of them, and 26
  others. At 4,096 it failed in 1 of 11,625 cycles at top-p 0.95 and in 1 of 12,276 at 0.99.
- In the A/Bs with the final code, 52,550 cycles took the two-stage head. Six were redrawn, all
  for an acceptance overflow, which the exact head has at the same rate; the certificate did
  not fire once.
- The redraw path, forced (`$S/ab-twostage-redraw2`, `INKLING_HEAD2_MARGIN`): with every cycle
  failing the certificate the server redraws every cycle from the exact head and accepts 56.0%
  of drafts on the prose prompt, against 56.3% unforced. Before a redrawn cycle drafted its next
  block again that was 38.6% (`$S/ab-twostage-redraw`): the queued block had been drafted from
  the discarded packet, and oMLX adopts it all the same.

**Fidelity offline** was measured before the build, on an exact top-M set and teacher-forced
text. The kernels reproduce it: in the test above no row's nucleus changed in 540 rows, and the
KL with top-p off is 1e-5.
- Measured on real verify rows with top-p applied as oMLX applies it
  (`$S/tests/head_twostage.py`, `$S/chain/head-twostage-ties*.txt`): 1,200 distinct positions
  each of NOTES.md and of `moe.py`, with a 4-bit screen. The exact nucleus has a median of 7
  tokens in the prose and 1 in the code, and a maximum of 2,246.

| Text, exact tokens M | Rows with a nucleus token left approximate | Rows whose nucleus changes | Chance that a same-seed draw differs, per row (mean) | KL against the exact head with top-p off, mean (worst row) |
|---|---|---|---|---|
| NOTES.md, 1,024 | 0.8% | 8.1% | 1.7e-4 | 1.1e-4 (3.2e-3) |
| NOTES.md, 4,096 | 0% | 1.3% (16 rows) | 2.8e-5 | 1.3e-5 (7.9e-4) |
| NOTES.md, 16,384 | 0% | 0% | 0 | 2.7e-7 (3.6e-5) |
| moe.py, 4,096 | 0% | 0.2% (2 rows) | 3.7e-6 | 2.7e-6 (2.4e-4) |
| moe.py, 16,384 | 0% | 0% | 0 | 5.5e-8 (1.2e-5) |

- Where the nucleus does not change, every token top-p can draw has its exact logit, so the
  filtered distribution is the exact head's and the same random numbers give the same tokens.
  Where it changes, the normalizer's error (at most 1.3e-3 at M = 4,096) has moved the 95% line
  across one group of equal logits at the edge of the nucleus: 0.2% of the row's mass on
  average, 0.4% at most. The fourth column is the mass of those tokens averaged over all rows:
  once in 36,000 tokens for the prose, once in 270,000 for the code. The acceptance test sees
  the same change in the kept mass, so cycles may differ up to about twice as often; that is an
  estimate, not a measurement. The live run above is the measurement: no cycle in 94,708.
- The deepest nucleus token sat at rank 2,991 of the screen in these rows, and at 3,383 in the
  first run's, so M = 4,096 has little margin: a row with a larger nucleus would leave its last
  tokens on 4-bit logits. M = 16,384 changed no nucleus in 2,700 rows and still saves 0.72%.
- For scale: the live kernel stack is KL 1.4e-3 against stock, and the 4-bit head alone is
  1.2e-3 to 3.6e-3 against the exact head. A 3-bit screen measures KL 7.8e-5 and a 2-bit
  screen 6.9e-4 at M = 4,096 (first run, 300 rows).
- **Correction, 28 November, after delivery.** This section first said that the top-p cutoff
  moves in about a third of rows at every M, and gave a filtered TV of 4.7e-4. Both were
  artifacts of my script, and the explanation I gave for them was wrong. The script cut the
  nucleus by position in a sort. The head's output is bfloat16, so equal logits are common (the
  64 likeliest tokens of a row hold about 40 distinct values), and a group of equal logits at
  the cutoff was split by sort order, which depends on unrelated entries of the row. oMLX keeps
  such a group together (`apply_top_p`, `accept.py`). The script now applies that rule and
  agrees with `apply_top_p` on every row; it still prints the old rule, and reproduces the
  first figures with it (`$S/chain/head-twostage-ties.txt`, the first run's 300 rows). The KL
  column was not affected. `head-twostage.txt` and `head-twostage-3bit-2bit.txt` are the first
  version's output: use only their KL columns.

**Variants that lost** (each bit-identical to the tile version where it applies):
- K-res with a simdgroup per 32 tokens, rescoring its hits one after another: 140 us whatever
  M was (2,048 to 8,192), where the tile costs 50 to 70. A chunk in which every token hits is a
  serial chain of 32 passes, and it sets the kernel's time.
- K-res with 8, 16 or 32 tokens per simdgroup and 4 columns per pass (`INKLING_HEAD2_G`):
  -129 ±7, -105 ±7 and -52 ±8 us against -147 ±6 for the tile in the same run. The smaller grid
  does not pay for the chains.
- The screen through oMLX's row-exact tile instead of stock `quantized_matmul`: -180 ±6 against
  -221 ±5.

**Switch and guard, as built.** `INKLING_HEAD2=M` is read at start by the hook, as every kernel
here: unset, nothing is wrapped and the path is today's, bit for bit. The head engages only in
verify cycles of one sampled request whose target filter is exactly top-p and that has no logits
processors (oMLX's `_nucleus_verify_eligible`, the acceptance kernel's own test), and it does
not activate at all without the acceptance kernels, which K-cert needs. Greedy requests, other
samplers, copy blocks wider than 4 rows and serial decode keep the exact head. On the side
server (`$S/ab-twostage-guard`) a sampled request used the two-stage head on 138 of 142 head
calls and a greedy request on 0 of 145. Each request logs one line with its counts: blocks,
exact-head calls, redraws by cause.

**To turn it on** (not done): the "Handoff" section at the top of this report has the steps,
the log lines to check and how to turn it off. 16,384 is the stricter setting at two thirds of
the gain.

**What the patch does not cover.**
- Log-probabilities returned to a client come from the two-stage rows. For a kept token they
  differ from the exact head's by the normalizer's error, at most 1.3e-3 nats in the test rows.
- Where the top-p line falls can differ by one group of equal logits (0.02% of live rows at
  4,096), because the row's total mass includes the screen's tail. That is what "not exact"
  still means here. No cycle's outcome differed for it in 94,708.
- Copy blocks wider than 4 rows keep the exact head: the stock 4-bit kernel is slow there.
- The measurements are English chat and code at temperature 1.0 and top-p 0.95 and 0.99.

**What kills it.** Your decision that the head stays exact. Fable (wave alpha) ruled out an
exact two-stage head and that still holds: a rigorous bound on the 4-bit error is far larger
than the logit spread.

### 3.2 Learned gate rule, and what a better signal could earn

`$S/analysis/gate_signal.py` on `cap-depth3-big` (30,438 cycles, 60 requests, 5 folds by request,
E21's costs, `tools/gate_fit.py`'s objective). It fits a small gradient-boosted regression of the
block weights P2 and P3 on a set of inputs and thresholds its predictions. Output in
`$S/analysis/gate_signal.out`.

| Policy | Gain over fixed depth 2 | code | prose | explain | 11k | edit |
|---|---|---|---|---|---|---|
| Live sum rule (2.8, 1.7) | +3.78% | +5.4 | +0.4 | +2.2 | +3.6 | +7.4 |
| Sum rule refit | +3.90 | +5.4 | +1.0 | +2.3 | +3.6 | +7.2 |
| Learned, entropies only | +3.96 | +5.4 | +0.9 | +2.4 | +3.7 | +7.3 |
| + top-1 probabilities | +3.94 | | | | | |
| + full-vocabulary drafter entropy, top-1, nucleus size | +4.09 | +5.5 | +1.2 | +2.4 | +4.0 | +7.4 |
| + the drafter's probability of the **earlier** drawn tokens | **+4.26** | +5.8 | +1.4 | +2.6 | +4.0 | +7.5 |
| + the previous cycle (entropies, accepted count, overlap) | +4.27 | | | | | |
| Bound: knows each position's true overlap with the target | +7.16 | +8.4 | +4.0 | +5.2 | +7.7 | +10.4 |
| Bound: knows the realized block weights (hindsight) | +11.01 | +11.9 | +8.8 | +9.7 | +11.4 | +13.3 |

- Out-of-fold R² of P2 / P3: entropies 0.36 / 0.39, every legal input 0.39 / 0.42, true overlaps
  0.63 / 0.65. The drafter does not know what the target will reject.
- The previous cycle adds 0.01%, as wave alpha found for it alone.
- The usable gain is +0.5% over the live rule. All inputs are legal under
  `tools/check_variable_depth.py`'s rule (q up to position j, tokens drawn before j).
- A chat A/B cannot confirm +0.5%: tokens per cycle swings ±1% per four rounds.

**Test plan.** Retake the capture with today's q (`DRAFT_SHORTLIST=...`), refit, export the rule
as two lookup tables, implement in `depthgate.kept_drafts`, extend the exhaustive check to a
rule that reads an earlier draw's probability. **Kill:** under +0.3% held out on the fresh
capture.

**Depth 0 is dead** (`$S/analysis/depth0.py`): verifying no draft on the least confident cycles
is worth +0.00 to +0.11%. The 2% of cycles with the highest first-draft entropy still accept
that draft 19% of the time, and break-even is 21%.

### 3.3 First layer visit

In the trace the first verify command buffer (visit 1) runs 281 us and the second (visit 2) 243,
both four rows wide. `preproj` and `attnfuse` install on 19 of the 20 sliding layers, so layer 0
keeps a stock input path. At most 38 us per cycle (0.3%), and part of it may be the embedding
and whatever else the first submit evaluates. First test: `chaincost.py` on the stock stages
layer 0 still calls.

### 3.4 Shorter draft block

DSpark's block attention is bidirectional (`DFlashDrafter.causal` is false for this checkpoint),
so fewer masks change the proposals; the output stays exact. Predraft timing with the shortlist,
two proposals (`$S/tests/draft_block_bench.py`, `$S/chain/draft-block.txt`):

| Block (trained 8) | Host build | Synced | Synced minus build |
|---|---|---|---|
| 8: anchor + 6 masks | 0.89 ms | 2.04 ms | 1.16 ms |
| 5: anchor + 3 masks | 0.81 | 1.93 | 1.12 |
| 4: anchor + 2 masks | 0.80 | 1.89 | 1.09 |

0.07 ms of GPU time at stake (0.6%). Tokens per cycle must not fall by more than 0.012 for it to
break even, and the model was trained on full blocks. Test: two captures (block 8 and 4, both
with the shortlist) and `tools/gate_fit.py`. I did not spend the 20 minutes: the upside is
small.

### 3.5 Host reordering (built, tested, no gain)

Both are loaded by `$S/hook/sitecustomize.py` in front of the repo's hook; nothing in the repo
changes.

- **`fable_prerb.py`.** The rollback's ~290 slices are a pure function of the accepted count.
  They are built for every possible count right after the predraft is queued, while the host
  waits 3.6 ms for the sync; after the sync only the assignments happen. The rollback call goes
  from 264 to 294 us down to 27 to 58 (`$S/tests/test_prerb.out`). Bit-identical: 158 of 158
  arrays for plain blocks (1 to 3 drafts), narrowed blocks and kept-3 blocks. In the server it
  takes the precomputed path on 53 to 56% of cycles with no misses.
- **`fable_prestart.py`.** Right after a cycle returns, the first visit of the next verify runs
  through the real `_call_backbone_captured` and is cut by an exception; the next cycle's verify
  call resumes at visit 2. Bit-identical for resume and for abort (158 of 158, kept 1, 2, 3;
  `$S/tests/test_prestart.out`). Prototype limit: it skips cycles whose queued tokens end the
  request, but an abnormal end (client disconnect) between prestart and resume is not handled.
- **Result** (2.4): the prestart alone is neutral (+0.008 ±0.009 ms) and the precomputed
  rollback costs 0.065 ms. Together they cut the head from 720 to 385 us and the cycle gets
  0.10 ms longer. Work before the sync is not quite free: the precompute builds about 800 lazy
  arrays per cycle.
- **When they would pay:** if the predraft's GPU time falls by more than about 0.2 ms, the first
  verify commit (at 745 us) would arrive after the predraft ends, and the head becomes exposed.
  E16 may already have met this: the shortlist's microbenchmark saved 0.42 ms and the cycle
  0.28.

### 3.6 Ranked separately

**Distilling the drafter.** I would un-park it if the target is more than a couple of percent.
- Every non-training lever measured this round is at or under 1%.
- The cycle is GPU-bound and most of a block is fixed per visit: one row costs 9.1 ms and each
  further row 1.05 to 1.45 ms. Accepted tokens per cycle is the only large lever left, and the
  drafter sets it (p(d1) 0.62 on prose).
- The bounds in 3.2 put a number on what knowing the target is worth even for gating alone:
  +3.3% over today's rule for a signal that knows the overlaps, +7.0% with hindsight.
- The concern about the training mix can be measured before a chat A/B, on held-out prompts with
  the capture tools.

**A gate signal from the target.** The decision for draft i may read the target's own row i-1
(it does not depend on the drawn token), so a probe on an early hidden state is legal. It needs
the block to stay wide until the probe's visit (each extra wide visit costs about 27 us per
dropped row) and a fitted probe. Net under +1% by my arithmetic; not tested.

## 4. The brief's other questions

**A. Experts.**
- *Launching the grid is not the fixed 30 us.* A kernel with K1G's grid and threadgroup size in
  which every thread returns at once costs 3.2 us per call at 3 rows and 1.4 at 4 (885k and 1.18M
  threads); K2E's grid 0 to 1.1 us, A2's 0.6 to 2.9 (`$S/chain/empty-grid.txt`, tool noise ±2).
  So the part of K1 that no probe moves is latency inside the threads, not dispatch.
- Today's in-chain costs from the same run, warm | cold: K1G 44.3 | 57.5 us at 3 rows and 58.4 |
  68.8 at 4; K2E 25.8 | 39.7 and 38.2 | 54.0; A2 21.6 | 31.1 and 25.4 | 30.5.
- *K2E with the lane's activations hoisted* (`INKLING_MOE_K2E_HOIST=1` in the patch). A lane
  reloads the same 36 to 40 activations for each of the four row pairs of its threadgroup; the
  variant loads them once as BF16 bits, kernel A2's idiom. Bit-identical (`test_k2c.py 3000 40`),
  and slower: 11.72 to 12.35 ms at 3 rows, 13.22 to 13.68 at 4. Registers again.
- *K1G with a lane-major word walk* (`INKLING_MOE_K1G_LM=1`): each lane takes nine consecutive
  words instead of every 32nd. Slower: 11.72 to 12.18 at 3 rows, 13.18 to 13.92 at 4. The
  interleaved walk, where a simdgroup touches two new cache lines per step, is the better
  pattern.
- Not tested: weights and scales interleaved (Neon 5). One scale word after every eight code
  words adds no bytes; a second copy of the expert weights is about 13.8 GB.

**B. Attention.** Fable 5 is dead. MLX's attention on q reshaped to `[1, 8, 9, D]` with the
float mask costs 131.5 us per call in the chain at 3 rows and 132.7 at 4, against 18.3 and 22.4
for `sdpa_decode` (`$S/chain/attn-alt.txt`). The live call is not "a few us of unique data"
either: 72 queries x 1,030 keys x 256 multiply-adds is 19 M per call, about 7.6 us at the rate
the weight kernels reach, plus two dependent launches.

**C. LM head.** Bandwidth-bound (3.1). The brief's 0.05 to 0.15 ms from kernel A2's structure is
not there: the fourth row costs 25 us in total.

**D. Accounting.** Closed in 2.5. Of the brief's 2.4 ms, about 1.3 ms is unhooked GPU work
(gate + output projection 0.45, measured; about 0.8 not split: epilogue, layer 0, wide visits)
and about 0.85 ms is head wait that exists only in the block benchmark.

**F. Tokens per cycle.** Depth 0 (3.2) and the shorter block (3.4). Not tested: second drafts
tilted toward shared experts, proposer agreement.

**G. Gate signal.** 3.2.

**H. Long context.** `$S/chain/attn-longctx.txt`, `$S/chain/window-fill.txt`, and the trace by
command buffer (`$S/analysis/cb_profile.py`).
- In the block, 11k context costs +0.47 ms at 3 rows (11.68 to 12.15), all of it the eight
  full-attention calls: 73.3 us each against 14.6 to 17.6 for a sliding call.
- A full-attention call at 11k is 203 M multiply-adds, so 73 us is the same 2.8 T/s as
  everything else. `sdpa_decode` already shares the loads; a grouped kernel has nothing to
  remove.
- In the server the long prompt costs +1.07 ms. The trace puts all of it in the verify buffers
  (+1.29 ms traced) and none in the drafter or acceptance: +130 us on chunks with a
  full-attention visit and +65 us on chunks without one.
- Part of that second half is that the short prompts are cheap, not that the long one is dear:
  their sliding windows are still filling. A 3-row block costs 11.44 / 11.57 / 11.70 ms at 256 /
  512 / 1,024 tokens of context. The remainder (about 0.4 ms) I did not identify; routing on
  that text is the candidate.

## 5. Checked and dropped

| What | Result | Where |
|---|---|---|
| Sliding attention through MLX's matrix path (Fable 5) | 131.5 us against 18.3 per call | `$S/chain/attn-alt.txt` |
| K2E, activations hoisted across output rows | +0.63 ms at 3 rows, +0.46 at 4; bit-identical | `$S/chain/k2e-hoist-*.txt` |
| K1G, lane-major word walk | +0.45 ms at 3 rows, +0.74 at 4 | `$S/chain/k1g-lanemajor.txt` |
| Rollback precomputed before the sync | +0.065 ±0.014 ms per cycle | `$S/ab-head4` |
| First verify visit before the emits | +0.008 ±0.009 alone; +0.101 ±0.013 with the above | `$S/ab-head5`, `$S/ab-head4` |
| `gc.freeze()` and rare young collections | +0.025 ±0.013 | `$S/ab-head4` |
| More early submits (1, 2, 6, 10) | +0.065 ±0.024 | `$S/ab-head1` |
| Gate read after visit 3 or 4 | +0.065 and +0.090 ±0.007 (first run: +0.064 and +0.101 ±0.020) | `$S/ab-gatevisit` |
| Depth 0 on unconfident cycles | at most +0.11% | `$S/analysis/depth0.out` |
| Previous-cycle inputs to the gate | +0.01% over the same rule without them | `$S/analysis/gate_signal.out` |
| LM head through kernel A2's structure | bandwidth-bound: a row is 25 us | E23's table |
| Grouped attention kernel at 11k | already at the multiply-add rate | `$S/chain/attn-longctx.txt` |
| Exact two-stage head | still not certifiable; the noise-class version is 3.1 | |
| Two-stage head, rescoring kernel with a simdgroup per 32 tokens and one column per pass | 140 us whatever M is, against 50 to 70 for the tile | `$S/chain/head2-price-3rows-v1.txt` |
| The same with 8, 16 or 32 tokens per simdgroup and 4 columns per pass | -129, -105 and -52 us per block against -147 for the tile; bit-identical | `$S/chain/head2-price-3rows-geom.txt` |
| Two-stage head, 4-bit screen through oMLX's row-exact tile | -180 us against -221 for stock `quantized_matmul` | `$S/chain/head2-price-3rows-b.txt` |
| Comparing two servers on identical responses, every seed pinned | not possible: the drafter's proposals are not reproducible (the third draft differs between two identical seeded requests in one server) | `$S/seed-check3`, `$S/hook/fable_seed.py` |
| Pipelining cycles as the block benchmark does | needs the next verify before the acceptance result | 2.5 |
| Shorter draft block | 0.07 ms of GPU time; acceptance not measured | `$S/chain/draft-block.txt` |
| Drafter part prices (`draft_bench.py --stub`) | the stubs do not reach the fused path: all three read as no change | `$S/chain/draft-block.txt` |

## 6. Tools and method notes

- **`$S/analysis/ab_adjust.py OUT [base] [--drop-round N] [--prompts ...]`.** Fits ms per cycle on
  prompt, kept-1 and kept-3 shares, copy cycles and arm. The shares come from a per-request line
  that `fable_probe.py` logs next to oMLX's MTP line; without it, tokens per cycle stands in.
  Residual 0.046 to 0.048 ms per cycle, so ±0.013 to 0.014 ms per arm in three rounds. As a
  check it recovers E21's costs from ordinary runs: a kept-1 cycle is 1.11 ±0.13 ms shorter and
  a kept-3 cycle 1.43 to 1.52 ±0.16 longer.
- **`$S/tools/ab_fable.sh`**: `tools/ab_host.sh` with the scratch hook in front and a kernel tree
  per arm (`FABLE_REPO`). It refuses to start if port 8011 is taken and never kills a server it
  did not start. An arm takes about a minute, so five arms x three rounds is 15 minutes.
- **`$S/patches/chaincost-alt-ctx.patch`** (applies to `ab68831`): `alt:` variants that price a
  candidate replacement as the extra dependent call (matrix attention, a 4-bit head, an empty
  grid), separate `sdpas` / `sdpaf` targets, and `CHAIN_CTX`.
- **`$S/tools/trace_blocks.sh`**, **`$S/analysis/gap_timeline.py`**, **`cb_profile.py`**: GPU time
  per block by submission mode, idle by position in the cycle, and GPU time per command buffer.
  They delimit cycles by `verify_in`, which works with the gate on.
- **`$S/tests/head2_price.py`** prices a replacement head by swapping it inside real verify
  blocks, in one process with the variants interleaved. Every variant starts from a fresh cache
  at the same context and verifies the same tokens. That resolves a variant to ±5 us in 8 rounds
  x 100 blocks; before I did that, the context grew through the run and the same comparison
  read ±40 to ±100 us.
- **`$S/hook/fable_shadow.py`** (`FABLE_SHADOW=exact,M,...`) compares any alternative head with
  the live one on real cycles under the cycle's own seed: the live head is untouched, each shadow
  draws its own acceptance packet, and `$S/analysis/shadow_summary.py` counts the cycles that
  would have emitted something else. The `exact` shadow is the control and must read zero.
- **`$S/hook/fable_seed.py`** (`FABLE_SEED=n`) pins `mx.random`, the acceptance kernel's seed and
  the fused drafter's per-call seed, and logs a digest of every request. It does not make
  responses repeat: the drafter's proposals still differ from run to run, so a same-seed
  comparison has to be made per cycle, as the shadow does.
- **`tools/ab_analyze.py`'s gate shares mislead across arms.** They come from each server's last
  2,000-cycle log line, so a round of 3,900 gated cycles is counted on its first half and one of
  4,050 on all of it. Read the per-request lines (`fable gatemix`) instead; `ab_adjust.py` does.
- **A redraw adopts a stale predraft** (existing behaviour, not the two-stage head's). After an
  acceptance overflow oMLX redraws the cycle but still adopts the next block, which was drafted
  from the discarded packet. It happens in about 2 of 100,000 cycles, so it costs nothing
  measurable; forced on every cycle it took draft acceptance from 56% to 39%. The patch drafts
  again after a redraw of its own cycles; `accept.py` could do the same for the rest.
- **Rotate the arm order.** In the A/Bs where my base arm ran first, neutral arms read +0.02 to
  +0.03 ms; I cannot tell an order effect from a real cost at that size.
- **Do not run CPU jobs during an A/B.** My two-minute analysis slowed the round it overlapped
  (`ab-head3` round 1; the tables above exclude it or come from later A/Bs).
- **A fallback can be silent.** Two of my arms did not run what their label says, and only the
  logs showed it. The first precomputed-rollback arm (`prerb` and `prerbgv4` in `$S/ab-head2`,
  whose raw files I later deleted: section 7) took the stock path on every cycle, because the generator holds a wrapper around the model.
  The prestart-only arm (`pre1` in `$S/ab-head3`) skipped every cycle for the same reason.
  Both are second baselines (+0.016 ±0.020 and +0.012 ±0.030 ms), nothing more. Both modules now
  find the model without that lookup, and the valid arms are in `$S/ab-head3` to `$S/ab-head5`.

## 7. What was touched

- **Production (:8000):** not driven, restarted or reconfigured. Same process throughout (pid
  48362); its log was last written at 12:37, before I started.
- **Side server (:8011):** one traced run and seven host A/Bs (80 arm-rounds). After delivery,
  for the two-stage head: two A/Bs (20 arm-rounds) and four short runs; the gate-visit
  re-run (9 arm-rounds); the same-seed shadow runs (7 servers, about 40 minutes); then, to
  finish the patch, 34 more servers (two A/Bs of 20 arm-rounds, the forced-redraw runs, the
  seed-pinning checks, two shadow runs and the handoff check). Each server was stopped after
  use. No settings were written through
  the admin API.
- **`this repository`:** unchanged (`git status` clean). Kernel changes live in a clone,
  `$S/kernels`, and in the three patches. The two-stage patch touches one line of `draftq.py`
  (the drafter leaves its 4-bit head copy where the head finds it) and adds a block to the hook.
- **`the author's service repository`:** the A/Bs call `chat_bench.py` as `tools/ab_host.sh` does, so they appended about
  1,315 rows to the uncommitted `bench/results/chat-mlx-community--Inkling-2-Mini-oQ4e-mtp.jsonl`:
  about 650 before delivery (labels `base-r*`, `head300-r*`, `pre300-r*`, `e610-r*`, `prerb-r*`,
  `prerbgv4-r*`, `gv3-r*`, `gv4-r*`, `pre1-r*`, `both-r*`, `all-r*`, `gc-r*`, `v3-r*` to
  `v24-r*`, `warm-live`, `tr-live`) and 667 after it. Of those, 379 are A/B rows (`base-r*`,
  `h2-r*`, `h2x-r*`, `gv3-r*`, `gv4-r*`, `sampled-r1`, `greedy-r1`, and the short `normal-r1`,
  `a-r1`, `b-r1`, `same-r1`, `handoff-check`). The other 288 are not performance data: the shadow runs
  (`shadow-r*`, `shadow99-r1`, `shadowc-r1`, `shadowc99-r1`, `sh-r1`) ran three to five extra
  heads per cycle and read about 125 tok/s, and the forced-redraw arms (`all-r1`, `some-r1`,
  `m12-r1`) redrew cycles on purpose. Nothing else there was touched.
- **A deletion of my own data.** I started the first two-stage A/B with `rm -rf $S/ab-head2`
  in front of it, reusing a folder name without looking at what it held. That deleted the raw
  files of the second host A/B (arms base, prerb, gv4, gv3, prerbgv4). The machine has no
  snapshot or backup of them. What survives is in `$S/ab-head2` with a README: the command and
  both analysis outputs as printed at the time, and the 120 per-request rows from the bench
  history. I re-ran the gate-visit arms (`$S/ab-gatevisit`), and they agree with the first run.
  The prerb arms of that A/B had fallen back to the stock path and were not re-run.
  `ab_fable.sh` now refuses an output folder that already holds results.
- **Secrets and network:** the API key was read only by `chat_bench.py`; nothing was uploaded.
  I made no web requests.
- **`astra-scratch/`:** another agent's folder, written between 13:42 and 13:48 and paused
  since (no file newer than 13:48 when I finished). My first GPU run started at 13:57, so the
  two did not overlap. I read its checkpoint note once to check that; I used nothing from it
  and changed nothing in it.

## 8. Reproduce

Interpreter `PY=~/.local/share/uv/tools/omlx/bin/python`, `S` as above. One GPU job at a time.

```bash
# trace of the production settings, then where the idle sits
cd this repository && source tools/live_env.sh
OUT=$S/trace-live PROBE=4 tools/trace_prod.sh live INKLING_PROBE_EVENTS=$S/trace-live/ev
$PY -I $S/analysis/gap_timeline.py $S/trace-live/tr-live-prose $S/trace-live/ev
$PY -I $S/analysis/cb_profile.py $S/trace-live/tr-live-prose $S/trace-live/ev

# host A/Bs (15 minutes each), then the adjusted analysis
OUT=$S/ab-vdelay RUNS=2 PROBE= $S/tools/ab_fable.sh 3 'base:FABLE_HEADLOG=1' \
  'v3:FABLE_HEADLOG=1 FABLE_VDELAY=3:200' 'v6:FABLE_HEADLOG=1 FABLE_VDELAY=6:200' \
  'v12:FABLE_HEADLOG=1 FABLE_VDELAY=12:200' 'v24:FABLE_HEADLOG=1 FABLE_VDELAY=24:200'
OUT=$S/ab-head4 RUNS=2 PROBE= $S/tools/ab_fable.sh 3 'base:FABLE_HEADLOG=1' \
  'gc:FABLE_HEADLOG=1 FABLE_GC=freeze' 'prerb:FABLE_HEADLOG=1 FABLE_PRERB=1' \
  'both:FABLE_HEADLOG=1 FABLE_PRERB=1 FABLE_PRESTART=1' \
  'all:FABLE_HEADLOG=1 FABLE_PRERB=1 FABLE_PRESTART=1 FABLE_GC=freeze'
$PY -I $S/analysis/ab_adjust.py $S/ab-head4 base

# bit-identity of the two host prototypes (load the model)
$PY -I $S/tests/test_prerb.py 1024 30 --time
$PY -I $S/tests/test_prestart.py 1024 30

# GPU time per block by submission mode
$S/tools/trace_blocks.sh $S/trace-blocks3 3 3

# in-chain prices, from the clone (the patch applied): attention, long context, empty grids, 4-bit head
cd $S/kernels
K=${LIVE_KERNELS%,overlap},overlap
CHAIN_ALT=1 $PY -I chaincost.py --rows 3 --rounds 2 --targets sdpad --tiny "" --kernels $K
CHAIN_CTX=11000 $PY -I chaincost.py --rows 3 --rounds 2 --targets sdpas,sdpaf --tiny "" --kernels $K
CHAIN_ALT=1 $PY -I chaincost.py --rows 3 --rounds 2 --targets k1g,k2e,projA2,lmhead --tiny "" --kernels $K
ROWS=3 $S/tools/inmodel_fable.sh 2 "live||" "hoist|INKLING_MOE_K2E_HOIST=1|" "lm|INKLING_MOE_K1G_LM=1|"

# two-stage LM head (3.1): kernels against the live head, the guard, the in-model price, the A/B
cd $S/kernels
$PY -I test_head2.py 60
$PY -I test_head2_guard.py
$PY -I $S/tests/head2_price.py --rows 3 --rounds 8 --blocks 100 --variants stock,screen,thr:4096,two:4096
FABLE_REPO=$S/kernels OUT=$S/ab-twostage-3 RUNS=2 PROBE= $S/tools/ab_fable.sh 4 'base:FABLE_HEADLOG=1' \
  'h2:FABLE_HEADLOG=1 INKLING_HEAD2=4096' 'h2x:FABLE_HEADLOG=1 INKLING_HEAD2=16384'
$PY -I $S/analysis/ab_adjust.py $S/ab-twostage-3 base
FABLE_REPO=$S/kernels OUT=$S/ab-twostage-edit RUNS=4 PROBE= CB_ARGS="--prompts edit --max-tokens 4096" \
  $S/tools/ab_fable.sh 4 'base:FABLE_HEADLOG=1' 'h2:FABLE_HEADLOG=1 INKLING_HEAD2=4096'
# the redraw path, forced: every cycle fails the certificate (INKLING_HEAD2_MARGIN=100), or some (12)
FABLE_REPO=$S/kernels OUT=$S/ab-twostage-redraw2 RUNS=1 PROBE= CB_ARGS="--prompts prose,code --max-tokens 400" \
  $S/tools/ab_fable.sh 1 'normal:INKLING_HEAD2=4096' 'm12:INKLING_HEAD2=4096 INKLING_HEAD2_MARGIN=12' \
  'all:INKLING_HEAD2=4096 INKLING_HEAD2_MARGIN=100'
# both heads on live cycles with the same seed (30 minutes; the exact head stays live)
FABLE_REPO=$S/kernels OUT=$S/shadow-live RUNS=12 PROBE= $S/tools/ab_fable.sh 4 \
  "shadow:FABLE_HEADLOG=1 FABLE_SHADOW=exact,256,1024,4096,16384 FABLE_SHADOW_OUT=$S/shadow-live/cycles.jsonl"
$PY -I $S/analysis/shadow_summary.py $S/shadow-live

# offline (CPU; not during an A/B)
cd this repository
$PY -I $S/analysis/gate_signal.py ~/src/inkling-research/cap-depth3-big --trees 100
$PY -I $S/analysis/depth0.py ~/src/inkling-research/cap-depth3-big 1.25
# two-stage head fidelity (loads the model: a minute of GPU, then CPU; not during an A/B)
STEP=rows $PY -I $S/tests/head_twostage.py 400 3   # TEXT=file for another text; SCREEN_BITS=3|2 for other screens
```

## 9. Caveats

- **Tracing changes the thing traced.** Section 2.1's idle figures describe the traced server.
  The untraced claims rest on the A/Bs in 2.3 and 2.4, not on the trace.
- **GPU busy time in a trace may also be inflated.** The synced block benchmark shows 11.84 ms
  busy per block traced and 11.7 ms in total untraced. I therefore do not claim the untraced
  idle is zero, only that no host-side change recovered any.
- **Three rounds.** The A/B effects are from 3 rounds x 2 runs (4 for `ab-head3`); the stated
  errors are regression standard errors and do not include the arm-order effect noted in
  section 6.
- **The capture predates the shortlist.** `cap-depth3-big` has the old q; DATA.md says the
  target side is unchanged and tokens per cycle within noise. The gate table should be redone on
  a fresh capture before anything is built on it.
- **Two-stage head.** The speed is from four A/Bs (the four chat prompts and the edit prompt)
  at temperature 1.0 and top-p 0.95. Fidelity is from 2,400 teacher-forced rows of two texts (and the first run's
  300) at 1k to 2k context on an exact top-M set, from 540 rows through the real kernels, and
  from the same-seed comparison on 110,656 live cycles of the four chat prompts (English,
  temperature 1.0, top-p 0.95 and 0.99). Other prompts, languages and temperatures are not
  covered.
- **Kernel experiments.** I tried two expert-kernel variants and stopped; that is two data
  points, not a survey. The owner's notes cover this ground far better than I can.
- **Temperature.** Everything is at temperature 1.0, top-p 0.95.

## 10. Files

All under `$S` = `~/src/inkling-research/wave-beta/fable-scratch/`.

| Path | What |
|---|---|
| `hook/sitecustomize.py` | Runs the repo's hook, then the switches below. Put `hook/` first on `PYTHONPATH` (`tools/side_fable.sh` does) |
| `hook/fable_probe.py` | `FABLE_HEADLOG`, `FABLE_DELAY_US` / `FABLE_DELAY_AT`, and the per-request gate-mix line |
| `hook/fable_vdelay.py` | `FABLE_VDELAY=visit:us` |
| `hook/fable_prerb.py`, `hook/fable_prestart.py`, `hook/fable_gc.py` | The three host changes of 2.4 |
| `hook/fable_shadow.py`, `analysis/shadow_summary.py` | Shadow heads on live cycles with the cycle's own seed, and their summary (3.1) |
| `hook/fable_seed.py` | Pinned seeds and a per-request digest; shows that responses do not repeat (section 6) |
| `tests/test_prerb.py`, `tests/test_prestart.py` | Bit-identity tests, with outputs |
| `tests/block_modes.py`, `tests/head_twostage.py`, `tests/draft_block_bench.py` | Block modes for tracing; two-stage head fidelity; drafter timing by block size |
| `kernels/head2.py`, `kernels/test_head2.py`, `kernels/test_head2_guard.py` | The two-stage head (3.1), its bit-identity and certificate test and its guard test, in the clone |
| `tests/head2_price.py`, `tests/test_head2.out`, `tests/head2_v1.py.txt` | In-model pricing of head variants; the test's output; the first rescoring kernel, for the record |
| `tools/ab_fable.sh`, `tools/side_fable.sh`, `tools/inmodel_fable.sh`, `tools/trace_blocks.sh` | Runners |
| `analysis/ab_adjust.py`, `gap_timeline.py`, `cb_profile.py`, `trace_blocks.py`, `gate_signal.py`, `depth0.py`, `ev_dump.py` | Analysis |
| `patches/chaincost-alt-ctx.patch` | Cost-tool additions; worth merging |
| `patches/moe-dead-experiments.patch` | K2E hoist and K1G lane-major, both behind switches, both slower; for the record |
| `patches/head2-two-stage.patch` | The two-stage head: `head2.py`, one line in `draftq.py`, its switch in the hook, two tests. Applies to `ab68831`; tests pass |
| `kernels/` | Clone of the repo at `ab68831` with the three patches applied |
| `ab-head1`, `ab-head3` .. `ab-head5`, `ab-vdelay`, `ab-smoke` | Host A/B folders (`res-*`, `side-*.log`) |
| `ab-head2`, `ab-gatevisit` | The record of an A/B whose raw files I deleted (README inside), and the re-run of its gate-visit arms |
| `ab-twostage-3`, `ab-twostage-edit` | Two-stage head, final code: the A/B on the four chat prompts (both settings) and on the edit prompt |
| `ab-twostage-1`, `ab-twostage-2` | The two earlier A/Bs, before the certificate |
| `ab-twostage-smoke`, `ab-twostage-guard`, `ab-twostage-final`, `ab-twostage-redraw`, `ab-twostage-redraw2` | Short runs: the switch, the guard, the hook wiring, and the forced redraws before and after the next-block fix |
| `shadow-live`, `shadow-top99`, `shadow-check`, `shadow-check2` | Same-seed shadow runs (`cycles.jsonl`, `summary.txt`): the main one, top-p 0.99, and two short validation runs |
| `shadow-cert`, `shadow-cert99`, `seed-check`, `seed-check2`, `seed-check3` | The certificate on live cycles at top-p 0.95 and 0.99; the seed-pinning checks |
| `handoff-check` | The handoff steps followed on a fresh clone with only the patch applied: test output, side-server log |
| `trace-live/`, `trace-blocks3/` | Traces, exported tables, host events |
| `chain/*.txt` | Outputs of the in-chain and in-model runs |
