# inkling-kernels

[Inkling 2 Mini](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp) now decodes faster on
[oMLX](https://github.com/jundot/omlx) with Apple silicon. This repository is a runtime hook with Metal kernels for
verify forward, a leaner speculative (MTP) cycle, a scheduler for handling multiple requests, and new kernels plus a
drafter path for oMLX's batched MTP at 8-32 concurrent requests. The hook patches oMLX 0.8.5 when the
model starts. The output distribution matches stock oMLX, except for two arithmetic differences explained in
"Fidelity."

All figures are measured on one machine: a Mac Studio, M5 Ultra, 512 GB. If you run it on another machine, please
post your numbers in [this discussion](https://github.com/dkrisman/inkling-kernels/discussions/1).

## Results

Decode tok/s, `mlx-community/Inkling-2-Mini-oQ4e-mtp`, real chat requests through oMLX's
OpenAI-compatible API (temperature 1.0, top-p 0.95, reasoning on, 1,024 new tokens unless noted):

| Benchmark | Stock oMLX 0.8.5, MTP depth 2 | With this hook | Change |
|---|---:|---:|---:|
| Chat (code, prose, explain, ~11k-token context; 4 runs each) | 118.9 | **185.2** | +56% |
| Code suite (8 languages and tasks; 2 runs each) | 137.8 | **216.0** | +57% |
| Edit task (file in context, whole file back; 4,096 tokens; 4 runs) | 148.4 | **217.7** | +47% |
| Greedy (temperature 0; 2 runs each) | 125.1 | **178.9** | +43% |
| 2 concurrent requests, aggregate | 130-139 | **217-242** | +73% |
| 4 concurrent requests, aggregate | 194-202 | **234-250** | +22% |
| 8 concurrent requests, aggregate | 234-241 | **420-428** | +79% |
| 16 concurrent requests, aggregate | 283-287 | **615-631** | +118% |
| 32 concurrent requests, aggregate | 371-378 | **742-764** | +102% |

Both columns use oMLX 0.8.5 on a separate server with its own data folder, with arms
interleaved over two rounds.
For concurrency, `tools/concurrency_bench.py` runs chat prompts of 1,024 tokens each, four times per
level (showing the range and mean changes). The 8-32 hook results use oMLX's batched
predraft (`INKLING_NATIVE_PREDRAFT`, six runs per level), which the launcher enables. With the hook's predraft,
results were 406-413, 597-616, and 746-761. The edit task shows the most variation between runs (hook: 202-228,
stock: 139-165). For up to 4 requests, the hook runs each cycle on its own lane thread, sharing verify
forwards from 4 requests. With 5 or more, it batches requests using oMLX's batched MTP (6 and 7 requests
on 0.8.4: about 320 and 355 tok/s, compared to about 256 and 261 on lanes), using one [B, 3] verify forward for
all. The hook replaces most of this step: verify attention, experts, attention projections, and the router use the
hook's kernels. Next blocks are drafted before acceptance is read (on 0.8.5, oMLX's own predraft is left off for
this model's drafter, and the hook turns it on). The drafter's tail, ring writes,
attention, and (on 0.8.4) acceptance run once per batch instead of per request. Beyond 32 requests,
total throughput stopped increasing on 0.8.4 (around 690 tok/s) and each stream slowed, so the launcher
limits concurrency to 32.

Here's how the time is spent (oMLX 0.8.5, GPU-synced phases): For a single request, a verify forward of 3 rows
takes 11.1 ms (stock: 14.3 ms), drafting the next block takes 2.5 ms, and each cycle commits about 2.05 tokens. For
batched steps at 8, 16, or 32 requests, the costs are 39, 49, and 67 ms, respectively. At 32 requests, the [32, 3] verify
forward takes 52.5 ms, acceptance takes 3.5 ms, drafting the next blocks takes 9.0 ms, and the per-request cycle
code, rollback, and adoption take 2.0 ms. Each request commits about 2.06 tokens per step. `NOTES.md` contains the full
record, with 139 numbered entries for every A/B test, including unsuccessful attempts.

## Fidelity

- **Bit-identical** to the paths they replace: the expert kernels K1N, K1G and K2E, attnfuse, overlap,
  the host diet, and a verify block the depth gate narrows (`tests/test_depthgate.py`).
- **Distribution-exact:** the drafter changes, the acceptance kernels and the depth gate only change what is
  proposed; acceptance keeps the target distribution (`tests/test_accept.py`, `tests/test_draftfuse.py`).
- **Not bit-identical (summation order):**
  - Several fused kernels reduce in a different order. Teacher-forced on stock's greedy output (256 steps), KL
    against stock is 1.80e-3 with 100% top-1 agreement; stock's own batched-vs-step difference on the same
    tokens is 1.53e-3 with 99.2% (oMLX 0.8.5; the same on 0.8.4).
  - On human-written passages in 9 languages, the stack sits at stock's own batched-vs-step floor: median KL
    0.74-1.12x the floor, and as many single-position spikes (40 against 42; 0.8.5; the same on 0.8.4).
- **Two-stage LM head** (`INKLING_HEAD2`): a 4,096-token shortlist first, with the exact head when the
  shortlist can't certify the sampled token. In 109k same-seed cycles, no outcome differed.
- **Concurrent requests at temperature 0** aren't bit-identical to the same request alone, even in stock oMLX. A joined request passes through oMLX's ordinary join steps, which split at near-ties.
- **Shared verify forwards** (4+ concurrent requests): each request's logits are those of its own verify,
  except that 2-4-row blocks alone use a different expert kernel (K1G) than a shared block (K1W). The two
  differ in rare one-ulp flips.
- **The batched path** (5+ requests): the verify attention kernel is bit-identical to oMLX's at oMLX's key
  chunk; split-K experts, the router and loop-message matmuls, fused and wide-row projections and 256-key
  full-attention chunks reduce in other orders (the one-kernel router matmul is closer to float64 than MLX's own
  FP32 matmul). Each was checked teacher-forced against the same requests run alone: KL
  0.9-1.7e-3, in the range of stock's own batched-vs-alone difference, 1.1-2.4e-3.
  Re-checked on 0.8.5 (18 blocks at 16 and 32 requests): every switch moves the logits no more than batching
  does (1.3-2.1e-3 against 1.6-2.9e-3), and the whole batched stack is 1.6-1.9e-3 from each request run alone. The batched drafter changes only
  the proposals; each request's q is reported exactly, and batched acceptance gives the same packets as
  per-request acceptance with the same seeds.

## Requirements and caveats

- **oMLX 0.8.5** (MLX 0.32.5), the version the numbers above are measured on. 0.8.4 also works: the
  same speed for single requests, 5-12% slower at 8-32 concurrent requests. 0.8.6rc1 runs level
  with 0.8.5. The hook monkeypatches oMLX internals;
  `tools/patch_sites.py` lists the 73 attributes it touches. Another oMLX version needs a port; `NOTES.md` describes the
  last one.
- **Inkling 2 Mini only**, BF16 activations, MTP fixed depth 2. Inkling 2 Small needs a port.
- **Tuned for an M5 Ultra.** Threadgroup sizes and row tiling are optimized for its GPU. On other Apple GPUs, you
  may see smaller gains or even losses until they are re-tuned. No measurements have been done on M3, M4, or
  Max/Pro chips.
- The kernels cover batch-1 verify blocks of up to 16 rows (and 16-row prefill chunks). Concurrent requests
  run as separate cycles or as shared forwards of up to 16 rows. Anything else falls back to oMLX's own
  path, as does any request the hook doesn't recognize.
- From 5 concurrent requests the hook uses oMLX's own batched MTP (`INKLING_CONC_BATCH=5`) with the batched-path
  switches in the launcher. There, the depth gate, two-stage head, and shared forwards are idle, and each
  step verifies two drafts per request.

## Long contexts (optional, off by default)

Inkling 2 Mini's full-attention layers keep about 33 KB of keys and values per context token: a 738k-token prompt
holds 24.5 GB of cache beside the 16.5 GB model. `kvpack` stores that cache as 4-bit records and reads them in
place, in decode, verify and prefill. It is **not exact**: the attention of a long request reads quantized keys
and values. The example launcher leaves it off and has one commented block that turns it on.

- **What is packed.** A request whose prompt reaches `INKLING_KV_PACK_MIN` tokens (32,768 by default; the author
  runs 8,192). Shorter requests keep oMLX's cache and paths bit for bit, and the newest 1,024 rows of a packed
  request stay exact.
- **What it gives.** Single requests on oMLX 0.8.6rc1 as released, with this path alone and nothing else of the
  hook, one run per cell, dense -> packed:

  | Prompt tokens | 67k | 187k | 738k |
  |---|---:|---:|---:|
  | Backbone time per MTP cycle (ms) | 20.1 -> 18.2 | 24.2 -> 19.6 | 47.4 -> 28.9 |
  | Footprint in decode (GB) | 19.1 -> 17.6 | 23.2 -> 19.7 | 41.0 -> 24.8 |
  | Restore from the prompt cache, footprint peak (GB) | 21.6 -> 18.0 | 35.3 -> 18.8 | 65.7 -> 25.0 |

  On disk the KV blocks of the three prompts take 6.6 GB against 22.7 GB. Prefill speed and short requests are
  unchanged.
- **What it costs.** Measured on the public model's own held-out text, against the unquantized cache.
  On prompts of 8,192+ tokens the next token agrees 97.1% of the time and the next-token distribution differs by
  0.025 in total variation. On the same sequences oMLX's own 8-bit KV setting reads 97.5% and 0.019, and this
  repository's other kernels with nothing packed read 97.4% and 0.021 (a different rounding order alone moves
  this measure that far). Draft acceptance on 50k-token contexts is unchanged (-0.25% +- 0.97). Codes planted in
  long text were recalled 16 of 16 times at 100k tokens, 236 of 264 at 400k and 13 of 16 at 880k, against 16 of
  16, 250 of 264 and 14 of 16 unpacked. The difference at 400k is two replies of 33 that used their
  whole token limit reasoning and never answered, which no unpacked reply did; in replies that answer, packed
  and unpacked miss alike (4 of 240 codes against 6 of 256).
- **Limits.** It needs an M5 (it runs oMLX's tensor-unit kernels). One model family is tested. A short request
  that shares a prefix first stored by a long one would restore those rows quantized; `INKLING_KV_SHORT=exact`
  makes it prefill them instead.
- **Two prompt-cache changes** go with it and also work without it. They change what is stored, not how anything
  is computed: `INKLING_STORE_TAIL=1` ends a stored conversation at the prompt, so the next turn reuses all of
  it, and `INKLING_SNAP_EVERY=8` keeps fewer sliding-window snapshots on disk. `INKLING_SNAP_EARLY=4,5,6,7` adds
  back the ones at 8,192 to 14,336 tokens, so a request that branches there restores as without the thinning
  (0.63 GB more per long conversation).

## Install

1. **oMLX 0.8.5 in its own environment** (Python 3.12; 0.8.4 also works), from the release wheel on oMLX's GitHub releases
   page:

   ```bash
   python3.12 -m venv ~/omlx-0.8.5 && ~/omlx-0.8.5/bin/pip install omlx-0.8.5-*.whl
   ```

2. **This repository**, anywhere. Nothing to build (`native/` is an optional experiment):

   ```bash
   git clone https://github.com/dkrisman/inkling-kernels
   ```

3. **The model:** `mlx-community/Inkling-2-Mini-oQ4e-mtp`, which oMLX downloads or finds in the Hugging Face
   cache.

4. **The drafter checkpoint the numbers use** (Apache-2.0, 0.64 GB): a fine-tune of Intuit's DSpark weights
   ([intuit/Inkling-2-Mini-dspark](https://huggingface.co/intuit/Inkling-2-Mini-dspark), +3.3% over the bundled
   drafter) that is level with Intuit's on short prompts and +2.7% on prompts of 1,024+ tokens.
   One checkpoint for every prompt:

   ```bash
   hf download algr-net/Inkling-2-Mini-dspark-long-algr long_trunk.safetensors \
     --local-dir ~/models-intuit/Inkling-2-Mini-dspark-long-algr
   ```

   The launcher checks `$INKLING_WEIGHTS` (default is `~/models-intuit`). If it's not set, oMLX uses its
   bundled drafter. The tables here use Intuit's checkpoint plus this one for long prompts; using just this one
   gave similar results. Intuit's checkpoint still works with `INKLING_DSPARK_WEIGHTS`.

5. **Run** (loopback, port 8000):

   ```bash
   OMLX_BIN=~/omlx-0.8.5/bin/omlx examples/omlx-inkling.sh
   ```

6. **Set the model's MTP to fixed depth 2** once, in oMLX's admin UI or through its API:

   ```bash
   curl -X PUT -H "Authorization: Bearer $OMLX_API_KEY" -H 'Content-Type: application/json' \
     -d '{"mtp_enabled": true, "mtp_fixed_depth": 2}' \
     http://127.0.0.1:8000/admin/api/models/mlx-community--Inkling-2-Mini-oQ4e-mtp/settings
   ```

   The depth gate then widens a cycle to 3 drafts or narrows it to 1 per cycle.

When the hook installs, the server log shows `inkling-kernels: ...`. If something fails, it prints
`[inkling-kernels] hook disabled: ...` and oMLX runs the standard version.

## Measuring

```bash
OMLX_URL=http://127.0.0.1:8000 python3 bench/chat_bench.py mlx-community--Inkling-2-Mini-oQ4e-mtp mylabel --runs 4
```

- `bench/chat_bench.py` reads the API key from `$OMLX_API_KEY` or `~/.config/omlx/api-key`, and appends
  JSON lines to `bench/results/`. Prompt sets are selected with `--prompts` (`edit`, `codesuite`, ...).
- Its long-context prompt here is built from this repo's `NOTES.md`. The published runs used a private
  repository instead, so long-context figures will be close but not equal.
- `tools/concurrency_bench.py`, `tools/short_request_bench.py` and `tools/join_bench.py` measure concurrent
  requests.
- Standalone, without a server: `decode_bench.py` (verify-block timing) and `tools/check_logits.py`
  (teacher-forced KL against stock, with the batched-vs-step floor). Run them with oMLX's Python after
  `source tools/live_env.sh`, which sets the production switches and `OMLX_PY` (the Python beside `OMLX_BIN`).
- `tools/side.sh` starts a second server on port 8011 with its own data folder, for A/Bs that leave a
  running server alone.

Evaluate changes using interleaved A/B tests in the full configuration, not just microbenchmarks. Many dead
ends in NOTES seemed promising in isolation but didn't hold up.

## How it works

| Piece | Files | What it does |
|---|---|---|
| Expert kernels | `moe.py`, `moe_dd.py` | NVFP4 / affine-4 expert matmuls decoded in registers, at stock rounding points, shared across verify rows |
| Input stages | `preproj.py`, `fullproj.py` | Sliding- and full-attention input projections as two kernels each |
| Post-attention chain | `postmix.py`, `attnres.py` | Short conv, unit RMS, residual mix, mlp_norm, router and top-k as one 16-threadgroup-per-row kernel |
| Loop controllers | `loopmix.py` | The looped layers' controller messages in two kernels, with a split-sum up projection |
| Attention | `attnfuse.py`, `vattn.py` | Epilogue writes SDPA's inputs and appends K/V in place; verify rows as heads with per-row sinks |
| Graph submission | `overlap.py` | Submits partial graphs while the verify forward is still being built |
| Drafter and acceptance | `draftfuse.py`, `draftshort.py`, `draftq.py`, `accept.py`, `head2.py` | A shorter drafter tail, exact stochastic acceptance in four kernels, two-stage LM head |
| Depth gate | `depthgate.py` | Picks 1-3 drafts per cycle from the drafter's confidence after the second layer visit |
| Concurrency | `omlx_hook/conc.py` | `INKLING_CONC=cycles:N:K`: each request's cycle on its own thread and MLX stream; `INKLING_CONC_SHARED=4`: 4+ requests verify in shared forwards, groups of lanes taking turns; `INKLING_CONC_BATCH=5`: oMLX's batched MTP from 5 requests; `exppad.py` (`INKLING_EXPERT_PAD=300`): mid-sized batches' experts on oMLX's batched path |
| Batched verify | `batchkern.py`, `batchattn.py`, `expsplit.py`, `rowsplit.py`, `rowmm.py`, `projfuse.py`, `projwide.py` | oMLX's [B, 3] verify forward: attention sharing each K/V tile across a block's rows, split-K NVFP4 experts, one-kernel FP32 router and loop-message matmuls, one 8-bit launch for an attention layer's projections (a wide-row kernel from 48 rows) |
| Batched drafting and acceptance | `nativepre.py` (0.8.5), `bpredraft.py` (0.8.4), `draftbatch.py`, `draftvec.py`, `draftattn.py`, `accept.py` | The batch's next blocks drafted before acceptance is read (oMLX 0.8.5's own predraft with its gate for the DSpark drafter lifted; the hook's on 0.8.4); the drafter's fused tail with a sparse q for all requests; ring writes as one scatter per layer; the drafter's attention as one kernel; acceptance for all requests in one launch per kernel (inside bpredraft on 0.8.4; on 0.8.5 `INKLING_NATIVE_ACCEPT`, off: level there) |
| Shared forward | `sharedfwd.py` | Several requests' verify blocks in one forward, each on its own cache: experts and projections read once for all, attention and convs per request |
| Drafter checkpoints | `draftw.py` | Load another DSpark checkpoint under the same model id |
| Packed KV cache (optional) | `kvcore.py`, `kvcore_ref.py`, `kvattn.py`, `kvprefill.py`, `kvpack.py`, `kvdisk.py` | Full-attention keys and values of long requests as 4-bit records with an exact 1,024-row tail, read in place in decode, verify and prefill; packed prompt-cache blocks |
| Prompt cache (optional) | `storetail.py`, `snapthin.py` | A stored conversation that ends at the prompt; fewer sliding-window snapshots on disk |
| Prefill (optional) | `prefillbuf.py` | `INKLING_PREFILL_BUF_MB=50`: a prompt's prefill evaluated visit by visit under MLX's own command-buffer cap, so the raised caps apply to decoding only |
| Prefill (optional) | `packfill.py` | `INKLING_PACK_PREFILL=1`: requests that wait together with 64 to 768 uncached tokens each share one prefill forward (oMLX's packed prefill, which the release does not have for this model); each request's cache is bit-identical to its own prefill. For bursts on an otherwise quiet server; beside long conversations in prefill it costs a few tenths of a second per request |
| Prefill (optional) | `stallcap.py` | `INKLING_STALL_MS=250`: while requests decode, a prefill chunk is sized for that pause at the rate measured at the request's own context. Running streams stall less and short requests start sooner during a long prefill; the long prompt itself starts 12-32% later |
| Requests (optional) | `joinfast.py` | `INKLING_JOIN_FAST=1`: a chat request joins the scheduler step that is about to start instead of waiting out a whole one, a chain of decode steps ends for an arriving request, and the lanes run one cycle per step while one arrives. First token of a cached request beside 1 / 2 / 4 / 8 running ones 0.14 / 0.19 / 0.27 / 0.30 s instead of 0.30 / 0.32 / 0.49 / 0.38 s, throughput unchanged; it checks oMLX's request path at start and stays off on a release that changed it |
| Requests (optional) | `joindirect.py` | `INKLING_JOIN_DIRECT=1`: a request that joins one to three running ones is taken into the lanes as it is: the running requests keep their draft state and their own caches, and the new one starts with one forward of its own, where oMLX restarts every row together. With the row above, first token of a cached request beside 1 / 2 / 3 running ones 0.11 / 0.15 / 0.18 s instead of 0.14 / 0.19 / 0.27 s, the running requests pause 10-45 ms less, and at temperature 0 48 of 54 replies equal the reply the request gives alone instead of 16; nothing changes beside four or more (a join that makes five requests is oMLX's batched mode). `INKLING_JOIN_DIRECT=all` does the same there: beside 4 / 8 / 12 running requests the first token comes after 0.25 / 0.29 / 0.36 s instead of 0.32 / 0.34 / 0.42 s, the running requests' longest pause at a join is 170 / 183 / 220 ms instead of 244 / 260 / 337 ms, and of five new requests arriving together beside 8 running ones the median has its first token after 1.20 s instead of 1.56 s. It patches oMLX's batch join and stays off, with a line in the log, on a release whose batch generator changed |
| Requests (optional) | `joinsettle.py` | `INKLING_JOIN_SETTLE=1`: when a request joins a decoding batch or leaves it, the batch's sliding-window states (80 arrays, 1.2 GB for 13 requests of 570 tokens) are written once, into a buffer with room, where oMLX allocates them up to three times, and MLX's buffer pool is kept (up to 16 GB, `INKLING_JOIN_SETTLE_POOL_MB`) where oMLX empties it after every layer, after every finished request and while it admits one. The rows hold the same keys in the same order. Beside 4 / 8 / 12 running requests a short cached request's first token comes after 0.19 / 0.23 / 0.28 s instead of 0.25 / 0.29 / 0.35 s, a leaving row holds the others up for 105 ms instead of 164 and the cycle after it takes 36 ms instead of 73, and a burst of five new requests beside eight is done in 3.4 s instead of 3.9; the process's memory peak in the soak is 7 GB higher. Needs `INKLING_CONC`. `INKLING_JOIN_SETTLE=all` adds `keep`: the buffers a join or a leaving row retires are kept by the module (up to 8 GB, `INKLING_JOIN_SETTLE_KEEP_MB`) and the next one writes into them in place, because oMLX has to empty the pool every 1,024 generated tokens: a join's cache extend beside eight requests takes 6.5 ms instead of 50, a short request's first token beside 8 comes 0.03 s sooner again, and the process's peak in the soak is another 6-10 GB higher |
| Requests (optional) | `nativepre.py`, `draftbatch.py` | `INKLING_NATIVE_MIXED=1`: a batch that holds requests at temperature 0 and sampled ones together keeps the one host read and the batched predraft. oMLX's batched step has a branch for a block of greedy requests and one for a block of sampled ones; a block of both runs row by row, 49-56 ms a cycle beside eight requests instead of 36, for as long as the odd request is there. Here every row's packet is built by its own rule and all are read at once; a greedy row's result and a sampled row's draws are the row path's. With `INKLING_JOIN_SETTLE=all`: a short request at temperature 0 beside 8 / 12 sampled ones gets its first token after 0.18-0.19 / 0.20-0.21 s instead of 0.23-0.25 / 0.28 s, a burst of five beside eight is done in 2.6 s instead of 3.3-3.4, and in a soak of both kinds the short replies run at 34-36 tok/s per request instead of 28-30 (one pair of runs). Needs `INKLING_NATIVE_PREDRAFT=1` and `INKLING_DRAFT_BATCH=1`; rows with logits processors keep the row path |
| Requests (optional) | `startdirect.py` | `INKLING_START_DIRECT=1`: a request's first block is drafted from its prompt. oMLX starts every request by running its first sampled token through the model alone, a forward of one row that every running request waits through (28 ms beside eight); the block drafter drafts from the positions before its anchor and the prompt already holds them, so the request starts in the state a cycle that emitted one token leaves, and its first cycle verifies that token with the draft. A short request's first token beside 1 / 2 / 3 running ones comes after 0.07 / 0.09 / 0.13 s instead of 0.11 / 0.14 / 0.19-0.26 s, beside 8 / 12 after 0.12-0.13 / 0.15 s instead of 0.14-0.15 / 0.16-0.20 s; throughput is unchanged. oMLX's start stays where it is needed (no block drafter, a depth controller, logits processors, a first token on a commit boundary), and the switch stays off on a release whose start reads differently. Open: in soaks, a code asked on a prompt of 150k tokens or more was missed in 14% of the turns with the switch and 8.5% without (5 and 14 soaks; the misses come in streaks and the difference is not established), so leave it off where conversations grow that long |

The other top-level modules are optional pieces the hook can load (off by default) and helpers of the live ones.
Parked experiments are in `experiments/`; NOTES' "Tried, no gain" table says which, and why.

## Repository map

- `NOTES.md`: the experimental record, one entry per change or question, with the A/B behind it.
  Its opening section says how to read it.
- `research/`: the research rounds' reports and patches, distillation code, and `results/`, raw output
  cited by NOTES (one file per entry). An archive: `research/README.md` has the index.
  - Paths under `~/src/inkling-research/` in NOTES refer to the author's local scratch data (captures, raw
    logs), which isn't included.
- `tools/`: benchmarks, A/B drivers, probes, analysis. `tools/live_env.sh` sets the production environment for
  standalone tools.
- `tests/`: unit and fidelity tests, each a script. Run them from the repository root with oMLX's Python, e.g.
  `source tools/live_env.sh; $OMLX_PY -I tests/test_depthgate.py`. Most load the model; they need the GPU.
  `tests/run_all.sh` runs all of them with production's switches and prints one line per test.
- `experiments/`: kernels and paths that were measured and parked (off, not installed by the hook).
- `omlx_hook/`: the `sitecustomize` entry point oMLX loads through `PYTHONPATH`, and the concurrency scheduler.
- `data/`: drafter shortlists and gate cost tables the live path reads, and a pinned test text.

## License

Apache-2.0 (`LICENSE`); attribution in `NOTICE`. oMLX is Apache-2.0; MLX and mlx-lm are MIT.
