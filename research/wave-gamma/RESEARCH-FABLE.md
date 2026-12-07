FABLE, wave gamma. Question A (concurrent requests). Nothing proposed on B-E; two side observations for the owner are in section 7.

Base commit `88e30cf`. Patch: `fable-scratch/patches/0001-Wave-gamma-FABLE-concurrent-requests-keep-MTP-INKLIN.patch` (commit `54f0094` in the scratch clone `fable-scratch/inkling-kernels`). Everything is off unless `INKLING_CONC` is set. Production was not touched.

## 1. Summary

**The two-copy baseline is not beaten on aggregate speed by anything I built.** What I built beats it on its three listed downsides, in one process with one copy of the weights:

| Simultaneous requests | 1 | 2 | 3 | 4 | Short request during 2 long ones | Extra memory |
|---|---|---|---|---|---|---|
| Today (batch of 2+ loses MTP), measured | 187 | 115 (58) | 148 (50) | 178 (45) | 0.59 s | 0 |
| **`INKLING_CONC=slice`**, measured | 197 | 171 (89) | 171 (61) | 170 (45) | 0.61 s | 0 |
| **`INKLING_CONC=lanes:2`**, measured | 178 | 189 (100) | 180 (62) | 196 (52) | 0.57 s | 0 |
| Two copies, queued in each (E41, the baseline) | 192 | 238 (124) | | 244 (127, two wait) | waits for a long reply to finish (not measured by me; E40's queued finish times put it at ~5 s) | ~20 GB |

Aggregate tok/s (per stream), `tools/concurrency_bench.py`, side server at production settings, 2-3 rounds each. Single-request figures differ by round because the prompt mix rotates (178-197 is the same path in all three rows).

Where the larger numbers are, priced but not built:

- The GPU overlap that makes two copies work is available inside one process: two threads with their own MLX streams run two 3-row verify blocks in **16.6 ms** against 22.5 ms one after the other, bit-identical outputs (measured at block level). My `lanes` prototype only gets part of it (189 vs an estimated ~240) because acceptance, rollback and drafting still run serially on one thread.
- One shared forward for several requests costs far less per row than anything above once it runs in the fast paths: 4 requests x 1 row in a 4-row block is **12.5 ms** against 21.4 ms on today's batch path (measured proxy). That is an estimated ~300 tok/s at 4 requests with no MTP at all, and ~330-340 with depth-1 MTP on two lanes. It needs sequence-aware kernels.

Decision for the owner: `slice` or `lanes:2` can replace today's behaviour now for a +50-65% gain at 2 requests with no queueing and no second copy, but they give up ~20% aggregate against two copies. Running `INKLING_CONC=slice` inside each of two copies should give the copies' ~240 without their queueing (estimated, not measured: the brief limits side servers to port 8011).

## 2. Ranked ideas

| # | Idea | Gain at 2 / 4 requests (aggregate tok/s) | Effort | Fidelity | How sure |
|---|---|---|---|---|---|
| 1 | Cycle-level time slicing with private per-request caches (`INKLING_CONC=slice`) | 115 -> 171 / 178 -> 170; no queueing | built; ~0.5 day to review | each cycle is a single-request cycle; bit-identical at temperature 0 for a request nobody joins | measured in the server |
| 2 | Verify forwards on worker threads (`INKLING_CONC=lanes:2`) | 115 -> 189 / 178 -> 196 | built as a prototype; 1 day to harden | same as 1 (same check passes) | measured in the server |
| 3 | Whole cycle per lane (each request pinned to a thread and stream) | ~235-245 / ~240 | 2-4 days | same as 1 if no shared state is missed | block level measured (16.6 ms per pair); server figure estimated |
| 4 | Shared forward in the 4-row fast path, depth chosen per load ("batch gate") | ~255 / ~305-325 | 4-8 days of kernel work | exact per sequence; needs `test_batch.py`-style proof | cost curve measured on a proxy; tok/s estimated |
| 5 | 3 + 4 together (two lanes, each a shared 4-row block) | — / ~330-340; 8 requests ~400 | after 3 and 4 | as 4 | 8 rows on two lanes measured (19.1 ms); tok/s estimated |
| 6 | `slice` inside each of two copies | ~240 / ~240, no queueing | 5-minute test | as 1 | estimated |

Estimates use: aggregate = requests x tokens per cycle / (ms per round + 0.5). Tokens per cycle: 1.0 at depth 0, ~1.67 at depth 1 (1 + p(d1), 0.62-0.72), ~2.1-2.25 gated.

## 3. Pricing the batched verify (the brief's first test)

`fable_bxr.py` in the clone: B sequences prefilled with different texts (1,024 tokens), R-row verify blocks of real consecutive tokens through oMLX's verify wrapper, production kernel settings, median of 120-150 rounds.

```
cd ~/src/inkling-research/wave-gamma/fable-scratch/inkling-kernels && source tools/live_env.sh
~/.local/share/uv/tools/omlx/bin/python -I fable_bxr.py --b 2 --rows 3 --modes seq,pipe,batch,wide,thr --check --kernels $LIVE_KERNELS
```

ms per round for all requests' blocks (all measured; files `fable-scratch/results/bxr-sweep1.txt`, `thr-sweep1.txt`, `thr-sweep2.txt`, `pipe2-sweep1.txt`):

| Requests x rows | One after another | One thread, one sync (`pipe`) | Today's batch path (`batch`) | Two+ threads, own streams (`thr`) | One wide block, same row count (`wide`, proxy) |
|---|---|---|---|---|---|
| 2 x 1 | 17.2 | 15.1 | 17.1 | fails (see 6) | 10.0 |
| 2 x 2 | 19.8 | 17.6 | 20.3 | 14.2 | 12.6 |
| **2 x 3** | **22.5** | 19.8 | 23.3 | **16.6** | **17.2** |
| 2 x 4 | 25.3 | 22.3 | 26.4 | 19.1 | 20.2 |
| 3 x 3 | | 30.6 | | 24.3 | 22.9 |
| 4 x 1 | 34.0 | 27.5 | 21.4 | | 12.5 |
| 4 x 2 | 39.5 | 31.5 | 27.8 | 27.9 | 20.1 |
| **4 x 3** | **44.7** | 36.4 | 34.0 | 32.7 | **29.1** |
| 5 x 3 / 8 x 2 | | | | | 34.6 / 35.7 |
| 2 threads x 6-row / 8-row wide blocks | | | | 27.9 / 33.6 | (12 / 16 rows: 29.1 / 35.7) |

`wide` is a single sequence whose block rows are drawn from B different texts: it prices the fast paths at B x R rows with B streams' expert routing, but its attention reads one context, so it is a timing proxy, not a correct forward. Rows from two texts cost the same as rows from one (17.22 vs 17.26 ms): expert overlap between streams does not matter.

What this says:

- **The ceiling the brief asked about**: 2 x 3 rows in one forward is 17.2 ms and 4 x 3 is 29.1 ms on today's wide kernels. That is ~237 tok/s at 2 requests and ~284 at 4 (estimated): no better than two copies at 2, +16% at 4.
- **Today's batch path keeps no advantage with MTP on**: 23.3 ms for 2 x 3 against 22.5 sequential. Batched MTP needs kernel work before it pays.
- **Rows are the scarce resource under load, so depth should fall.** The 5th row costs 3 ms (15.5 vs 12.6 ms, E38's kernel-path change), so the best 2-request block is 2 x 2 at 12.6 ms (~255 tok/s), and at 4 requests 4 x 1 at 12.5 ms (~308) or 4 x 2 at 20.1 ms (~325) beat 4 x 3 (~284).
- **Threads with their own streams reproduce the two-copy GPU sharing in one process**: 16.6 ms for 2 x 3, saturating at 3 threads (24.3 ms for 3 x 3, the same per-row rate), as E41 found for a third copy. Outputs are identical to the sequential run in 248 of 248 blocks (`--check`: argmax ids and maximum logit per block).
- One thread driving two streams gains nothing over one stream (19.78 vs 19.76 ms): the overlap needs the graph builds to run on separate threads.

## 4. Idea 1: time slicing (`INKLING_CONC=slice`), built and measured

**Mechanism.** oMLX 0.8.3 already has a batch MTP mode that needs no ragged rollback: an "independent verify" host (`fused_batch.advance`) runs each request's own cycle on that request's cache. Inkling opts out only through `_omlx_drafter_single_row`. `omlx_hook/conc.py` sets the two flags, skips the batch path's pre-clips (the gate needs its third draft, copies their length), and fixes the one thing that made oMLX's generic path unusable: it extracts every request's cache from the merged batch cache and merges it back every cycle. With that, a sliced cycle cost 31 ms of verify instead of 12.6 and 2 requests ran at 68 tok/s aggregate (measured, `results/conc-slice2.txt`). The hook keeps each request's cache as a single-request cache between cycles and rebuilds the merged cache only when the batch leaves MTP. Every request keeps the batch-1 kernels, the gate, the two-stage head and copies.

**Numbers** (`results/conc-f-slice.txt`, `conc-slice4.txt`, `short-f-slice.txt`): table in section 1. Verify per cycle 12.46 ms against 12.6 for a single request. Requests finish at 11-12 s (two) where today both finish at 17.8 s.

**Test.** `ROUNDS=3 ../final_run.sh LABEL slice` from the clone (one GPU turn: side server with the clone as kernel tree, concurrency 1-4, short request, output check).

**What would kill it.** A join costs more than it does today (the merged cache is rebuilt once per join); not measured at 11k context, where that rebuild copies a larger KV bank.

## 5. Idea 2: verify forwards on lanes (`INKLING_CONC=lanes:N`), built and measured

**Mechanism.** On top of slicing, the requests of a round with equal draft counts hand their verify forwards to N worker threads, each with its own MLX stream. The depth gate's decision reads only the drafter, so it is taken before the forward and the block is a plain narrower block (bit-identical to the block the gate narrows, per `test_depthgate.py`, and without its two wide visits). The two-stage head runs in the lane; its threshold goes back with the logits. Acceptance, rollback and drafting stay on the generation thread, so no cycle state is shared between threads.

**Numbers** (`results/conc-f-lanes2.txt`, 3 rounds; `conc-f-lanes.txt` and `conc-lanes8.txt` agree within 2%): table in section 1. Per round of 2 requests (`side-lanes5.log`): forwards 15.2 ms, then 3.6 ms of head, acceptance, rollback and drafting done serially, 1.8 ms waiting for the drafters before the next forwards, 0.5 ms between rounds. The forwards overlap as at block level; the ~6 ms of serial tail is what separates 189 from ~240.

Three attempts to shrink the tail changed nothing (all measured, 2 requests): a stream per request for acceptance and drafting (200 vs 201 tok/s), the head in the lane (197), lanes handing back scheduled arrays so the generation thread works during the forwards (199).

**What is not production-ready.** `overlap.py` keeps its visit counter in a module global that two lanes now write; it only decides where partial graphs are submitted, never a value, but it should be thread-local before shipping.

## 6. Ideas 3-5: what the next step costs

**Idea 3, whole cycle per lane.** Pin each request to a thread and stream and run its entire cycle there. What I measured that it must respect:
- MLX streams are thread-local, and a compiled trace is bound to the stream of the thread that traced it: a single-row forward from a second thread fails with `There is no Stream(gpu, 2) in current thread` (`results/thr-sweep2.txt`). Blocks of 2+ rows run from any thread. A thread may wait on another thread's scheduled array but cannot evaluate an unscheduled one.
- oMLX's verify arming flags are already thread-local. Ours are not: `depthgate._CYC` and `_PENDING`, `head2._CYCLE`, `overlap._STATE`, and the drafter's single pending pre-draft slot all assume one cycle at a time.
- Kill test: the temperature-0 check below, then a same-seed shadow.

**Idea 4, a shared forward.** Private per-request caches remove the ragged rollback problem: each request rolls back alone, and only the forward is shared, which is oMLX's `mtp_verify_rows` hook. The kernels then need per-sequence conv state and per-sequence attention in `preproj`, `fullproj`, `attnfuse`, `postmix`, K2C/K2E and `vattn`; `loopmix`, `attnres` and the expert kernels already take batch x rows. The first slice worth building is batch x 1 row with MTP off (4 requests: 21.4 -> 12.5 ms), which needs no drafter, gate or rollback work.

## 7. Fidelity and two observations for the owner

**Temperature-0 output check** (`tools/concurrent_output_check.py`, 400 tokens, 3 prompts each alone twice, then 2 and 3 together with starts 0.7 s apart, 3 trials; `results/greedy-g-none.txt`, `greedy-g-slice.txt`, `greedy-g-lanes-fix.txt`; `greedy-g-lanes.txt` is lanes before the fix described below, 0 of 15):

| Mode | Concurrent outputs identical to the request alone |
|---|---|
| Today (production path) | 0 of 15 |
| `slice` | 3 of 15: the last-arriving request, 3 of 3 |
| `lanes:2` | 3 of 15: the last-arriving request, 3 of 3 |

Alone twice is always identical. A request that nobody joins later is bit-identical to its alone output in both new modes. Requests that are joined differ, at the same character in every mode including today's (code at 225), which points at oMLX's join steps (a joined request passes through its ordinary decode step), not at this patch; I did not prove that. Sampled requests were not shadow-tested: the replicator should run the same-seed shadow on `lanes:2`, since the gate decision moves and the head runs on another thread.

A bug this check caught and I fixed: lanes verified 3 drafts on a greedy request's first cycle where a single request clips to 2. That one 4-row block changed the text 400 characters later.

**Observation 1: `test_batch.py` fails on the unmodified repository** at `88e30cf` under `tools/live_env.sh`: worst KL 6.75e-2 against its 0.05 limit, top-1 36 of 36 (`results/test_batch-pristine.txt`; the clone gives the same figure). E30 recorded 1.1e-2. Not caused by this patch, which adds no kernel entry point.

**Observation 2:** today's production path fails the output check on every concurrent request (table above).

## 8. Checked and dropped

| What | Result |
|---|---|
| oMLX's independent-verify path as it ships (extract and merge per cycle) | 68 tok/s aggregate at 2 requests, slower than today's 115 |
| One thread, two MLX streams | 19.78 vs 19.76 ms for 2 x 3: no overlap without a second thread |
| Pipelining two requests' graphs on one stream | 19.8 vs 22.5 ms (+14%), superseded by threads (16.6) |
| A third lane or copy | 3 x 3 rows 24.3 ms: the same per-row rate as two |
| Streams per request for acceptance and drafting; head in the lane; scheduled handoff | 197-200 vs 201 tok/s at 2 requests |
| Batched MTP on today's batch path | 23.3 vs 22.5 ms for 2 x 3 |
| Expert sharing between streams | 17.22 vs 17.26 ms: none to exploit |

Not measured: 11k-context concurrency, memory (argued, not read from the process), a 4-round chat A/B for a single request with `INKLING_CONC` set (the single-request path is unchanged by construction), `slice` inside two copies.

## 9. For the replicator

```
git -C <fresh checkout of 88e30cf> am ~/src/inkling-research/wave-gamma/fable-scratch/patches/0001-*.patch
source tools/live_env.sh
INKLING_CONC=lanes:2 SIDE_PYPATH=<checkout>/omlx_hook tools/side.sh "$LIVE_KERNELS"     # or INKLING_CONC=slice
python3 tools/concurrency_bench.py LABEL --levels 1,2,3,4 --rounds 3
python3 tools/short_request_bench.py LABEL --long 2 --rounds 3
python3 tools/concurrent_output_check.py LABEL --stagger 0.7 --trials 3
```

`fable-scratch/final_run.sh LABEL none|slice|lanes:2` does all of it in one GPU turn. `fable-scratch/hook/` is the earlier measurement version of the same code (runs `slice1` to `lanes8`); it lacks the clip fix of section 7 and should not be used. Raw logs: `fable-scratch/results/` (`side-*.log` per server run, `conc-*`, `short-*`, `greedy-*`, `concurrency-rows-fable.jsonl`).
