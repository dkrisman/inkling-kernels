# Research wave gamma: synthesis

1 December 2026. Four reports against `88e30cf` (production at 180-181 tok/s chat mean, split-sum
kernel on): `RESEARCH-FABLE.md` (question A), `RESEARCH-NEON.md` (B, D), `RESEARCH-CARBON.md`
(C, E), `RESEARCH-ASTRA.md` (replication). Raw runs, clones and logs stay in
`~/src/inkling-research/wave-gamma/<name>-scratch/` (about 30 GB, most of it ASTRA's clones);
the patches are copied to `patches/`. Relative links in the reports point at that folder.

None of the agents changed the repo or production. Every GPU job went through `tools/gpulock.py`:
185 turns in all. The leak flag fired 15 times, all during side-server lifetimes, and the
AGXResource count was 8,825 at the end.

## 1. What reproduced

All figures below are ASTRA's independent runs on fresh clones of `88e30cf` unless marked.

| Item | Author's claim | ASTRA | Fidelity | Status |
|---|---|---|---|---|
| **NEON exact verify stack**: row-shared parallel `epi2` (`INKLING_ATTNFUSE_EPI2_SP=4 INKLING_ATTNFUSE_EPI2_TG=256`), `K1G-v2` (`INKLING_MOE_K1G_V2=1`), `K2EH-v3` (`INKLING_MOE_K2E_V3=1`) | -0.139 ±0.015 ms/cycle; chat +1.56% ±0.84 | **-0.137 ±0.010 ms/cycle; chat +1.85% ±0.84**; blocks -0.14 / -0.16 / -0.24 ms at 2 / 3 / 4 rows | **Bit-identical**: zero differing logits at 2/3/4 rows, narrowing 208/208, `check_logits` same as production | **Committed `7a44c1b`, off by default.** Ready to enable. |
| **NEON fast math** (`INKLING_MOE_K1G_FASTMATH`, `INKLING_LOOPMIX_FASTMATH`, `INKLING_OPROJ_FASTMATH`) on top of exact | -0.240 ms; chat +2.27% | -0.261 ms; chat +2.25% (+0.4 pp over exact) | **Not exact.** Verify KL vs production 0.8-2.7e-3; multilingual KL up on 4 languages, down on 4, Chinese top-1 -0.8 pp; **breaks 5-row narrowing (0/158) when combined with CARBON's full4** | In the commit, off. Owner's decision. |
| **CARBON 5-row verify cliff fix**: head2 at 5 rows, K1G up to 64 slots, single-launch A2 at 5 rows | 15.51 → 14.44 ms/block | 15.55 → 14.46 ms (-1.09) | Bit-identical (158/158, zero head bit differences) | Patch only; it pays only when 5-row blocks run (full4). |
| **CARBON full4 gate** (fourth draft after a two-cycle confidence streak) + 5-row fix + trunk routing | edit +6.60%, code +0.83%, chat +0.69% | edit **+3.65% ±1.96** pooled over two runs (+1.36%, +5.02%), code +2.40% ±1.11, chat +0.75% ±0.86 (prose -1.1%) | Exact (prefix-only gate, certified head) | Edit was overstated by ~3 pp; chat is flat. Hold (section 3). |
| **CARBON trunk routing alone**: prompts of 1,024 tokens or more draft with a grafted trunk (r4 transformer layers + the shipped Markov head), production gate | edit +4.1-5.0% (from earlier distillation runs) | **edit +6.01% ±2.65**; long-context offline +1.54% (live thresholds), modeled again at 1.74% after refit; graft rebuilt byte for byte | **Exact** (only proposals change); short prompts untouched by construction | Patch only. Best new single-request item after NEON exact; needs one chat A/B (section 2). |
| **FABLE `INKLING_CONC=slice`**: per-request cycles in a batch, each on its own single-request cache | 2 requests 115 → 171 tok/s | 114 → **172** (+50%) | Joined requests diverge at temperature 0 (1/15 identical); **production does the same (0/15)** | Patch only. Owner's decision (section 4). |
| **FABLE `INKLING_CONC=lanes:2`**: slice plus verify forwards on two worker threads | 115 → 189 | 114 → **195** (+70%); 196-201 at 4 requests | As slice; lane shadow: 4,632 cycles, zero missed certificates | Prototype: `overlap.py` keeps a module-global visit counter that two lanes write. Not shippable as is. |
| **Combined stack** (NEON exact + CARBON + slice) | — | chat **+1.73%**, code +1.75%, edit +4.82% | Exact; 158/158 narrowing | Gains do not add: on chat the combination is -0.12% ±0.81 against NEON exact alone. |

## 2. Recommended next steps

1. **Turn on NEON exact in production.** Set `INKLING_ATTNFUSE_EPI2_SP=4
   INKLING_ATTNFUSE_EPI2_TG=256 INKLING_MOE_K1G_V2=1 INKLING_MOE_K2E_V3=1` in
   the service script and `live_env.sh`. It is bit-identical, replicated to within 0.002 ms, and
   worth ~+1.8% chat. It needs a restart.
2. **Trunk routing.** Take only the routing parts of CARBON's patch: `draftw.py`
   `activate_long` and the hook line for `INKLING_DSPARK_LONG_WEIGHTS`. Move
   `r4Lay_intMkv.safetensors` (606 MB on disk) out of scratch to a durable place. Then run one
   side A/B, NEON exact against NEON exact plus routing, on chat (where only `longctx` routes)
   and on edit. Enable if edit holds and long context does not regress. It is exact, and it adds
   ~0.13 GB of resident drafter layers.
3. **Declined by the owner (1 Dec): fast math stays off.** **Leave fast math off** unless you accept a fourth non-exact switch, after `head2` and
   `loopmix_ups`. It adds ~0.4-1.5 pp on chat. If it is ever enabled, keep `K1G_FASTMATH` off
   whenever full4 is on (ASTRA conflict 2).

## 3. Held

**Update, 1 Dec:** shipped since: NEON exact (E42), trunk routing (E43), `slice` (E45, E46); the
`test_batch` failure explained (E44); fast math declined; full4 retested on top of routing and
dropped (E47, edit -3.5%). oMLX 0.8.4 (26 Nov) ships its own fused Inkling 2 kernels and batch MTP,
so the remaining items wait for a port to 0.8.4.


- **full4 + 5-row blocks.** Single-request gains are real on code and edit, but they do not add
  to NEON's on chat, and prose loses ~1%. FABLE's lane pre-gate parses a three-draft score at
  width four under full4 (ASTRA conflict 3). Revisit after routing ships, since a better long
  drafter feeds full4's streak.
- **Distillation for the long trunk** (CARBON idea 4): ~1,500 English code-edit sequences of
  2k-8k tokens, then train behind the router. CARBON measured +1.88% offline on long context for
  its 1,600-step run, and a live long-context latency of -2.94% ms/cycle, but tok/s rose only
  +0.42% (CARBON) / +2.07% (ASTRA). Worth doing after routing is in, as its own task.
- **Inkling 2 Small port** (CARBON idea 3). Its weights are on disk (341 GB) and it has a 5-layer
  DSpark drafter, which corrects E39. The ~1.5x estimate is not measured, and loading it beside
  production risks the wired-memory limit. Owner's call; it needs a maintenance window.
- **MLX / oMLX upgrade.** About 0% decode gain for ~2 days per oMLX minor version (CARBON's
  coupling audit). Stay pinned.

## 4. Concurrency (question A): the decision

Nothing in one process beats two copies on aggregate: the best was lanes at 195 tok/s against
the copies' 238 at 2 requests and 244 at 4. Slice and lanes do remove the copies' downsides:
no queueing (a short request finished in 0.51-0.56 s against ~5 s queued), no second 20 GB copy,
and one cache.

FABLE priced the routes to more:
- whole-cycle lanes, ~240 at 2 requests (block level measured: 16.6 ms against 22.5 ms for two
  3-row blocks);
- a shared forward through the fast paths with depth chosen per load, ~255 / ~305-325
  (estimated from a proxy; it needs sequence-aware kernels);
- both together, ~330-340 at 4 requests.

Output isolation fails for joined requests in every mode, including today's production path
(0/15 identical at temperature 0; alone-twice is always identical). The cause lies in oMLX's
join path and is not yet found (ASTRA did not reproduce FABLE's "last arrival is exact" pattern).
Slice does not make this worse.

Options:
- (a) slice in production now (+50% at 2 streams, no memory cost);
- (b) slice inside two copies (estimated ~240 with no queueing; untested);
- (c) leave concurrency as is and give whole-cycle lanes, the shared forward and the join-path
  divergence to a later wave.

## 5. Pre-existing problems the wave found

1. **`test_batch.py` fails on unmodified `88e30cf`**: worst KL 6.75e-2 against its 0.05 limit,
   top-1 36/36. E30 recorded 1.1e-2. FABLE, NEON and ASTRA all reproduced it, and NEON
   attributes it to `INKLING_LOOPMIX_UPS=4`. The batch path (2+ requests) is the only one
   affected. **Resolved (NOTES E44):** one knife-edge position that stock oMLX's own batched path
   moves more (0.186, top-1 flipped); the batch path is sound and the test is recalibrated.
2. **Concurrent requests are not isolated at temperature 0** in production (section 4).
3. **Multilingual teacher-forced KL in production** exceeds stock's batched-vs-step floor on
   German (0.0205 vs 0.0099), Spanish and Arabic (ASTRA's table). E39 tied the spikes to the
   older kernels, not the split-sum kernel; this is unchanged.

## 6. Grades (1-10, quality of the research)

| Agent | Grade | Why |
|---|---:|---|
| ASTRA | 9 | Independent and thorough. It reproduced every headline to within error and found four real merge conflicts. One of them was a dispatch bug a mechanical merge would have shipped: NEON's one-ballot K1G selected on 5-8-row blocks. It also corrected CARBON's edit figure, did not reproduce FABLE's greedy pattern, and measured routing alone, the best new result. Two minor weaknesses: the combined arms don't separate contributions on code, and it spent 3.9 h waiting on its own queued jobs. |
| NEON | 8 | A clean, bit-identical win, replicated to 0.002 ms, with a long and useful dead-end table (45+ variants). It priced fast math honestly as non-exact. Against it: it did not run the multilingual check before recommending fast math, and idea 3 (the threshold retune) is noise-level. |
| FABLE | 7.5 | The headline is honest ("not beaten"). It answered the brief's first test with a measured cost table and built two working schedulers. It also found the pre-existing `test_batch` failure and production's isolation failure. Against it: its greedy "last arrival is exact" claim did not reproduce, and lanes is still a prototype (shared global state). |
| CARBON | 7 | The best forensic work of the wave: foreign-language dilution, the Markov head as the source of overconfidence, and `gate_fit`'s relative metric hiding an absolute loss. Its 5-row fix reproduced to 0.02 ms, and its routing idea is the best new item. Against it: it overstated edit (+6.6% claimed vs +3.65% pooled), its merge-compatibility note was wrong (the K1G conflict), its helper asserted on fresh clones, and the Small speedup is an estimate presented with high confidence. |
