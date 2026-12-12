# research/

Measurement code, reports and raw output behind `NOTES.md`. It's an archive: scripts are kept as they ran,
so many expect the author's machine (oMLX installs, a side server on port 8011, scratch folders under
`~/src/inkling-research/`, which aren't included). The maintained tools are in `tools/`, the tests in `tests/`.

| Folder | What | Entries |
|---|---|---|
| `results/` | Raw output cited by NOTES, one file per entry or run | E1-E138 |
| `wave-alpha/`, `wave-beta/`, `wave-gamma/` | Three rounds of parallel research agents (code names Fable, Carbon, Astra, Neon): each agent's report as delivered, their patches, tools and results. `wave-gamma/SYNTHESIS.md` says what reproduced and what was adopted | E11-E45 |
| `distill/` | Drafter distillation: prompt sets, capture, training (`train.py`, `train_long.py`) and acceptance evaluation; `PLAN.md` | E31-E33, E50, E51, E111 |
| `omlx-0.8.4-port/` | The port from oMLX 0.8.3 to 0.8.4: function diffs, bisects, A/Bs; `PLAN.md` | E49 |
| `fidelity/` | Teacher-forced KL on passages in 9 languages (`langs.json`, written for this project) | E39, E55 |
| `join-isolation/` | Whether a request joining a running batch changes another's output at temperature 0 | E52 |
| `conc-lanes/` | Concurrent requests as lanes (one cycle per request, own MLX stream) | E53 |
| `shared-forward/` | Several requests' verify blocks in one forward | E56, E59-E61 |
| `wide-rows/` | Wide-row kernels for 5-16-row blocks | E57 |
| `batched/` | oMLX's batched MTP path: bandwidth, attention knobs, acceptance and drafting costs, side-server arms | E63-E92 |
| `small/` | Inkling 2 Small scoping: profiles and checks on the larger model | E76 |
| `omlx-0.8.5-check/` | Stock oMLX 0.8.5 against 0.8.4 and this repo: bench script, function diffs, the 32-request slowdown isolated | E93, E94 |
| `omlx-0.8.5-port/` | The port to oMLX 0.8.5: per-group logit checks, tests, side-server A/Bs | E95 |
| `omlx-0.8.5-release/` | The release table re-measured on oMLX 0.8.5: stock vs hook, side server | E96 |
| `omlx-0.8.5-predraft/` | Batched predraft on 0.8.5: ours vs oMLX's native one (gate probes, A/Bs), the switch's A/B, stock with the gate removed | E97-E99 |
| `omlx-0.8.5-native-extras/` | bpredraft's batched acceptance and predraft inputs on 0.8.5's native predraft, side server, production's switches | E103 |
| `unified-drafter/` | E51's checkpoint as the only drafter vs production's routing vs Intuit only: offline acceptance, live A/Bs; production switched in E108 | E107, E108 |
| `drafter-085/` | Groundwork for drafter training on oMLX 0.8.5: replay of held-out captures and their drift, offline scores on old and new captures, live acceptance per drafter (`accept.sh`, with `tools/accept_bench.py`) and the prompt-by-prompt comparison (`accept_cmp.py`); the offline score counted per cycle as a server counts it (`cyclesim.py`); loss weights from it and one training run with them (`cycweights.py`, `train.sh`); a second candidate in the verify block priced offline (`branchsim.py`) | E109-E111, E138 |
| `kvcore/` | Packed KV attention core (NVFP4, FP8) for Inkling 2's full-attention visits: the simulated formats and the table fit (`kvsim.py`, `kvsim.sh`, `kvfit.py`), the long-context tools (`long_ctx.py`, `needle.py`), the M0 simulation driver (`m0.sh`), replays on the real `PackedKV` cache (`replay.py`, `m1_replay.sh`), K/V capture for the codec tests, per-visit attention timing (`bench_attn.py`) verify blocks at long contexts (`decode_long.py`) and long prefills (`prefill_long.py`). The code is `kvcore.py` / `kvcore_ref.py` / `kvattn.py` / `kvprefill.py` at the top level | E126, E139 |
| `omlx-0.8.5-measure/` | the README's fidelity and time figures re-measured on 0.8.5 (verify forward, synced cycle and batched-step phases, teacher-forced logits) | E105 |
| `omlx-main-hook/` | the hook on oMLX main after #6045 / #6074 vs production on 0.8.5, and with main's relaxed gate lifted | E104 |
| `omlx-main-predraft/` | oMLX main's relaxed predraft gate (#5941) vs 0.8.5's, stock, side server; the fix vs main (E101 at f7a8136f, E102 rebased on 546aa681 for the PR) | E100-E102 |
| `gpuuse/` | How busy the GPU is while serving: macmon samples (active share, clock, power) per load level on a side server; `gpu_use.sh`, `table.py` | E140 |
| `release/` | `verify.sh`: runs a release tree on its own (side server from its launcher, its bench, its tests) | |

The agents' reports name files by their paths at the time; files have since moved (tests to `tests/`,
benches to `tools/`, parked experiments to `experiments/`).
