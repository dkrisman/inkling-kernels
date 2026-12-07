# ASTRA research checkpoint

The GPU handoff below is historical. Research resumed after it and the measurements, patches and reproduction commands are in the [wave beta report](../RESEARCH-ASTRA.md).

Paused on 28 November 2026 after the first GPU experiment. The trace runner exited successfully, the side server completed shutdown, and a host-side `lsof -nP -iTCP:8011 -sTCP:LISTEN` returned no listeners. The source checkout was clean at `ab68831e8872e5b68d54a6ab6700838d25c0bb12`.

## Recorded measurements

Four 2.5-second Metal System Trace recordings cover code, prose, explain and 11,027-token context. Each was taken during a separate 2,048-token request at production settings on port 8011 with probe 4. The raw traces, exported intervals, command-buffer submissions and host events are in [trace-live](./trace-live/). The [runner](./trace_side.py) uses the existing chat prompts, writes locally and closes only its own server. The [request log](./trace-run.txt) records completion for all four prompts.

The initial whole-window screen found that gaps of 0.5 µs to under 20 ms in **this server's GPU activity** occupied 4.95% on code, 4.98% on prose, 4.35% on explain and 4.35% on long context. The pooled figure was 4.66%. This is a traced process-level measurement. Other GPU work can occupy those gaps, and tracing can change host timing. Only the percentages in the [first screen](./trace-idle-screen.txt) are ready to use. Its illustrative 12 ms cycle length needs replacement with actual cycle counts.

The stock `gpu_gaps.py` aligned all four traces to host calls at 100% on its alignment metric. Its per-cycle results use the settlement event as the denominator. The gate handles narrowed settlement directly, so its output implied 55–315 ms per cycle on these four runs. Use complete intervals between consecutive cycle entries (event 2), with actual command-buffer commit times, before pricing host work. Retain the full steady window so gaps larger than 1 ms are represented.

## Reproduction

From this scratch directory, with the GPU free, the original collection command was:

```sh
source kernels/tools/live_env.sh
~/.local/share/uv/tools/omlx/bin/python -I -u trace_side.py trace-live
```

The runner requires a fresh output directory for a repeat. Saved XML and host events can be analyzed on CPU immediately. The screen command was:

```sh
~/.local/share/uv/tools/omlx/bin/python -I kernels/tools/gpu_idle.py --cycle-ms 12 trace-live/{code,prose,explain,longctx}.xml
```

## Pending at the pause

- Finish host-phase attribution from the saved traces. Count cycles reliably, distinguish late commits from restart latency and account for other processes.
- A [scratch-only K2E patch](./k2e-sg-experiment.patch) lets fewer SIMDgroups process the same row/slot pairs before the sum and convolution. It passed `git diff --check` only. First run `test_k2c.py` and then a real-text four-row block A/B against the original checkout. The repo's stock A/B wrapper hardcodes the original directory, so use the scratch copy of `decode_bench.py` explicitly for experimental arms.
- Price a depth rule from the saved distributions. Hold out whole requests, use prefix-legal information for each decision, and quote gains against the live gate.
- Write the ranked report to `../RESEARCH-ASTRA.md` once the evidence and estimates have been checked.
