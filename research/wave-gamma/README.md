# Research wave gamma: index

- `BRIEF.md`, `PROMPTS.md`: what the four agents were asked (30 November 2026).
- `RESEARCH-FABLE.md`, `RESEARCH-NEON.md`, `RESEARCH-CARBON.md`, `RESEARCH-ASTRA.md`: the reports
  as delivered (1 December). Relative paths in them refer to `~/src/inkling-research/wave-gamma/`,
  where the raw runs, clones and logs stay.
- `SYNTHESIS.md`: what reproduced, recommendations, what is held, the concurrency decision,
  pre-existing problems found, grades.

## Patches (`patches/`), all against `88e30cf`, every new path behind a switch that is off by default

| File | What | Status |
|---|---|---|
| `neon-wave-gamma.patch` | exact `epi2` / `K1G-v2` / `K2EH-v3` and three fast-math switches (attnfuse, moe, loopmix, postmix) | **committed as `7a44c1b`** |
| `carbon-wave-gamma.patch` | full4 streak gate, 5-row verify fixes, long-prompt trunk routing (`INKLING_DSPARK_LONG_WEIGHTS`); weights in `carbon-scratch/r4Lay_intMkv.safetensors` | measured; routing recommended, the rest held |
| `fable-wave-gamma.patch` | `INKLING_CONC=slice` and `lanes:N` (`omlx_hook/conc.py`), `fable_bxr.py` pricing bench, concurrency output and short-request tools (`git am` format) | measured; owner's decision |
| `combined-astra.patch` | all three merged, with NEON's K1G ballot restricted to `rows * k <= 32` so 5-8-row blocks use CARBON's wide K1G | replicated; do not combine lanes with full4 |
