# Research wave alpha: what became of each idea

Four reports (27-28 November 2026, in this folder; the originals and Fable's scratch are in
`~/src/inkling-research/wave-alpha/`): `RESEARCH-ASTRA.md`, `RESEARCH-NEON.md`, `RESEARCH-CARBON.md`,
`RESEARCH-FABLE.md`. Each idea below was tested in the real block or the real server, or priced
offline on a replay capture; `E..` is the entry in `NOTES.md` with the numbers.

Production went from 158.1 to about 172 tok/s over the wave (chat mean, four prompts). Of that,
the wave-alpha ideas themselves gave about +7% (native decode SDPA, register FP4 decode, the
depth gate, the drafter shortlist), and the kernel work the fourth-row question led to gave the
rest (E18-E20, about -3.1% per cycle).

## Shipped

| Idea | Proposed by | Result | Entry |
|---|---|---|---|
| Verify attention through oMLX's bundled `sdpa_decode` | Neon 3 (Astra 3 and Carbon 2 aim at the same reads) | ms/cycle -1.9% on every prompt; logits within the model's numeric noise | E11 |
| FP4 decode in registers (FP16 bit tricks, no threadgroup table) | Carbon 3 (third part) | ms/cycle -0.6% | E12 |
| Per-cycle draft depth from the drafts' entropies (1, 2 or 3 drafts) | Fable 1 (built the narrow half), Neon 1, Carbon 5 | chat +1.8% (code +4.7%); modeled +3.8% over fixed depth 2 at today's row costs | E13, E21 |
| Drafter vocabulary shortlist, fitted on chat prompts, plus the request's own history | Neon 2, Astra 1, Fable 2 | chat +2.5%, ms/cycle -2.2%, acceptance unchanged | E16 |

## Tested and dead

| Idea | Proposed by | Result | Entry |
|---|---|---|---|
| Long context for the drafter's global layer (`local_layer_ids = [0, 2]`) | Carbon 1, Neon 4 (second part) | tokens/cycle -0.2% ±1.8; the drafter does not use older context | E11 |
| K2X (dedup K2) at 3-4 rows | Carbon 3 (first part) | 3 rows +0.04 ms, 4 rows -0.17: too little | E11, E14 |
| 16-lane rows in K2E (the half-empty fifth step) | Carbon 3 (second part) | 3 rows equal, 4 rows -0.1 ms; not bit-identical | E12 |
| Draft MLP through the M5 tensor unit / `matmul2d` | Astra 8, Neon 6, Carbon 4, Fable 6 | predraft 2.37 vs 2.37 ms at 8 rows | E11 |
| Only the consumed rows in the drafter's last layer | Astra 6, Neon 7 (first part) | 2.365 -> 2.345 ms: below resolution | E11 |
| Suffix evidence mixed into the second draft | Astra 2, Neon 4 (first part), Carbon 6 | +0.16% held out, offline; oracle bound +0.9 to +3.1% | E15 |
| Loop messages once per pass | Astra 5, Carbon 7, Neon 8 | bit-identical, -0.002 ms per block: the dispatches already overlap the chain | E17 |
| Lossless repacking / compression of expert weights | Astra 7 | codes are at 95-99% of their bit width (Fable 4.1) | Fable report |
| Retuning the gate's thresholds (twice: bigger capture, then cheaper row) | Fable suggestion 4 | <= +0.1% modeled; then +0.16% modeled, -0.7% ±0.7 in an A/B | E13, E21 |

## Followed up beyond the reports

The reports' open question was why the fourth verify row costs more than the third (Fable
suggestion 2, Carbon 3's "occupancy cliff"). The answer changed the cost model (E18):

- The cost tool priced warm compute, not the chain (`dup` re-reads weights it just read). With
  cold weights the three weight kernels are compute-bound, all at about 2.5 T multiply-adds/s. A
  row is about 4.9 G multiply-adds per block.
- Registers per thread decide the rate. Kernel A fell off at 4 rows because it held 4 x 16
  activations as floats.
- Shipped from there: kernel A2 (E18, E20), the LUT-free K1 (E18, affine layers in E20), K1 with
  one decode per expert group (E19). Dead: the same for K2 inside K2E's barrier threadgroups, a
  barrier-free K2 with a separate sum / conv (E19), moving that sum / conv into the next visit's
  input mix (E22).

## Not tested

| Idea | Proposed by | Why not, and what is known now |
|---|---|---|
| Sliding attention reshaped to `[1, 8, 9, D]` so MLX routes it to its matrix attention kernel | Fable 5 | `sdpa_decode` shipped instead and took the shared K/V reads. The attention call is still 18.5 us (0.89 ms per 3-row block), the third largest item. Open. |
| NAX cooperative-tensor grouped attention with the gate epilogue inline | Carbon 2 | Same target as above; the tensor-unit path lost on the draft MLP (E11), which lowers the odds. Open. |
| Second drafts tilted toward a cheaper expert union | Astra 4, Carbon 8 | Not built. Now priced: one more distinct expert costs 0.126 ms per 4-row block (E18, `routehack.py`), so the oracle bound can be computed. Open. |
| Expert weights and scales co-located per cache line | Neon 5 | Not built. E18's probes: scale lookups are about 5 us of a K1 call and 5 of a K2E call, weight-word loads 5 and 11. Open, needs a re-laid weight copy (memory). |
| Native C++ MLX primitive and Metal 4 barriers for the cycle | Neon 9 | Not built. The host builds the verify graph in about 6.7 ms of thread CPU per 11.9 ms cycle. Open. |
| Shorter draft block (anchor + 2-3 masks), `block_size` 8 -> 3..4 | Fable 7, Neon 7 (second part) | Not tested. Changes proposals (still exact); about 0.1 ms. |
| Proposer agreement (copy + DSpark) as a depth signal | Fable 3 | Not tested; edit and code only. |
| Cross-request suffix store; cache prior in the draft | Fable 4, Fable 8 | Not tested; workload-specific. E15 makes within-request suffix evidence unpromising. |
| Skip predraft on copy streaks | Carbon 4 (second part) | Not tested; copy cycles are a few percent of cycles outside the edit task. |
| The rest of Neon 8 (the m-half of the loop controllers' down kernel) | Neon 8 | Not built; E17 says that work already overlaps the chain. |
