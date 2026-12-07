#!/usr/bin/env python3
"""In-model price of the two-stage head: the head swapped (not added) inside real verify blocks.

  source ~/src/inkling-kernels/tools/live_env.sh
  ~/.local/share/uv/tools/omlx/bin/python -I tests/head2_price.py [--rows 3] [--rounds 5]
      [--blocks 80] [--variants stock,screen,thr:4096,two:4096]

One process, variants interleaved over rounds (as chaincost.py does). Each block verifies
consecutive real text through oMLX's verify wrapper with the live kernels; one token is kept per
block. Per variant and round: the median synced block (verify call, then mx.eval of the logits)
and the pipelined block (block s + 1 built while block s runs: GPU-bound).

Variants replace Model.logits_from_hidden for the block's rows:
  stock        the live head (oMLX's row-exact tile) and the logit tail
  screen       the 4-bit screen and the tail: not a head, the floor of any two-stage head
  thr:M        screen, K-thr (the threshold for about M tokens per row), tail
  two:M        the two-stage head (screen, K-thr, K-res) and the tail
  g8:M, g16:M, g32:M   the same with K-res at 8, 16 or 32 tokens per simdgroup (two:M is 4)
  tile, tthr:M, ttwo:M   the same with the screen through oMLX's row-exact tile (4-bit weights)
"""
import argparse
import os
import statistics as st
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO = Path(os.environ.get("FABLE_REPO") or Path(__file__).resolve().parent.parent / "kernels")
sys.path.insert(0, str(REPO))
import decode_bench as db  # noqa: E402
import head2 as H2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--blocks", type=int, default=80)
ap.add_argument("--ctx", type=int, default=1024)
ap.add_argument("--variants", default="stock,screen,thr:4096,two:4096")
ap.add_argument("--kernels", default=os.environ.get("LIVE_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"))
a = ap.parse_args()

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, a.kernels)
H2.screen_weights(model)
orig = M.Model.logits_from_hidden
_TILE = {}


def tile_screen(self, h):
    """The 4-bit screen through oMLX's row-exact tile instead of stock quantized_matmul."""
    import mlx.nn as nn
    from omlx.patches import row_exact_qmv as R
    lin = _TILE.get("lin")
    if lin is None:
        w4, s4, b4 = H2.screen_weights(self)
        lin = nn.QuantizedLinear(h.shape[-1], w4.shape[0], bias=False, group_size=H2.SCREEN_GS, bits=H2.SCREEN_BITS)
        lin.weight, lin.scales, lin.biases = w4, s4, b4
        _TILE["lin"] = lin
    return R.quantized_linear(lin, h).reshape(h.shape[-2], -1)


_STUB = {}


def stub(kind, self, flat, scr, thr):
    """Stubs that isolate what a K-res launch costs when nothing is rescored (same grid as K-res):
    tiny   reads the screen and thresholds, writes 64 values (the tail then reads the screen);
    pass   passes the screen through to a new [rows, V] array;
    passw  the same with the head's weights, scales and biases bound as (unused) inputs."""
    rows, v = scr.shape
    small = kind in ("tiny", "e0", "e2", "e3")           # write 64 values; the tail then reads the screen
    if kind not in _STUB:
        # e0: the K-res grid with no work at all; e3: an eighth of that grid, no work;
        # e2: every lane (not 4 of 32) reads the screen values of its simdgroup's 4 tokens
        body = """
            const int col = int(threadgroup_position_in_grid.z) * 8 + int(simdgroup_index_in_threadgroup) * 4
                + int(thread_index_in_simdgroup) % 4;
            if (LANES) {
                for (int i = 0; i < ROWS; i++) { T v = scr[i * V_SIZE + col]; BODY }
            }
        """
        ins = ["x", "w", "scales", "biases", "scr", "thr"] if kind == "passw" else ["scr", "thr"]
        body = body.replace("BODY", "if (col < 16 && float(v) >= thr[i]) y[col + i * 16] = v;" if small
                            else "y[i * V_SIZE + col] = v;")
        body = body.replace("LANES", {"e0": "col < 4 && thread_index_in_simdgroup < 4u", "e3": "col < 4 && thread_index_in_simdgroup < 4u",
                                      "e2": "true"}.get(kind, "thread_index_in_simdgroup < 4u"))
        _STUB[kind] = mx.fast.metal_kernel(name=f"fable_head2_stub_{kind}", input_names=ins, output_names=["y"], source=body)
    head = self.lm_head
    ins = [flat, head.weight, head.scales, head.biases, scr, thr] if kind == "passw" else [scr, thr]
    out = _STUB[kind](inputs=ins, template=[("T", scr.dtype), ("V_SIZE", v), ("ROWS", rows)],
                      grid=(32, 2, v // (64 if kind == "e3" else 8)), threadgroup=(32, 2, 1),
                      output_shapes=[(64,) if small else (rows, v)], output_dtypes=[scr.dtype])[0]
    return mx.depends([scr], [out])[0] if small else out


def variant(spec):
    kind, _, m = spec.partition(":")
    target = int(m or 4096)
    if kind == "stock":
        return orig

    def f(self, h):
        if h.ndim < 2 or h.shape[-2] not in H2.ROWS_OK:
            return orig(self, h)
        rows, k = int(h.shape[-2]), int(h.shape[-1])
        flat = h.reshape(rows, k)
        scr = tile_screen(self, h) if kind in ("tile", "tthr", "ttwo") else H2.screen(self, flat)
        if kind in ("screen", "tile"):
            y = scr
        elif kind in ("thr", "tthr"):
            y = mx.depends([scr], [H2.threshold(scr, target)])[0]
        elif kind in ("two", "ttwo"):
            y = H2.rescore(self.lm_head, flat, scr, H2.threshold(scr, target))
        elif kind in ("g4", "g8", "g16", "g32"):         # K-res with that many tokens per simdgroup
            y = H2.rescore(self.lm_head, flat, scr, H2.threshold(scr, target), geom=int(kind[1:]))
        elif kind in ("tiny", "pass", "passw", "e0", "e2", "e3"):
            y = stub(kind, self, flat, scr, H2.threshold(scr, target))
        else:
            raise SystemExit(f"unknown variant {spec}")
        return M._logit_tail_compiled(y.reshape(*h.shape[:-1], -1), self._softcap, self._vocab_bias)

    return f


text = (Path.home() / "src/inkling-kernels/NOTES.md").read_text()
toks = tok.encode(text) * 4
state = {"cache": None, "pos": a.ctx}


def fresh():
    """Every segment starts from the same context and verifies the same tokens, so the variants
    differ only in the head (the context, and with it the full-attention cost, grows per block)."""
    state["cache"] = None
    cache = make_prompt_cache(model)
    M.Model.logits_from_hidden = orig
    mx.eval(model(mx.array([toks[:a.ctx]]), cache=cache))
    state["cache"], state["pos"] = cache, a.ctx


def block():
    p, cache = state["pos"], state["cache"]
    blk = mx.array([toks[p:p + a.rows]])
    t0 = time.perf_counter()
    out = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
    mx.eval(out)
    dt = time.perf_counter() - t0
    model.mtp_partial_rollback(cache, 0, a.rows - 1)
    state["pos"] = p + 1
    return dt


def pipe(n):
    outs, cache = [], state["cache"]
    t0 = time.perf_counter()
    for _ in range(n):
        p = state["pos"]
        out = bg._call_backbone_captured(model, mx.array([toks[p:p + a.rows]]), cache, n_confirmed=1,
                                         capture_layer_ids=None)[0]
        mx.async_eval(out)
        model.mtp_partial_rollback(cache, 0, a.rows - 1)
        state["pos"] = p + 1
        outs.append(out)
        if len(outs) > 2:
            mx.eval(outs.pop(0))
    mx.eval(outs)
    return 1000 * (time.perf_counter() - t0) / n


specs = [s for s in a.variants.split(",") if s]
fns = {s: variant(s) for s in specs}
sync, piped = {s: [] for s in specs}, {s: [] for s in specs}
fresh()
for s in specs:                                          # compile every kernel before timing
    M.Model.logits_from_hidden = fns[s]
    for _ in range(4):
        block()
for r in range(a.rounds):
    for s in (specs if r % 2 == 0 else specs[::-1]):     # alternate the order between rounds
        fresh()
        M.Model.logits_from_hidden = fns[s]
        for _ in range(8):
            block()
        sync[s].append(1000 * st.median([block() for _ in range(a.blocks)]))
        piped[s].append(pipe(a.blocks))
    print(f"r{r} " + "  ".join(f"{s} {sync[s][-1]:.2f}|{piped[s][-1]:.2f}" for s in specs), flush=True)
M.Model.logits_from_hidden = orig
ref = specs[0]
print(f"\n{a.rows} rows, context {a.ctx} to {state['pos']} in every segment, {a.rounds} rounds x {a.blocks} blocks; ms per block, synced | pipelined")
for s in specs:
    ds = [x - y for x, y in zip(sync[s], sync[ref])]
    dp = [x - y for x, y in zip(piped[s], piped[ref])]
    se = lambda v: (st.stdev(v) / len(v) ** 0.5) if len(v) > 1 else float("nan")  # noqa: E731
    print(f"{s:<10} {st.mean(sync[s]):6.2f} | {st.mean(piped[s]):6.2f}    against {ref}: "
          f"{1000 * st.mean(ds):+7.0f} ±{1000 * se(ds):.0f} us | {1000 * st.mean(dp):+7.0f} ±{1000 * se(dp):.0f} us")
