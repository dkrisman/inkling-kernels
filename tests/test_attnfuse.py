#!/usr/bin/env python3
"""attnfuse (sliding attention layout + window append inside the input stage's epilogue) against
the live path: verify-block logits and window buffers must match bit for bit.

  $OMLX_PY -I tests/test_attnfuse.py [ctx] [blocks]
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def main(ctx=3000, blocks=40):
    import attnfuse
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.inkling2 import cache as windows
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text * 4)[:ctx + 2 * blocks + 4]

    def run(enabled):
        attnfuse.ENABLED = enabled
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):   # keep 2 of 3 rows per block (exercises rollback after the append)
            blk = mx.array([ids[ctx + 2 * b: ctx + 2 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
            model.mtp_partial_rollback(cache, 1, 2)
        attnfuse.ENABLED = True
        wins = []
        for kv, st in windows.visits(cache):
            if kv is None and st.cache[windows.KEYS] is not None:
                wins += [st.cache[windows.KEYS], st.cache[windows.VALUES]]
        mx.eval(wins)
        return mx.concatenate(outs), wins

    s0 = dict(attnfuse.STATS)
    got, wg = run(True)
    print("attnfuse calls:", {k: attnfuse.STATS[k] - s0[k] for k in s0})
    ref, wr = run(False)
    same = (got == ref) | (mx.isnan(got) & mx.isnan(ref))
    fin = mx.isfinite(got) & mx.isfinite(ref)
    diff = mx.where(fin, mx.abs(got - ref), 0.0).max().item()
    nbad = (~same).sum().item()
    print(f"non-identical logits: {nbad}; non-finite: {(~fin).sum().item()}")
    wdiff = max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max().item() for x, y in zip(wg, wr))
    same_shapes = all(x.shape == y.shape for x, y in zip(wg, wr)) and len(wg) == len(wr)
    print(f"{got.shape[0]} rows: max |logit diff| {diff:.3e}; {len(wg)} window views, "
          f"shapes equal {same_shapes}, max diff {wdiff:.3e}")
    ok = nbad == 0 and wdiff == 0 and same_shapes and attnfuse.STATS["fast"] > s0["fast"]
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    args = [int(x) for x in sys.argv[1:]]
    sys.exit(0 if main(*args) else 1)
