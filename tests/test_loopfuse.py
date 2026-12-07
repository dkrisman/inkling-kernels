#!/usr/bin/env python3
"""loopfuse (residual mixes folded into the loop controllers' down projection) against the live
path: verify-block logits over blocks with rollback, bit for bit.

  $OMLX_PY -I tests/test_loopfuse.py [ctx] [blocks]
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def main(ctx=3000, blocks=40):
    import decode_bench as db
    import loopfuse
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text * 4)[:ctx + 2 * blocks + 4]
    mx.disable_compile()   # so the switch takes effect in the (otherwise traced) stages

    def run(on):
        loopfuse.ENABLED = on
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + 2 * b: ctx + 2 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
            model.mtp_partial_rollback(cache, 1, 2)
        loopfuse.ENABLED = True
        return mx.concatenate(outs)

    s0 = dict(loopfuse.STATS)
    got = run(True)
    print("loopfuse calls:", {k: loopfuse.STATS[k] - s0[k] for k in s0})
    ref = run(False)
    same = (got == ref) | (mx.isnan(got) & mx.isnan(ref))
    fin = mx.isfinite(got) & mx.isfinite(ref)
    nbad = (~same).sum().item()
    diff = mx.where(fin, mx.abs(got - ref), 0.0).max().item()
    print(f"{got.shape[0]} verify rows: non-identical logits {nbad}, max diff {diff:.3e}")
    ok = nbad == 0 and loopfuse.STATS["ad"] > s0["ad"] and loopfuse.STATS["pd"] > s0["pd"]
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(*[int(x) for x in sys.argv[1:]]) else 1)
