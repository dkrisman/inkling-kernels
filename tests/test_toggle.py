#!/usr/bin/env python3
"""A module-level switch on vs off inside real verify blocks (3 rows, rollback, compile off so the
switch takes effect): bit-identity, or mean/max KL and top-1 agreement of the verify logits.

  $OMLX_PY -I tests/test_toggle.py postmix.OPROJ [ctx] [blocks]
"""

import importlib
import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def main(switch, ctx=3000, blocks=40):
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    modname, attr = switch.split(".")
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    mod = importlib.import_module(modname)
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text * 4)[:ctx + 2 * blocks + 4]
    mx.disable_compile()

    def run(on):
        setattr(mod, attr, on)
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
        return mx.concatenate(outs)

    got, ref = run(True), run(False)
    same = (got == ref) | (mx.isnan(got) & mx.isnan(ref))
    nbad = (~same).sum().item()
    lp, lq = got - mx.logsumexp(got, -1, keepdims=True), ref - mx.logsumexp(ref, -1, keepdims=True)
    pq = mx.exp(lq)
    kl = mx.sum(mx.where(pq > 0, pq * (lq - lp), 0.0), -1)
    top = (mx.argmax(got, -1) == mx.argmax(ref, -1)).astype(mx.float32).mean().item()
    print(f"{switch}: {got.shape[0]} verify rows, non-identical logits {nbad}; "
          f"KL mean {kl.mean().item():.2e} max {kl.max().item():.2e}; top-1 agree {100 * top:.1f}%")


if __name__ == "__main__":
    main(sys.argv[1], *[int(x) for x in sys.argv[2:]])
