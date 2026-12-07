#!/usr/bin/env python3
"""fullproj.py against the stock full-attention ``_pre`` (per call on real visits, then logits).

  $OMLX_PY -I tests/test_fullproj.py
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import fullproj  # noqa: E402


def rel(a, b):
    a = a.astype(mx.float32); b = b.astype(mx.float32)
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30)).item()


def main(ctx=3000, blocks=32):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,overlap")
    mx.disable_compile()
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text)[:ctx + 3 * blocks]
    calls = []
    fused = M.Inkling2Layer._pre

    def rec(self, *a):
        if not self.attn.sliding:
            calls.append((self, a))
        return fused(self, *a)

    cache = make_prompt_cache(model)
    for s0 in range(0, ctx, 2048):
        mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
    M.Inkling2Layer._pre = rec
    mx.eval(bg._call_backbone_captured(model, mx.array([ids[ctx:ctx + 3]]), cache, n_confirmed=1,
                                       capture_layer_ids=None)[0])
    M.Inkling2Layer._pre = fused
    names = ["q", "k", "v", "rel", "gate", "sink", "ks", "vs", "h_n"]
    worst = dict.fromkeys(names, 0.0)
    for layer, a in calls:
        got = fused(layer, *a)
        fullproj.ENABLED = False
        ref = fused(layer, *a)
        fullproj.ENABLED = True
        for nm, x, y in zip(names, got, ref):
            worst[nm] = max(worst[nm], rel(x, y))
    print(f"per call ({len(calls)} full visits, tau given: {calls[0][1][4] is not None}):",
          " ".join(f"{k} {v:.1e}" for k, v in worst.items()))

    def run(enabled):
        fullproj.ENABLED = enabled
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + 3 * b: ctx + 3 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
        fullproj.ENABLED = True
        return mx.concatenate(outs)

    def compare(r, g, label):
        lp_r = r - mx.logsumexp(r, axis=-1, keepdims=True)
        lp_g = g - mx.logsumexp(g, axis=-1, keepdims=True)
        fin = mx.isfinite(lp_r) & mx.isfinite(lp_g)
        kl = mx.where(fin, mx.exp(lp_r) * (lp_r - lp_g), 0.0).sum(axis=-1)
        top1 = (mx.argmax(r, axis=-1) == mx.argmax(g, axis=-1)).mean().item()
        print(f"{label:>18}: {r.shape[0]} rows, mean KL {kl.mean().item():.2e}, max KL {kl.max().item():.2e}, "
              f"top-1 {100 * top1:.1f}%")
        return kl.mean().item(), top1

    ref = run(False)
    kl, top1 = compare(ref, run(True), "fullproj vs live")
    # Per call the differences are single BF16 ulps of a few projection outputs (kernel A sums
    # the rows' dot products in its own order; kernel B is exact given the same projections, see
    # NOTES). The model amplifies such flips into a few high-KL rows, so the logits bound is loose;
    # check_logits.py against stock is the reference fidelity number.
    ok = all(worst[k] < 1e-2 for k in ("q", "k", "v", "rel", "ks", "vs")) and kl < 5e-3 and top1 >= 0.95
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
