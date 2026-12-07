#!/usr/bin/env python3
"""Correctness of the one-kernel experts (moe_fused.fused_experts_f) on real weights.

For NVFP4 and affine layers, 1-4 rows with overlapping expert sets, each variant must be
row-exact (RED=0; RED=1 is checked to tolerance, atomics are unordered) and as close to stock
as the live pair-major kernels (moe.fused_experts) are.

  $OMLX_PY -I tests/test_moe_fused.py [ic=128,lpr=4,tg=256,red=0 ...]
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import moe  # noqa: E402
import moe_fused  # noqa: E402


def main():
    specs = sys.argv[1:] or ["ic=128,lpr=4,tg=256,red=0", "ic=128,lpr=4,tg=256,red=1"]
    model, _ = db.load()
    layers = model.model.layers
    ok = True
    for spec in specs:
        fname, _, rest = spec.partition(":") if ":" in spec else ("fused_experts_f", "", spec)
        fn = getattr(moe_fused, fname)
        kw = {k: int(v) for k, v in (kv.split("=") for kv in filter(None, rest.split(",")))}
        worst = 0.0
        for li in (0, 7, 13, 19, 20, 23):
            mlp = layers[li].mlp
            for rows in (1, 2, 3, 4):
                for overlap in (0.0, 0.3, 1.0):
                    mx.random.seed(li * 100 + rows * 10 + int(overlap * 3))
                    base = mx.random.normal((1, 2304))
                    x = (base * overlap + mx.random.normal((rows, 2304)) * (1.0 - overlap)
                         + 1e-3 * mx.random.normal((rows, 2304))).astype(mx.bfloat16)
                    inds, w = mlp.route(x)
                    inds = inds.astype(mx.uint32)
                    got = fn(mlp.experts, x, inds, w, **kw)
                    v1 = moe.fused_experts(mlp.experts, x, inds, w)
                    want = mlp.experts(x, inds, w)
                    mag = mx.max(mx.abs(want))
                    rel = (mx.max(mx.abs(want - got)) / mag).item()
                    rel_v1 = (mx.max(mx.abs(want - v1)) / mag).item()
                    if kw.get("red", 0) == 0 and fname == "fused_experts_f":
                        rowx = all(mx.array_equal(
                            fn(mlp.experts, x[r:r + 1], inds[r:r + 1], w[r:r + 1], **kw),
                            got[r:r + 1]).item() for r in range(rows))
                    else:
                        rowx = True
                    worst = max(worst, rel)
                    bad = not rowx or rel > max(5e-3, 4 * rel_v1)
                    ok &= not bad
                    if bad or rows == 3:
                        print(f"{spec} layer {li:>2} {mlp.experts.w13.mode:>6} rows={rows} ov={overlap}: "
                              f"row-exact={rowx} rel-vs-stock {rel:.1e} (live {rel_v1:.1e})"
                              + ("  <-- FAIL" if bad else ""))
        print(f"{spec}: worst rel-vs-stock {worst:.1e}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def model_check(ctx=3000, blocks=32):
    """Verify-block logits (oMLX's verify wrapper, identical cache states) with the live expert
    pair, the stock experts and the dedup pair; KL of each against the live pair."""
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,vattn,overlap")
    mx.disable_compile()   # the compiled layer stages would keep the first-traced expert path
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text)[:ctx + 3 * blocks]

    def run():
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + 3 * b: ctx + 3 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
        return mx.concatenate(outs)

    def compare(ref, got, label):
        lp_r = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
        lp_g = got - mx.logsumexp(got, axis=-1, keepdims=True)
        fin = mx.isfinite(lp_r) & mx.isfinite(lp_g)
        kl = mx.where(fin, mx.exp(lp_r) * (lp_r - lp_g), 0.0).sum(axis=-1)
        top1 = (mx.argmax(ref, axis=-1) == mx.argmax(got, axis=-1)).mean().item()
        print(f"{label:>22}: {ref.shape[0]} rows, mean KL {kl.mean().item():.2e}, max KL {kl.max().item():.2e}, "
              f"top-1 {100 * top1:.1f}%")
        return kl.mean().item(), top1

    live = moe.fused_experts
    ref = run()
    compare(ref, run(), "live vs live")
    moe.fused_experts = lambda e, x, i, w, stage=None: e(x, i, w)
    stock = run()
    kl_s, _ = compare(ref, stock, "stock experts vs live")
    moe.fused_experts = live
    moe_fused.install(model)
    got = run()
    moe.fused_experts = live
    kl_d, top1 = compare(ref, got, "dedup pair vs live")
    compare(stock, got, "dedup pair vs stock")
    return kl_d < max(3 * kl_s, 2e-3) and top1 >= 0.95


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "model":
        print("PASS" if model_check() else "FAIL")
        sys.exit(0)
    sys.exit(main())
