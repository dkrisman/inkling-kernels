#!/usr/bin/env python3
"""postmix.py against the stock ``_post``.

  $OMLX_PY -I tests/test_postmix.py         # per call + verify-logits KL
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import postmix  # noqa: E402


def rel(a, b):
    a = a.astype(mx.float32); b = b.astype(mx.float32)
    return (mx.abs(a - b).max() / (mx.abs(b).max() + 1e-30)).item()


def main(ctx=3000, blocks=32):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.inkling2 import model as M
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,vattn,overlap,postmix")
    mx.disable_compile()
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text)[:ctx + 3 * blocks]

    # per call: record _post inputs during one verify block, compare fused vs stock on them
    calls = []
    fused = M.Inkling2Layer._post

    def rec(self, *a):
        calls.append((self, a))
        return fused(self, *a)

    cache = make_prompt_cache(model)
    for s0 in range(0, ctx, 2048):
        mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
    M.Inkling2Layer._post = rec
    mx.eval(bg._call_backbone_captured(model, mx.array([ids[ctx:ctx + 3]]), cache, n_confirmed=1,
                                       capture_layer_ids=None)[0])
    M.Inkling2Layer._post = fused
    worst = {"h": 0.0, "s2": 0.0, "s3": 0.0}
    inds_bad = 0
    import moe
    seen = []
    orig_fe = moe.fused_experts
    moe.fused_experts = lambda e, x, i, w, **kw: (seen.append(i), orig_fe(e, x, i, w, **kw))[1]
    orig_ex = M.Inkling2Experts.unreduced     # oMLX's own _post (the reference; 0.8.5 on) calls its experts here

    def rec_ex(self, x, inds, *a, **kw):
        seen.append(inds)
        return orig_ex(self, x, inds, *a, **kw)
    M.Inkling2Experts.unreduced = rec_ex
    for layer, a in calls:
        out, gate, h, blocks_, s2, s3 = a[:6]
        msgs = a[6] if len(a) > 6 else None
        seen.clear()
        got = fused(layer, out, gate, h, list(blocks_), s2, s3, msgs)
        gi = seen[-1]
        seen.clear()
        postmix.ENABLED = False
        ref = fused(layer, out, gate, h, list(blocks_), s2, s3, msgs)
        ri = seen[-1].reshape(gi.shape)
        postmix.ENABLED = True
        for k, x, y in zip(("h", "s2", "s3"), got, ref):
            worst[k] = max(worst[k], rel(x, y))
        same = (mx.sort(gi, axis=-1) == mx.sort(ri, axis=-1)).all(axis=-1)
        inds_bad += int((~same).sum().item())
    moe.fused_experts = orig_fe
    M.Inkling2Experts.unreduced = orig_ex
    rows = 3 * len(calls)
    print(f"per call ({len(calls)} visits): worst rel h {worst['h']:.2e}, s2 {worst['s2']:.2e}, "
          f"s3 {worst['s3']:.2e}; expert sets differ in {inds_bad}/{rows} rows")

    def run(enabled):
        postmix.ENABLED = enabled
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + 3 * b: ctx + 3 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
        postmix.ENABLED = True
        return mx.concatenate(outs)

    def compare(ref, got, label):
        lp_r = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
        lp_g = got - mx.logsumexp(got, axis=-1, keepdims=True)
        fin = mx.isfinite(lp_r) & mx.isfinite(lp_g)
        kl = mx.where(fin, mx.exp(lp_r) * (lp_r - lp_g), 0.0).sum(axis=-1)
        top1 = (mx.argmax(ref, axis=-1) == mx.argmax(got, axis=-1)).mean().item()
        print(f"{label:>18}: {ref.shape[0]} rows, mean KL {kl.mean().item():.2e}, max KL {kl.max().item():.2e}, "
              f"top-1 {100 * top1:.1f}%")
        return kl.mean().item(), top1

    ref = run(False)
    compare(ref, run(False), "live vs live")
    kl, top1 = compare(ref, run(True), "postmix vs live")
    # The logits bound was 2e-3 while the reference was this repo's attnres over oMLX 0.8.3's _post (9.5e-4 then).
    # Since 0.8.5 the reference is oMLX's own fused _post, another order of the same sums: 3.3e-3 with no switches,
    # 4.2e-3 with production's (per call as before, and the whole stack against stock is check_logits.py's job).
    ok = worst["h"] < 2e-2 and inds_bad == 0 and kl < 1e-2 and top1 >= 0.95
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
