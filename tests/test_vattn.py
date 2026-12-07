#!/usr/bin/env python3
"""vattn.verify_attention against oMLX's row-exact verify attention (one _decode_attention per
row), on strided K/V views like the caches return, full and sliding layers, 2-4 rows.

  $OMLX_PY -I tests/test_vattn.py
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import vattn  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "sdpa"


def reference(q, k, v, rel, sink, scale, window):
    from omlx.patches.inkling2 import kernels as K
    L, S = q.shape[2], k.shape[2]
    rows = [K._decode_attention(q[:, :, r:r + 1], k[:, :, :S - L + 1 + r], v[:, :, :S - L + 1 + r],
                                rel[:, r:r + 1], sink[:, r:r + 1], scale, window).transpose(0, 2, 1, 3)
            for r in range(L)]
    return mx.concatenate(rows, axis=1).transpose(0, 2, 1, 3)


def main():
    mx.random.seed(0)
    ok = True
    for S, window, L in ((5, 0, 3), (300, 0, 3), (1024, 1024, 3), (1030, 1024, 3), (1500, 0, 2),
                         (11000, 0, 3), (11000, 0, 4), (4000, 1024, 3)):
        cap = S + 77
        kc = mx.random.normal((1, 8, cap, 128)).astype(mx.bfloat16)
        vc = mx.random.normal((1, 8, cap, 128)).astype(mx.bfloat16)
        k, v = kc[:, :, :S], vc[:, :, :S]                      # strided views, like cache fetches
        q = mx.random.normal((1, L, 24, 128)).astype(mx.bfloat16).transpose(0, 2, 1, 3)
        rel = (mx.random.normal((1, L, 24, 1024)) * 2).astype(mx.bfloat16)
        sink = mx.random.normal((1, L, 24)).astype(mx.bfloat16)
        scale = 128 ** -0.5
        ref = reference(q, k, v, rel, sink, scale, window).astype(mx.float32)
        fn = vattn.verify_attention_sdpa if MODE == "sdpa" else vattn.verify_attention
        got = fn(q, k, v, rel, sink, scale, window).astype(mx.float32)
        err = mx.abs(got - ref).max().item()
        rel_err = err / max(mx.abs(ref).max().item(), 1e-6)
        good = rel_err < 2e-2 and tuple(got.shape) == tuple(ref.shape)
        ok &= good
        print(f"S={S:6d} window={window:4d} L={L}: max abs err {err:.2e} (rel {rel_err:.1e}) {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()


def model_check(ctx=3000, blocks=24):
    """Real model: verify-block logits with and without vattn from identical cache states."""
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.inkling2 import kernels as KN
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,overlap")
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text)[:ctx + 3 * blocks]

    def run(nc=1):
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):
            blk = mx.array([ids[ctx + 3 * b: ctx + 3 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=nc, capture_layer_ids=[5, 23, 41, 48])[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
        return mx.concatenate(outs)

    ref = run()
    # per call: vattn against the stock row-exact attention inside the real verify forward
    from omlx.patches.qwen35_verify_qmm import is_row_exact_armed
    orig = KN.banded_sink_attention
    errs = {"full": [], "sliding": []}

    def spy(q, k, v, rel, sink, *, scale, window=0, left_padding=None):
        r = orig(q, k, v, rel, sink, scale=scale, window=window, left_padding=left_padding)
        if is_row_exact_armed() and vattn.eligible(q, k, rel, left_padding):
            g = vattn.verify_attention_sdpa(q, k, v, rel, sink, scale, window).astype(mx.float32)
            rr = r.astype(mx.float32)
            errs["sliding" if window else "full"].append(mx.abs(g - rr).max() / (mx.abs(rr).max() + 1e-6))
        return r
    KN.banded_sink_attention = spy
    run()
    KN.banded_sink_attention = orig
    worst = {kind: max(e.item() for e in es) for kind, es in errs.items() if es}
    print("per-call relative error vs stock:", ", ".join(f"{k} {len(errs[k])} calls max {v:.1e}" for k, v in worst.items()))
    vattn.install(model)
    got = run()
    KN.banded_sink_attention = vattn._ORIG["bsa"]
    lp_r = ref - mx.logsumexp(ref, axis=-1, keepdims=True)
    lp_g = got - mx.logsumexp(got, axis=-1, keepdims=True)
    fin = mx.isfinite(lp_r) & mx.isfinite(lp_g)
    kl = mx.where(fin, mx.exp(lp_r) * (lp_r - lp_g), 0.0).sum(axis=-1)
    maxdiff = mx.where(fin, mx.abs(ref - got), 0.0).max().item()
    top1 = (mx.argmax(ref, axis=-1) == mx.argmax(got, axis=-1)).mean().item()
    print(f"model, context {ctx}: {ref.shape[0]} verify rows, mean KL {kl.mean().item():.2e}, "
          f"max KL {kl.max().item():.2e}, top-1 agreement {100 * top1:.1f}%, max |dlogit| {maxdiff:.3f}")
    # bf16 rounding per call (one SDPA over all rows' keys vs one per row); full layers exact
    return worst.get("full", 0.0) == 0.0 and worst.get("sliding", 0.0) < 1e-2 and top1 >= 0.95


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "model":
    print("PASS" if model_check() else "FAIL")
