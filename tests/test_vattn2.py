#!/usr/bin/env python3
"""vattn2 (window attention + in-place append) against oMLX's row-exact verify attention over
windows.append, on real window states; then verify-block logits in the model.

  $OMLX_PY -I tests/test_vattn2.py [unit|model]
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import vattn2  # noqa: E402


def reference(q, k, v, rel, sink, scale, window):
    from omlx.patches.inkling2 import kernels as K
    L, S = q.shape[2], k.shape[2]
    rows = [K._decode_attention(q[:, :, r:r + 1], k[:, :, :S - L + 1 + r], v[:, :, :S - L + 1 + r],
                                rel[:, r:r + 1], sink[:, r:r + 1], scale, window).transpose(0, 2, 1, 3)
            for r in range(L)]
    return mx.concatenate(rows, axis=1).transpose(0, 2, 1, 3)


def unit():
    from omlx.patches.inkling2 import cache as windows
    mx.random.seed(0)
    ok = True
    for pre, L in ((5, 3), (300, 3), (1021, 3), (1030, 3), (1500, 2), (2000, 4), (1700, 3)):
        st = windows.ArraysCache(windows.SLOTS, window=1024)
        k0 = mx.random.normal((1, 8, pre, 128)).astype(mx.bfloat16)
        v0 = mx.random.normal((1, 8, pre, 128)).astype(mx.bfloat16)
        windows.append(st, k0, v0)
        mx.eval(st.cache[0], st.cache[1])
        buf = windows._buffer(st)
        if buf.n + L > buf.capacity:   # force room, as the server's buffers usually have
            windows.append(st, k0[:, :, :1], v0[:, :, :1]); windows.trim(st, [1])
            buf = windows._buffer(st)
        q = mx.random.normal((1, L, 24, 128)).astype(mx.bfloat16)
        kn = mx.random.normal((1, L, 8, 128)).astype(mx.bfloat16)
        vn = mx.random.normal((1, L, 8, 128)).astype(mx.bfloat16)
        rel = (mx.random.normal((1, L, 24, 1024)) * 2).astype(mx.bfloat16)
        sink = mx.random.normal((1, L, 24)).astype(mx.bfloat16)
        scale = 128 ** -0.5
        # reference: a copy of the state through windows.append
        ref_st = windows.ArraysCache(windows.SLOTS, window=1024)
        ref_st.cache = list(st.cache)
        kk, vv, _ = windows.append(ref_st, kn.transpose(0, 2, 1, 3), vn.transpose(0, 2, 1, 3))
        ref = reference(q.transpose(0, 2, 1, 3), kk, vv, rel, sink, scale, 1024).transpose(0, 2, 1, 3)
        ref_keys = ref_st.cache[0]
        mx.eval(ref, ref_keys, ref_st.cache[1])
        if buf.n + L > buf.capacity:
            print(f"pre={pre} L={L}: no room, skipped"); continue
        first = windows._floor_tile(buf.n - 1023)
        nold = buf.n
        got = vattn2.window_attention(q, kn, vn, buf.keys, buf.values, rel, sink, first=first, nold=nold,
                                      scale=scale, window=1024)
        mx.eval(got)
        new_k = buf.keys[:, :, nold:nold + L]
        kerr = mx.abs(new_k.astype(mx.float32) - kn.transpose(0, 2, 1, 3).astype(mx.float32)).max().item()
        err = mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max().item()
        rel_err = err / max(mx.abs(ref.astype(mx.float32)).max().item(), 1e-6)
        good = rel_err < 2e-2 and kerr == 0
        ok &= good
        print(f"pre={pre:5d} L={L} S={nold + L - first}: max abs err {err:.2e} (rel {rel_err:.1e}), "
              f"append err {kerr} {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return ok


def model(ctx=3000, blocks=32):
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,vattn,attnres,postmix,vattn2,overlap")
    text = (Path(__file__).resolve().parents[1] / "NOTES.md").read_text()
    ids = tok.encode(text)[:ctx + 2 * blocks + 4]

    def run(enabled):
        vattn2.ENABLED = enabled
        cache = make_prompt_cache(model)
        for s0 in range(0, ctx, 2048):
            mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
        outs = []
        for b in range(blocks):   # keep 2 of 3 tokens per block (exercises rollback after the append)
            blk = mx.array([ids[ctx + 2 * b: ctx + 2 * b + 3]])
            lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
            mx.eval(lg)
            outs.append(lg[0].astype(mx.float32))
            model.mtp_partial_rollback(cache, 1, 2)
        vattn2.ENABLED = True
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

    # compile caches trace the first path: rebuild between runs
    import chaincost
    ref = run(False)
    chaincost.rebuild(model.model)
    s0 = dict(vattn2.STATS)
    got = run(True)
    print("vattn2 calls:", {k: vattn2.STATS[k] - s0[k] for k in s0})
    chaincost.rebuild(model.model)
    compare(ref, run(False), "live vs live")
    kl, top1 = compare(ref, got, "vattn2 vs live")
    # both against oMLX's row-exact per-row attention (vattn off as well)
    import vattn
    from omlx.patches.inkling2 import kernels as KN
    patched = KN.banded_sink_attention
    KN.banded_sink_attention = vattn._ORIG["bsa"]
    exact = run(False)
    KN.banded_sink_attention = patched
    compare(exact, ref, "vattn vs exact")
    compare(exact, got, "vattn2 vs exact")
    ok = kl < 2e-3 and top1 >= 0.95
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "unit"
    sys.exit(0 if (unit() if mode == "unit" else model()) else 1)
