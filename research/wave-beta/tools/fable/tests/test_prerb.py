#!/usr/bin/env python3
"""Bit-identity of the precomputed rollback (hook/fable_prerb.py) against oMLX's stock rollback.

  source ~/src/inkling-kernels/tools/live_env.sh
  ~/.local/share/uv/tools/omlx/bin/python -I tests/test_prerb.py [ctx_tokens] [blocks] [--time]

For each block shape the depth gate produces (plain j-draft blocks, j = 1..3; 4-row blocks narrowed
to j + 1 rows, j = 1, 2; kept-3 blocks): the same real-text tokens and the same scripted accepted
counts are run twice from fresh caches, once with the stock rollback and once with the slices
precomputed before the rollback call (what the server does before its sync). Compared bit for bit:
every block's logits and drafter taps, and 8 single-row decode steps afterwards, which read every
visit's keys and conv state. --time adds the host time of the rollback call in both modes.
"""
import os
import sys
import time
import types
from pathlib import Path

import mlx.core as mx

REPO = Path(os.environ.get("FABLE_REPO") or Path.home() / "src/inkling-kernels")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hook"))
os.environ.setdefault("INKLING_GATE", "full")
import decode_bench as db  # noqa: E402
import depthgate as G  # noqa: E402
import fable_prerb as P  # noqa: E402

KERNELS = os.environ.get("TEST_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
TAPS = [5, 23, 41, 48]
TEXT = (REPO / "NOTES.md").read_text()
K = G.K


def ctx(cache):
    return {"score": None, "active": False, "used": False, "visit": 0, "j": K, "h": None,
            "m": None, "cache": cache, "state": types.SimpleNamespace(depth=2), "depth": None}


def run(model, ids, n_ctx, n_blocks, mode, j, pre, rb_time=None):
    """mode plain: (j + 1)-row blocks; gated: (K + 1)-row blocks narrowed to j + 1; wide: K + 1 rows kept."""
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids[:n_ctx]]), cache=cache))
    pos, outs = n_ctx, []
    for i in range(n_blocks):
        acc = (i * 5 + i // 3) % (j + 1)                # scripted accepted count: 0..j
        rows = j + 1 if mode == "plain" else K + 1
        blk = mx.array([ids[pos:pos + rows]])
        if mode in ("gated", "wide"):                   # the gate's layer hook is live (wide: keeps all K)
            G._CYC = ctx(cache)
        try:
            res = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=TAPS)
            if mode == "gated":
                assert G._CYC["j"] == j, "the gate did not narrow"
        finally:
            G._CYC = None
        mx.eval(res[0], *res[3])
        outs += [res[0][:, :j + 1], *[c[:, :j + 1] for c in res[3]]]
        k_roll = j                                       # the rollback's draft count as the cycle sees it
        if pre:
            assert P.precompute(model, cache, k_roll), "precompute refused"
        t0 = time.perf_counter()
        if acc < j:
            # gated / wide blocks: the cycle believes K drafts; the gate's wrapper turns it into j
            ok = model.mtp_partial_rollback(cache, acc, K if mode in ("gated", "wide") else j)
            assert ok
        else:
            bg._clear_rollback(cache)
            P._TAB.clear()
        if rb_time is not None and acc < j:
            rb_time.append(time.perf_counter() - t0)
        pos += acc + 1
    for s in range(8):
        out = model(mx.array([[ids[pos + s]]]), cache=cache)
        mx.eval(out)
        outs.append(out)
    return outs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_ctx = int(args[0]) if args else 1024
    n_blocks = int(args[1]) if len(args) > 1 else 30
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    ids = tok.encode(TEXT)[: n_ctx + 4 * n_blocks + 64]
    mx.eval(model(mx.array([ids[:8]])))                  # kernels install on the first forward
    P.install_inner()                                    # innermost, as in the server hook
    G.FORCE = 1
    G.activate()
    G._install_layer_hook()
    failed = False
    cases = [("plain", 1), ("plain", 2), ("plain", 3), ("gated", 1), ("gated", 2), ("wide", 3)]
    for mode, j in cases:
        G.FORCE = j
        before = dict(P.STATS)
        ref = run(model, ids, n_ctx, n_blocks, mode, j, pre=False)
        mid = dict(P.STATS)
        got = run(model, ids, n_ctx, n_blocks, mode, j, pre=True)
        used = P.STATS["used"] - mid["used"]
        stock = mid["stock"] - before["stock"]
        same = [bool(mx.array_equal(a, b).item()) for a, b in zip(ref, got)]
        print(f"{mode:<5} j={j}: {sum(same)} of {len(same)} arrays bit-identical "
              f"({n_blocks} blocks at {n_ctx} context; rollbacks: {stock} stock in the reference, "
              f"{used} precomputed in the test, misses {P.STATS['miss'] - before['miss']})")
        failed |= not all(same) or used == 0 or (P.STATS["miss"] - before["miss"]) > 0
    if "--time" in sys.argv:
        for mode, j in cases:
            G.FORCE = j
            a, b = [], []
            run(model, ids, n_ctx, n_blocks, mode, j, pre=False, rb_time=a)
            run(model, ids, n_ctx, n_blocks, mode, j, pre=True, rb_time=b)
            a.sort(), b.sort()
            print(f"  {mode:<5} j={j}: rollback call median {1e6 * a[len(a) // 2]:.0f} us stock, "
                  f"{1e6 * b[len(b) // 2]:.0f} us with precomputed slices")
    print("FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
