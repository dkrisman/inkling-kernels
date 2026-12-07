#!/usr/bin/env python3
"""Model-level check of depthgate.py: a verify block narrowed mid-forward to j + 1 rows must equal a
plain (j + 1)-row verify (loads the model: run it like the other test_*.py, not while benchmarking).

  INKLING_GATE=1|full $OMLX_PY -I tests/test_depthgate.py [ctx_tokens] [blocks] [--time]

For each j < K: reference (j + 1)-row verify blocks through oMLX's verify wrapper, rolled back with
mtp_partial_rollback(cache, accepted, j) (or cleared when all j are accepted). Gated: (K + 1)-row
blocks with the gate forced to keep j drafts after visit GATE_VISIT, rolled back as the cycle
would (accepted of K drafts, through depthgate's rollback). Same real-text tokens and the same
accepted pattern, fresh caches.
Compared bit for bit: logits rows 0..1, the drafter taps, and single-row decode steps afterwards
(which read every visit's keys and conv state, so a cache left one row off shows up there).
--time adds synced ms per block for 3-row, narrowed and 2-row blocks.
"""
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import depthgate as G  # noqa: E402

KERNELS = os.environ.get("TEST_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
TAPS = [5, 23, 41, 48]
TEXT = (HERE / "NOTES.md").read_text()


import types  # noqa: E402
os.environ.setdefault("INKLING_GATE", "1")
K = G.K


def ctx(cache):
    return {"score": None, "active": False, "used": False, "visit": 0, "j": K, "h": None,
            "m": None, "cache": cache, "state": types.SimpleNamespace(depth=2), "depth": None}


def run(model, ids, n_ctx, n_blocks, mode, j=1, timing=None):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids[:n_ctx]]), cache=cache))
    pos, outs = n_ctx, []
    for i in range(n_blocks):
        acc = (i * 5 + i // 3) % (j + 1)            # scripted accepted count: 0..j
        rows = j + 1 if mode == "plain" else K + 1
        blk = mx.array([ids[pos:pos + rows]])
        if mode == "gated":
            G._T.cyc = ctx(cache)
        t0 = time.perf_counter()
        try:
            res = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=TAPS)
            narrowed = mode == "gated" and G._T.cyc["j"] == j
        finally:
            G._T.cyc = None
        keep = [res[0][:, :j + 1], *[c[:, :j + 1] for c in res[3]]] if mode != "plain" else [res[0], *res[3]]
        mx.eval(res[0], *res[3])
        if timing is not None and i >= 4:
            timing.append(time.perf_counter() - t0)
        if mode == "gated":
            assert narrowed, "the gate did not narrow (layer hook not reached?)"
            assert tuple(res[0].shape[:2]) == (1, K + 1), res[0].shape
        if mode == "plain":
            if acc < j:
                assert model.mtp_partial_rollback(cache, acc, j)
            else:
                bg._clear_rollback(cache)
        elif mode == "gated":                       # the cycle believes K drafts and accepted <= j
            assert model.mtp_partial_rollback(cache, acc, K)
        else:                                       # "wide": a full (K + 1)-row block, timing only
            assert model.mtp_partial_rollback(cache, min(acc, K - 1), K)
        outs += keep
        pos += acc + 1
    for s in range(8):                              # decode steps read every visit's cache
        out = model(mx.array([[ids[pos + s]]]), cache=cache)
        mx.eval(out)
        outs.append(out)
    return outs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n_ctx = int(args[0]) if args else 1024
    n_blocks = int(args[1]) if len(args) > 1 else 40
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    ids = tok.encode(TEXT)[: n_ctx + 3 * n_blocks + 64]
    mx.eval(model(mx.array([ids[:8]])))             # first forward: kernels install before the gate wraps
    G.FORCE = 1
    G.activate()
    G._install_layer_hook()
    failed = False
    for j in range(1, K):
        G.FORCE = j
        ref = run(model, ids, n_ctx, n_blocks, "plain", j)
        got = run(model, ids, n_ctx, n_blocks, "gated", j)
        same = [bool(mx.array_equal(a, b).item()) for a, b in zip(ref, got)]
        print(f"{K + 1} rows narrowed to {j + 1} vs a {j + 1}-row verify: {sum(same)} of {len(same)} arrays "
              f"bit-identical ({n_blocks} blocks at {n_ctx} context, gate after visit {G.GATE_VISIT}, then 8 decode steps)")
        failed |= not all(same)
    if failed:
        worst = max(float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item()) for a, b in zip(ref, got))
        la, lb = ref[-1].astype(mx.float32).reshape(-1), got[-1].astype(mx.float32).reshape(-1)
        pa = mx.softmax(la)
        kl = float((pa * (mx.log_softmax(la) - mx.log_softmax(lb))).sum().item())
        print(f"FAIL: max abs difference {worst:.3e}; last decode step KL {kl:.2e}, "
              f"same argmax {bool((mx.argmax(la) == mx.argmax(lb)).item())}")
        print("(one-ulp bf16 differences would mean some kernel's arithmetic depends on the row count;"
              " large ones mean a cache or block slice is wrong)")
        sys.exit(1)
    if "--time" in sys.argv:
        for mode, j in [("wide", K)] + [x for jj in range(1, K) for x in (("gated", jj), ("plain", jj))]:
            G.FORCE = j
            t = []
            run(model, ids, n_ctx, max(n_blocks, 60), mode, j, timing=t)
            t.sort()
            print(f"  {mode:<6} j={j} block: median {1000 * t[len(t) // 2]:.2f} ms synced")
    print("PASS")


if __name__ == "__main__":
    main()
