#!/usr/bin/env python3
"""Bit-identity of a prestarted verify (hook/fable_prestart.py) against the plain forward.

  source ~/src/inkling-kernels/tools/live_env.sh
  ~/.local/share/uv/tools/omlx/bin/python -I tests/test_prestart.py [ctx_tokens] [blocks]

Gated 4-row blocks (the gate forced to keep j = 1, 2 or 3 drafts), same tokens and accepted
counts, fresh caches, three ways:
  ref     the verify call alone;
  resume  the first V visits run first (as the module does after a cycle), then the verify call
          resumes at visit V;
  abort   the first V visits run, are undone, then the verify call runs whole.
Compared bit for bit: logits and drafter taps of every block and 8 decode steps afterwards.
"""
import os
import sys
import types
from pathlib import Path

import mlx.core as mx

REPO = Path(os.environ.get("FABLE_REPO") or Path.home() / "src/inkling-kernels")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hook"))
os.environ.setdefault("INKLING_GATE", "full")
import decode_bench as db  # noqa: E402
import depthgate as G  # noqa: E402
import fable_prestart as P  # noqa: E402

KERNELS = os.environ.get("TEST_KERNELS", "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap")
TAPS = [5, 23, 41, 48]
TEXT = (REPO / "NOTES.md").read_text()
K = G.K


def ctx(cache):
    return {"score": None, "active": False, "used": False, "visit": 0, "j": K, "h": None,
            "m": None, "cache": cache, "state": types.SimpleNamespace(depth=2), "depth": None}


def run(model, ids, n_ctx, n_blocks, j, how):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids[:n_ctx]]), cache=cache))
    pos, outs = n_ctx, []
    for i in range(n_blocks):
        acc = (i * 5 + i // 3) % (j + 1)
        toks = mx.array(ids[pos:pos + K + 1])
        state = types.SimpleNamespace(next_main=toks[:1], drafts=toks[1:])
        if how != "ref":                                 # what fable_prestart.cycle does after a cycle
            snap = P._snapshot(cache, K + 1)
            P._PRE["mode"] = "prefix"
            try:
                bg._call_backbone_captured(model, mx.concatenate([state.next_main, state.drafts])[None, :],
                                           cache, n_confirmed=1, capture_layer_ids=TAPS)
                raise AssertionError("the prefix forward ran to the end")
            except P._Prestarted as exc:
                cont = exc.args[0]
            finally:
                P._PRE["mode"] = None
            cont.update(state=state, next_main=state.next_main, drafts=state.drafts, cache=cache,
                        snap=snap, shape=(1, K + 1))
            P._PRE["cont"] = cont
            if how == "abort":
                P.abort("test")
        G._CYC = ctx(cache)
        try:
            res = bg._call_backbone_captured(model, mx.concatenate([state.next_main, state.drafts])[None, :],
                                             cache, n_confirmed=1, capture_layer_ids=TAPS)
            assert G._CYC["j"] == j, "the gate did not decide"
        finally:
            G._CYC = None
        assert P._PRE["cont"] is None
        mx.eval(res[0], *res[3])
        outs += [res[0][:, :j + 1], *[c[:, :j + 1] for c in res[3]]]
        if acc < j:
            assert model.mtp_partial_rollback(cache, acc, K)
        elif j < K:                                      # a narrowed cycle always rolls back (num_drafts = K)
            assert model.mtp_partial_rollback(cache, acc, K)
        else:
            bg._clear_rollback(cache)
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
    P.install_inner()                                    # innermost: before the kernels wrap the model call
    db.install_kernels(model, KERNELS)
    ids = tok.encode(TEXT)[: n_ctx + 4 * n_blocks + 64]
    mx.eval(model(mx.array([ids[:8]])))
    G.FORCE = 1
    G.activate()
    G._install_layer_hook()
    P.install_outer()
    failed = False
    for j in (1, 2, 3):
        G.FORCE = j
        ref = run(model, ids, n_ctx, n_blocks, j, "ref")
        for how in ("resume", "abort"):
            before = dict(P.STATS)
            got = run(model, ids, n_ctx, n_blocks, j, how)
            same = [bool(mx.array_equal(a, b).item()) for a, b in zip(ref, got)]
            d = {k: P.STATS[k] - before[k] for k in ("resumed", "aborted")}
            print(f"kept {j}: {how:<6} {sum(same)} of {len(same)} arrays bit-identical "
                  f"({n_blocks} blocks at {n_ctx} context; resumed {d['resumed']}, aborted {d['aborted']})")
            failed |= not all(same) or d["resumed" if how == "resume" else "aborted"] != n_blocks
    print("FAIL" if failed else "PASS")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
