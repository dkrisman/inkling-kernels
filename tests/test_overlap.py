#!/usr/bin/env python3
"""overlap.py must not change results: verify blocks and decode steps, with and without the
mid-forward submits, on fresh caches, compared bit for bit (logits and captured hiddens).

  $OMLX_PY -I tests/test_overlap.py
"""

import sys
from pathlib import Path

import mlx.core as mx

sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
import decode_bench as db  # noqa: E402
import overlap  # noqa: E402


def run(model, tok, every):
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    overlap.EVERY = every
    ids = tok.encode("Write a haiku about the sea, then explain its meter. " * 8)
    cache = make_prompt_cache(model)
    mx.eval(model(mx.array([ids]), cache=cache))
    outs = []
    toks = [(i * 7919) % 50000 + 100 for i in range(200)]
    for s in range(20):   # 3-row verify blocks with layer captures, as the server runs them
        blk = mx.array([toks[3 * s:3 * s + 3]])
        res = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=[5, 23, 41, 48])
        outs += [res[0], res[1], *(res[3] or [])]
        mx.eval(outs[-6:])
    for s in range(20):   # single-row decode
        outs.append(model(mx.array([[toks[100 + s]]]), cache=cache))
        mx.eval(outs[-1])
    return outs


def main():
    model, tok = db.load()
    db.install_kernels(model, "loopmix,moe,preproj,overlap")
    ref = run(model, tok, 0)
    for every in (1, 4, 8):
        got = run(model, tok, every)
        same = all(mx.array_equal(a, b).item() for a, b in zip(ref, got))
        print(f"EVERY={every}: {len(got)} arrays bit-identical to no overlap: {same}")
        if not same:
            print("FAIL")
            return
    print("PASS")


if __name__ == "__main__":
    main()
