#!/usr/bin/env python3
"""Verify-block logits under two environment settings (each in its own process), compared bit for
bit (or by KL). For compile-time kernel switches.

  $OMLX_PY -I tests/test_env.py "INKLING_PREPROJ_WPF=0" "INKLING_PREPROJ_WPF=1" [ctx] [blocks]
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

KERNELS = "loopmix,moe,preproj,vattn,attnres,postmix,fullproj,attnfuse,overlap"


def child(out, ctx, blocks):
    sys.path[:0] = [(_root := str(Path(__file__).resolve().parents[1])), _root + "/experiments", _root + "/tools", _root + "/tests"]
    import mlx.core as mx
    import numpy as np
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    model, tok = db.load()
    db.install_kernels(model, KERNELS)
    ids = tok.encode((Path(__file__).resolve().parents[1] / "NOTES.md").read_text() * 4)[:ctx + 2 * blocks + 20]
    cache = make_prompt_cache(model)
    for s0 in range(0, ctx, 2048):
        mx.eval(model(mx.array([ids[s0:min(ctx, s0 + 2048)]]), cache=cache))
    outs = []
    rows = int(os.environ.get("TEST_ROWS", "3"))
    for b in range(blocks):
        if rows == 3:   # keep 2 of 3 rows per block
            blk = mx.array([ids[ctx + 2 * b: ctx + 2 * b + 3]])
        else:           # wide blocks: keep 1 row per block (rejected drafts)
            blk = mx.array([ids[ctx + b: ctx + b + rows]])
        lg = bg._call_backbone_captured(model, blk, cache, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(lg)
        outs.append(np.array(lg[0].astype(mx.float32)))
        if rows == 3:
            model.mtp_partial_rollback(cache, 1, 2)
        else:
            model.mtp_partial_rollback(cache, 0, rows - 1)
    np.save(out, np.concatenate(outs))


def main(a, b, ctx=3000, blocks=30):
    import numpy as np
    files = []
    for envs in (a, b):
        f = tempfile.mktemp(suffix=".npy")
        env = dict(os.environ, **dict(kv.split("=", 1) for kv in envs.split()))
        subprocess.run([sys.executable, "-I", __file__, "--child", f, str(ctx), str(blocks)], env=env,
                       check=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        files.append(f)
    x, y = np.load(files[0]), np.load(files[1])
    same = (x == y) | (np.isnan(x) & np.isnan(y))
    lx = x - np.logaddexp.reduce(x, -1, keepdims=True); ly = y - np.logaddexp.reduce(y, -1, keepdims=True)
    px = np.exp(lx)
    kl = np.where(px > 0, px * (lx - ly), 0).sum(-1)
    print(f"[{a}] vs [{b}]: {x.shape[0]} rows, non-identical {(~same).sum()}, KL mean {np.nanmean(kl):.2e}, "
          f"top-1 agree {100 * (x.argmax(-1) == y.argmax(-1)).mean():.1f}%")


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        main(sys.argv[1], sys.argv[2], *[int(v) for v in sys.argv[3:]])
