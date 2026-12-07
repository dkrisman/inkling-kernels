#!/usr/bin/env python3
"""Which layers' batched expert blocks reach the split-K kernels (E76)?

test_expsplit_logits counted 80 split-K calls per batch shape on Inkling 2 Small: 40 layers x (w13, w2), not 48.
Compile is disabled here so every visit calls through; each routes() / gather() call is recorded with its layer
index, path and pair count.

  INKLING_MODEL=Inkling-2-Small-oQ4e INKLING_EXPERT_SPLITK=1 INKLING_EXPERT_SPLITK_MIN=128 \
      $OMLX_PY -I research/small/splitk_layers.py [B]
"""
import collections
import os
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import decode_bench as db  # noqa: E402

B = int(sys.argv[1]) if len(sys.argv) > 1 else 16
model, tok = db.load()
import expsplit  # noqa: E402

expsplit.install()
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

layers = [m for _, m in model.named_modules() if type(m).__name__ == "Inkling2Layer"]
owner = {id(l.mlp.experts): i for i, l in enumerate(layers)}
proj_owner = {id(l.mlp.experts.w13): i for i, l in enumerate(layers)}
proj_owner.update({id(l.mlp.experts.w2): i for i, l in enumerate(layers)})
seen = collections.defaultdict(list)

orig_routes = M.Inkling2Experts.routes


def routes(self, x, inds, call=None):
    seen[owner.get(id(self))].append(("routes", int(inds.size), call is not None, M.is_row_exact_armed()))
    return orig_routes(self, x, inds, call)


M.Inkling2Experts.routes = routes
orig_gather = expsplit.gather


def gather(proj, x, idx, *a, **k):
    seen[proj_owner.get(id(proj))].append(("splitk", int(x.shape[0])))
    return orig_gather(proj, x, idx, *a, **k)


expsplit.gather = gather

text = tok.encode(open(ROOT / "NOTES.md").read())
caches = []
for b in range(B):
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([text[997 * b: 997 * b + 1024]]), cache=c))
    caches.append(c)
m = [type(caches[0][j]).merge([c[j] for c in caches]) for j in range(len(caches[0]))]
m = model.restore_cache(m) if hasattr(model, "restore_cache") else m
seen.clear()
mx.disable_compile()
blk = mx.array([text[997 * b + 1024: 997 * b + 1027] for b in range(B)])
mx.eval(bg._call_backbone_captured(model, blk, m, n_confirmed=1, capture_layer_ids=None)[0])
full = [i for i, l in enumerate(layers) if not l.sliding]
for i in range(len(layers)):
    kinds = collections.Counter(e[0] for e in seen.get(i, []))
    print(f"layer {i:2d} {'full   ' if i in full else 'sliding'} {dict(kinds)} {seen.get(i, [])[:3]}")
print("layers without split-K:", [i for i in range(len(layers)) if not any(e[0] == "splitk" for e in seen.get(i, []))])
mx.synchronize()
mx.clear_cache()
