#!/usr/bin/env python3
"""exppad.py and expsplit.py replace oMLX's Inkling2Experts.routes: keywords a later oMLX adds to it must reach
oMLX's own routes, and the two this repository knows (`batched`, `s13`) must not stop its own paths.
CPU only: oMLX's routes is replaced by a recorder before the two modules install over it.

  $OMLX_PY -I tests/test_routes_kw.py
"""
import os
import sys
import types
from pathlib import Path

os.environ["INKLING_EXPERT_PAD"] = "300"
os.environ["INKLING_EXPERT_SPLITK"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402
from omlx.patches.inkling2 import verify_experts as VE  # noqa: E402

bad = total = 0
seen = []


def check(name, ok, note=""):
    global bad, total
    total += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name} {note}", flush=True)


def recorder(self, x, inds, call=None, sorted_rows=False, **kw):
    seen.append(dict(rows=int(inds.shape[0]), call=call, sorted_rows=sorted_rows, kw=dict(kw)))
    z = mx.zeros((*inds.shape, 4))
    return (z, None) if sorted_rows else z


stock = M.Inkling2Experts.routes
E, K = 128, 4
me = types.SimpleNamespace(w13=types.SimpleNamespace(weight=mx.zeros((E, 2, 2))), w2=types.SimpleNamespace(weight=mx.zeros((E, 2, 2))))
target = VE.PAIRS_PER_EXPERT * E
try:
    # --- exppad alone
    M.Inkling2Experts.routes = recorder
    import exppad  # noqa: E402

    assert exppad.install()
    routes = M.Inkling2Experts.routes
    rows = 90                                                      # 360 pairs: inside 300..511, padded to 512
    x, inds, s13 = mx.zeros((rows, 8)), mx.zeros((rows, K), dtype=mx.uint32), mx.ones((rows, K))
    seen.clear()
    z = routes(me, x, inds)
    check("exppad pads a mid-sized block as before", len(seen) == 1 and seen[0]["rows"] * K == target and z.shape[0] == rows and not seen[0]["kw"])
    seen.clear()
    z, order = routes(me, x, inds, sorted_rows=True, batched=True, s13=s13)
    check("exppad: `batched` goes on with the padded block, the per-row `s13` does not",
          len(seen) == 1 and seen[0]["rows"] * K == target and seen[0]["kw"] == {"batched": True} and order is None and z.shape[0] == rows)
    seen.clear()
    routes(me, x, inds, sorted_rows=True, something_new=1, s13=s13)
    check("exppad: an unknown keyword leaves the call to oMLX, unpadded, with every keyword",
          len(seen) == 1 and seen[0]["rows"] == rows and seen[0]["sorted_rows"] and set(seen[0]["kw"]) == {"something_new", "s13"})
    seen.clear()
    routes(me, x[:8], inds[:8], batched=False, s13=s13[:8])
    check("exppad: a small block passes through with both keywords", len(seen) == 1 and seen[0]["rows"] == 8 and set(seen[0]["kw"]) == {"batched", "s13"})

    # --- expsplit alone (the fused block and the split-K kernels need the real weights: the GPU tests cover them)
    M.Inkling2Experts.routes = recorder
    import expsplit  # noqa: E402

    orig_call = M.ExpertProj.__call__
    assert expsplit.install()
    routes = M.Inkling2Experts.routes
    seen.clear()
    routes(me, x[:8], inds[:8], batched=True, s13=s13[:8])
    check("expsplit: a small block passes through with both keywords",
          len(seen) == 1 and seen[0]["call"] is None and set(seen[0]["kw"]) == {"batched", "s13"})
    seen.clear()
    routes(me, x, inds, call=(1, 2, 3), sorted_rows=True, something_new=1)
    check("expsplit: an unknown keyword leaves the call to oMLX with its arguments",
          len(seen) == 1 and seen[0]["call"] == (1, 2, 3) and seen[0]["sorted_rows"] and seen[0]["kw"] == {"something_new": 1})
    seen.clear()
    routes(me, x[:8], inds[:8])
    check("expsplit: no keywords, nothing added", len(seen) == 1 and not seen[0]["kw"] and not seen[0]["sorted_rows"])
    M.ExpertProj.__call__ = orig_call
finally:
    M.Inkling2Experts.routes = stock
print(f"{total - bad}/{total} checks pass")
sys.exit(1 if bad else 0)
