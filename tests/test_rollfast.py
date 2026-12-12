#!/usr/bin/env python3
"""rollfast: oMLX's batched rollback with and without the memoized shifts, on copies of one merged cache after a
[B, 3] verify forward, with mixed accepted counts (so the per-request roll runs): every cache array bit-identical,
three rollbacks in a row (the memo reused). Then ms of host time per rollback.

  source tools/live_env.sh
  $OMLX_PY -I tests/test_rollfast.py
"""
import copy
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [(_root := str(HERE)), _root + "/experiments", _root + "/tools", _root + "/tests"]
os.environ["INKLING_ROLLBACK_MEMO"] = "1"
import decode_bench as db  # noqa: E402
import rollfast  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from omlx.patches.mlx_lm_mtp import batch_generator as bg  # noqa: E402

model, tok = db.load()
db.install_kernels(model, os.environ.get("LIVE_KERNELS", ""))
B, CTX, R = 8, 600, 3
toks = tok.encode(open(HERE / "NOTES.md").read())
rows = []
for b in range(B):
    c = make_prompt_cache(model)
    mx.eval(model(mx.array([toks[997 * b:997 * b + CTX + 37 * b]]), cache=c))
    rows.append(c)
cache = [type(rows[0][j]).merge([rc[j] for rc in rows]) for j in range(len(rows[0]))]
cache = model.restore_cache(cache) if hasattr(model, "restore_cache") else cache


def arrays(c):
    out = []
    for e in c:
        st = getattr(e, "state", None)
        if isinstance(st, (list, tuple)):
            out += [a for a in st if isinstance(a, mx.array)]
        cc = getattr(e, "cache", None)
        if isinstance(cc, list):
            out += [a for a in cc if isinstance(a, mx.array)]
    return out


accepted_sets = [[0, 1, 2, 0, 2, 1, 1, 0], [2, 2, 1, 0, 0, 1, 2, 2], [1, 0, 2, 2, 1, 0, 0, 1]]
pos = CTX
results = {}
for arm in ("stock", "memo"):
    if arm == "memo":
        rollfast.install()
    c = copy.deepcopy(cache)
    p = pos
    for acc in accepted_sets:
        blk = mx.array([toks[997 * b + p + 37 * b:997 * b + p + 37 * b + R] for b in range(B)])
        out = bg._call_backbone_captured(model, blk, c, n_confirmed=1, capture_layer_ids=None)[0]
        mx.eval(out)
        t0 = time.perf_counter()
        assert model.rollback_speculative_cache(c, None, acc, R) == acc
        results.setdefault(arm, []).append(time.perf_counter() - t0)
        mx.eval(arrays(c))
        p += 1
    results[arm + "_arrays"] = arrays(c)
a, b_ = results["stock_arrays"], results["memo_arrays"]
same = len(a) == len(b_) and all(x.shape == y.shape and bool(mx.array_equal(x, y).item()) for x, y in zip(a, b_))
print(f"{len(a)} cache arrays after 3 rollbacks: {'all bit-identical' if same else 'DIFFER'}; memo stats {rollfast.STATS}")
print(f"host ms per rollback: stock {[round(1e3 * t, 2) for t in results['stock']]}, memo {[round(1e3 * t, 2) for t in results['memo']]}")
if same and not rollfast.STATS["trims"]:
    print("SKIP: the rollback memo is not installed on this oMLX (its cache.trim changed); the stock rollback ran twice, bit-identical")
else:
    print("PASS" if same else "FAIL")
sys.exit(0 if same else 1)
