#!/usr/bin/env python3
"""On an oMLX whose prefill runs several requests' chunks in one forward (`Inkling2Layer._packed_call`), with this
repository's kernels and the prefill switch loaded: every row of a packed forward leaves the cache its chunk
leaves when it runs alone, bit for bit. On an oMLX without packed prefill for this model the test is skipped.

  source tools/live_env.sh
  PYTHONPATH=<an oMLX tree with packed prefill> $OMLX_PY tests/test_packed_rows.py [--kernels LIST]
                                                    (default: $LIVE_KERNELS; --kernels "" for oMLX alone)

Three requests (470, 520 and 400 tokens of this repository's sources, each from its own place) are prefilled twice
on fresh caches: each alone, then the three in one packed forward. Then a second, uneven chunk per request (300
and 1,100 tokens and the shortest row oMLX packs for this model) on top of what is there, again alone and packed. Passes if every array of every layer's cache
state is identical between the two after each step, and the packed forwards were evaluated per visit under the
prefill switch's cap.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "600")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1000")
os.environ["INKLING_PREFILL_BUF_MB"] = os.environ.get("INKLING_PREFILL_BUF_MB") or "50"

import mlx.core as mx  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402

if not hasattr(M.Inkling2Layer, "_packed_call"):
    print("SKIP: this oMLX has no packed prefill for Inkling 2 (Inkling2Layer._packed_call)")
    sys.exit(0)

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402
import prefillbuf  # noqa: E402
from omlx.prefill.packed import PackedRow, packed_min_row_tokens, run_packed_prefill  # noqa: E402

args = sys.argv[1:]
kernels = args.pop(args.index("--kernels") + 1) if "--kernels" in args else os.environ.get("LIVE_KERNELS", "")

model, tok = db.load()
if kernels:
    db.install_kernels(model, kernels)
prefillbuf.activate()
text = "".join((HERE / f).read_text() for f in ("moe.py", "postmix.py", "attnfuse.py", "loopmix.py"))
ids = tok.encode(text)
FIRST, SECOND, STARTS = (470, 520, 400), (300, 1100, int(packed_min_row_tokens(model))), (0, 6000, 12000)
assert len(ids) >= STARTS[-1] + FIRST[-1] + SECOND[-1], f"the sources give only {len(ids)} tokens"
chunks = [[mx.array([ids[s:s + a]]), mx.array([ids[s + a:s + a + b]])] for s, a, b in zip(STARTS, FIRST, SECOND)]


def arrays(x, out):
    """Every array inside a cache state, in order (states nest lists and tuples and hold None for unset slots)."""
    if isinstance(x, mx.array):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            arrays(y, out)
    return out


def states(cache):
    out = arrays([c.state for c in cache], [])
    mx.eval(out)
    return out


def compare(name, alone, packed):
    worst, count, ok = 0.0, 0, True
    for r, (ca, cp) in enumerate(zip(alone, packed)):
        a, p = states(ca), states(cp)
        ok = ok and len(a) == len(p) and len(a) > 0
        for x, y in zip(a, p):
            same = x.shape == y.shape and x.dtype == y.dtype and bool(mx.all(x == y).item())
            if not same and x.shape == y.shape:
                worst = max(worst, float(mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item()))
            ok = ok and same
            count += 1
    print(f"{name}: {count} cache arrays of {len(alone)} rows, identical {ok}" + ("" if ok else f" (max |difference| {worst:.3g})"), flush=True)
    return ok


alone = [model.make_cache() for _ in chunks]
packed = [model.make_cache() for _ in chunks]
good = True
for step, label in ((0, f"first chunks {FIRST}"), (1, f"second chunks {SECOND} on top")):
    for row, cache in zip(chunks, alone):
        model(row[step], cache=cache)
        mx.eval([c.state for c in cache])
    before = dict(prefillbuf.STATS)
    run_packed_prefill(model, [PackedRow(request_id=str(i), tokens=row[step], cache=cache) for i, (row, cache) in enumerate(zip(chunks, packed))])
    mx.eval([c.state for cache in packed for c in cache])
    forwards, evals = prefillbuf.STATS["forwards"] - before["forwards"], prefillbuf.STATS["evals"] - before["evals"]
    good = compare(label, alone, packed) and good
    print(f"  the packed forward: {forwards} forward under the cap, {evals} visits evaluated", flush=True)
    good = good and forwards == 1 and evals >= 2
print("PASS" if good else "FAIL")
sys.exit(0 if good else 1)
