#!/usr/bin/env python3
"""packfill (INKLING_PACK_PREFILL): every row of a packed prefill forward leaves the cache its chunk leaves when it
runs alone, bit for bit, with this repository's kernels and the prefill switch loaded. Skipped on an oMLX that packs
Inkling 2 prefill itself (tests/test_packed_rows.py covers that).

  source tools/live_env.sh
  $OMLX_PY -I tests/test_packfill.py [--kernels LIST] [--cases A+B+C/D+E+F,...] [--time]
                                           (default: $LIVE_KERNELS; --kernels "" for oMLX alone)

A case is the requests' first chunks, then after "/" a second chunk per request on top of the first (0: that request
is done). Default cases: three requests of 470, 520 and 400 tokens with uneven second chunks; two short ones (64
and 100); four of about 500; a short one beside a long one; chunks at oMLX's kernel thresholds (512 and 769
tokens: 4,096 and 6,152 routes); four around this repository's expert-kernel limit (128 tokens); a request of
9,000 tokens (with kvpack loaded its full-attention caches are packed from 8,192) and its next chunk. Every chunk is
at least 64 tokens, oMLX's floor for a packed row: shorter chunks alone take other kernels, and are not exact. Requests are prefilled twice on fresh caches: each alone, the way the scheduler
runs a chunk, then together in packed forwards. With kernels, the ones the server adds by switch are installed too
(exppad, batchkern, expsplit, rowsplit, projfuse, as tools/live_env.sh sets them). Passes if every array of every layer's cache state is identical
after each step, and so are the layers a block drafter captures (three of them are asked for, as the scheduler
does for the drafter), cut per request. --time adds the time of both ways (one process, warm: for information).
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "600")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1000")
os.environ["INKLING_PREFILL_BUF_MB"] = os.environ.get("INKLING_PREFILL_BUF_MB") or "50"

import mlx.core as mx  # noqa: E402
from omlx.patches.inkling2 import model as M  # noqa: E402

if hasattr(M.Inkling2Layer, "_packed_call"):
    print("SKIP: this oMLX packs Inkling 2 prefill itself (tests/test_packed_rows.py)")
    sys.exit(0)

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "tools")]
import decode_bench as db  # noqa: E402
import packfill  # noqa: E402
import prefillbuf  # noqa: E402
from omlx.prefill.packed import PackedRow  # noqa: E402

args = sys.argv[1:]


def opt(name, default):
    return args[args.index(name) + 1] if name in args else default


kernels = opt("--kernels", os.environ.get("LIVE_KERNELS", ""))
cases = opt("--cases", "470+520+400/300+1100+64,64+100/64+0,500+480+510+470,100+900/700+0,512+769/257+255,129+140+64+500/64+70+300+100,9000+300/400+350")
timed = "--time" in args

model, tok = db.load()
if kernels:
    db.install_kernels(model, kernels)
    server = []                                                     # the kernels the server hook adds by switch (omlx_hook/conc.py)
    for env, name in (("INKLING_EXPERT_PAD", "exppad"), ("INKLING_BATCH_KERNELS", "batchkern"), ("INKLING_EXPERT_SPLITK", "expsplit"),
                      ("INKLING_ROWMM_SPLITK", "rowsplit"), ("INKLING_PROJ_FUSE", "projfuse")):
        if os.environ.get(env) and __import__(name).install():
            server.append(name)
    kernels += "".join("," + n for n in server)
assert packfill.install_model()
prefillbuf.activate()
text = "".join((HERE / f).read_text() for f in ("moe.py", "postmix.py", "attnfuse.py", "loopmix.py", "kvpack.py", "expsplit.py"))
ids = tok.encode(text)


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


TAPS = [1, 20, model.model.num_visits]                              # layer visits a drafter might read; the last is the output


def same_taps(alone_out, packed_out, live, step):
    """The captured layers of the packed forward, cut per request, against each request's own."""
    ok, at = True, 0
    for r in live:
        n = step[r]
        for la, lp in zip(alone_out[r].hidden_states, packed_out.hidden_states):
            ok = ok and bool(mx.all(la == lp[:, at:at + n]).item())
        at += n
    return ok


def compare(alone, packed):
    worst, count, ok = 0.0, 0, True
    for ca, cp in zip(alone, packed):
        a, p = states(ca), states(cp)
        ok = ok and len(a) == len(p) and len(a) > 0
        for x, y in zip(a, p):
            same = x.shape == y.shape and x.dtype == y.dtype and bool(mx.all(x == y).item())
            if not same and x.shape == y.shape:
                worst = max(worst, float(mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item()))
            ok = ok and same
            count += 1
    return ok, count, worst


good, pos = True, 0
for case in cases.split(","):
    steps = [[int(n) for n in part.split("+")] for part in case.split("/")]
    rows = len(steps[0])
    chunks = []
    for r in range(rows):                                           # each request its own stretch of the text
        need = sum(step[r] for step in steps)
        assert pos + need <= len(ids), f"the sources give only {len(ids)} tokens"
        seq, at = ids[pos:pos + need], 0
        pos += need
        chunks.append([])
        for step in steps:
            chunks[r].append(mx.array([seq[at:at + step[r]]]) if step[r] else None)
            at += step[r]
    for rep in range(2 if timed else 1):                            # with --time the first pass warms the shapes up
        alone = [model.make_cache() for _ in range(rows)]
        packed = [model.make_cache() for _ in range(rows)]
        for s, step in enumerate(steps):
            live = [r for r in range(rows) if step[r]]
            t0 = time.perf_counter()
            outs = {}
            for r in live:
                outs[r] = model(chunks[r][s], cache=alone[r], capture_layer_ids=TAPS)
                mx.eval([c.state for c in alone[r]])
            t1 = time.perf_counter()
            before = dict(packfill.STATS)
            if len(live) > 1:
                out = packfill.run(model, [PackedRow(request_id=str(r), tokens=chunks[r][s], cache=packed[r]) for r in live], TAPS)
                mx.eval([c.state for r in live for c in packed[r]])
            else:
                out = model(chunks[live[0]][s], cache=packed[live[0]], capture_layer_ids=TAPS)
                mx.eval([c.state for c in packed[live[0]]])
            t2 = time.perf_counter()
            ran = packfill.STATS["forwards"] - before["forwards"] == (1 if len(live) > 1 else 0)
            shared = packfill.STATS["shared_expert_rows"] - before["shared_expert_rows"]
            ok, count, worst = compare(alone, packed)
            taps = same_taps(outs, out, live, step)
            good = good and ok and ran and taps
            if rep == (1 if timed else 0):
                print(f"{case} step {s + 1} {tuple(step[r] for r in live)}: {count} cache arrays of {rows} requests identical {ok}"
                      + ("" if ok else f" (max |difference| {worst:.3g})") + ("" if ran else "; NO PACKED FORWARD RAN")
                      + f"; captured layers identical {taps}; experts shared by {shared // model.model.num_visits} of {len(live)}"
                      + (f"; alone {1000 * (t1 - t0):.0f} ms, packed {1000 * (t2 - t1):.0f} ms" if timed else ""), flush=True)
good = good and packfill.STATS["shared_expert_rows"] > 0
print(f"packed forwards {packfill.STATS['forwards']}, rows {packfill.STATS['rows']}, tokens {packfill.STATS['tokens']}, "
      f"rows whose experts ran shared {packfill.STATS['shared_expert_rows']}; "
      f"kernels {kernels or '-'}")
print("PASS" if good else "FAIL")
sys.exit(0 if good else 1)
