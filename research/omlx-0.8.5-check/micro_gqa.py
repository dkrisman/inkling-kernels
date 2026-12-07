#!/usr/bin/env python3
"""Replay a captured sliding-window gqa_flash_decode_attention call with variants; ms per call (synced, median of 7x40)."""
import os, sys, time, statistics as st
import mlx.core as mx
from omlx.patches.inkling2 import kernels as KN
f = sys.argv[1]
d = dict(mx.load(f))
kw = dict(scale=float(d["scale"].item()), window=int(d["window"].item()))
if "left_padding" in d: kw["left_padding"] = d["left_padding"]
tails = [int(x) for x in d["tails"].tolist()] if "tails" in d else None
variants = [("as captured", tails)]
if tails is not None:
    variants += [("tails=None", None), ("tails all 0", [0] * len(tails))]
for wr in ([None, 0] if hasattr(KN, "_WINDOW_ROWS_MAX") else [None]):
    if wr is not None: KN._WINDOW_ROWS_MAX = wr
    for name, t in variants:
        extra = {} if t is None and "tails" not in KN.gqa_flash_decode_attention.__code__.co_varnames else {"tails": t}
        fn = lambda: KN.gqa_flash_decode_attention(d["q"], d["k"], d["v"], d["rel"], d["sink"], **kw, **extra)
        for _ in range(10): mx.eval(fn())
        ts = []
        for _ in range(7):
            mx.synchronize(); t0 = time.perf_counter()
            for _ in range(40): mx.eval(fn())
            mx.synchronize(); ts.append((time.perf_counter() - t0) / 40)
        print(f"{os.path.basename(f)} q{tuple(d['q'].shape)} k{tuple(d['k'].shape)} window_rows_max={wr} {name:12s}: {1e3*st.median(ts):.3f} ms")
