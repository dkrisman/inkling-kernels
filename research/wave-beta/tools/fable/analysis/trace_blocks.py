#!/usr/bin/env python3
"""GPU time per verify block by submission mode, from tools/trace_blocks.sh's output folder.

usage: trace_blocks.py OUTDIR      (blocks.xml, blocks.trace, windows.json)

Per mode window (trimmed by 0.2 s at both ends): the union of this process's GPU intervals per
block ("busy"), the sum of the intervals' own durations per block ("work": larger than busy when
command buffers overlap on the GPU), idle per block and command buffers per block.
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.expanduser("~/src/inkling-kernels"))
from trace_gpu import rows  # noqa: E402

out = sys.argv[1]
W = json.load(open(os.path.join(out, "windows.json")))
iv = []
for r in rows(os.path.join(out, "blocks.xml")):
    p = r.get("process")
    if p is None or "python" not in (p.attrib.get("fmt") or ""):
        continue
    s = int(r["start"].text)
    iv.append((s, s + int(r["duration"].text)))
iv = np.array(sorted(iv), np.int64)
toc = subprocess.run(["xctrace", "export", "--input", os.path.join(out, "blocks.trace"), "--toc"],
                     capture_output=True, text=True).stdout
sd = re.search(r"<start-date>(.*?)</start-date>", toc).group(1)
off = W["up"] - (W["wall"] - int(dt.datetime.fromisoformat(sd).timestamp() * 1e9))   # uptime -> trace clock
print(f"{len(iv)} GPU intervals; trace starts {sd}")
print(f"{'mode':<10} {'ms/block':>9} {'busy':>8} {'work':>8} {'idle':>7} {'buffers':>8}   (per block, ms; traced)")
for w in W["windows"]:
    a, b = w["u0"] - off + int(0.2e9), w["u1"] - off - int(0.2e9)
    frac = (b - a) / (w["u1"] - w["u0"])
    nb = w["blocks"] * frac
    m = (iv[:, 1] > a) & (iv[:, 0] < b)
    x = iv[m].copy()
    x[:, 0] = np.maximum(x[:, 0], a)
    x[:, 1] = np.minimum(x[:, 1], b)
    work = (x[:, 1] - x[:, 0]).sum()
    busy, cur = 0, None
    for s, e in x:
        if cur is None:
            cur = [s, e]
        elif s <= cur[1]:
            cur[1] = max(cur[1], e)
        else:
            busy += cur[1] - cur[0]
            cur = [s, e]
    if cur is not None:
        busy += cur[1] - cur[0]
    print(f"{w['mode']:<10} {w['ms_per_block']:9.2f} {busy / 1e6 / nb:8.2f} {work / 1e6 / nb:8.2f} "
          f"{(b - a - busy) / 1e6 / nb:7.2f} {m.sum() / nb:8.1f}")
