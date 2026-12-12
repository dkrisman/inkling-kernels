#!/usr/bin/env python3
"""Are two replays (recapture.py outputs) the same bit for bit? Compares taps, top ids and log-probabilities per file.

  python same_caps.py DIR_A DIR_B
"""
import glob
import os
import sys

import numpy as np

a, b = sys.argv[1:3]
same = diff = 0
for f in sorted(glob.glob(a + "/*.npz")):
    g = os.path.join(b, os.path.basename(f))
    if not os.path.exists(g):
        continue
    with np.load(f) as x, np.load(g) as y:
        ok = all(np.array_equal(x[k], y[k]) for k in ("tokens", "taps", "top_ids", "top_lp"))
    same += ok
    diff += not ok
    if not ok:
        print("differs:", os.path.basename(f))
print(f"{same} identical, {diff} different, of the files in both")
