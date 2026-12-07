"""Frequency-ranked token shortlists for INKLING_REPLAY_SHORTLIST (CPU only).

usage: make_shortlist.py OUT_PREFIX (--dumps DIR [DIR ...] | --mass DIR [DIR ...]) [--sizes 8192,16384,32768]

--dumps: DIR holds seq_*.npy token histories written by INKLING_COPY_DUMP (copyk.py); tokens are
ranked by count. --mass: DIR holds mass_*.npy from an INKLING_REPLAY_MASS capture
(tools/capture_depth3.sh MASS=1 PROMPT_FILE=tools/vocab_prompts.json); tokens are ranked by the
target's summed probability over every verify row, a much smoother estimate than counts. Use
requests other than the ones you will evaluate on, or the shortlist is fitted to the test text.
Writes OUT_PREFIX-<size>.npy (int32 token ids, most frequent first).
"""
import argparse
import glob
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--dumps", nargs="+", default=[])
ap.add_argument("--mass", nargs="+", default=[])
ap.add_argument("--sizes", default="8192,16384,32768")
a = ap.parse_args()
count = np.zeros(1 << 18, dtype=np.int64)
n = 0
for d in a.dumps:
    for f in glob.glob(os.path.join(d, "seq_*.npy")):
        ids = np.load(f).astype(np.int64)
        count += np.bincount(ids, minlength=len(count))[: len(count)]
        n += len(ids)
for d in a.mass:
    for f in glob.glob(os.path.join(d, "mass_*.npy")):
        m = np.load(f)
        count = count.astype(np.float64)
        count[: len(m)] += m
        n += int(open(f[:-4] + ".rows").read())
rank = np.argsort(-count, kind="stable")
seen = int((count > 0).sum())
print(f"{n} tokens, {seen} distinct")
for size in (int(x) for x in a.sizes.split(",")):
    keep = rank[: min(size, seen)].astype(np.int32)
    np.save(f"{a.out}-{size}.npy", keep)
    print(f"{a.out}-{size}.npy: {len(keep)} ids, covers {count[keep].sum() / max(n, 1):.4f} of the dump tokens")
