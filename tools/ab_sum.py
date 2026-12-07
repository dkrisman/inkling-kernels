"""Summarize ab_host.sh runs: per variant, chat tok/s, probe3 sync-to-sync, tokens per cycle (accept
log) and ms per token, mean and spread over rounds.  usage: ab_sum.py name1 name2 ..."""
import glob
import re
import sys

import numpy as np

import os
S = os.environ.get("OUT", "/tmp/inkling-ab")
base = None
for name in sys.argv[1:]:
    rows = []
    for log in sorted(glob.glob(f"{S}/side-{name}-r*.log")):
        r = log.split("-r")[-1].split(".")[0]
        txt = open(log, errors="replace").read()
        s2s = re.findall(r"s2s ([\d.]+)", txt)
        tpc = re.findall(r"\(([\d.]+) tokens per cycle\)", txt)
        pp = []
        res = f"{S}/res-{name}-r{r}.txt"
        try:
            tg = [float(l.split()[7]) for l in open(res) if len(l.split()) > 7]
            pp = [float(l.split()[6]) for l in open(res) if len(l.split()) > 7 and l.split()[1] == "longctx"]
        except FileNotFoundError:
            tg = []
        if s2s and tpc and tg:
            rows.append((float(s2s[-1]), float(tpc[-1]), float(s2s[-1]) / float(tpc[-1]), np.mean(tg), np.mean(pp) if pp else np.nan))
    if not rows:
        continue
    a = np.array(rows)
    m = a.mean(0)
    if base is None:
        base = m
    print(f"{name:<8} n={len(a)}  s2s {m[0]:.3f} ms  tok/cycle {m[1]:.3f}  ms/token {m[2]:.4f} "
          f"({100*(m[2]/base[2]-1):+.2f}%, rounds {' '.join(f'{x:.4f}' for x in a[:,2])})  "
          f"chat {m[3]:.1f} tok/s ({100*(m[3]/base[3]-1):+.1f}%)  longctx PP {m[4]:.0f}")
