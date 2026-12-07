#!/usr/bin/env python3
"""KL vs stock at chosen positions for every variant check_logits --out saved.
  python3 spike_table.py DIR lang:pos,pos ...      (DIR/<lang>/<variant>.npy)"""
import glob, os, sys
import numpy as np
d = sys.argv[1]
for spec in sys.argv[2:]:
    lang, pos = spec.split(":"); pos = [int(p) for p in pos.split(",")]
    ref = np.load(f"{d}/{lang}/stock_a.npy"); pr = np.exp(ref)
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{d}/{lang}/*.npy") if not f.endswith(("seq.npy", "stock_a.npy", "stock_b.npy")))
    names = [n for n in ("prefill", "patched") if n in names] + [n for n in names if n not in ("prefill", "patched")]
    print(f"== {lang}: KL at positions {pos}; mean / median over all positions")
    for n in names:
        x = np.load(f"{d}/{lang}/{n}.npy"); ok = np.isfinite(ref) & np.isfinite(x)
        kl = np.where(ok, pr * (np.where(ok, ref, 0) - np.where(ok, x, 0)), 0).sum(-1)
        print(f"  {n:<13}" + "".join(f"{kl[p]:8.3f}" for p in pos) + f"   {kl.mean():.2e} / {np.median(kl):.2e}")
