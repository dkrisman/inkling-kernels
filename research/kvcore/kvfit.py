#!/usr/bin/env python3
"""E112: fit the 8 magnitudes of a 4-bit KV code to the model's own keys and values (Lloyd-Max).

Input: samples of |x| / block maximum (blocks of 16 along the head dimension) saved by kvsim.py's `collect` mode
(INKLING_KV_SIM=collect, INKLING_KV_COLLECT=prefix) per key/value and full-attention visit. For keys and for values:
the 8 levels in (0, 1] that minimize the squared error of rounding each sample to the nearest level (1-D k-means
from several starts), next to the error of NVFP4's grid and of the uniform one on the same samples. The top level
is the clip: values above it round down to it. Writes the tables kvsim.py's `kvt4` mode reads.

  python3 kvfit.py SAMPLES_PREFIX OUT.json [--power P]     (P < 1 fits in a companded domain: |y|^P)
"""
import glob
import json
import sys

import numpy as np

NV = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]) / 6
IN = np.arange(8) / 7


def err(y, lv):
    mids = (lv[1:] + lv[:-1]) / 2
    q = lv[np.searchsorted(mids, y)]
    return float(np.mean((q - y) ** 2))


def lloyd(y, start, iters=60, power=1.0):
    z = y ** power
    lv = np.sort(np.asarray(start, dtype=np.float64) ** power)
    for _ in range(iters):
        idx = np.searchsorted((lv[1:] + lv[:-1]) / 2, z)
        new = np.array([z[idx == i].mean() if np.any(idx == i) else lv[i] for i in range(len(lv))])
        if np.max(np.abs(new - lv)) < 1e-6:
            break
        lv = new
    return np.sort(lv ** (1 / power))


def main():
    prefix, out = sys.argv[1], sys.argv[2]
    power = float(sys.argv[sys.argv.index("--power") + 1]) if "--power" in sys.argv else 1.0
    data = {}
    for f in glob.glob(prefix + ".*.npz"):
        z = np.load(f)
        for k in z.files:
            data.setdefault(k, []).append(z[k].astype(np.float64))
    data = {k: np.concatenate(v) for k, v in data.items()}
    table = {}
    rng = np.random.default_rng(0)
    for kind in "kv":
        y = np.concatenate([v for k, v in data.items() if k[0] == kind])
        if len(y) > 6_000_000:
            y = rng.choice(y, 6_000_000, replace=False)
        fits = [lloyd(y, s, power=power) for s in (NV.clip(1e-3), IN.clip(1e-3), np.linspace(0.05, 1, 8), np.quantile(y, np.linspace(0.1, 0.999, 8)))]
        best = min(fits, key=lambda lv: err(y, lv))
        rms = float(np.sqrt(np.mean(y ** 2)))
        print(f"{'keys' if kind == 'k' else 'values'}: {len(y)} samples; |y| mean {y.mean():.3f}, median {np.median(y):.3f}, rms {rms:.3f}; share under 0.1: {100 * np.mean(y < 0.1):.1f}%")
        print("  relative RMS error: NVFP4 grid %.4f, integer grid %.4f, fitted %.4f" % tuple(np.sqrt(err(y, lv)) / rms for lv in (NV, IN, best)))
        print("  fitted levels (of the block maximum): " + " ".join(f"{x:.3f}" for x in best) + f"   (NVFP4: {' '.join(f'{x:.3f}' for x in NV)})")
        per = [np.sqrt(err(data[f'{kind}{i}'], best)) / np.sqrt(np.mean(data[f'{kind}{i}'] ** 2)) for i in range(8) if f"{kind}{i}" in data]
        print("  fitted grid's relative RMS error per visit: " + " ".join(f"{x:.3f}" for x in per))
        table[kind] = [float(x / best[-1]) for x in best]
        table[f"{kind}_clip"] = float(best[-1])
    json.dump(table, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
