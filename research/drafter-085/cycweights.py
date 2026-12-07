#!/usr/bin/env python3
"""E111: loss weights that count cycles, from cyclesim.py's per-anchor acceptances of the starting checkpoint.

For each sequence: g_j[t] = cycles saved per unit of acceptance of draft j at anchor t (-dC/da_j[t]) at fixed depth 3,
from the expected walk (cyclesim.py) and its backward pass. The walk's start is spread over the first 4 anchors, so
the weights don't carry the phase of one particular start. Scaled so the mean weight of draft 1 over all loaded
anchors is 1 (draft 2 and 3 then average about 0.47 and 0.18, E110).

  load(["DIR/dense-NAME.npz", ...]) -> {(set name, file name): float32 [anchors, 3]}; the set name is the cache folder's
  name without its "w-" prefix (w-gen/dense-e51.npz -> "gen"), and anchor i is position max(n_prompt, 1) + i.
"""
import os

import numpy as np

K = 3


def sens(acc):
    a = acc.astype(np.float64)
    n = len(a)
    a1, a2, a3 = a[:, 0], a[:, 1], a[:, 2]
    pk = np.stack([1 - a1, a1 * (1 - a2), a1 * a2 * (1 - a3), a1 * a2 * a3], 1)
    s = np.zeros(n + K + 1)
    s[:min(4, n)] = 1.0 / min(4, n)
    for i in range(n):
        if s[i]:
            s[i + 1:i + K + 2] += s[i] * pk[i]
    V = np.zeros(n + K + 2)
    for t in range(n - 1, -1, -1):
        V[t] = 1 + pk[t, 0] * V[t + 1] + pk[t, 1] * V[t + 2] + pk[t, 2] * V[t + 3] + pk[t, 3] * V[t + 4]
    s = s[:n]
    V1, V2, V3, V4 = V[1:n + 1], V[2:n + 2], V[3:n + 3], V[4:n + 4]
    return np.stack([s * (V1 - (1 - a2) * V2 - a2 * (1 - a3) * V3 - a2 * a3 * V4),
                     s * a1 * (V2 - (1 - a3) * V3 - a3 * V4), s * a1 * a2 * (V3 - V4)], 1)


def load(paths):
    out, tot, cnt = {}, 0.0, 0
    for p in paths:
        z = np.load(os.path.expanduser(p))
        name = os.path.basename(os.path.dirname(os.path.abspath(os.path.expanduser(p))))
        name = name[2:] if name.startswith("w-") else name
        offs = np.concatenate([[0], np.cumsum(z["lens"])])
        for i, f in enumerate(z["names"]):
            g = sens(z["acc"][offs[i]:offs[i + 1]])
            out[(name, str(f))] = g
            tot += g[:, 0].sum()
            cnt += len(g)
    scale = cnt / tot
    return {k: (g * scale).astype(np.float32) for k, g in out.items()}


if __name__ == "__main__":
    import sys
    w = load(sys.argv[1:])
    allw = np.concatenate(list(w.values()), 0)
    print(f"{len(w)} sequences, {len(allw)} anchors; mean weight by draft {allw.mean(0).round(3).tolist()}; "
          f"draft 1 percentiles 5/50/95: {np.percentile(allw[:, 0], [5, 50, 95]).round(2).tolist()}, max {allw.max(0).round(2).tolist()}")
