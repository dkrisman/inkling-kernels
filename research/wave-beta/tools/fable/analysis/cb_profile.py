#!/usr/bin/env python3
"""GPU time per command buffer by its position in the cycle (Metal trace + host event log).

usage: cb_profile.py TRACE_BASE EVDIR
Each cycle (verify_in to the next verify_in) commits about 16 command buffers: 14 inside the verify
call (overlap's submits), then the acceptance packet and the predraft. Prints the mean GPU duration
of the i-th buffer of a cycle and which host phase committed it, so two prompts can be compared
buffer by buffer (e.g. where the extra GPU time of a long context sits). Uses gap_timeline's clock
offset (run that first: it caches TRACE_BASE.offset).
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/src/inkling-kernels"))
from trace_gpu import rows

base, evdir = sys.argv[1], sys.argv[2]
gpu = {}
for r in rows(base + ".xml"):
    p = r.get("process")
    if p is None or "python" not in (p.attrib.get("fmt") or ""):
        continue
    cb = r.get("cmdbuffer-id")
    if cb is None or not cb.text:
        continue
    s = int(r["start"].text); d = int(r["duration"].text)
    g = gpu.setdefault(int(cb.text), [s, s + d, 0])
    g[0] = min(g[0], s); g[1] = max(g[1], s + d); g[2] += d
sub = {}
for r in rows(base + "-metal-application-command-buffer-submissions.xml"):
    p = r.get("process")
    if p is None or "python" not in (p.attrib.get("fmt") or ""):
        continue
    sub[int(r["cmdbuffer-id"].text)] = int(r["start"].text) + int(r["duration"].text)
off = int(open(base + ".offset").read())
z = [np.load(f) for f in sorted(glob.glob(evdir + "/ev_*.npz"))]
code = np.concatenate([x["code"] for x in z]); t = np.concatenate([x["t"] for x in z]) - off
vin = t[code == 4]; vout = t[code == 5]; pin = t[code == 6]
cbs = sorted((c, cb) for cb, c in sub.items() if cb in gpu)
ct = np.array([c for c, _ in cbs])
lo, hi = ct[0], ct[-1]
sel = vin[(vin > lo) & (vin < hi)]
prof = {}
ncyc = 0
for a, b in zip(sel[:-1], sel[1:]):
    i0, i1 = np.searchsorted(ct, a), np.searchsorted(ct, b)
    if i1 - i0 < 10 or i1 - i0 > 24:
        continue
    vo = vout[np.searchsorted(vout, a)]
    ncyc += 1
    nver = 0
    for j in range(i0, i1):
        c, cb = cbs[j]
        if c <= vo:
            key = ("verify", nver); nver += 1
        else:
            key = ("after", j - i0 - nver)
        prof.setdefault(key, []).append(gpu[cb][2])
print(f"{ncyc} cycles; mean GPU duration per command buffer (us), by position:")
tot = {"verify": 0.0, "after": 0.0}
for key in sorted(prof):
    v = np.array(prof[key]) / 1e3
    if len(v) < ncyc * 0.5:
        continue
    tot[key[0]] += v.mean() * len(v) / ncyc
    print(f"  {key[0]:<6} #{key[1]:<2} n={len(v):4d}  {v.mean():7.0f}")
print(f"per cycle: verify-call buffers {tot['verify']:.0f} us, buffers after the verify call (acceptance, predraft) {tot['after']:.0f} us")
