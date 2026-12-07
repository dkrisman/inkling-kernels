"""Total GPU idle over a whole trace window (gaps 0.5 us - 20 ms), by gap size.  usage: idle3.py --cycle-ms X xml..."""
import sys; import numpy as np
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
from trace_gpu import rows
cyc = float(sys.argv[2]); tot = [0, 0]
for path in sys.argv[3:]:
    iv = []
    for r in rows(path):
        p = r.get("process")
        if p is None or 'python' not in (p.attrib.get("fmt") or ""): continue
        s = int(r["start"].text); iv.append((s, s + int(r["duration"].text)))
    iv.sort(); m = []
    for s, e in iv:
        if m and s <= m[-1][1]: m[-1][1] = max(m[-1][1], e)
        else: m.append([s, e])
    m = np.array(m); g = m[1:, 0] - m[:-1, 1]; span = m[-1, 1] - m[0, 0]
    g = g[(g >= 500) & (g < 20e6)]
    bins = [(500, 20e3), (20e3, 1e6), (1e6, 20e6)]
    n = span / 1e6 / cyc
    print(f"{path.split('/')[-1]:<22} idle {100*g.sum()/span:.2f}% = {g.sum()/1e3/n:.0f} us/cycle  [" +
          "; ".join(f"{lo/1e3:g}-{hi/1e3:g}us {g[(g>=lo)&(g<hi)].sum()/1e3/n:.0f}" for lo, hi in bins) + "]")
    tot[0] += g.sum(); tot[1] += span
print(f"all: {100*tot[0]/tot[1]:.2f}%")
