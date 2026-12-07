"""Where in the cycle the GPU idles: Metal System Trace joined to the host event log.

usage: gap_timeline.py TRACE_BASE EVDIR [--bin-us 250]
  TRACE_BASE.xml (metal-gpu-intervals), TRACE_BASE-metal-application-command-buffer-submissions.xml,
  TRACE_BASE.trace (for the start date), EVDIR/ev_*.npz (cycle_probe INKLING_PROBE=4).

Cycles are delimited by verify_in events (one per cycle; `sync` events are not logged on the
accept-kernel path). Prints, per cycle on average:
  - GPU busy / idle, split into "waiting for the commit" and "commit -> GPU start";
  - idle by position relative to verify_in (bins), and what the host was doing at the gap start;
  - the host timeline (verify call wall and CPU, async_eval count and time, tail wait, head).
The clock alignment is gpu_gaps.py's (commits fall inside async_eval / eval calls).
"""
import datetime as dt
import glob
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.expanduser("~/src/inkling-kernels")
sys.path.insert(0, ROOT)
from trace_gpu import rows  # noqa: E402

EVENTS = {1: "sync", 2: "cycle_in", 3: "cycle_out", 4: "verify_in", 5: "verify_out",
          6: "predraft_in", 7: "predraft_out", 8: "chain_in", 9: "chain_out", 10: "rollback_in",
          11: "rollback_out", 12: "async_eval_in", 13: "async_eval_out", 14: "gc_start", 15: "gc_stop",
          16: "eval_in", 17: "eval_out"}

base, evdir = sys.argv[1], sys.argv[2]
BIN = 250e3
if "--bin-us" in sys.argv:
    BIN = float(sys.argv[sys.argv.index("--bin-us") + 1]) * 1e3

gpu = []
for r in rows(base + ".xml"):
    p = r.get("process")
    if p is None or "python" not in (p.attrib.get("fmt") or ""):
        continue
    cb = r.get("cmdbuffer-id")
    s = int(r["start"].text)
    gpu.append((s, s + int(r["duration"].text), int(cb.text) if cb is not None and cb.text else -1))
gpu.sort()
sub = {}
for r in rows(base + "-metal-application-command-buffer-submissions.xml"):
    p = r.get("process")
    if p is None or "python" not in (p.attrib.get("fmt") or ""):
        continue
    s = int(r["start"].text)
    sub[int(r["cmdbuffer-id"].text)] = (s, s + int(r["duration"].text))

seg = []
for s, e, cb in gpu:
    if seg and s <= seg[-1][1]:
        seg[-1][1] = max(seg[-1][1], e)
    else:
        seg.append([s, e, cb])
seg = np.array(seg, np.int64)
br = np.where(seg[1:, 0] - seg[:-1, 1] > 1e6)[0]
cuts = np.concatenate([[0], br + 1, [len(seg)]])
k = int(np.argmax([seg[b - 1, 1] - seg[a, 0] for a, b in zip(cuts[:-1], cuts[1:])]))
seg = seg[cuts[k]:cuts[k + 1]]
span = seg[-1, 1] - seg[0, 0]

fs = sorted(glob.glob(evdir + "/ev_*.npz"))
z = [np.load(f) for f in fs]
code = np.concatenate([x["code"] for x in z])
t = np.concatenate([x["t"] for x in z])
cpu = np.concatenate([x["cpu"] for x in z])
wall, up = int(z[-1]["wall"]), int(z[-1]["up"])
toc = subprocess.run(["xctrace", "export", "--input", base + ".trace", "--toc"],
                     capture_output=True, text=True).stdout
sd = re.search(r"<start-date>(.*?)</start-date>", toc).group(1)
off0 = up - (wall - int(dt.datetime.fromisoformat(sd).timestamp() * 1e9))
ci = np.array(sorted(v[1] for v in sub.values()), np.int64)


def pairs(cin):
    out, open_t = [], None
    for cc, tt in zip(code, t):
        if cc == cin:
            open_t = tt
        elif cc == cin + 1 and open_t is not None:
            out.append((open_t, tt))
            open_t = None
    return out


iv = np.array(sorted(pairs(12) + pairs(16)), np.int64)


def score(off):
    c = ci + off
    c = c[(c > iv[0, 0]) & (c < iv[-1, 1])]
    j = np.searchsorted(iv[:, 0], c) - 1
    return np.mean(c <= iv[j, 1] + 5000)


cache = base + ".offset"
if os.path.exists(cache):
    off = int(open(cache).read())
else:
    offs = np.arange(-int(3e9), int(3e9), int(50e3))
    sc = np.array([score(off0 + o) for o in offs])
    o1 = offs[np.argmax(sc)]
    fine = np.arange(o1 - 60000, o1 + 60000, 500)
    sf = np.array([score(off0 + o) for o in fine])
    off = off0 + fine[np.argmax(sf)]
    open(cache, "w").write(str(off))
print(f"alignment: {100 * score(off):.1f}% of commits inside async_eval/eval calls")
th = t - off                      # host events on the trace clock

# cycles inside the steady piece
vin_idx = np.where(code == 4)[0]
vin = th[vin_idx]
sel = np.where((vin > seg[0, 0]) & (vin < seg[-1, 1]))[0]
sel = sel[1:-1]                   # whole cycles only
ncyc = len(sel) - 1
c_lo, c_hi = vin[sel[0]], vin[sel[-1]]
cyc_ms = (c_hi - c_lo) / 1e6 / ncyc
print(f"{ncyc} cycles in the steady piece, {cyc_ms:.3f} ms per cycle (traced)")

gs, ge, gcb = seg[:-1, 1], seg[1:, 0], seg[1:, 2]
m = (gs >= c_lo) & (gs < c_hi) & (ge - gs >= 500)
gs, ge, gcb = gs[m], ge[m], gcb[m]
tot_idle = (ge - gs).sum() / 1e3 / ncyc
wait_commit = lat = pre = 0.0
for a, b, cb in zip(gs, ge, gcb):
    if cb not in sub:
        continue
    c = sub[cb][1]
    if c > a:
        wait_commit += min(c, b) - a
        lat += b - max(c, a)
    else:
        pre += b - a
print(f"GPU idle {tot_idle:.0f} us/cycle ({100 * tot_idle / 1e3 / cyc_ms:.2f}%): waiting for the commit "
      f"{wait_commit / 1e3 / ncyc:.0f}, commit -> GPU start {lat / 1e3 / ncyc:.0f}, "
      f"buffer already committed {pre / 1e3 / ncyc:.0f}; gaps per cycle {len(gs) / ncyc:.2f} "
      f"(>= 20 us: {np.sum(ge - gs >= 20e3) / ncyc:.2f})")

# idle by position relative to the cycle's verify_in
vin_c = vin[sel]
nb = int(np.ceil(1.6 * cyc_ms * 1e6 / BIN))
hist = np.zeros(nb)
for a, b in zip(gs, ge):
    j = np.searchsorted(vin_c, a, side="right") - 1
    x = a
    while x < b:                       # spread the gap over the bins it covers
        r = x - vin_c[j]
        bi = int(r // BIN)
        nxt = min(b, vin_c[j] + (bi + 1) * BIN)
        if bi < nb:
            hist[bi] += nxt - x
        x = nxt
print(f"idle by time since verify_in (us per cycle, {BIN / 1e3:.0f} us bins; '.' < 2):")
line = []
for bi in range(nb):
    v = hist[bi] / 1e3 / ncyc
    if v >= 2:
        line.append(f"  {bi * BIN / 1e6:5.2f}-{(bi + 1) * BIN / 1e6:5.2f} ms: {v:6.1f}")
print("\n".join(line))

# host state at each gap start
tab = {}
for a, b in zip(gs, ge):
    j = np.searchsorted(th, a, side="right") - 1
    ph = EVENTS[int(code[j])]
    # inside which call?
    x = tab.setdefault(ph, [0, 0.0])
    x[0] += 1
    x[1] += (b - a) / 1e3
print("idle by the last host event before the gap began (us per cycle):")
for ph, (n, us) in sorted(tab.items(), key=lambda q: -q[1][1]):
    print(f"  {ph:<16} {n / ncyc:5.2f} gaps/cycle {us / ncyc:7.1f}")

# host timeline per cycle
def per_cycle(c_in, c_out):
    """mean wall / cpu between the first c_in and the first following c_out in each cycle"""
    w, u, n = 0.0, 0.0, 0
    for a, b in zip(vin_idx[sel[:-1]], vin_idx[sel[1:]]):
        cc = code[a:b]
        i = np.where(cc == c_in)[0]
        if not len(i):
            continue
        j = np.where(cc[i[0]:] == c_out)[0]
        if not len(j):
            continue
        w += t[a + i[0] + j[0]] - t[a + i[0]]
        u += cpu[a + i[0] + j[0]] - cpu[a + i[0]]
        n += 1
    return w / max(n, 1) / 1e3, u / max(n, 1) / 1e3, n


vw, vu, _ = per_cycle(4, 5)
print(f"host: verify call {vw:.0f} us wall, {vu:.0f} us thread CPU")
ae_w = ae_n = 0
ae_in_v = 0.0
for a, b in zip(vin_idx[sel[:-1]], vin_idx[sel[1:]]):
    cc, tt = code[a:b], t[a:b]
    i_in = np.where(cc == 12)[0]
    for i in i_in:
        if i + 1 < len(cc) and cc[i + 1] == 13:
            ae_w += tt[i + 1] - tt[i]
            ae_n += 1
            vo = np.where(cc == 5)[0]
            if len(vo) and i < vo[0]:
                ae_in_v += tt[i + 1] - tt[i]
print(f"host: {ae_n / ncyc:.1f} async_eval calls per cycle, {ae_w / 1e3 / ncyc:.0f} us in them "
      f"({ae_in_v / 1e3 / ncyc:.0f} us inside the verify call)")
# tail: predraft_out -> next host event with a wall jump (the sync); head: that event -> verify_in
tail_w = tail_u = head_w = head_u = n2 = 0
for a, b in zip(vin_idx[sel[:-1]], vin_idx[sel[1:]]):
    cc = code[a:b]
    po = np.where(cc == 7)[0]
    if not len(po):
        continue
    i = a + po[0]
    tail_w += t[i + 1] - t[i]
    tail_u += cpu[i + 1] - cpu[i]
    head_w += t[b] - t[i + 1]
    head_u += cpu[b] - cpu[i + 1]
    n2 += 1
print(f"host: predraft_out -> next event (the sync wait) {tail_w / 1e3 / n2:.0f} us wall, "
      f"{tail_u / 1e3 / n2:.0f} us CPU; then -> verify_in {head_w / 1e3 / n2:.0f} us wall, {head_u / 1e3 / n2:.0f} us CPU")
vo_w, vo_u, _ = per_cycle(5, 7)
print(f"host: verify_out -> predraft_out {vo_w:.0f} us wall, {vo_u:.0f} us CPU")
# blocked time inside the verify call (wall - cpu), i.e. the gate read and throttling
print(f"host: blocked inside the verify call {vw - vu:.0f} us per cycle")
# GPU busy per cycle
busy = 0
m2 = (seg[:, 1] > c_lo) & (seg[:, 0] < c_hi)
for s, e, _ in seg[m2]:
    busy += min(e, c_hi) - max(s, c_lo)
print(f"GPU busy {busy / 1e3 / ncyc:.0f} us per cycle of {cyc_ms * 1e3:.0f}")
