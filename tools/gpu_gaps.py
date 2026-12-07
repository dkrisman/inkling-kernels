"""GPU gaps vs command-buffer commits (same trace clock). For each idle gap >= 20 us in steady
decode: the command buffer that ends it, when the host committed it, and how much of the gap
is the host committing late vs submit-to-start latency. Optionally aligns a host event log
(cycle_probe INKLING_PROBE=4) on commit times and attributes host-late gaps to host phases.
usage: gap2.py trace_base [evdir]   (expects trace_base.xml and
       trace_base-metal-application-command-buffer-submissions.xml)"""
import glob
import sys

import numpy as np

import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'omlx_hook'))
from trace_gpu import rows

base = sys.argv[1]
evdir = sys.argv[2] if len(sys.argv) > 2 else None

gpu = []
for r in rows(base + ".xml"):
    p = r.get("process")
    if p is None or 'python' not in (p.attrib.get("fmt") or ""):
        continue
    cb = r.get("cmdbuffer-id")
    s = int(r["start"].text)
    gpu.append((s, s + int(r["duration"].text), int(cb.text) if cb is not None and cb.text else -1))
gpu.sort()
sub = {}
for r in rows(base + "-metal-application-command-buffer-submissions.xml"):
    p = r.get("process")
    if p is None or 'python' not in (p.attrib.get("fmt") or ""):
        continue
    s = int(r["start"].text)
    sub[int(r["cmdbuffer-id"].text)] = (s, s + int(r["duration"].text))
print(f"{len(gpu)} GPU intervals, {len(sub)} submissions, "
      f"{np.mean([g[2] in sub for g in gpu])*100:.0f}% matched")

# merge, remembering the first interval of each merged segment
seg = []
for s, e, cb in gpu:
    if seg and s <= seg[-1][1]:
        seg[-1][1] = max(seg[-1][1], e)
    else:
        seg.append([s, e, cb])
seg = np.array(seg, np.int64)
# steady piece: longest run without >1 ms gaps
br = np.where(seg[1:, 0] - seg[:-1, 1] > 1e6)[0]
cuts = np.concatenate([[0], br + 1, [len(seg)]])
k = np.argmax([seg[b - 1, 1] - seg[a, 0] for a, b in zip(cuts[:-1], cuts[1:])])
seg = seg[cuts[k]:cuts[k + 1]]
span = seg[-1, 1] - seg[0, 0]
gs, ge, gcb = seg[:-1, 1], seg[1:, 0], seg[1:, 2]
g = ge - gs
big = g >= 20e3
late, lat, nolate, unk = 0, 0, 0, 0
commits = []
for a, b, cb in zip(gs[big], ge[big], gcb[big]):
    if cb not in sub:
        unk += b - a
        continue
    c = sub[cb][1]
    commits.append((a, b, c))
    if c > a:
        late += min(c, b) - a
        lat += b - max(c, a)
    else:
        nolate += b - a
print(f"steady piece {span/1e6:.0f} ms, gaps >= 20 us: {big.sum()}, {g[big].sum()/1e6:.1f} ms "
      f"({100*g[big].sum()/span:.2f}%); all gaps >= 0.5 us {100*g[g >= 500].sum()/span:.2f}%")
print(f"  host committed during the gap: {late/1e6:.1f} ms waiting for the commit, "
      f"{lat/1e6:.1f} ms commit->GPU start")
print(f"  committed before the gap began (GPU-side / dependency wait): {nolate/1e6:.1f} ms; unmatched {unk/1e6:.1f} ms")
cl = np.array([(b - max(c, a)) / 1e3 for a, b, c in commits if c > a])
if len(cl):
    print(f"  commit->start latency in late gaps: median {np.median(cl):.0f} us, p90 {np.percentile(cl, 90):.0f} us")
# small gaps between back-to-back command buffers
small = g[(g >= 500) & (g < 20e3)]
print(f"  small gaps 0.5-20 us: {len(small)}, {small.sum()/1e6:.1f} ms ({100*small.sum()/span:.2f}%)")

if evdir:
    from cycle_probe import EVENTS
    fs = sorted(glob.glob(evdir + "/ev_*.npz"))
    z = [np.load(f) for f in fs]
    code = np.concatenate([x["code"] for x in z]); t = np.concatenate([x["t"] for x in z])
    wall, up = int(z[-1]["wall"]), int(z[-1]["up"])
    import datetime as dt, re, subprocess
    toc = subprocess.run(["xctrace", "export", "--input", base + ".trace", "--toc"], capture_output=True, text=True).stdout
    sd = re.search(r"<start-date>(.*?)</start-date>", toc).group(1)
    off0 = up - (wall - int(dt.datetime.fromisoformat(sd).timestamp() * 1e9))
    # commits must fall inside an async_eval or eval call, or in a sync (tolist) right before settle
    ci = np.array(sorted(v[1] for v in sub.values()), np.int64)
    ins = np.where(np.isin(code, [12, 16]))[0]
    outs = ins + 1   # wrapper pairs are adjacent unless nested; use matching out events
    def pairs(cin):
        out, open_t = [], None
        for cc, tt in zip(code, t):
            if cc == cin: open_t = tt
            elif cc == cin + 1 and open_t is not None: out.append((open_t, tt)); open_t = None
        return out
    iv = np.array(sorted(pairs(12) + pairs(16)), np.int64)

    def score(off):
        c = ci + off
        c = c[(c > iv[0, 0]) & (c < iv[-1, 1])]
        j = np.searchsorted(iv[:, 0], c) - 1
        return np.mean(c <= iv[j, 1] + 5000)

    import os
    cache = base + ".offset"
    if os.path.exists(cache):
        off = int(open(cache).read()); offs = np.array([off - off0]); sc = np.array([score(off)]); o1 = off - off0
    else:
        offs = np.arange(-int(3e9), int(3e9), int(50e3))
        sc = np.array([score(off0 + o) for o in offs])
        o1 = offs[np.argmax(sc)]
    fine = np.arange(o1 - 60000, o1 + 60000, 500)
    sf = np.array([score(off0 + o) for o in fine])
    off = off0 + fine[np.argmax(sf)]
    open(cache, "w").write(str(off))
    print(f"\nalignment: {100*sf.max():.1f}% of commits inside async_eval/eval calls "
          f"(next best away from it {100*(sc[np.abs(offs - o1) > 300000].max() if (np.abs(offs - o1) > 300000).any() else float("nan")):.1f}%)")
    th = t - off
    pc = np.isin(code, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15])
    pidx = np.where(pc)[0]
    syn = th[code == 1]
    tab = {}
    for a, b, c in commits:
        j = pidx[np.searchsorted(th[pidx], a) - 1]
        ph = EVENTS[int(code[j])]
        if c <= a:
            ph = "(committed before gap) " + ph
        x = tab.setdefault(ph, [0, 0.0]); x[0] += 1; x[1] += (b - a) / 1e3
    s_in = syn[(syn > seg[0, 0]) & (syn < seg[-1, 1])]
    ncyc = len(s_in) - 1
    print(f"{ncyc} cycles in the piece ({span/1e6/ncyc:.2f} ms each); idle >= 20 us per cycle by host phase at gap start:")
    for ph, (n, us) in sorted(tab.items(), key=lambda x: -x[1][1]):
        print(f"  {ph:<40} {n:>4} gaps {us/ncyc:7.1f} us/cycle")
    print(f"  total {sum(v[1] for v in tab.values())/ncyc:.0f} us/cycle")

    # head-of-cycle vs mid-verify: gap start relative to the verify call entry
    bins = [(-1e9, 0, "before verify_in"), (0, 1.5e6, "first 1.5 ms of verify"), (1.5e6, 1e9, "rest of verify / after")]
    acc = {n: [0, 0.0] for _, _, n in bins}
    vin_all = th[code == 4]
    for a, b, cmt in commits:
        k = np.searchsorted(vin_all, a) - 1
        syn_k = syn[np.searchsorted(syn, a) - 1]
        rel = a - vin_all[k] if vin_all[k] > syn_k else -1
        for lo_, hi_, n in bins:
            if lo_ <= rel < hi_:
                acc[n][0] += 1; acc[n][1] += (b - a) / 1e3
    print("by position:", "; ".join(f"{n}: {v[0]} gaps, {v[1]/ncyc:.0f} us/cycle" for n, v in acc.items()))
    # example timelines: host events and commits around verify-phase gaps
    shown = 0
    cts = np.array(sorted(v[1] for v in sub.values()))
    vin_t = th[code == 4]
    for a, b, cmt in commits:
        j = pidx[np.searchsorted(th[pidx], a) - 1]
        v0_ = vin_t[np.searchsorted(vin_t, a) - 1]
        if EVENTS[int(code[j])] not in ("verify_in", "predraft_in") or b - a < 200e3 or a - v0_ < 1.5e6:
            continue
        v0 = vin_t[np.searchsorted(vin_t, a) - 1]
        print(f"\n-- gap {(b-a)/1e3:.0f} us at {(a-v0)/1e3:.0f} us into the verify call; commit of the resuming buffer at {(cmt-a)/1e3:+.0f} us")
        lo_, hi_ = a - 0.8e6, b + 0.1e6
        k0, k1 = np.searchsorted(th, lo_), np.searchsorted(th, hi_)
        for kk in range(k0, k1):
            pass
            print(f"   host {(th[kk]-a)/1e3:+7.0f} {EVENTS[int(code[kk])]}")
        cc = cts[(cts > lo_) & (cts < hi_)]
        print("   commits:", " ".join(f"{(x-a)/1e3:+.0f}" for x in cc))
        shown += 1
        if shown >= int(os.environ.get('SHOW', '0')):
            break
