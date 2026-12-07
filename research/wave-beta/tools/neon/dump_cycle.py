#!/usr/bin/env python3
"""Inspect per-cycle GPU command buffers, gaps, and host events from trace-live."""
import glob, os, sys
import numpy as np
sys.path.insert(0, "~/src/inkling-kernels")
sys.path.insert(0, "~/src/inkling-kernels/omlx_hook")
from trace_gpu import rows
from cycle_probe import EVENTS

for prompt in ["code", "prose", "explain", "longctx"]:
    base = f"~/src/inkling-research/wave-beta/neon-scratch/trace-live/tr-live-{prompt}"
    evdir = "~/src/inkling-research/wave-beta/neon-scratch/trace-live/ev"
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

    # Merge intervals per cmdbuffer
    by_cb = {}
    for s, e, cb in gpu:
        if cb not in by_cb:
            by_cb[cb] = [s, e]
        else:
            by_cb[cb][0] = min(by_cb[cb][0], s)
            by_cb[cb][1] = max(by_cb[cb][1], e)
    cbs = sorted((s, e, cb) for cb, (s, e) in by_cb.items())

    off = int(open(base + ".offset").read())
    fs = sorted(glob.glob(evdir + "/ev_*.npz"))
    z = [np.load(f) for f in fs]
    code = np.concatenate([x["code"] for x in z])
    t = np.concatenate([x["t"] for x in z]) - off
    cpu = np.concatenate([x["cpu"] for x in z])

    # Find verify_in (4) and verify_out (5) within trace span
    t0, t1 = cbs[0][0], cbs[-1][1]
    m = (t >= t0) & (t <= t1)
    ct, cc, ccpu = t[m], code[m], cpu[m]
    vins = ct[cc == 4]
    vouts = ct[cc == 5]
    # Count actual cycles from verify_in!
    ncyc = len(vins) - 1
    span = vins[-1] - vins[0]

    # Merge all GPU intervals in [vins[0], vins[-1]]
    seg = []
    for s, e, cb in gpu:
        if e < vins[0] or s > vins[-1]:
            continue
        if seg and s <= seg[-1][1]:
            seg[-1][1] = max(seg[-1][1], e)
        else:
            seg.append([s, e, cb])
    seg = np.array(seg, np.int64)
    g = seg[1:, 0] - seg[:-1, 1]
    big = g >= 20e3
    print(f"\n================ {prompt} ({ncyc} real cycles in {span/1e6:.1f} ms = {span/1e6/ncyc:.2f} ms/cycle) ================")
    print(f"GPU idle >=20us: {big.sum()} gaps ({big.sum()/ncyc:.2f}/cyc), total {g[big].sum()/1e3/ncyc:.0f} us/cycle ({100*g[big].sum()/span:.2f}%)")
    # Classify gaps by committed-before vs late
    late_wait = late_start = pre_gap = 0.0
    n_late = n_pre = 0
    for gs, ge, cb in zip(seg[:-1, 1][big], seg[1:, 0][big], seg[1:, 2][big]):
        c = sub[cb][1] if cb in sub else -1
        if c > gs:
            n_late += 1
            late_wait += (min(c, ge) - gs) / 1e3
            late_start += (ge - max(c, gs)) / 1e3
        else:
            n_pre += 1
            pre_gap += (ge - gs) / 1e3
    print(f"  Host late ({n_late/ncyc:.2f}/cyc): wait-for-commit {late_wait/ncyc:.0f} us/cyc + commit->start {late_start/ncyc:.0f} us/cyc")
    print(f"  Committed BEFORE gap ({n_pre/ncyc:.2f}/cyc): {pre_gap/ncyc:.0f} us/cyc")

    # Host phase durations per cycle
    def pair_dur(cin):
        durs, cdurs = [], []
        o_t = o_c = None
        for evc, evt, evu in zip(cc, ct, ccpu):
            if evc == cin: o_t, o_c = evt, evu
            elif evc == cin + 1 and o_t is not None:
                durs.append((evt - o_t)/1e3); cdurs.append((evu - o_c)/1e3); o_t = None
        return np.array(durs), np.array(cdurs)
    vd, vcd = pair_dur(4)
    pd, pcd = pair_dur(6)
    rd, rcd = pair_dur(10)
    ad, acd = pair_dur(12)
    print(f"  Host verify wall {np.median(vd):.0f} us (CPU {np.median(vcd):.0f} us), predraft {np.median(pd):.0f} us, rollback {np.median(rd):.0f} us")
    print(f"  async_eval calls/cyc={len(ad)/ncyc:.1f}, median {np.median(ad):.0f} us, p90 {np.percentile(ad,90):.0f} us, max {ad.max():.0f} us, sum/cyc {ad.sum()/ncyc:.0f} us")

    if prompt == "prose":
        # Dump 2 complete cycles in detail (cycles 10 and 11)
        for ci in (10, 11):
            a0, a1 = vins[ci] - 500e3, vins[ci + 1] + 200e3
            print(f"\n--- Detailed cycle {ci} (t=0 at verify_in, next verify_in at {(vins[ci+1]-vins[ci])/1e3:.0f} us) ---")
            evs = [(evt - vins[ci], "HOST", f"{EVENTS[int(evc)]} (cpu={(evu-ccpu[0])/1e3:.0f})") for evc, evt, evu in zip(cc, ct, ccpu) if a0 <= evt <= a1]
            # Add cmdbuffers whose commit or start is in [a0, a1]
            cb_evs = []
            for s, e, cb in cbs:
                if s <= a1 and e >= a0:
                    cm = sub[cb][1] if cb in sub else -1
                    cb_evs.append((s - vins[ci], "GPU ", f"cb={cb} GPU=[{(s-vins[ci])/1e3:+7.0f}..{(e-vins[ci])/1e3:+7.0f}] dur={(e-s)/1e3:5.0f}us commit={(cm-vins[ci])/1e3:+7.0f}us (lat={(s-cm)/1e3:+5.0f}us)"))
            for dt, kind, msg in sorted(evs + cb_evs):
                print(f"  {dt/1e3:+8.0f} us | {kind} | {msg}")
