#!/usr/bin/env python3
"""Read a step trace (INKLING_PROBE=7 with INKLING_PROBE_OUT=file, omlx_hook/cycle_probe.py): scheduler steps by kind
around a change of the batch's membership, with each kind's median time and the pieces inside it.

  python3 research/kvcore/step_trace.py FILE [MIN_ROWS=8] [KIND N]     (KIND N: print N steps of that kind with their neighbors)

Kinds: join step (a request was admitted), leave step (a row finished), 1st after join / leave, 2nd and 3rd after a
change, steady. With the direct join a new row's first tokens go out in a step of their own (0.2 ms), so the first
decode cycle after a join is "2nd after change".
"""
import json, sys, statistics as st
from collections import defaultdict
recs=[json.loads(l) for l in open(sys.argv[1])]
minrows=int(sys.argv[2]) if len(sys.argv)>2 else 8
cat=defaultdict(list)
prev=None
for i,r in enumerate(recs):
    if r["rows"][0] < minrows and r["rows"][1] < minrows: prev=r; continue
    if r["joined"] and r["left"]: k="join+leave step"
    elif r["joined"]: k="join step"
    elif r["left"]: k="leave step"
    elif prev is not None and prev["joined"]: k="1st after join"
    elif prev is not None and prev["left"]: k="1st after leave"
    elif r["since"]==1: k="2nd after change"
    elif r["since"]>=3: k="steady"
    else: k="3rd after change"
    cat[k].append((i,r)); prev=r
def med(x): return st.median(x) if x else float('nan')
for k,v in cat.items():
    parts=defaultdict(list)
    for _,r in v:
        for p,ms in (r.get("parts") or {}).items():
            if not p.endswith("#"): parts[p].append(ms)
    fw=[sum(f[-1] for f in r.get("fwd",[])) for _,r in v]
    nf=[len(r.get("fwd",[])) for _,r in v]
    print(f"{k:18s} n={len(v):4d} step {med([r['step_ms'] for _,r in v]):6.1f} ms (p90 {sorted(r['step_ms'] for _,r in v)[int(len(v)*0.9)]:.0f}); forwards/step {med(nf)}, fwd ms {med(fw):.1f}; gap {med([r['gap_ms'] or 0 for _,r in v]):.1f}")
    print("     parts (median ms when present, n): "+", ".join(f"{p} {med(x):.1f} ({len(x)})" for p,x in sorted(parts.items(), key=lambda kv:-med(kv[1])) if med(x)>=0.5))
if len(sys.argv)>3:
    want=sys.argv[3]
    for i,r in cat[want][:int(sys.argv[4]) if len(sys.argv)>4 else 4]:
        for j in range(max(0,i-1), min(len(recs), i+3)):
            x=recs[j]
            print(("  > " if j==i else "    ")+json.dumps({k:v for k,v in x.items() if k not in ("t",)})[:900])
        print()
