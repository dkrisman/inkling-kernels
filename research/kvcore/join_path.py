#!/usr/bin/env python3
"""A joining request's time to its first visible text, split by where it goes: the client's probes (join_ttft.py --out)
matched by time with the server's lines of the join probe (INKLING_PROBE=6, omlx_hook/cycle_probe.py).

  python3 research/kvcore/join_path.py PROBES.jsonl SERVER.log

Per level and kind of probe, medians in ms: before add_request (HTTP, the prompt's rendering, the wait for the
running step), add_request to the scheduler's first text (a tag such as <think> counts as text there), and from
that step's end to the client's first visible delta; the admission step's and the first-text step's pieces; and
the way out: hand-over to the stream, its read, the chunk with visible text made and written, the next step's time.
"""
import json, re, sys, statistics as st, datetime as dt
from collections import defaultdict
probes=[json.loads(l) for l in open(sys.argv[1])]
lines=[]
for l in open(sys.argv[2], errors="replace"):
    if "inkling-kernels: join: " not in l: continue
    t=dt.datetime.strptime(l[:23], "%Y-%m-%d %H:%M:%S,%f").timestamp()
    m=re.search(r"join: (\w+) arrived with (\d+) running.*first step began (\d+) ms later; first text (\d+) ms after arrival; steps \(ms/running/scheduled/tokens/text\): (.*?); admission step: (.*?)(?:; first-text step: (.*))?$", l.strip())
    if not m: continue
    parts=lambda s: {k: float(v) for k, v in re.findall(r"(\w+) (\d+) ms", s or "")}
    lines.append(dict(rid=m[1], t=t, running=int(m[2]), wait=int(m[3]), text=int(m[4]), steps=m[5], adm=parts(m[6]), ft=parts(m[7])))
outs={}
for l in open(sys.argv[2], errors="replace"):
    if "inkling-kernels: join out: " not in l: continue
    m=re.search(r"join out: (\w+) handed to its stream (\S+) ms after .*?\((\d+) steps.*?read (\S+) ms later; write began (\S+) ms later and took (\S+) ms; outputs handed over before the write (\d+), the second (\S+) ms before it; chunk made (\S+) ms after the read; the next step began (\S+) ms after the hand-over and took (\S+) ms", l)
    if m: outs[m[1]]=dict(zip("put steps get send took puts put2 made next0 nextms".split(), [None if x=="-" else float(x) for x in m.groups()[1:]]))
g=defaultdict(list)
for p in probes:
    end=p["start"]+p["first_token_s"]
    c=[x for x in lines if -0.005 <= end-x["t"] < 0.15 and x["t"]-x["text"]/1000 >= p["start"]-0.005]
    c=sorted(c, key=lambda x: end-x["t"])[:1]
    if len(c)!=1: g[(p["running"],p["kind"],"unmatched")].append(p); continue
    x=c[0]; x=dict(x, client=1000*p["first_token_s"], before=1000*((x["t"]-x["text"]/1000)-p["start"]), after=1000*(end-x["t"]))
    g[(p["running"],p["kind"])].append(x)
med=lambda v: st.median(v) if v else float("nan")
for k,v in g.items():
    if k[-1]=="unmatched": print(k, len(v)); continue
    keys=sorted({q for x in v for q in x["adm"]}); fk=sorted({q for x in v for q in x["ft"]})
    print(f"beside {k[0]} {k[1]:7s} n={len(v):2d}: client first token {med([x['client'] for x in v]):5.0f} ms = before add_request {med([x['before'] for x in v]):5.1f} + add_request to the scheduler's first text {med([x['text'] for x in v]):4.0f} + the scheduler's first text to the client's first visible delta {med([x['after'] for x in v]):5.1f}")
    print("      steps e.g. "+v[len(v)//2]["steps"])
    print("      admission step: "+", ".join(f"{q} {med([x['adm'].get(q,0) for x in v]):.0f}" for q in keys))
    o=[outs[x["rid"]] for x in v if x["rid"] in outs]
    if o:
        mm=lambda k: med([q[k] for q in o if q[k] is not None])
        print(f"      way out (n={len(o)}, written {sum(q['send'] is not None for q in o)}): handed over {mm('put'):.1f} ms after the step, read {mm('get'):.1f} later, chunk made {mm('made'):.1f} later, write began {mm('send'):.1f} after the read; next step began {mm('next0'):.1f} after the hand-over, took {mm('nextms'):.1f}; second output {mm('put2'):.1f} before the write; outputs before the write {mm('puts'):.0f}")
    print("      first-text step: "+", ".join(f"{q} {med([x['ft'].get(q,0) for x in v]):.0f}" for q in fk))
