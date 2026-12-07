import sys,collections,re
d=collections.defaultdict(list)
for l in open(sys.argv[1], errors="replace"):
    f=l.split()
    if not f or not f[0].startswith("e93-") or "n=" in l: continue
    m=re.match(r"e93-(\w+)-r\d-(\w+)",f[0]); arm,t=m.groups()
    d[(t,arm,f[1])].append(float(f[7]))
arms=["s84","s85","ours84"]
for t in ["chat","codesuite","edit"]:
    prompts=sorted({k[2] for k in d if k[0]==t})
    print(f"## {t}   " + "".join(f"{a:>8s}" for a in arms))
    tot={a:[] for a in arms}
    for p in prompts:
        row=[]
        for a in arms:
            v=d.get((t,a,p),[]); row.append(sum(v)/len(v) if v else float("nan")); tot[a]+=v
        print(f"  {p:14s}"+"".join(f"{x:8.1f}" for x in row))
    m={a:sum(tot[a])/len(tot[a]) for a in arms}
    print(f"  {'mean':14s}"+"".join(f"{m[a]:8.1f}" for a in arms), f"  s85 vs s84 {m['s85']/m['s84']-1:+.1%}, ours vs s85 {m['ours84']/m['s85']-1:+.1%}")
