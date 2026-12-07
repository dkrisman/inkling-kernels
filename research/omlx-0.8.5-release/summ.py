"""E96 summary: per-benchmark mean decode tok/s (all runs, all prompts) per arm, and concurrency aggregates per level."""
import sys, collections, re
d = collections.defaultdict(list); c = collections.defaultdict(list)
for l in open(sys.argv[1], errors="replace"):
    f = l.split()
    if not f or not f[0].startswith("e96-"): continue
    if " n=" in l:
        m = re.match(r"e96-(\w+)-r\d", f[0]); n = int(re.search(r"n=(\d+)", l).group(1))
        c[(m.group(1), n)].append(float(re.search(r"aggregate ([\d.]+)", l).group(1))); continue
    arm, t = re.match(r"e96-(\w+)-r\d-(\w+)", f[0]).groups()
    d[(t, arm, f[1])].append(float(f[7]))
arms = ["stock", "hook"]
for t in ["chat", "codesuite", "edit", "greedy"]:
    prompts = sorted({k[2] for k in d if k[0] == t})
    print(f"## {t}   " + "".join(f"{a:>8s}" for a in arms))
    tot = {a: [] for a in arms}
    for p in prompts:
        row = []
        for a in arms:
            v = d.get((t, a, p), []); row.append(sum(v) / len(v) if v else float("nan")); tot[a] += v
        print(f"  {p:14s}" + "".join(f"{x:8.1f}" for x in row))
    m = {a: sum(tot[a]) / len(tot[a]) for a in arms}
    print(f"  {'mean':14s}" + "".join(f"{m[a]:8.1f}" for a in arms) + f"   n={len(tot['hook'])}  hook vs stock {m['hook'] / m['stock'] - 1:+.1%}")
print("## concurrency (aggregate tok/s per run; min-max, mean)")
for n in sorted({k[1] for k in c}):
    s, h = c[("stock", n)], c[("hook", n)]
    ms, mh = sum(s) / len(s), sum(h) / len(h)
    print(f"  n={n:<3d} stock {min(s):6.1f}-{max(s):6.1f} ({ms:6.1f})   hook {min(h):6.1f}-{max(h):6.1f} ({mh:6.1f})   {mh / ms - 1:+.0%}")
