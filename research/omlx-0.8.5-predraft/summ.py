"""E97 summary: aggregate tok/s per arm and level from ab.sh / ab2.sh output (label prefix as the first argument)."""
import re, sys, collections
pre, path = sys.argv[1], sys.argv[2]; d = collections.defaultdict(list)
for l in open(path):
    m = re.match(pre + r"-(\w+)-r(\d) n=(\d+) round \d: .*aggregate ([\d.]+)", l)
    if m: d[(m.group(1), int(m.group(3)))].append(float(m.group(4)))
for n in sorted({k[1] for k in d}):
    o, s = d[("ours", n)], d[("native", n)]; mo, ms = sum(o) / len(o), sum(s) / len(s)
    print(f"  n={n:<3d} ours {min(o):6.1f}-{max(o):6.1f} ({mo:6.1f})   native {min(s):6.1f}-{max(s):6.1f} ({ms:6.1f})   ours vs native {mo / ms - 1:+.1%}")
