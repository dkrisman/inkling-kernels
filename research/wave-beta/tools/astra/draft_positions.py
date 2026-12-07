"""Decompose tokens per cycle into accepted positions using untraced oMLX request counters."""
from collections import defaultdict
from pathlib import Path
import re
import sys

import numpy as np

folder=Path(sys.argv[1])
values=defaultdict(list)
for result in sorted(folder.glob("res-*.txt")):
    tag=result.stem.removeprefix("res-")
    requests=[r.split() for r in result.read_text().splitlines()]
    metrics=[]
    for line in (folder/f"side-{tag}.log").read_text().splitlines():
        m=re.search(r"MTP\[\d+\] finish=\S+ tokens=(\d+) cycles=(\d+).*?depth\[([^\]]+)\]",line)
        if m and int(m[1])>=100:
            by_depth={int(j):int(a) for j,a in re.findall(r"d(\d+)=(\d+)/\d+",m[3])}
            metrics.append((int(m[1]),np.array([by_depth.get(i,0) for i in (1,2,3)])/int(m[2])))
    for req,(tokens,per_cycle) in zip(requests,metrics,strict=True):
        assert abs(tokens-int(req[4]))<=2
        values[tag.rsplit("-r",1)[0],req[1]].append(per_cycle)
print("Logged d1/d2/d3 acceptances per total cycle, averaged across complete requests; copy counts are separate.")
for p in ("code","prose","explain","longctx"):
    a,b=(np.mean(values[v,p],axis=0) for v in ("base","block4"))
    print(f"{p:8s} base "+" ".join(f"{v:.4f}" for v in a)+"   block4 "+" ".join(f"{v:.4f}" for v in b)
          +"   change "+" ".join(f"{v:+.4f}" for v in b-a))
