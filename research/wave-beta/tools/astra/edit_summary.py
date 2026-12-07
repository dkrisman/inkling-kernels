"""Pool the separate edit runs and compare cycle time at similar realized copy workloads."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import runpy
import sys
import numpy as np

folders=sys.argv[1:]
script=Path.home()/"src/inkling-kernels/tools/ab_analyze.py"
observations=[]
for study,folder in enumerate(folders):
    sys.argv=[str(script),folder,"base"]
    with redirect_stdout(io.StringIO()) as log:
        table=runpy.run_path(str(script))["rows"]
    assert "warning" not in log.getvalue()
    for arm in ("base","both"):
        data=table[arm,"edit"]
        copies=len(data)//4
        assert copies in (1,2) and len(data)==4*copies
        for i,row in enumerate(data):
            observations.append([study, i//copies, int(arm=="both"),row["tps"],row["tpc"],row["ms_cycle"],
                                 row["copy_cycles"],row["copy_cycles"]/row["cycles"]])
x=np.array(observations)
def changes(arr):
    av=[arr[arr[:,2]==arm,3:7].mean(0) for arm in (0,1)]
    return np.array(av),100*(av[1]/av[0]-1)
means,delta=changes(x)
print(f"{len(x)//2} edit requests per arm, 4096 tokens each. Columns: tok/s, tokens/cycle, ms/cycle, copy cycles/request.")
print("base",means[0],"both",means[1])
rng=np.random.default_rng(2914)
rounds=[[x[(x[:,0]==s)&(x[:,1]==i)] for i in range(4)] for s in range(len(folders))]
bs=[]
for _ in range(6000):
    part=np.concatenate([r[i] for r in rounds for i in rng.integers(4,size=4)])
    bs.append(changes(part)[1])
print("Both vs base, percent",delta)
print("95% interval, whole rounds resampled within study",np.quantile(bs,[.025,.975],axis=0))
# Post-treatment covariates make this a descriptive fixed-work cost, separate from actual speed.
cov=np.column_stack((np.ones(len(x)),x[:,2],*[x[:,0]==s for s in range(1,len(folders))],
                     x[:,4]-x[:,4].mean(),x[:,7]-x[:,7].mean()))
inv=np.linalg.inv(cov.T@cov)
coef=inv@cov.T@x[:,5]
errors=x[:,5]-cov@coef
leverage=np.sum((cov@inv)*cov,axis=1)
product=cov*(errors/(1-leverage))[:,None]
se=np.sqrt(np.diag(inv@(product.T@product)@inv))
print(f"Descriptive ms/cycle difference at the same emitted tokens/cycle and copy-cycle fraction: "
      f"{coef[1]:+.4f} ± {se[1]:.4f} ms (HC3 SE).")
