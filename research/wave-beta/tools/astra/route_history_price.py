"""Price a fixed, target-free proposal that favors recent token IDs."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from route_choices import select_records
from route_timing_price import CHAT, FIXED, GATED


def metrics(row, history, first, scope):
    ids, q = np.array(row["ids"]), np.array(row["q"])
    u = np.array(row["extra"])/48.
    if scope == 0:
        q_new = np.zeros_like(q)
        q_new[np.argmin(u)] = 1.
    else:
        recent = np.append(history[-(scope-1):], first)
        q_new = q * np.where(np.isin(ids,recent),1.5,1.)
        q_new /= q_new.sum()
    a = row["a"]
    known = np.array(row["p_known"])
    cap = a*np.array(row["p"])
    upper = np.where(known,cap,a*row["p64"])
    delta_low = np.minimum(q_new,cap)-np.minimum(q,cap)
    delta_high = np.minimum(q_new,upper)-np.minimum(q,upper)
    lo, hi = np.minimum(delta_low,delta_high).sum(), np.maximum(delta_low,delta_high).sum()
    assert lo<=hi+1e-12
    band = 1.7 < row["h01"] <= 2.8
    saved_u = (q-q_new)@u
    return np.array([saved_u,lo,hi,band*saved_u,band*lo,band*hi, np.abs(q-q_new).sum()/2,
                     1+a+np.minimum(q,cap).sum(), 1+a+np.minimum(q,upper).sum()])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("routes",type=Path)
    args=p.parse_args()
    sampled,histories=select_records(16,2811)
    # Old and new acceptance contributions use the same missing target probabilities.
    # For fixed two the denominator is also bracketed; for the band use the brief's live TPC.
    slope=.166607
    live_tokens=(2.43,1.99,1.96,1.98)
    for scope in (2,16,0):
        groups={name:[] for name in CHAT}
        for j,prompt,n,entries in sampled:
            if prompt not in CHAT:
                continue
            raw=json.loads((args.routes/f"request-{j:02d}.json").read_text())
            xs=[]
            for row,(key,cap) in zip(raw["rows"],entries,strict=True):
                assert row["hlen"]==cap["hlen"]
                xs.append(metrics(row,histories[key][:row["hlen"]],int(cap["d0"]),scope))
            groups[prompt].append((n,np.mean(xs,axis=0)))
        results, draws=[],[]
        rng=np.random.default_rng(2711)
        def price(x,k):
            def ratio(time_gain,lo,hi,tlo,thi,ms):
                adj=ms/(ms-slope*time_gain)
                low=np.minimum(lo/tlo,lo/thi)
                high=np.maximum(hi/tlo,hi/thi)
                return 100*((1+low)*adj-1),100*((1+high)*adj-1)
            fixed=ratio(x[...,0],x[...,1],x[...,2],x[...,7],x[...,8],FIXED[k])
            gated=ratio(x[...,3],x[...,4],x[...,5],live_tokens[k],live_tokens[k],GATED[k])
            return np.stack((x[...,6],slope*1000*x[...,0],x[...,1],x[...,2],*fixed,*gated),axis=-1)
        for k,name in enumerate(CHAT):
            w,v=zip(*groups[name])
            w,v=np.array(w),np.stack(v)
            results.append(price(np.average(v,axis=0,weights=w),k))
            idx=rng.integers(len(w),size=(4000,len(w)))
            draws.append(price((v[idx]*w[idx,None]).sum(1)/w[idx].sum(1)[:,None],k))
        m=np.mean(results,axis=0)
        lo,hi=np.quantile(np.mean(draws,axis=0),(.025,.975),axis=0)
        policy = (f"Last {scope} IDs including draft one; multiply matching mass by 1.5, normalize."
                  if scope else "Hindsight comparison: always select the minimum-expert candidate.")
        print(f"{policy} Mass moved {m[0]:.4f}, fixed-two latency saving {m[1]:.3f} us, "
              f"expected second acceptance delta [{m[2]:+.5f},{m[3]:+.5f}]")
        print(f"Fixed-two rate change [{m[4]:+.3f},{m[5]:+.3f}]%, "
              f"request bootstrap outer range [{lo[4]:+.3f},{hi[5]:+.3f}]%. "
              f"Guaranteed gate band only [{m[6]:+.3f},{m[7]:+.3f}]%, "
              f"outer range [{lo[6]:+.3f},{hi[7]:+.3f}]%.")


if __name__=="__main__":
    main()
