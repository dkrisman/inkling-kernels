"""Price historical suffix agreement and structural-token mass as depth signals, by held-out request."""
import argparse
import json
from pathlib import Path
import unicodedata

import numpy as np
from tokenizers import Tokenizer

CHAT = ("code", "prose", "explain", "longctx")
COST = {"code": (11.04,12.09,13.52), "prose": (10.91,11.95,13.38),
        "explain": (10.87,11.96,13.36), "longctx": (11.65,13.02,14.41)}


def suffix_feature(history, first, candidates, probs):
    ctx = np.append(history, first)
    ends = np.flatnonzero(ctx[:-1] == first)
    previous = None
    best_length = 0
    for length in range(1, 25):
        if not len(ends) or length > len(ctx):
            break
        previous, best_length = ends, length
        if length == len(ctx):
            break
        ends = ends[ends >= length]
        ends = ends[ctx[ends-length] == ctx[-1-length]]
    if previous is None:
        return 0, 0.
    next_ids, counts = np.unique(ctx[previous+1], return_counts=True)
    law = dict(zip(candidates, probs))
    return best_length, sum(counts[i] * law.get(x, 0.) for i,x in enumerate(next_ids)) / counts.sum()


def read(directory):
    windows = json.loads((directory/"requests.json").read_text())
    starts = [x["t0"] for x in windows]
    tz = next((Path.home()/".cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-oQ4e-mtp/snapshots").glob("*/tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(tz))
    cache, flags, prior_anchors, out = {}, {}, {}, []
    keys = ("t","req","hlen","x0","d0","k","q1ids","q1lq","qent0","qent1","qent2","r0","r1","r2","a320")
    for path in sorted(directory.glob("cap_*.npz")):
        with np.load(path) as z:
            data = {k:z[k] for k in keys}
        groups = np.searchsorted(starts, data["t"], side="right")-1
        pid = path.stem.split("_")[1]
        for i,g in enumerate(groups):
            if g<0 or windows[g]["prompt"] not in CHAT or data["t"][i] > windows[g]["t1"] or data["k"][i]!=3:
                continue
            hlen, anchor = int(data["hlen"][i]), int(data["x0"][i])
            if hlen<2:
                continue
            key = pid, int(data["req"][i])
            if key not in cache:
                f = directory/f"hist_{pid}_{key[1]}.npy"
                cache[key] = np.load(f) if f.exists() else np.array([])
            h = cache[key]
            prev = prior_anchors.setdefault(g, [])
            prev.append((hlen-1,anchor))
            if not all(j<len(h) and j>=0 and h[j]==x for j,x in prev[-4:]):
                continue
            probs = np.exp(data["q1lq"][i].astype(float))
            use = (probs>0)&(data["q1ids"][i]>=0)
            ids, q = data["q1ids"][i][use], probs[use]
            q = q / q.sum()
            for token in ids:
                if token not in flags:
                    txt = tokenizer.decode([int(token)], skip_special_tokens=False)
                    flags[token] = bool(txt) and "\ufffd" not in txt and all(
                        c.isspace() or unicodedata.category(c)[0] in "PS" for c in txt)
            struct = sum(w*flags[t] for w,t in zip(q,ids))
            L, agree = suffix_feature(h[:hlen], int(data["d0"][i]), ids, q)
            h2 = float(data["qent0"][i]+data["qent1"][i])
            h3 = h2 + float(data["qent2"][i])
            P2 = min(1., min(1.,float(data["r0"][i])) * float(data["r1"][i]))
            P3 = min(1.,P2*float(data["r2"][i]))
            out.append((g,CHAT.index(windows[g]["prompt"]),h2,h3,float(data["a320"][i]),P2,P3,struct,L,agree))
    return np.array(out).T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dir",type=Path)
    args = parser.parse_args()
    g,p,h2,h3,A,P2,P3,struct,L,agreement = read(args.dir)
    g,p = g.astype(int),p.astype(int)
    req = np.unique(g)
    rg = np.searchsorted(req,g)
    req_prompt = np.array([p[np.where(g==x)[0][0]] for x in req])
    fold = np.zeros(len(req),int)
    for k in range(4):
        m = np.flatnonzero(req_prompt==k)
        fold[m]=np.arange(len(m))%5
    cost = np.array([COST[name] for name in CHAT])[p]
    def aggregate(k2,k3):
        d = k2.astype(int) + (k2&k3).astype(int)
        tokens = 1+A+k2*P2+(k2&k3)*P3
        ms = cost[np.arange(len(d)),d]
        return np.stack([np.bincount(rg,weights=x,minlength=len(req)) for x in (tokens,ms)],axis=1)
    def rates(tables,sel):
        vals = [tables[(req_prompt==k)&sel].sum(0) for k in range(4)]
        return np.array([v[0]/v[1] for v in vals])
    live = aggregate(h2<=2.8,h3<=1.7)
    all_req=np.ones(len(req),bool)
    print(f"cycles={len(g)} requests={len(req)} five folds by request, mean of four chat prompt ratios")
    for k,name in enumerate(CHAT):
        m = p==k
        print(f"{name:<8} cycles={m.sum()} requests={(k==req_prompt).sum()} match2={(L[m]>=2).mean():.3f} "
              f"match4={(L[m]>=4).mean():.3f} structural_mass={struct[m].mean():.3f}")
    feature_sets={"threshold": [np.zeros(len(g))], "structural":[struct-.5],
                  "copy":[np.where(L>=n,agreement-.5,0) for n in (2,4)]}
    rng=np.random.default_rng(2013)
    resamples=[rng.choice(np.flatnonzero(req_prompt==k),size=(2500,(k==req_prompt).sum())) for k in range(4)]
    for stage in (2,3):
        print(f"vary decision at draft {stage}; other threshold stays live")
        control=None
        for name,features in feature_sets.items():
            grid=[2.3,2.55,2.8,3.05,3.3] if stage==2 else [1.3,1.5,1.7,1.9,2.1,2.3,2.5]
            live_t=2.8 if stage==2 else 1.7
            params=[(t,alpha,f) for t in sorted(grid,key=lambda t:abs(t-live_t))
                    for alpha in ([0] if name=="threshold" else [0,.25,-.25,.5,-.5,1.,-1.])
                    for f in range(len(features))]
            tables=[]
            for t,alpha,f in params:
                boundary=t+alpha*features[f]
                tables.append(aggregate(h2 <= (boundary if stage==2 else 2.8),
                                        h3 <= (boundary if stage==3 else 1.7)))
            held=np.zeros_like(live)
            picks=[]
            for k in range(5):
                tr=fold!=k
                base_rate=rates(live,tr)
                i=int(np.argmax([(rates(v,tr)/base_rate).mean() for v in tables]))
                held[~tr]=tables[i][~tr]
                picks.append(params[i])
            if control is None:
                control=held.copy()
            def compare(reference):
                pp=100*(rates(held,all_req)/rates(reference,all_req)-1)
                boot=[]
                for b in resamples:
                    v=held[b].sum(1)
                    r=reference[b].sum(1)
                    boot.append(100*((v[:,0]/v[:,1])/(r[:,0]/r[:,1])-1))
                ci=np.quantile(np.mean(boot,axis=0),[.025,.975])
                return pp.mean(),ci,pp
            avg,interval,pp=compare(live)
            delta,dci,_=compare(control)
            print(f"{name:<11} vs live {avg:+.3f}% [{interval[0]:+.3f},{interval[1]:+.3f}] "
                  f"vs threshold control {delta:+.3f}% [{dci[0]:+.3f},{dci[1]:+.3f}] "
                  + " ".join(f"{n} {v:+.3f}" for n,v in zip(CHAT,pp)) + f"; picks {picks}")


if __name__=="__main__":
    main()
