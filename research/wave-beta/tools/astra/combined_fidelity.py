"""Compare complete vocabulary distributions on the same real prefixes with live and stock."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from route_choices import select_records
from trace_side import check_free
from combined_ab import NEON, OFF

WIDTHS = (2,3,4)
BLOCKS = 4


def selected():
    groups,histories=select_records(16,2811)
    counts={}
    choices=[]
    for j,name,_,records in groups:
        if counts.get(name,0)>=2:
            continue
        for key,row in records[len(records)//2:] + records[:len(records)//2]:
            history=histories[key]
            start=int(row["hlen"])-1
            if start>4 and start+BLOCKS*sum(WIDTHS)<=len(history):
                assert history[start]==row["x0"]
                choices.append((j,name,start,history))
                counts[name]=counts.get(name,0)+1
                break
    assert len(choices)==10 and all(v==2 for v in counts.values())
    return choices


def score(ref,cur):
    r,c=ref.astype(np.float64),cur.astype(np.float64)
    assert np.array_equal(np.isfinite(r),np.isfinite(c)) and np.isfinite(r).any(1).all()
    def logprob(x):
        centered=x-x.max(axis=1,keepdims=True)
        return centered-np.log(np.exp(centered).sum(axis=1,keepdims=True))
    a,b=logprob(r),logprob(c)
    mask=np.isfinite(a)
    diff=np.where(mask,a,0)-np.where(mask,b,0)
    return ((np.exp(a)*diff).sum(axis=1),(r.argmax(axis=1)==c.argmax(axis=1)).astype(int))


def evaluate(arm,temp,out):
    repo = (HERE/"combined-kernels") if arm in ("neon","both") else Path.home()/"src/inkling-kernels"
    sys.path.insert(0,str(repo))
    import mlx.core as mx
    import decode_bench as db
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    mx.set_cache_limit(2*1024**3)
    model,_=db.load()
    db.install_kernels(model,os.environ["LIVE_KERNELS"] if arm in ("live","neon","both") else "")
    if arm=="both":
        import head2
        assert head2.activate("always")
    cases=selected()
    rows_per_case=BLOCKS*sum(WIDTHS)
    shape=(len(cases)*rows_per_case,model.lm_head.weight.shape[0])
    reference={}
    for name in ("stockstep","live"):
        if arm==name or (temp/f"{name}.bin").exists():
            reference[name]=np.memmap(temp/f"{name}.bin",np.float32,"w+" if arm==name else "r",shape=shape)
    ix=0
    results=[]
    for j,prompt,start,ids in cases:
        cache=make_prompt_cache(model)
        for begin in range(0,start,1024):
            mx.eval(model(mx.array(ids[begin:min(begin+1024,start)][None,:]),cache=cache))
        pos=start
        for width in WIDTHS:
            for _ in range(BLOCKS):
                batch=ids[pos:pos+width]
                if arm=="stockstep":
                    block=[]
                    for token in batch:
                        logits=model(mx.array([[int(token)]]),cache=cache)
                        block.append(np.array(logits[0].astype(mx.float32)))
                    z=np.concatenate(block)
                else:
                    logits=bg._call_backbone_captured(model,mx.array(batch[None,:]),cache,
                                                       n_confirmed=1,capture_layer_ids=None)[0]
                    z=np.array(logits[0].astype(mx.float32))
                    bg._clear_rollback(cache)
                assert z.shape==(width,shape[1])
                for name,memory in reference.items():
                    if arm==name:
                        memory[ix:ix+width]=z
                    else:
                        kl,top=score(memory[ix:ix+width],z)
                        for k in range(width):
                            results.append(dict(arm=arm,ref=name,request=j,prompt=prompt,pos=pos+k,
                                                width=width,kl=float(kl[k]),top=int(top[k])))
                ix+=width
                pos+=width
    assert ix==shape[0]
    if arm=="both":
        assert all(head2.STATS[w]>=len(cases)*BLOCKS for w in WIDTHS),head2.STATS
        print("two-stage calls by width", {w:head2.STATS[w] for w in WIDTHS})
    (out/f"{arm}.json").write_text(json.dumps(results))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--arm")
    p.add_argument("--temp",type=Path)
    args=p.parse_args()
    if args.arm:
        return evaluate(args.arm,args.temp,args.out)
    check_free()
    out=args.out.resolve()
    out.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        for arm in ("stockstep","stockblock","live","neon","both"):
            switches=NEON if arm in ("neon","both") else OFF
            env=dict(os.environ, **switches, INKLING_HEAD2="4096" if arm=="both" else "0",
                     HF_HUB_OFFLINE="1",PYTHONDONTWRITEBYTECODE="1")
            with (out/f"{arm}.log").open("x") as log:
                subprocess.run([sys.executable,"-IB",__file__,str(out),"--arm",arm,"--temp",temp],
                               stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
            data=json.loads((out/f"{arm}.json").read_text())
            for ref in ("stockstep","live"):
                rows=[x for x in data if x["ref"]==ref]
                if rows:
                    kl=np.array([x["kl"] for x in rows])
                    top=np.array([x["top"] for x in rows])
                    print(f"{arm:10s} vs {ref:9s} {len(kl)} rows top1 {100*top.mean():.2f}% "
                          f"KL mean {kl.mean():.4g} p95 {np.quantile(kl,.95):.4g} max {kl.max():.4g}",flush=True)


if __name__=="__main__":
    main()
