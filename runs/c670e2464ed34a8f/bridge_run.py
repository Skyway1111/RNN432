"""Prospective acquisition for the per-ray matched-moment transfer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time
import numpy as np

from bridge import SHAPES,BRANCH,MODELS,TWIN_STOPS,begin,forecast,observed,forward
from az import field
from trial import TMP
from study import seal

AGES=(1024,4096)
BASE=2304000
N=96
EVAL=16384


def before(job):
    s,d,n,w=job
    z=begin(w,s,d,n,AGES)
    pred=np.stack([forecast(q,s,d,n,age) for age,q in zip(AGES,z)])
    return z,pred


def after(job):
    s,d,n,z=job
    res=[observed(q,s,d,n,age) for age,q in zip(AGES,z)]
    return tuple(map(np.stack,zip(*res)))


def filename(folder,stage,d,n,first):
    return folder/f"{stage}_{d}_{n}_{first:07d}.npz"


def winner(w,x,d,n):
    return forward(field.unpack(w,d,n),x)[1].argmax(1)


READOUT=("A","m","v","R","X","gain","top","norm","cubic","N",
         "f_full","f_gain","f_top","f_uniform","f_raw","f_cubic","f_moment","f_R","f_X")


def decisions(job):
    s,d,n,z,pred,obs=job
    counts=np.zeros((len(AGES),2,len(READOUT),8))
    for j,age in enumerate(AGES):
        rng=np.random.default_rng([s,d,n,age,3])
        x=rng.standard_normal((EVAL,n))
        true=x.argsort(axis=1)[:,-2]
        for k,t in enumerate((64,128)):
            it=TWIN_STOPS.index(t)
            w=obs[j,it]
            b=w[BRANCH.index("B")]
            orig=winner(b,x,d,n)
            dest=winner(w[BRANCH.index("A")],x,d,n)
            changed=orig!=dest
            for row,name in enumerate(READOUT):
                if name=="A":
                    y=dest
                else:
                    q=b+pred[j,it,MODELS.index(name[2:])] if name.startswith("f_") else w[BRANCH.index(name)]
                    y=winner(q,x,d,n)
                hit=changed&(y==dest)
                counts[j,k,row]=(len(x),(orig==true).sum(),(y==true).sum(),changed.sum(),
                                 (y!=orig).sum(),hit.sum(),(changed&(dest!=true)).sum(),
                                 (hit&(dest!=true)).sum())
    return counts


def gather(folder,stage,d,n):
    paths=sorted(folder.glob(f"{stage}_{d}_{n}_*.npz"))
    rows=[]
    for file in paths:
        with np.load(file) as data:
            rows.append({k:data[k] for k in data.files})
    arrays={k:np.concatenate([f[k] for f in rows],axis=0) for k in rows[0]}
    return arrays


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pre","post","eval"))
    p.add_argument("--folder",default="transfer")
    p.add_argument("--lo",type=int,default=0)
    p.add_argument("--hi",type=int,default=N)
    p.add_argument("--base",type=int,default=BASE)
    p.add_argument("--block",type=int,default=8)
    p.add_argument("--workers",type=int,default=2,choices=[1,2])
    opt=p.parse_args()
    if opt.stage=="pre":
        import torch
        from az.zoo import flat,initialize
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        first={int(s):{(d,n):flat(initialize(int(s),(d,n))) for d,n in SHAPES}
                  for s in range(opt.base+opt.lo,opt.base+opt.hi)}
    folder=TMP/opt.folder
    folder.mkdir(exist_ok=True)
    stage=opt.stage
    clock=time.monotonic()
    fields={"pre":("z","pred"),"post":("obs","log","check"),"eval":("decisions",)}[stage]
    worker={"pre":before,"post":after,"eval":decisions}[stage]
    with ProcessPoolExecutor(opt.workers) as pool:
        for lo in range(opt.lo,opt.hi,opt.block):
            seeds=list(range(opt.base+lo,opt.base+min(opt.hi,lo+opt.block)))
            for d,n in SHAPES:
                if stage=="pre":
                    jobs=[(s,d,n,first[s][d,n]) for s in seeds]
                else:
                    pre=np.load(filename(folder,"pre",d,n,seeds[0]))
                    assert np.array_equal(pre["seeds"],seeds)
                    if stage=="post":
                        jobs=[(s,d,n,z) for s,z in zip(seeds,pre["z"])]
                    else:
                        post=np.load(filename(folder,"post",d,n,seeds[0]))
                        assert np.array_equal(post["seeds"],seeds)
                        jobs=[(s,d,n,z,f,w) for s,z,f,w in zip(seeds,pre["z"],pre["pred"],post["obs"])]
                rows=list(pool.map(worker,jobs))
                results=[np.stack(rows)] if stage=="eval" else [np.stack(x) for x in zip(*rows)]
                np.savez(filename(folder,stage,d,n,seeds[0]),seeds=seeds,**dict(zip(fields,results)))
                print(stage,seeds[0],seeds[-1],d,n,"wall",round(time.monotonic()-clock,2),flush=True)
    seal(folder,f"{stage}_*.npz")


if __name__=="__main__":
    main()
