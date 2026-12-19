"""New stock PyTorch starts without SIMD-trained prefixes or custom optimizers."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from az.zoo import initialize, snapshot, training, update, flat
from replica import clone, _init_lock, target
from cohort import OUT, write, data, digest
from audit import one, TARGETS
from model import batches, RNG

ARMS="N U D FD YD HD BD OD".split()
COUNT=12


def normalized(x,norm):
    den=x.norm()
    return x*(norm/den) if den>0 else torch.zeros_like(x)


def stock(i,pilot=False):
    seed,data_seed,suffix,eval_seed=(2361650,2361651,2361652,2361653) if pilot else (
        2368000+i,2368500+i,2368600+i,2377500+i)
    with _init_lock:
        state=training(initialize(seed))
    rng=torch.Generator().manual_seed(data_seed)
    for t in range(8192):
        x=torch.randn(1024,10,generator=rng)
        update(state,x,x.sort(dim=1,stable=True).indices[:,-2])
    s=snapshot(state).astype("float32")
    x=torch.tensor(RNG(eval_seed).normal(size=(2048,10)))
    j=int(one(s[:1],x,0)[0,0])
    learners=[clone(seed,s,8192) for arm in ARMS]
    out=[]
    trace=[]
    for step,batch in enumerate(batches(RNG(suffix),1024)):
        x=torch.tensor(batch.T.copy())
        y=x.sort(dim=1,stable=True).indices[:,-2]
        gold=torch.eye(10)[y]
        U,D=[gold-target(x.double(),k).float() for k in "UD"]
        lr=.01*((8192+step)/16384)*.01**(2*(8192+step)/1048576)
        magnitudes=[]
        for arm,(net,opt) in zip(ARMS,learners):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"]=lr
            h,z=net[0](x[...,None])
            loss=cross_entropy(net[1](z[0]),y)
            loss.backward()
            with torch.no_grad():
                mask=h[:,-1,j]>0
                if arm=="N":
                    native=mask
                else:
                    w=net[1].weight[:,j]
                    label=U if arm=="U" else D
                    use=native if arm in ("FD","YD") else mask
                    prev=h[:,-2].T/len(x)
                    raw=prev@((label@w)*use)
                    if arm=="D":
                        dose=raw.norm()
                        sign=raw.sum().sign()
                    if arm=="YD":
                        raw=normalized(raw,dose)
                    if arm=="HD":
                        raw=normalized(prev@mask.float(),dose*sign)
                    if arm in ("BD","OD"):
                        binary=prev@(use*label[:,9]*(w[9]-w[:9].mean()))
                        raw-=normalized(binary if arm=="BD" else raw-binary,raw.norm())
                    net[0].weight_hh_l0.grad[j].add_(raw)
                    magnitudes.append(float(raw.norm()))
            opt.step()
        trace.append(magnitudes)
        if step+1 in (64,1024):
            out.append([flat(net).astype("float32") for net,opt in learners])
    return dict(s=s,j=j,w=np.array(out),dose=np.array(trace,dtype="float32"))


def train():
    timer=process_time()
    rows=[]
    with ThreadPoolExecutor(2) as pool:
        for i,row in enumerate(pool.map(stock,range(COUNT))):
            rows.append(row)
            print("stock",i,"cpu",round(process_time()-timer,2))
    write(OUT/"fresh.npz",{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def report():
    r=data("fresh")
    print("Entirely new Torch",len(r["j"]),digest(r),"init 2368000+i torch prefixes 2368500+i, PCG64 suffix 2368600+i")
    print("Target j",r["j"].tolist(),"Arm order",ARMS)
    # Reuse the same panel as for selection in this implementation check only.
    z=np.array([[one(w,torch.tensor(RNG(2377500+i).normal(size=(2048,10))),int(j))
                 for w in r["w"][i]] for i,j in enumerate(r["j"])])
    for t,a in zip([64,1024],z.transpose(1,0,2,3)):
        q=a[:,:,TARGETS.index("Q")]
        print("stock",t,"mean Q",q.mean(0).round(6).tolist(),"positive U−D",int((q[:,1]>q[:,2]).sum()))
        print("mean accuracy",a[:,:,TARGETS.index("accuracy")].mean(0).round(6).tolist())
        print("different positive winners",(a[:,:,0]!=a[:,:1,0]).sum(0).tolist())
    # In this independent implementation empty directions give zero. Report all misses.
    d=r["dose"]
    print("stock missing YD/HD reference",(d[:,:,3:5]==0).sum((0,1)).tolist(),
          "max absolute difference",abs(d[:,:,3:5]-d[:,:,1:2]).max((0,1)).tolist())


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        r=stock(0,True)
        print("stock pilot",r["j"],r["w"].shape,np.isfinite(r["w"]).all())
    else:
        {"train":train,"report":report}[sys.argv[1]]()
