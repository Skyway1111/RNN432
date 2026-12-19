"""Independent stock PyTorch continuations from the common saved cut."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
from threading import Lock
import sys

import numpy as np
import torch
from torch.nn import functional as F

from az.zoo import initialize, flat
from check import target
from cohort import OUT, data, read_frozen, write, digest
from model import RNG, batches
from score import Panel, IDX

_init_lock=Lock()


def clone(seed,s,t):
    with _init_lock:
        net=initialize(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.01,weight_decay=.001)
    pos=0
    for p in net.parameters():
        vals=torch.tensor(s[:,pos:pos+p.numel()]).reshape(3,*p.shape)
        pos+=p.numel()
        with torch.no_grad():
            p.copy_(vals[0])
        opt.state[p]={"step":torch.tensor(float(t)),"exp_avg":vals[1],"exp_avg_sq":vals[2]}
    return net,opt


def run(seed,s,j,stream,t=8192,steps=1024):
    models=[clone(seed,s,t) for _ in range(3)]
    q=batches(RNG(stream),steps)
    out=[]
    for k,arr in enumerate(q):
        x=torch.tensor(arr.T.copy())
        y=x.argsort(dim=1,stable=True)[:,-2]
        oracle=torch.eye(10)[y]
        projected=[None]+[oracle-target(x.double(),kind).float() for kind in "UD"]
        lr=.01*min((t+k)/16384,1)*max(.01,.01**(2*(t+k)/1048576))
        for (net,opt),v in zip(models,projected):
            opt.param_groups[0]["lr"]=lr
            opt.zero_grad(set_to_none=True)
            h,z=net[0](x[...,None])
            loss=F.cross_entropy(net[1](z[0]),y)
            if v is not None:
                # Separate graph for one occurrence. No backward path to h9, a or O.
                last=h[:,8].detach()@net[0].weight_hh_l0[j]+x[:,9]*net[0].weight_ih_l0[j,0].detach()
                loss=loss+(F.relu(last)*(v@net[1].weight[:,j].detach())).mean()
            loss.backward()
            opt.step()
        if k+1 in (1,16,64,256,1024):
            out.append([flat(m).astype(np.float32) for m,_ in models])
    return np.array(out).transpose(1,0,2)


def replica(cuts,group,index):
    i=index if group=="main" else int(cuts["neg"][index])
    sel=int(group=="neg")
    j=cuts["which8192"][i,sel]
    return run(2362000+i,cuts["s"][i,1],j,2366000+i)


def train(group,count):
    cuts=read_frozen()
    timer=process_time()
    rows=[]
    with ThreadPoolExecutor(2) as pool:
        for k,w in enumerate(pool.map(lambda index:replica(cuts,group,index),range(count))):
            rows.append(w)
            print(group,k,"cpu",process_time()-timer)
    write(OUT/("torch-"+group+".npz"),dict(w=np.stack(rows)))


def report(group):
    cuts=read_frozen()
    raw=data(group)
    check=data("torch-"+group)
    actual=check["w"]
    n=len(actual)
    print("Torch",group,n,digest(check),"same stream from common cut")
    ref=raw["w"][:n,:3]
    metrics=[]
    for k,i in enumerate(raw["ids"][:n]):
        panel=Panel((2373000,int(i),8192))
        j=cuts["which8192"][i,int(group=="neg")]
        metrics.append([panel.table(w,j) for w in (ref[k],actual[k])])
    metrics=np.array(metrics)
    role="positive" if group=="main" else "any"
    for ix,t in enumerate([1,16,64,256,1024][:actual.shape[2]]):
        a=metrics[:,:, :,ix]
        diff=a[:,:,1,IDX["Q"]]-a[:,:,2,IDX["Q"]]
        c=a[:,:,:,IDX[role]]
        print(t,"max |W| discrepancy",abs(actual[:,:,ix]-ref[:,:,ix]).max(),
              "mean Q(U-D)",diff.mean(0),"MAE",abs(diff[:,1]-diff[:,0]).mean(),
              "same sign",np.mean(diff[:,0]*diff[:,1]>0),
              "same roles",np.mean(c[:,0]==c[:,1]),
              "D vs N changes",(c[:,:,0]!=c[:,:,2]).sum(0),
              "accuracy",a[:,:,:,IDX["accuracy"]].mean(0).round(6).tolist())


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        from design import prepare
        from study import fork
        s=prepare(0,True)[1]
        w=run(2360100,s,15,2360500,steps=64)
        ref=fork(s,15,batches(RNG(2360500),64),[0,1,2],(1,16,64))[0]
        print("Torch pilot max abs through +1,16,64",abs(w-ref).max(axis=(0,2)))
        np.testing.assert_allclose(w[:,0],ref[:,0],atol=2e-6)
    elif sys.argv[1]=="report":
        report("main")
        report("neg")
    else:
        train(sys.argv[1],int(sys.argv[2]))
