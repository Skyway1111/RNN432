"""Verification of the post-release accuracy reversal on a new unselected cohort."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys

import numpy as np
import torch

from model import RNG, batches, advance, prefix, gate, matrices
from study import identify
from replica import clone
from audit import one
from cohort import OUT, data, write, digest
from report import Bootstrap

T=(1,64,256,1024,1088,1280,2048,3072)


def init_case(i):
    seed,pre,treat,release,choose=(2369000+i,2369200+i,2369400+i,2369600+i,2375000+i) if i>=0 else range(2361700,2361705)
    s=prefix(seed,pre)
    x=RNG(choose).normal(size=(2048,10))
    e=identify(s[0],x)[1]
    return s,e,treat,release


def learn(s,j,treat,release):
    z=np.tile(s[None],(4,1,1))
    rng=RNG(treat)
    trace=[]
    first=0
    dose=[]
    errors=[]
    for t in T:
        if first==1024:
            rng=RNG(release)
        # Identical normal draws for the four arms.
        q=batches(rng,t-first)
        for k,w in enumerate(z):
            if t>1024 or k==0:
                advance(w,8192+first,q)
            elif k==1:
                g=advance(w,8192+first,q,1,j,details=True)[:,-16:]
                donor=np.copysign(np.linalg.norm(g,axis=1),g.sum(1))
                dose.append(donor)
            else:
                applied=donor if k==2 else -donor
                g=advance(w,8192+first,q,23,j,details=True,dose=applied)[:,-16:]
                errors.append((abs(np.linalg.norm(g,axis=1)-abs(applied))/np.maximum(abs(applied),1e-15)).max())
        first=t
        trace.append(z[:,0].copy())
    assert max(errors)<2e-6
    return np.stack(trace),np.concatenate(dose),max(errors)


def stock(seed,s,j,treat,release,limit=3072):
    models=[clone(seed,s,8192) for _ in range(4)]
    result=[]
    dose=[]
    for offset,n in ((0,1024),(1024,2048)):
        if offset>=limit:
            break
        rng=RNG(treat if not offset else release)
        for t,q in enumerate(batches(rng,min(n,limit-offset)),start=offset):
            x=torch.tensor(q.T.copy())
            y=x.argsort(dim=1,stable=True)[:,-2]
            if t<1024:
                v=x[:,9]
                hi=x[:,:9].sort(dim=1,stable=True)
                b,m=hi.values[:,-2:].double().T
                top=hi.indices[:,-1]
                supplied=((v>=m).double()-torch.special.ndtr(-m)/torch.special.ndtr(-b))*(v>=b)
            for k,(net,opt) in enumerate(models):
                opt.param_groups[0]["lr"]=.01*((8192+t)/16384)*.01**(2*(8192+t)/1048576)
                opt.zero_grad(set_to_none=True)
                h,z=net[0](x[...,None])
                torch.nn.functional.cross_entropy(net[1](z[0]),y).backward()
                if t<1024 and k:
                    with torch.no_grad():
                        old=h[:,8].T/len(x)
                        active=(h[:,9,j]>0).float()
                        if k==1:
                            col=net[1].weight[:,j]
                            g=old@(active*supplied.float()*(col[top]-col[9]))
                            amount=torch.copysign(g.norm(),g.sum())
                        else:
                            mean=old@active
                            if mean.norm()==0:
                                mean[j]=1.
                            g=mean/mean.norm()*(amount if k==2 else -amount)
                        net[0].weight_hh_l0.grad[j]+=g
                        dose.append(float(g.norm()))
                opt.step()
            if t+1 in T:
                result.append([torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
                               for net,_ in models])
    return np.array(result),np.array(dose).reshape(-1,3)


def pilot():
    s,j,t,r=init_case(-1)
    w,d,e=learn(s,j,t,r)
    other,cost=stock(2361700,s,j,t,r,64)
    print("check",j,w.shape,e,abs(cost[:,1:]-cost[:,:1]).max(),abs(w[:2]-other).max((1,2)))
    np.testing.assert_allclose(w[0],other[0],atol=2e-6,rtol=0)


def train():
    timer=process_time()
    def make(i):
        s,j,t,r=init_case(i)
        w,d,e=learn(s,j,t,r)
        return dict(s=s,j=j,w=w,d=d,err=e)
    with ThreadPoolExecutor(2) as pool:
        rows=[]
        for i,a in enumerate(pool.map(make,range(96))):
            rows.append(a)
            if i%8==7:
                print(i,"cpu",round(process_time()-timer,3))
    payload={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    write(OUT/"release.npz",payload)
    print(digest(payload))


def replicate():
    timer=process_time()
    f=data("release")
    def make(i):
        return stock(2369000+i,f["s"][i],int(f["j"][i]),2369400+i,2369600+i)
    with ThreadPoolExecutor(2) as pool:
        rows=[]
        for i,a in enumerate(pool.map(make,range(8))):
            rows.append(a)
            print(i,"cpu",round(process_time()-timer,3))
    payload={"w":np.stack([r[0] for r in rows]),"d":np.stack([r[1] for r in rows])}
    write(OUT/"release-torch.npz",payload)
    print(digest(payload))


def score(check=False):
    f=data("release")
    other=data("release-torch")
    z=[]
    audit=[]
    mismatch=0.
    for i,j in enumerate(f["j"]):
        x=RNG(2375300+i).normal(size=(4096,10))
        a=torch.tensor(x)
        z.append(np.stack([one(row,a,j) for row in f["w"][i]]))
        if i<len(other["w"]):
            audit.append(np.stack([one(row,a,j) for row in other["w"][i]]))
        for t in [3,7]:
            for k,p in enumerate(f["w"][i,t]):
                raw=gate(p,x,j)[[1,4]]
                mismatch=max(mismatch,abs(raw-z[-1][t,k,[2,4]]).max())
    payload=dict(z=np.array(z),a=np.array(audit),mismatch=np.array(mismatch))
    if check:
        assert digest(payload)==digest(data("score-release"))
    else:
        write(OUT/"score-release.npz",payload)
    print("Release scores",digest(payload))


def remeasure(weights,x):
    gold=x.argsort(axis=1,kind="stable")[:,-2]
    prev=np.zeros_like(x.T)
    prev[1:]=np.maximum.accumulate(np.maximum(x.T[:-1],0),axis=0)
    out=[]
    for w in weights:
        a,r,o=matrices(w.astype(float))
        h=np.zeros((len(x),16))
        error=np.zeros(16)
        for v,m in zip(x.T,prev):
            z=h@r.T
            diff=z+m[:,None]*a
            error+=np.einsum("ij,ij->j",diff,diff)
            h=np.maximum(z+v[:,None]*a,0)
        out.append([np.argmin(error/a**2),((h@o.T).argmax(1)==gold).mean()])
    return np.array(out)


def panel(check=False):
    f=data("release")["w"][:,-1]
    other=data("release-torch")["w"][:,-1]
    ref=data("score-release")["z"]
    test=remeasure(f[0],RNG(2375300).normal(size=(4096,10)))
    np.testing.assert_array_equal(test,ref[0,-1][:,[1,4]])
    def measure(i):
        x=RNG(2376000+i).normal(size=(32768,10))
        w=np.concatenate((f[i],other[i])) if i<len(other) else f[i]
        return remeasure(w,x)
    with ThreadPoolExecutor(2) as pool:
        values=list(pool.map(measure,range(len(f))))
    result=dict(main=np.stack([v[:4] for v in values]),stock=np.stack([v[4:] for v in values[:len(other)]]))
    if check:
        assert digest(result)==digest(data("panel-release"))
    else:
        write(OUT/"panel-release.npz",result)
    print("Release measurement audit",digest(result))


def report():
    f=data("release")
    other=data("release-torch")
    scores=data("score-release")
    z,a=scores["z"],scores["a"]
    print("Post hoc lead tested on 96 fresh seeds 2369000+i, prefix PCG64 2369200+i, intervention 2369400+i, release 2369600+i.")
    print("Selection E on 2048 PCG64 2375000+i, assessment 4096 PCG64 2375300+i, bootstrap 2378015. Digest",digest(f))
    print("Replay from cuts",digest(other),"max relative matched norm error",f["err"].max())
    print("Torch max absolute norm difference",abs(other["d"][:,:,1:]-other["d"][:,:,:1]).max())
    print("Independent NumPy primary max delta",scores["mismatch"])
    neg=f["s"][np.arange(len(z)),0,f["j"]]<0
    print("N U H minusH, E positive/negative counts",sum(~neg),sum(neg))
    print("update Q, accuracy, role mismatch vs N, and Torch mean accuracies on first eight")
    for t,w,b in zip(T,z.transpose(1,0,2,3),a.transpose(1,0,2,3)):
        print(t,w[:,:,2].mean(0).round(5),w[:,:,4].mean(0).round(5),
              (w[:,:,1]!=w[:,:1,1]).mean(0).round(5),b[:,:,4].mean(0).round(5))
    bt=Bootstrap(len(z),15)
    for t in (3,7):
        acc=z[:,t,:,4]
        delta=acc[:,1]-acc[:,0]
        bt.test(f"fresh accuracy U-N at {T[t]}",delta,above=.005 if t==7 else None,below=0 if t==3 else None)
        bt.test(f"fresh U-minusH at {T[t]}",acc[:,1]-acc[:,3],above=0 if t==7 else None)
        bt.test(f"fresh |mean U-H| at {T[t]}",acc[:,1]-acc[:,2],below=.01 if t==7 else None,absolute=True)
        bt.test(f"fresh H-N at {T[t]}",acc[:,2]-acc[:,0])
        bt.test(f"fresh U-H at {T[t]}",acc[:,1]-acc[:,2])
        bt.test(f"fresh minusH-N at {T[t]}",acc[:,3]-acc[:,0])
        different=z[:,t,:,1]!=z[:,t,:1,1]
        bt.test(f"fresh role change U-N at {T[t]}",different[:,1])
        bt.test(f"fresh role change H-N at {T[t]}",different[:,2])
        bt.test(f"fresh H-U difference in role change at {T[t]}",different[:,2]*1.-different[:,1])
        for sel in (~neg,neg):
            print("mean accuracies split",sel.sum(),acc[sel].mean(0).round(6))
        changes=a[:,t,1,4]-a[:,t,0,4]
        print("First eight U-N, main and independent",round(delta[:len(a)].mean(),6),round(changes.mean(),6))
    bt.complete()
    second=data("panel-release")
    print("Descriptive repeat at +3072, same 96 starts, 32768 new rows PCG64 2376000+i. Bootstrap 2378016.",digest(second))
    u=second["main"]
    counts=(u[:,:,0]!=u[:,:1,0])
    print("Changed all-sign winners vs N",counts.sum(0),"changed since first panel",(u[:,:,0]!=z[:,-1,:,1]).sum(0))
    print("Mean accuracy N U H minusH",u[:,:,1].mean(0),"first eight",u[:8,:,1].mean(0),"stock",second["stock"][:,:,1].mean(0))
    alt=Bootstrap(len(u),16)
    for k,l,name in [(1,0,"U-N"),(2,0,"H-N"),(1,2,"U-H"),(1,3,"U-minusH")]:
        alt.test("repeat accuracy "+name,u[:,k,1]-u[:,l,1])
    alt.test("repeat signed role change difference H-U",counts[:,2]*1.-counts[:,1])


if __name__=="__main__":
    op=sys.argv[1]
    if op=="audit":
        score(True)
        panel(True)
    else:
        {"pilot":pilot,"train":train,"replicate":replicate,"score":score,"panel":panel,"report":report}[op]()
