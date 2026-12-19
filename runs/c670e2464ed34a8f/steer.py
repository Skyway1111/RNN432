"""Steer a preselected recurrent edge by reassigning fixed radii to training directions."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from az import field,response
from bridge import gram,drift,law_data,forward,adjoints,backward,step,batch,unit
from bridge_run import TMP,gather,seal
from score import Stat,agree

D,N,T,H=16,10,4096,64
R=slice(D,D+D*D)
METHODS=("future","immediate","random","block","indirect","direct","immediate_block","future_only")
# (selector, entries passed). Selector 3 is the shuffled half intervention.
ARMS=((0,"all"),(1,"all"),(3,"all"),(0,"other"),(2,"other"),(1,"one"),(1,"other"),(0,"one"))


def panel(s,n=16384):
    rng=np.random.default_rng([s,D,N,T,16])
    x=rng.standard_normal((n,N))
    return x*np.sqrt(N/(x*x).sum(1,keepdims=True))


def signal(w,x,vectors):
    h,z=forward(w,x)
    a,b=adjoints(z)
    f=a-b
    score=[]
    for v in vectors:
        i,r,o=field.unpack(v,D,N)
        t=np.zeros_like(h[0])
        for j,col in enumerate(x.T):
            t=(t@w.Wh.T+h[j]@r.T+col[:,None]*i)*(h[j+1]>0)
        score.append((f*(t@w.Wo.T+h[-1]@o.T)).sum(1))
    return f,np.stack(score)


def select(scores):
    order=np.argsort(-scores,kind="stable",axis=1)
    n=order.shape[1]
    mask=np.full((len(order)+1,n),-1.)
    np.put_along_axis(mask[:-1],order[:,:n//2],1.,axis=1)
    mask[-1,:n//2]=1
    return mask


def before(z,s):
    edge=D+int(np.random.default_rng([s,D,N,T,17]).integers(D*D))
    w=field.unpack(z[0],D,N)
    x=panel(s)
    M,_=gram(w,x[:2048],law_data(N)[0])
    e=np.zeros_like(z[0])
    e[edge]=1
    # D(H D)^k is symmetric, so one impulse extracts the desired row.
    b=drift(e[None],M,z,D,T,(H,))[0,0]
    directions=np.stack([b,-e,b-b[edge]*e])
    f,scores=signal(w,x,directions)
    masks=select(scores)
    forces=response.gradients(w,x,masks[:3].T[:,:,None]*f[:,None])
    g=np.stack([forces[0],forces[1],np.zeros_like(e),forces[0],forces[2],forces[1]*e,
                forces[1],forces[0]*e])
    g[[3,4,6],edge]=0
    estimate=drift(g,M,z,D,T,(H,))[0]
    q=(scores*masks[:3]).mean(1)
    gap=abs(estimate[[0,4],edge]-q[[0,2]]).max()
    assert gap<1e-11 and np.isfinite(estimate).all()
    tie=(scores==np.median(scores,axis=1,keepdims=True)).mean(1)
    measures=np.r_[gap,tie,np.mean(masks[0]!=masks[1]),np.mean(masks[0]!=masks[2])]
    return edge,directions,estimate,measures


def after(z,s,edge,directions):
    rng=np.random.default_rng([s,D,N,T,15])
    base=field.unpack(z[0],D,N)
    theta=np.tile(z,(len(ARMS),2,1,1))
    mu=law_data(N)[1]
    checks=np.zeros(4)
    results=[]
    for t in range(T,T+H):
        x,y=batch(rng,N)
        standardized=x*np.sqrt(N/(x*x).sum(1,keepdims=True))
        _,scores=signal(base,standardized,directions)
        masks=select(scores)
        ray=unit(x)
        checks[0]=max(checks[0],abs(masks.sum(1)).max())
        checks[1]+=np.count_nonzero(np.argpartition(ray,-2,axis=1)[:,-2]!=y)
        checks[2]=max(checks[2],abs((ray*ray).sum(1)-(x*x).sum(1).mean()).max())
        for i,(k,which) in enumerate(ARMS):
            for j,q in enumerate(theta[i]):
                w=field.unpack(q[0],D,N)
                h,logits=forward(w,ray)
                a,b=adjoints(logits)
                mask=masks[k][:,None]*(1-2*j)
                P=(a+b)/2
                P[np.arange(len(x)),y]-=mu
                d=(a-b)*mask/2
                if which=="all":
                    g=backward(w,ray,h,P+d)
                else:
                    g=backward(w,ray,h,P)
                    change=backward(w,ray,h,d)
                    if which=="other":
                        change[edge]=0
                        checks[3]=max(checks[3],abs(change[edge]))
                        g+=change
                    else: g[edge]+=change[edge]
                step(q,g,t,D)
        if t+1-T in (1,16,H): results.append(theta[:,:,0].copy())
    return np.stack(results),checks


def collect(folder,phase):
    pre=gather(folder,"pre",D,N)
    s=pre["seeds"]
    z=pre["z"][:,1]
    from time import monotonic
    start=monotonic()
    with ProcessPoolExecutor(2) as pool:
        if phase=="pre":
            keys=("edges","directions","pred","checks")
            values=pool.map(before,z,s)
        else:
            file=np.load(folder/"steer_pre.npz")
            assert np.array_equal(file["seeds"],s)
            keys=("w","checks")
            values=pool.map(after,z,s,file["edges"],file["directions"])
        parts=[]
        for i,row in enumerate(values,1):
            parts.append(row)
            if i%8==0 or i==len(z): print(phase,i,"of",len(z),"wall",monotonic()-start,flush=True)
        rows=dict(zip(keys,map(np.stack,zip(*parts))))
    np.savez(folder/f"steer_{phase}.npz",seeds=s,**rows)
    seal(folder,f"steer_{phase}.npz")


def report(folder):
    pre=np.load(folder/"steer_pre.npz")
    post=np.load(folder/"steer_post.npz")
    s=pre["seeds"]
    edge=pre["edges"]
    print("seed range",s[[0,-1]],"targets flat R indices",*(edge-D))
    print("pre max transfer adjoint error, ties by method, disagreement rates",pre["checks"].max(0))
    print("post max count difference, flips, RMS² mismatch, direct edit on blocked edge",post["checks"].max(0))
    pred=pre["pred"]
    w=post["w"]
    obs=w[:,:,:,0]-w[:,:,:,1]
    ix=np.arange(len(s))
    col=lambda a:a[ix,:,edge]
    print("order",METHODS)
    for k,t in enumerate((1,16,64)):
        y=col(obs[:,k])
        print(t,"actual means",y.mean(0),"positive",(y>0).sum(0))
    p=col(pred)
    print("predicted means",p.mean(0),"positive",(p>0).sum(0))
    print("target MSE/zero",np.sum((p-y)**2,0)/np.sum(y*y,0))
    print("R MSE/zero",np.sum((pred[...,R]-obs[:,-1,...,R])**2,(0,2))/
          np.sum(obs[:,-1,...,R]**2,(0,2)))
    print("R sign",agree(pred[...,R],obs[:,-1,...,R]).mean((0,2)))
    if len(s)<5: print("per root",y,p)
    stat=Stat.__new__(Stat)
    stat.tests=[]
    n=len(s)
    stat.B=np.random.default_rng(2305004).multinomial(n,np.full(n,1/n),size=20000 if n>2 else 200)/n
    first=col(obs[:,0])
    print("max abs blocked effect +1",abs(first[:,[3,4,6]]).max())
    assert abs(first[:,[3,4,6]]).max()<1e-12
    stat.mean("immediate ≥ future +1",first[:,1]>=first[:,0]-1e-14,lo=.96)
    for j,name in enumerate(METHODS):
        stat.mean(name+" signed effect",y[:,j])
        stat.mean(name+" positive",y[:,j]>0,
                  **({"lo":{0:.75,4:.78,5:.80}[j]} if j in (0,4,5) else {}))
        if j!=2:
            stat.mse(name+" target forecast",p[:,j],y[:,j],**({"hi":.35 if j==0 else .45} if j in (0,4) else {}))
            stat.mean(name+" forecast sign",agree(p[:,j],y[:,j]))
            if n>2: stat.corr(name+" forecast r",p[:,j],y[:,j])
    stat.div("future / |sham|",y[:,0],abs(y[:,2]),lo=5)
    stat.mean("future − immediate",y[:,0]-y[:,1],lo=0)
    stat.mean("future > immediate +64",y[:,0]>y[:,1],lo=.60)
    stat.mean("immediate_block negative",y[:,6]<0,lo=.70)
    stat.div("immediate separate energy / both",y[:,5]**2+y[:,6]**2,y[:,1]**2,lo=3)
    stat.div("future separate energy / both",y[:,3]**2+y[:,7]**2,y[:,0]**2)
    stat.mse("interference residual immediate",y[:,5]+y[:,6],y[:,1])
    stat.mse("interference residual future",y[:,3]+y[:,7],y[:,0])
    for j in (0,1,4,5):
        other=(abs(obs[:,-1,j,R]).sum(1)-abs(y[:,j]))/(D*D-1)
        stat.div(METHODS[j]+" |target|/|other|",abs(y[:,j]),other)
    print("P13 count",len(stat.tests),"passed",sum(v for _,v in stat.tests),
          "missed",[k for k,v in stat.tests if not v])
    np.savez_compressed(folder/"steering.npz",seeds=s,edge=edge-D,names=METHODS,
                        forecast=p,actual=col(obs[:,2]),first=first,middle=col(obs[:,1]),
                        other=(abs(obs[:,-1,:,R]).sum(2)-abs(y))/(D*D-1))
    seal(folder,"steering.npz")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("dev","pre","post","report"))
    opt=p.parse_args()
    folder=TMP/("dev2" if opt.stage=="dev" else "transfer")
    if opt.stage in ("dev","pre"): collect(folder,"pre")
    if opt.stage in ("dev","post"): collect(folder,"post")
    if opt.stage in ("dev","report"): report(folder)
