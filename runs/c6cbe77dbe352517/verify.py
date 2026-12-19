"""Independent forward, whitening, angular action, role readout, lag and donor checks."""
from pathlib import Path
import os
import sys

import numpy as np
from scipy.special import ndtr, ndtri
import torch as t

t.set_num_threads(1)
t.set_num_interop_threads(1)
t.set_default_dtype(t.float64)
t.random.default_generator.manual_seed(1876010)
ROOT = Path(__file__).resolve().parent
CACHE = ROOT/".cache"
FREQ = 2*t.pi*t.arange(1,4)/7
F = (t.view_as_real(t.exp(1j*t.arange(7)[:,None]*FREQ))*(2/7)**.5).reshape(7,6)


def generate(n, dev, repeat):
    if repeat:
        gen = t.Generator().manual_seed(1879740 if dev else 1876001)
        x = t.randn(n,10,generator=gen)
        b = t.randn(32768,10,generator=gen)
        values = x[:,:7].topk(2).values
        high,low = t.special.ndtr(values).T
        L = low[:,None]*t.rand(n,3,generator=gen)
        H = high[:,None]*t.rand(n,3,generator=gen)
        H[t.arange(n),t.randint(3,(n,),generator=gen)] = high+(1-high)*t.rand(n,generator=gen)
        ext = t.special.ndtri(low[:,None]*t.rand(n,7,generator=gen))
        donor = t.where(x[:,:7]<values[:,1,None],ext,x[:,:7])
        return x,b,donor,t.special.ndtri(H),t.special.ndtri(L)
    a,c,d,h = (1879210,1879200,1879230,1879220) if dev else (1870000,1871000,1872120,1872100)
    x = np.random.default_rng(a).normal(size=(n,10))
    b = np.random.default_rng(c).normal(size=(32768,10))
    top = -np.sort(-x[:,:7],axis=1)[:,:2]
    high,low = ndtr(top).T
    draw = np.random.default_rng(d).random((n,7))
    donor = np.where(x[:,:7]<top[:,1,None],ndtri(draw*low[:,None]),x[:,:7])
    r = np.random.default_rng(h)
    L = r.random((n,3))*low[:,None]
    H = r.random((n,3))*high[:,None]
    H[np.arange(n),r.integers(3,size=n)] = r.uniform(high,1)
    return tuple(t.as_tensor(z) for z in [x,b,donor,ndtri(H),ndtri(L)])


def ortho(matrix):
    a,v = t.linalg.eigh(matrix.T@matrix)
    assert a.min()>0
    return matrix @ (v / t.sqrt(a)) @ v.T


@t.no_grad()
def audit(parameters,inputs):
    x,b,donor,high,low=inputs
    theta=t.as_tensor(parameters).double()
    model=t.nn.RNN(1,16,batch_first=True,bias=False,nonlinearity="relu")
    model.weight_ih_l0.copy_(theta[:16,None])
    model.weight_hh_l0.copy_(theta[16:272].reshape(16,16))
    head=theta[272:].reshape(10,16)
    def hidden(x):
        return model(x.unsqueeze(-1))[1][0]
    def choice(x):
        return (hidden(x)@head.T).argmax(1)
    base=hidden(b[:,:7])
    mu=base.mean(0)
    cov=(base-mu).T@(base-mu)/len(base)
    D=t.linalg.cholesky(cov+1e-6*t.diag(cov.diagonal()))
    def enc(h):
        return t.linalg.solve_triangular(D,(h-mu).T,upper=False).T
    code=enc(base)
    u=ortho(code.T@(b[:,:7]@F))
    A,B=[code.T@F[ix] for ix in b[:,:7].topk(2).indices.T]
    V=ortho(t.cat([A/A.norm(),B/B.norm()],dim=1))
    q=enc(hidden(x[:,:7]))
    q9=enc(hidden(x[:,:9]))
    assert t.allclose(V.T@V,t.eye(12),atol=1e-7)
    def act(z, suffix=x[:,7:]):
        h=(z@D.T+mu).unsqueeze(0)
        return (model(suffix.unsqueeze(-1),h)[1][0]@head.T).argmax(1)
    def complex_code(z,frame):
        return t.view_as_complex((z@frame).reshape(len(z),-1,2).contiguous())
    def apply(z,frame,c):
        return z+(t.view_as_real(c).flatten(1)-z@frame)@frame.T
    def turn(z,frame,angle):
        return apply(z,frame,complex_code(z,frame)*t.exp(1j*angle))
    c=choice(x)
    assert t.equal(act(q),c) and t.equal(act(q9,x[:,9:]),c)
    y=x.topk(2).indices[:,1]
    a,s=x[:,:7].topk(2).indices.T
    out={}
    def count(key,hit,cond=None):
        if cond is not None:
            hit=hit[cond]
        if key not in out:
            out[key]=np.zeros(2)
        out[key]+=(float(hit.sum()),len(hit))
    count("native/accuracy",c==y)
    for i,f in enumerate(FREQ):
        phi=t.eye(3)[i]*t.pi/2
        p,m=[act(turn(q,u,d*phi)) for d in (1,-1)]
        j=(t.sin((p-c)*f)*(p<7)-t.sin((m-c)*f)*(m<7))/2
        count(f"J/input/{i+1}{i+1}",j,c<7)
        count("J/input/wrong",j,(c<7)&(y!=c))
    for sign in (1,-1):
        shifted=x.clone()
        shifted[:,:7]=x[:,:7].roll(sign,dims=1)
        star=choice(shifted)
        true=shifted.topk(2).indices[:,1]
        roles=turn(q,V,sign*FREQ.repeat(2))
        first=turn(q,u,sign*FREQ)
        for name,trial in [("rank",roles),("input",first)]:
            pred=act(trial)
            count(f"map/{name}/recall",pred==star,c!=star)
            count(f"map/{name}/error",pred==star,(c!=star)&(star!=true))
        for name,frame in [("A",V[:,:6]),("B",V[:,6:])]:
            pred=act(turn(q,frame,sign*FREQ))
            count(f"map/{name}/H",pred==star,(c!=star)&(y==a))
            count(f"map/{name}/L",pred==star,(c!=star)&(y==s))
        split=turn(q,V,t.cat([sign*FREQ,-sign*FREQ]))
        ph,pl=(a+sign)%7,(s-sign)%7
        count("split/roles/distinct",(act(split,high)==ph)&(act(split,low)==pl),ph!=pl)
        dest=t.tensor([1,3,5,2,0,6,4])
        if sign<0:
            dest=dest.argsort()
        def move(start):
            val=x.clone()
            val[:,dest+start]=x[:,start:start+7]
            return choice(val),val.topk(2).indices[:,1]
        lag,yt=move(2)
        absolute,_=move(0)
        slots=(q9@V).reshape(-1,2,6)@F.T
        change=((slots[:,:,dest.argsort()]-slots)@F).flatten(1)
        pred=act(q9+change@V.T,x[:,9:])
        for name,answer in [("lag",lag),("abs",absolute)]:
            count("lag/9/rank/"+name,pred==answer,lag!=absolute)
            count("lag/9/rank/"+name+"Err",pred==answer,(lag!=absolute)&(lag!=yt))
    source=t.cat([donor,x[:,7:]],1)
    assert t.equal(source.topk(2).indices[:,1],y)
    star=choice(source)
    z=complex_code(q,V)
    z2=complex_code(enc(hidden(donor)),V)
    phase=t.where((z.abs()>1e-14)&(z2.abs()>1e-14),z2.angle(),z.angle())
    for name,angle in (("phase",phase),("reverse",2*z.angle()-phase)):
        pred=act(apply(q,V,t.polar(z.abs(),angle)))
        count("give/"+name+"/error",pred==star,(c!=star)&(star!=y))
    return out


def compare(dev):
    inputs=generate(8192,dev,False)
    other=generate(8192,dev,True)
    pooled={}
    maxerr=0
    if not dev:
        weights=np.load(ROOT/"ordinary.npz")
    for i in range(1 if dev else 80):
        if dev:
            with np.load(ROOT.parents[1]/"data"/"checkpoints.npz") as data:
                w=np.concatenate([data[f"s{i}.16777216.{n}"].ravel() for n in ("Wi","Wh","Wo")])
        else:
            w=weights[str(1860000+i)][2]
        with np.load(CACHE/(("dev" if dev else "fresh")+str(i)+".npz")) as data:
            truth=dict(zip(data["keys"],data["counts"][2,0],strict=True))
        exact=audit(w,inputs)
        for key,stat in exact.items():
            err=max(abs(truth[key]-stat))
            maxerr=max(err,maxerr)
            assert err<1e-7,(i,key,truth[key],stat)
        for key,stat in audit(w,other).items():
            pooled[key]=pooled.get(key,0)+stat
    print("Independent Torch RNN + Cholesky + complex phases, same panel",len(exact),"counts per model",i+1,
          "max abs residual",maxerr,"threads",len(os.listdir("/proc/self/task")))
    print("Independent Torch",1879740 if dev else 1876001,"calibration + test n=8192")
    for key,(num,den) in pooled.items():
        print("repeat",key,f"{num/den:.6f}",num,den)


if __name__=="__main__":
    compare("--dev" in sys.argv)
