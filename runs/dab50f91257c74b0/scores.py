"""Independent, cluster-paired scoring of the frozen tables."""
from functools import cache
from types import SimpleNamespace

import numpy as np
from scipy.special import betaincinv

from common import CAPS,GROUPS,NS,ROOT,STREAM,read
from forecast import INDEX,METHOD

REPS=10_000
ARITH=("refined","rank","gap","plain")
CONTROLS=("stagger","lattice","denseq","sobol")


@cache
def boot(n):
    # Same resampled training starts for all paired arms, scales, caps and controls.
    return STREAM(2247000).multinomial(n,np.full(n,1/n),size=REPS).astype(float)/n


def ci(x):
    return np.percentile(x,[2.5,97.5],axis=0)


def report(point,values):
    lo,hi=ci(values)
    return f"{point:.4f} [{lo:.4f},{hi:.4f}]"


def mean(a):
    return report(np.mean(a),boot(len(a))@a)


def ratio(a,b):
    w=boot(len(a))
    return report(np.mean(a)/np.mean(b),(w@a)/(w@b))


def confidence(hits,n,alpha=.05):
    lo=betaincinv(hits,n-hits+1,alpha/2)
    hi=betaincinv(hits+1,n-hits,1-alpha/2)
    return np.where(hits>0,lo,0.),np.where(hits<n,hi,1.)


def synthetic(p,g):
    """Smoke-test only. No execution of the trained network on any reference stream."""
    m=NS[g]
    rng=STREAM([2255000,g])
    z=rng.uniform(.6,.95,m)
    if g==0:
        z[:3]=.92
    n=2**19
    hist=np.zeros((m,2,3,24),np.int64)
    hist[:,:,0]=rng.multinomial(n,np.full(24,1/24),size=(m,2))
    hist[:,:,1]=rng.binomial(hist[:,:,0],z[:,None,None])
    pilot=np.full((m,4),1900.)
    s=np.zeros((m,4,4,len(CAPS)),np.int64)
    s[:,:,0]=rng.binomial(CAPS//2880,z[:,None,None],size=(m,4,len(CAPS)))
    s[:,:,2]=CAPS//1900
    s[:,:,1]=rng.binomial(s[:,:,2],z[:,None,None])
    cond=rng.binomial(32,z[:,None,None],size=(m,2,1710))
    return dict(hist=hist,sample=s,conditional=cond,pilot=pilot,model=p["model"],active=1900*np.full((m,2),n))


class Panel:
    def __init__(self,g,dry=False,rerate=False,half=None):
        self.g=g
        d=read(ROOT/f"pred{g:02}.npz")
        o=synthetic(d,g) if dry else read(ROOT/f"obs{g:02}.npz")
        np.testing.assert_array_equal(d["model"],o["model"])
        self.d=SimpleNamespace(**d)
        self.o=SimpleNamespace(**o)
        self.m=m=NS[g]
        self.boot=boot(m)
        self.pred,self.cost,self.alt=d["table"].transpose(3,0,1,2)
        self.valid=np.isfinite(self.pred[0])
        assert np.all(np.isfinite(self.pred)==self.valid)
        assert not np.any(self.o.hist[...,24:])  # Unreachable repeated-slot code 999.
        hist=self.o.hist.sum(-1)
        n=hist[0,0,0]*2
        assert np.all(hist[:,:,0]==n//2)
        counts=hist[:,:,1]
        if rerate and not dry:
            extra=read(ROOT/"repeat.npz")
            counts=extra["hist"]
            n=int(extra["n"])
        self.halves=counts/(n//2)
        self.hits=counts.sum(1) if half is None else counts[:,half]
        self.n=n if half is None else n//2
        self.r=r=self.hits/self.n
        self.v=v=r*(1-r)*self.n/(self.n-1)
        self.se=np.sqrt(v/self.n)
        self.err=self.pred-r[:,None,None]
        self.loss=self.err**2-v[:,None,None]/self.n
        self.cross=(self.pred-self.halves[:,0,None,None])*(self.pred-self.halves[:,1,None,None])
        self.units=units=self.o.pilot[:,0]
        self.dense=v[:,None]/(CAPS//2880)
        self.collapsed=v[:,None]/((CAPS-272)//2368)
        self.sparse=v[:,None]/((CAPS-272)//units[:,None])
        self.paid=v[:,None,None]/(self.cost//2880)
        self.active=v[:,None,None]/((self.cost-272)//units[:,None,None])
        self.other=v[:,None,None]/np.floor((self.alt-272)/units[:,None,None])
        self.other[:,:,0:4]=v[:,None,None]/(self.alt[:,:,0:4]//2880)
        sample=self.o.sample
        self.idraw=sample[:,:,0]/(CAPS//2880)
        self.sdraw=sample[:,:,1]/sample[:,:,2]
        self.id_loss=np.mean((self.idraw-r[:,None,None])**2,axis=1)-v[:,None]/self.n
        self.sp_loss=np.mean((self.sdraw-r[:,None,None])**2,axis=1)-v[:,None]/self.n
        if not dry:
            assert (sample[:,:,3]<=CAPS).all()
            assert (sample[:,:,3]+2368>CAPS).all()
        self.cl,self.ch=confidence(self.hits,self.n)

    def kept(self,b,name):
        return self.pred[:,b,INDEX[name]]

    def errors(self,b,name):
        return self.loss[:,b,INDEX[name]]

    def denom(self,b,name,metric):
        q=getattr(self,metric)
        return q[:,b] if q.ndim==2 else q[:,b,INDEX[name]]

    def risk(self,b,name,metric="dense",mask=None):
        a=self.errors(b,name)
        d=self.denom(b,name,metric)
        return ratio(a,d) if mask is None else ratio(a[mask],d[mask])

    def wins(self,b,name,bounds=None):
        lo,hi=(self.cl,self.ch) if bounds is None else bounds
        f=self.kept(b,name)
        k=CAPS[b]//2880
        at=lambda p:(f-p)**2*k-p*(1-p)
        z0,z1=at(lo),at(hi)
        win=(z0<0)&(z1<0)
        lose=(z0>0)&(z1>0)&((f<lo)|(f>hi))
        return win,lose


def simultaneous(a,rep):
    """Simultaneous standardized band across selected risk ratios."""
    assert np.all(a>0)
    sd=np.std(rep,axis=0,ddof=1)
    z=np.max(np.abs(rep-a)/sd,axis=1)
    return a+np.percentile(z,95)*sd


def summarize(panel):
    p=panel
    w=p.boot
    b,j=np.where(p.valid)
    e=p.loss[:,b,j]
    y=e.mean(0)
    sample=w@e
    costs=p.cost[:,b,j]
    cols=dict(budget=CAPS[b],method=np.array(METHOD)[j],N=np.full(len(b),p.m),
              pmean=np.full(len(b),p.r.mean()),bias=p.err[:,b,j].mean(0),
              rmse=np.sqrt(np.maximum(0,y)),mse=y,charge=costs.mean(0),
              over=(costs>CAPS[b]).sum(0),alt=np.mean(p.alt[:,b,j],0))
    for met in ("dense","sparse","collapsed","paid","active","other","id_loss","sp_loss"):
        q=getattr(p,met)
        a=q[:,b] if q.ndim==2 else q[:,b,j]
        cols[met]=y/a.mean(0)
        if met in ("dense","sparse","paid","active"):
            rep=sample/(w@a)
            cols[met+"_lo"],cols[met+"_hi"]=ci(rep)
    cols["raw"]=np.mean(p.err[:,b,j]**2,0)/p.dense[:,b].mean(0)
    cols["cross"]=p.cross[:,b,j].mean(0)/p.dense[:,b].mean(0)
    cols["individual_wins"]=(e<p.dense[:,b]).sum(0)
    for i in range(len(b)):
        yield {k:v[i] for k,v in cols.items()}


def paired_diff(p,q,b,name):
    """Independent reference streams, matched starts, same noise direction."""
    m=min(p.m,q.m)
    f=p.kept(b,name)[:m]-q.kept(b,name)[:m]
    d=p.r[:m]-q.r[:m]
    u=p.se[:m]**2+q.se[:m]**2
    err=(f-d)**2-u
    base=p.dense[:m,b]+q.dense[:m,b]
    clear=abs(d)>3*np.sqrt(u)
    return d,f,clear,err,base
