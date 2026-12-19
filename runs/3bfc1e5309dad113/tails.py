"""Independent last-token integration for strict decisions, including both prefix orders."""
from functools import cache
from time import process_time
import sys
import numpy as np
from scipy.special import ndtr,ndtri
from az.field import unpack
from az.zoo import checkpoint
from force import inputs,integrate
from measure import run
from spec import FIRST,load,save

PICKS=(('out',7,4),('out',0,4),('out',8,4),('out',9,4),
       ('hout',0,4),('hout',1,4),('hout',2,4),('hout',3,4),
       ('swap',0,4),('swap',1,4),('out',7,8),('out',0,8))
NAMES=('N','T','bottom','top','bottomH','topH','bottomNow','topNow','A','C','Nend','Tend')


def mass(lo,hi):
    return np.maximum(0,ndtr(-lo)-ndtr(-hi))


def win(wi,r,o,start,target):
    """Gaussian mass above start. Column 0 averages strict wins, 1 requires both."""
    n=len(start)
    roots=np.full_like(r,np.inf)
    np.divide(-r,wi,out=roots,where=wi!=0)
    roots[roots<=start[:,None,None]]=np.inf
    cuts=np.c_[start,np.sort(roots.reshape(n,-1),axis=1),np.full(n,np.inf)]
    result=np.zeros((n,2))
    for k in range(cuts.shape[1]-1):
        l,u=cuts[:,k],cuts[:,k+1]
        if not np.any(np.isfinite(l)):
            break
        idx=np.flatnonzero(l<u)
        if len(idx)==0:
            continue
        low,high=l[idx,None],u[idx,None]
        point=np.where(np.isfinite(high),(low+high)/2,low+1)
        c=r[idx]
        gate=c+point[:,:,None]*wi>0
        # Leading dimension is prefix; next is which orientation.
        q=(gate*c)@o.T
        s=(gate*wi)@o.T
        y=target[idx,:,None]
        a=np.take_along_axis(q,y,axis=2)-q
        b=np.take_along_axis(s,y,axis=2)-s
        np.put_along_axis(a,y,1.,axis=2)
        t=np.divide(-a,b,out=np.zeros_like(a),where=b!=0)
        lo=np.maximum(low,np.max(np.where(b>0,t,-np.inf),axis=2))
        hi=np.minimum(high,np.min(np.where(b<0,t,np.inf),axis=2))
        hi[((b==0)&(a<=0)).any(axis=2)]=-np.inf
        result[idx,0]+=mass(lo,hi).mean(1)
        result[idx,1]+=mass(lo.max(1),hi.min(1))
    return result


def data(x):
    idx,a,b,m,s=inputs(x)
    z=x.copy()
    z[idx,a],z[idx,b]=z[idx,b],z[idx,a]
    return np.stack([x,z],axis=1),np.stack([a,b],axis=1),m[:,0],s[:,0]


@cache
def panel(seed,n):
    return data(np.random.default_rng(seed).normal(size=(n,9)))


def integrate_row(w,sample):
    x,y,m,s=sample
    r=run(w,x)@w.Wh.T
    h,l=ndtr(-m),ndtr(s)
    a=win(w.Wi,r,w.Wo,m,y)
    b=win(-w.Wi,r,w.Wo,-s,y[:,::-1])
    g,t=integrate(w.Wi,r,m[:,None,None],s[:,None,None])
    d=np.sum((g*r+t*w.Wi)*(w.Wo[y]-w.Wo[y[:,::-1]]),axis=2).mean()
    weight=np.minimum(h,l)
    joint=(a[:,1]/h)*(b[:,1]/l)
    return np.array([d,weight@joint/weight.sum(),a[:,0].sum()/h.sum(),b[:,0].sum()/l.sum()])


def check():
    x,y,m,s=panel(972841,32)
    w=checkpoint(2,2**24)
    r=run(w,x)@w.Wh.T
    n=8192
    u=(np.arange(n)+.5)/n
    for label,a,wi,start in [('H',y,w.Wi,m),('L',y[:,::-1],-w.Wi,-s)]:
        exact=win(wi,r,w.Wo,start,a)/ndtr(-start[:,None])
        grid=[]
        for z,k,b in zip(r,a,start):
            values=-ndtri(u*ndtr(-b))
            scores=np.maximum(0,z[:,None,:]+wi*values[None,:,None])@w.Wo.T
            hits=(scores>=np.take_along_axis(scores,k[:,None,None],axis=2)).sum(-1)==1
            grid.append([hits.mean(),hits.all(0).mean()])
        err=np.max(np.abs(exact-grid))
        print(label,'exact affine interval vs 8192 quantile midpoints, max conditional error',err)
        assert err<33/n
    assert not win(w.Wi,r,np.zeros_like(w.Wo),m,y).any()
    start=process_time()
    for i in range(3):
        integrate_row(w,panel(972842+i,4096))
    print('All-zero tie check, 3×4096 analytic pairs cost',process_time()-start)


def scores(seed,n,check=False):
    weights={key:load(key,seed)['w'] for key in ('out','hout','swap')}
    out=np.empty((2,len(PICKS),4))
    for k in range(2):
        q=panel((972850 if seed<FIRST else 973150)+k,n)
        for j,(key,a,t) in enumerate(PICKS):
            out[k,j]=integrate_row(unpack(weights[key][a,t].astype(float),16,10),q)
    assert np.isfinite(out).all() and (out[:,:,1:]>=0).all() and (out[:,:,1:]<=1).all()
    return save('tail',seed,check,scores=out)


if __name__=='__main__':
    if sys.argv[1]=='check':
        check()
    else:
        first,count,n,*args=sys.argv[1:]
        for seed in range(int(first),int(first)+int(count)):
            t=process_time()
            print(seed,scores(seed,int(n),'--check' in args),round(process_time()-t,4),flush=True)
