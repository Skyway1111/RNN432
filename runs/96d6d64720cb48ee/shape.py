"""Preserve centered functions of the lower inputs, then compress only final drives."""
from ctypes import CDLL,c_int,c_void_p
from functools import lru_cache
import sys,time
import numpy as np
from scipy.special import ndtr,ndtri
from law import D,TMP,rng,model,contexts
from predict import orderlaw,ptr,bands
from rival import quant


@lru_cache
def native():
    f=CDLL(str(TMP/'shape.so')).shaped
    v,i=c_void_p,c_int
    f.argtypes=[v,i,v,v,i,v,i,i,v,v];f.restype=None
    return f


def lower(ctx,m):
    u,p=orderlaw(m)
    h=ndtri(ndtr(ctx[:,2,None])*u)
    n=h.size
    t=h.ravel()
    a=np.full(n,-9.)
    v=np.linspace(0,1,5)
    z=quant(a,t,v)
    pos=t>0
    if pos.any():
        mid=np.zeros(pos.sum())
        z[pos,:3]=quant(a[pos],mid,v[::2]);z[pos,2:]=quant(mid,t[pos],v[::2])
    return np.c_[t,np.tile(p,len(ctx)),z].reshape(len(ctx),len(u),7)


def last(ctx):
    a,b,t=ctx[:,:3].T
    lo,hi=np.full(len(ctx),-9.),np.full(len(ctx),9.)
    v=np.linspace(0,1,9)
    q=[]
    for x,y,u in [(lo,b,1-(1-v)**2),(b,a,.5*(1-np.cos(np.pi*v))),(a,hi,v*v)]:
        s=quant(x,y,u)
        q.append([s[:,:5],s[:,4:]])
    return np.ascontiguousarray(np.array(q).transpose(2,0,1,3))


def shape(w,ctx,m=3,rank=0,signs=6):
    x=last(ctx);tab=lower(ctx,m)
    y=np.zeros((len(ctx),6,3))
    c=np.empty((len(ctx),4))
    native()(ptr(w),len(ctx),ptr(ctx),ptr(tab),m,ptr(x),rank,signs,ptr(y),ptr(c))
    assert y.min()>=-1.e-9 and y.max()<=1+1.e-9
    return y,c


def pilot():
    from score import load,law,risk,within
    d=load();pi=law(d)
    y=np.moveaxis((d['count'][:,:,:,1].astype(float)*pi[:,:,None]).sum(-1)/512,2,0)
    y=y[:,:,0,:48]
    for m,k,l in [(0,0,6),(0,2,6),(0,4,6),(0,6,6),(3,0,6),(3,2,6),(3,4,6),(3,6,6),
                  (3,-2,6),(3,-6,6),(3,0,1),(2,0,6),(1,0,6)]:
        t=time.process_time()
        vals=[];price=[]
        for i in range(6):
            w=d['w'][i,0,1];ctx=d['ctx'][i,0,:48]
            p,c=shape(w,ctx,m,k,l)
            if i==0:
                g=rng(5669099);idx=g.permutation(16);scale=np.exp(g.uniform(-1,1,16))
                wp=np.r_[w[:16][idx]*scale,(w[16:272].reshape(16,16)[idx][:,idx]*(scale[:,None]/scale)).ravel(),
                          (w[272:].reshape(10,16)[:,idx]/scale).ravel()]
                q,_=shape(wp,ctx[:8],m,k,l)
                np.testing.assert_allclose(q,p[:8],atol=1e-8,rtol=1e-8)
            vals.append((p*pi[i,0,:48]).sum(-1))
            price.append(c)
        a=np.array(vals)
        print(m,k,l,'MSE,centeredR2,price,ms',
              risk(a.mean(-1),y.mean(-1)).mean(),1-within(a,y).mean()/within(0,y).mean(),
              np.array(price)[:,:,0].mean(),(time.process_time()-t)*1000/(6*48),flush=True)


if __name__=='__main__':pilot()
