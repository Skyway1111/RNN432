"""#2445 with x at 9 and the low x band widened down to -9."""
from ctypes import CDLL,c_void_p,c_int
from functools import lru_cache
import numpy as np
from scipy.special import ndtr,ndtri
from law import TMP
from predict import ptr


@lru_cache
def pair():
    lib=CDLL(str(TMP/'pair.so'))
    v=c_void_p
    lib.pair.argtypes=[v,c_int,v,v,c_int,c_int,c_int,v,v]
    lib.pair.restype=None
    return lib.pair


def quant(l,h,u):
    a=ndtr(l)[:,None]*(1-u)+ndtr(h)[:,None]*u
    b=ndtr(-l)[:,None]*(1-u)+ndtr(-h)[:,None]*u
    z=np.where(a<b,ndtri(a),-ndtri(b))
    z[:,0]=l
    z[:,-1]=h
    return z


def shadow(w,ctx):
    A,B,T,i,j,q=ctx.T
    n=len(ctx)
    c=np.ascontiguousarray(np.column_stack((i,j,np.full(n,9.),A,B,T)))
    lo,hi=np.full(n,-9.),np.full(n,9.)
    t=np.linspace(0,1,5)
    z=quant(lo,T,t)
    pos=T>0
    if pos.any():
        h=np.zeros(pos.sum())
        z[pos,:3]=quant(lo[pos],h,t[::2])
        z[pos,2:]=quant(h,T[pos],t[::2])
    knots=[z,quant(lo,B,t),quant(B,A,t),quant(A,hi,t)]
    v=np.linspace(0,1,9)
    for l,h,u in ((lo,B,1-(1-v)**2),(B,A,(1-np.cos(np.pi*v))/2),(A,hi,v*v)):
        a=quant(l,h,u);knots.extend([a[:,:5],a[:,4:]])
    arr=np.ascontiguousarray(np.stack(knots,axis=1))
    assert np.all(np.diff(arr,axis=2)>0)
    p=np.zeros((n,7,3));cost=np.zeros((n,4))
    pair()(ptr(w),n,ptr(c),ptr(arr),4,2,6,ptr(p),ptr(cost))
    loc=(q-(q>i)-(q>j)).astype(int)
    # All seven possible third locations computed and charged, one queried.
    ans=p[np.arange(n),loc]
    assert ans.min()>=-1e-9 and ans.max()<=1+1e-9
    d=np.zeros((n,10));d[:,0]=cost[:,:3].sum(1)+2048
    return np.broadcast_to(ans[:,None,:],(n,6,3)).copy(),d
