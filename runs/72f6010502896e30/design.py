"""Unordered top-three placements and conditional Gaussian coordinates."""
import numpy as np
import refine
from scipy.special import ndtri,ndtr
import closure


def law(idx,u,high,p,r):
    m=len(idx);i=np.arange(m)
    f=refine.fourth(u[:,0])
    v=1-np.sqrt(1-u[:,2]**r)
    d=(1-v)*u[:,1]**p
    w=(u[:,1]**(p-1))*(u[:,2]**(r-1))
    size=np.column_stack([v,d,1-v-d])
    x=np.empty((m,10))
    free=np.ones(x.shape,bool);free[i[:,None],idx]=False
    slots=np.nonzero(free)[1].reshape(m,7)
    x[i[:,None],idx]=np.column_stack([f+(1-f)*(v+d),f+(1-f)*v,f])
    pos=(u[:,9]*7).astype(int)
    x[i,slots[i,pos]]=f
    x[i[:,None],slots[(np.arange(7)!=pos[:,None])].reshape(m,6)]=f[:,None]*u[:,3:9]
    return ndtri(x*ndtr(high)),size,w

def check(k,mode,seed=2400130):
    n=1<<k
    v,a=closure.native(k,seed,mode,audit=True)
    assert np.isfinite(v).all()
    assert np.all((a[:10]>0)&(a[:10]<1))
    p=a[10].astype(int)
    np.testing.assert_array_equal(np.sort(p),np.arange(len(v)))
    idx=refine.locations(n)
    np.testing.assert_array_equal(v[p,10:13],idx)
    pp,rr=((1.5,1.125),(1.375,1.125),(1.5,1.),(1.,1.))[mode//4]
    x,size,w=law(idx,a[:10].T,4.5,pp,rr)
    w*=np.where(idx[:,2]>5,1,2);w/=w.sum()
    f=refine.balance(idx,w,size,n)
    g=matrix(x,idx,size,f,4.5)
    np.testing.assert_allclose(v[p],g,rtol=1e-6,atol=2e-7)
    np.testing.assert_allclose((v[:,15:18]*v[:,18:21]).sum(),1.,atol=5e-7)
    return np.max(abs(v[p]-g))

def matrix(x,idx,size,f,high):
    from scipy.special import ndtr
    q=1/(ndtr(-x[np.arange(len(x)),idx[:,2]])-ndtr(-high))
    return np.column_stack([x,idx,np.full(len(x),high),q,f,size]).astype('f')
