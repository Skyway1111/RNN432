"""Exploratory localization. Expose the second slot. Intervene on predicted laws."""
from ctypes import CDLL,c_void_p,c_int
from functools import lru_cache
import sys,time
import numpy as np
from scipy.special import ndtr,ndtri,roots_jacobi
from law import TMP,contexts,model,rng
from panel import C,J,path,sha
from predict import bands,orderlaw,tables,ptr,forecast,METHODS
from reference import free,sweep

Q=16     # contexts/direction for two-slot profile
M=8      # contexts/direction for moment replacement
R=192    # physical rows per component per half
LOWS=np.array([0.,.20,.60,.90,1.])


@lru_cache
def lib():
    a=CDLL(str(TMP/'detail.so'))
    v=c_void_p;i=c_int
    a.profile.argtypes=[v,i,v,i,v,v,v,v,v,v]
    a.profile.restype=None
    a.decode.argtypes=[v,i,v,v,v]
    a.decode.restype=None
    return a


def joint(ctx,k=2):
    # Two independent order ratios. Conditional on the maximum, the second is max of 5.
    u,p=orderlaw(3)
    v,r=roots_jacobi(k,0,4)
    v=(v+1)/2;r/=r.sum()
    peak=ndtri(ndtr(ctx[:,2:3])*u)
    x=np.repeat(ctx,k,axis=0)
    x[:,2]=ndtri((ndtr(ctx[:,2:3])*v).ravel())
    t=tables(x,3).reshape(len(ctx),k,3,26)
    t[:,:,:,0]*=r[None,:,None]
    return t.reshape(len(ctx),k*3,26),np.tile(peak,(1,k))


def prof(w,ctx,method,second=False):
    n=len(ctx)
    o=np.array(METHODS[method][:-1],np.int32)
    tab,peak=joint(ctx) if second else (tables(ctx,3),None)
    m=tab.shape[1]
    est=np.zeros((n,6,5,3) if second else (n,6,3))
    z=None if second else np.zeros((n,6,m,2,8,273))
    c=np.empty((n,10))
    lib().profile(ptr(w),n,ptr(ctx),m,ptr(tab),ptr(peak) if second else None,
                  ptr(o),ptr(est),ptr(z) if z is not None else None,ptr(c))
    c[:,0]+=10+m*(181+9*(180+14)+8*14+45)+(3*181 if second else 0)
    assert est.min()>=-1e-9 and est.max()<1+1e-9
    if z is not None:np.testing.assert_allclose(z[...,0].sum((2,3,4)),1,atol=1e-12)
    return est,z,c[:,:6].sum(1)


def cells(ctx,z):
    # Placement and interval endpoints for each component carried to the final step.
    idx,q,node,sign,last=np.where(z[...,0]>0)
    h=z[idx,q,node,sign,last]
    v=h[:,1:].reshape(-1,17,16).copy()
    a,b=np.triu_indices(16,1)
    v[:,a+1,b]=v[:,b+1,a]
    loc=free(ctx)[idx,q]
    cap=tables(ctx,3)[idx,node,1]
    ceiling=ndtr(cap)
    limits=np.sort(np.c_[ceiling[:,None]*LOWS,np.minimum(.5,ceiling)],axis=1)
    split=(free(ctx)[idx,0]==0)&(loc!=0)&(cap>0)
    begin=np.where(split&(sign==1),.5,0.)
    end=np.where(split&(sign==0),.5,ceiling)
    lo=np.zeros((len(idx),9));hi=np.broadcast_to(ceiling[:,None],lo.shape).copy()
    lo[:,0]=begin;hi[:,0]=end
    # Positive-width bins are left-contiguous when the sign cut is the upper endpoint.
    lo[:,-1]=limits[np.arange(len(idx)),last]
    hi[:,-1]=limits[np.arange(len(idx)),last+1]
    assert np.all(hi[:,-1]>lo[:,-1])
    return idx,q,h[:,0],np.ascontiguousarray(v),loc,cap,lo,hi


def decode(w,ctx,z):
    p=np.empty((len(ctx),3))
    lib().decode(ptr(w),len(ctx),ptr(ctx),ptr(z),ptr(p))
    return np.einsum('ni,ni->n',p,bands(ctx))


def actual(w,x):
    a=w[:16];r=w[16:272].reshape(16,16)
    xx=np.ascontiguousarray(x.reshape(-1,9).T)
    h=np.maximum(xx[0,:,None]*a,0)
    for t in xx[1:]:h=np.maximum(h@r.T+t[:,None]*a,0)
    return (h@r.T).reshape(len(x),x.shape[1],16)


def replace(w,ctx,key,n=R):
    # Two independent empirical moments, used ONLY in this diagnostic.
    y,z,_=prof(w,ctx,'six')
    idx,q,mass,v,loc,cap,lo,hi=cells(ctx,z)
    u=ctx[idx]
    def pool(p):
        return np.bincount(6*idx+q,weights=mass*p,minlength=6*len(ctx)).reshape(-1,6)
    pred=pool(decode(w,u,v))
    np.testing.assert_allclose(pred,np.einsum('nqi,ni->nq',y,bands(ctx)),atol=2e-12,rtol=0)
    vals=[]
    for h in range(2):
        g=rng([*key,h])
        x=ndtri(g.random((len(idx),n,9))*(hi-lo)[:,None]+lo[:,None])
        i=np.arange(len(idx))
        x[i,:,loc]=cap[:,None]
        x[i[:,None],:,u[:,3:].astype(int)]=u[:,:3,None]
        zt=actual(w,x)
        mu=zt.mean(1,keepdims=True)
        cent=zt-mu
        cov=cent.transpose(0,2,1)@cent/(n-1)
        oracle=np.concatenate((mu,cov),axis=1)
        muonly=np.concatenate((mu,v[:,1:]),axis=1)
        covonly=np.concatenate((v[:,:1],cov),axis=1)
        val=[pred,pool(sweep(w,u,x).mean(1))]
        for arr in [oracle,muonly,covonly]:
            val.append(pool(decode(w,u,arr)))
        # A fixed contraction and zero, no oracle data in these rows.
        for f in [.5,0.]:
            arr=v.copy();arr[:,1:]*=f
            val.append(pool(decode(w,u,arr)))
        vals.append(val)
    return np.array(vals)


def double(w,ctx):
    d={}
    for name in ['two','six']:
        p,_,c=prof(w,ctx,name,True)
        d[name]=p;d[name+'cost']=c
    return d


def test():
    for b in [0,2,5]:
        w=model(b,7,5660000)[1]
        ctx=contexts([5660088,b],8)
        t=time.process_time()
        for name in ['six','two']:
            d,_,_=prof(w,ctx,name)
            a=forecast(w,ctx,name)[0]
            print('fresh recurrence',b,name,abs(a-d).max())
            np.testing.assert_allclose(a,d,atol=1e-10,rtol=1e-10)
        x=double(w,ctx)
        print('second shape,time',x['six'].shape,time.process_time()-t)
        t=time.process_time()
        y=replace(w,ctx,[5660089,b])
        print('moment shape,time',y.shape,time.process_time()-t)


def predict():
    for b in range(6):
        for j in range(J):
            t=time.process_time()
            ctx=contexts([5662000+b,j],C)
            w=model(b,j)[1]
            z=double(w,ctx[:Q])
            np.savez(TMP/f'd{b}_{j}.npz',**z)
            print('second',b,j,sha(z),time.process_time()-t,flush=True)


def moments():
    for b in range(6):
        for j in range(J):
            ctx=contexts([5662000+b,j],C)
            w=model(b,j)[1]
            z=replace(w,ctx[:M],[5666000+b,j])
            np.save(TMP/f'm{b}_{j}.npy',z)
            print('moments',b,j,sha({'z':z}),flush=True)


if __name__=='__main__':globals()[sys.argv[1]]()
