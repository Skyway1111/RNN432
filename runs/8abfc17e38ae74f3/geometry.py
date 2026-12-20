"""Hidden-unit gauges and the exact first state change under monotone recurrent edits."""
import numpy as np
from probe import split,forward
from behavior import gauge,transfer

def minimax(r,negative=False):
    # Largest mean log weight of a directed cycle is the unavoidable log-infinity norm.
    A=np.where((r<0) if negative else (r!=0),np.log(np.abs(r).clip(1.e-300)),-np.inf)
    path=A
    mean=-np.inf
    for k in range(1,len(r)+1):
        mean=max(mean,float(np.diag(path).max())/k)
        path=np.max(A[:,:,None]+path[None,:,:],axis=1)
    if not np.isfinite(mean):
        raise ValueError('no constrained cycle')
    # No strictly positive cycle remains. Longest paths give a feasible gauge.
    p=np.zeros(len(r))
    for _ in range(len(r)-1):
        p=np.maximum(p,np.max(A+p[None,:],axis=1)-mean)
    s=np.exp(p.mean()-p)
    g=r*s[:,None]/s
    actual=np.max(-g if negative else abs(g))
    np.testing.assert_allclose(actual,np.exp(mean),rtol=2.e-12,atol=2.e-12)
    return s,actual

def observe(w,x):
    a,r,o=split(w)
    s,mag=minimax(r)
    negs,nmag=minimax(r,True)
    uv=transfer(w,x)
    g=gauge(w,s)
    ga,gr,go=split(g)
    ref=transfer(g,x)
    err=max(float(np.abs(a-b).max()) for a,b in zip(uv,ref))
    assert err<1.e-7 and np.array_equal(uv[2].argmax(1),ref[2].argmax(1))
    return np.array([np.max(-r),np.max(abs(r)),nmag,mag,(r*r).sum(),(gr*gr).sum(),
                     (r[r<-3]**2).sum(),(gr[r<-3]**2).sum(),s.max()/s.min(),err])

def exposed(w,edited,x):
    # Up to the first divergence, compare each new drive on the old states.
    a,r,o=split(w)
    _,q,_=split(edited)
    ix=np.flatnonzero((q!=r).any(1))
    if not len(ix):
        return np.zeros(len(x),bool)
    delta=q[ix]-r[ix]
    assert (delta>=0).all() or (delta<=0).all()
    h,_=forward(w,x)
    before=h[1:-1]@r[ix].T+x[:,1:].T[:,:,None]*a[ix]
    d=h[1:-1]@delta.T
    support=(d!=0) & ((before>0)|(before+d>0))
    return np.any(support,axis=(0,2))

if __name__=='__main__':
    from train import load,rng,R
    for i in [500,502,509,512]:
        w=load(i)[-1,0].astype(float)
        x=rng(5677002,i).standard_normal((2048,10))
        print('development',i,'raw, negative, minimax, energy and gauge error',observe(w,x))
        for k in [-3.,0.]:
            edit=w.copy()
            edit[R][w[R]<-3]=k
            valid=exposed(w,edit,x)
            h,_=forward(w,x)
            he,_=forward(edit,x)
            assert np.array_equal(valid,np.max(abs(he-h),axis=(0,2))>1.e-11)
            print('cap',k,'exposed',valid.sum())
