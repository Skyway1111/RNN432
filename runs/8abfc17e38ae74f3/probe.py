"""Per-edge signals on independent Gaussian examples. i receives, j sends."""
import numpy as np
from train import R, rng

def split(w):
    return w[:16], w[R].reshape(16,16), w[272:].reshape(10,16)

def forward(w,x):
    a,r,o=split(w)
    h=np.zeros((11,len(x),16))
    for t in range(10):
        h[t+1]=np.maximum(h[t]@r.T+x[:,t,None]*a,0)
    return h,h[-1]@o.T

def traces(w,x):
    h,z=forward(w,x)
    _,r,o=split(w)
    p=np.exp(z-z.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    p[np.arange(len(x)),x.argsort(1)[:,-2]]-=1
    d=np.empty_like(h[1:])
    zbar=p@o
    for t in reversed(range(10)):
        d[t]=zbar*(h[t+1]>0)
        if t: zbar=d[t]@r
    return h,d

def panel(w,x):
    a,r,o=split(w)
    n=len(x)
    h,d=traces(w,x)
    u=h[1:-1].reshape(-1,16)
    v=h[2:].reshape(-1,16)
    back=d[1:].reshape(-1,16)
    uon=(u>0).astype(float)
    von=(v>0).astype(float)
    med=np.array([np.median(c[c>0]) if np.any(c>0) else 0. for c in u.T])
    tiny=u*(u<med)
    count=von.T@uon
    signed=back.T@u/n
    l1=abs(back).T@u/n
    small=back.T@tiny/n
    lsmall=abs(back).T@tiny/n
    rms=np.sqrt(np.mean(u*u,axis=0))
    reach=np.linalg.norm(o-o.mean(0),axis=0)
    # Use a single example as the independent atom, retaining correlations across time.
    grad=d[1:].transpose(1,2,0)@h[1:-1].transpose(1,0,2)
    var=np.maximum(0.,np.einsum('nij,nij->ij',grad,grad)/n-signed**2)
    rmse=(signed**2+var/1024)**.5
    return dict(grad=signed,l1=l1,small=small,lsmall=lsmall,rmse=rmse,
                occ=count/(9*n),fire=(von.T@u)/n,open_j=uon.mean(0),open_i=von.mean(0),
                live=np.sqrt(von.T@(u*u)/(9*n)),rms=rms,reach=reach,
                power=abs(r)*reach[:,None]*rms,med=med)
