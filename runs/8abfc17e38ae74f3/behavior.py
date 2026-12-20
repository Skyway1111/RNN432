import numpy as np
from probe import forward,split

def labels(x):
    return x.argsort(1)[:,-2]

def facts(w,x,y=None):
    h,z=forward(w,x)
    y=labels(x) if y is None else y
    win=z.argmax(1)
    z-=z.max(1,keepdims=True)
    logp=z-np.log(np.exp(z).sum(1,keepdims=True))
    ce=-logp[np.arange(len(z)),y]
    return win,ce,logp

def changes(ref,new,y):
    a,c,l=ref
    b,d,m=new
    return np.asarray([np.mean(a==y),np.mean(b==y),np.mean(b!=a),np.mean(c),np.mean(d),
                       (np.exp(l)*(l-m)).sum(1).mean()])

def detector(w,x):
    a,r,o=split(w)
    h,z=forward(w,x)
    u=np.flatnonzero(a>0)
    if not len(u):
        return -1
    inc=np.diff(np.maximum.accumulate(np.maximum(x,0),axis=1),axis=1,prepend=0).T
    error=h[1:,:,u]/a[u]-inc[...,None]
    return int(u[np.mean(error**2,axis=(0,1)).argmin()])

def gauge(w,s):
    a,r,o=split(w)
    return np.concatenate([a*s,(r*s[:,None]/s).ravel(),(o/s).ravel()])

def transfer(w,x):
    h,z=forward(w,x)
    a,r,o=split(w)
    u=h[1:-1].reshape(-1,16)
    on=(h[2:]>0).reshape(-1,16).astype(float)
    rms=np.sqrt((u*u).mean(0))
    out=np.linalg.norm(o-o.mean(0),axis=0)
    all_=abs(r)*out[:,None]*rms
    live=abs(r)*out[:,None]*np.sqrt(on.T@(u*u)/len(u))
    return all_,live,z
