"""Pointwise paired intervals. The sampling unit is always one initialization."""
from functools import lru_cache
import numpy as np

BOOT=20000


@lru_cache(maxsize=2)
def draws(n):
    rng=np.random.default_rng(2136999)
    raw=np.empty((BOOT,n))
    for i in range(0,BOOT,100):
        ids=rng.integers(n,size=(100,n))+n*np.arange(100)[:,None]
        raw[i:i+100]=np.bincount(ids.ravel(),minlength=100*n).reshape(100,n)/n
    return raw


def fmt(x):
    return ' %.6f [%.6f,%.6f]'%tuple(x)


def means(**values):
    x=np.column_stack(list(values.values())).astype(float)
    if not len(x):
        print('empty',list(values))
        return
    assert x.shape[1]==len(values) and np.isfinite(x).all()
    bs=draws(len(x))@x
    qs=np.vstack([x.mean(0),np.quantile(bs,[.025,.975],axis=0)])
    for name,col in zip(values,qs.T):
        print(f'{name:<33}'+fmt(col))
    return qs


def ratio(name,x,d):
    assert x.ndim==d.ndim==1
    if d.sum()==0:
        print(name,'undefined (zero denominator)')
        return
    a,b=(draws(len(x))@np.column_stack([x,d])).T
    use=b>0.
    print(f'{name:<33}'+fmt(np.r_[x.sum()/d.sum(),np.quantile(a[use]/b[use],[.025,.975])]),
          *(['nonzero resamples',use.sum()] if not use.all() else []))


def prediction(y,p):
    err=(y-p)**2
    base=y*y
    a=lambda x: x.reshape(len(y),-1).mean(1)
    means(MSE=a(err),MSE_zero=a(base),gain=a(base-err))
    ratio('relative gain vs zero',a(base-err),a(base))


def showrow(name,values):
    print(f'{name:<28}',*(str(v) if isinstance(v,(int,np.integer)) else f'{v:.6f}' for v in values))
