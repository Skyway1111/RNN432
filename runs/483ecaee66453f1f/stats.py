"""Pointwise paired 95% intervals. All observations in a start travel together."""
from functools import lru_cache

import numpy as np


@lru_cache(3)
def weights(n):
    gen=np.random.default_rng(2056999)
    return gen.multinomial(n,np.full(n,1/n),size=20000).astype(float)


def flatten(x):
    a=np.asarray(x,dtype=float)
    return a.reshape(len(a),-1).mean(1)


def estimate(x,den=None):
    a=flatten(x)
    b=np.ones_like(a) if den is None else flatten(den)
    if not b.sum():
        return np.full(3,np.nan)
    wt=weights(len(a))
    norm=len(a) if den is None else wt@b
    num=wt@a
    if den is not None:
        valid=norm!=0
        if not valid.all():
            print('Undefined zero-denominator bootstrap draws',len(num)-valid.sum())
            num,norm=num[valid],norm[valid]
    return np.r_[a.sum()/b.sum(),np.percentile(num/norm,[2.5,97.5])]


def row(name,x,criterion='',den=None):
    v=estimate(x,den)
    flags=[]
    for expr in criterion.split():
        which,next_expr=(1,expr[2:]) if expr.startswith('lo') else (0,expr)
        if next_expr.startswith('abs'):
            value=abs(v[which])
            next_expr=next_expr[3:]
        else:
            value=v[which]
        threshold=float(next_expr[1:])
        flags.append(value>threshold if next_expr[0]=='>' else value<threshold)
    suffix=''
    if criterion:
        status='PASS' if all(flags) else 'MISS' if np.isfinite(v).all() else 'UNDEFINED'
        suffix=f'  {criterion} {status}'
    print(f'{name:52s} {v[0]:11.5f} [{v[1]:10.5f},{v[2]:10.5f}]{suffix}')
    return v[0]


def cond(name,x,mask,criterion=''):
    return row(name,np.asarray(x)*mask,criterion,mask)


def quantile(name,x):
    q=np.asarray(x)
    if q.size:
        print(name,'n',q.size,'mean',round(q.mean(),7),'q0,05,25,50,75,95,100',
              np.quantile(q,[0,.05,.25,.5,.75,.95,1]))
    else:
        print(name,'empty')


def decision(w,p):
    from geometry import regions,summary
    shape=w.shape[:-1]
    a=w.reshape(len(p),-1,8)
    rows=[[summary(regions(v,int(sign))) for v in path] for path,sign in zip(a,p)]
    return np.array(rows).reshape(*shape,9)


def changed(x,y,p):
    from geometry import regions,changes
    a=x.reshape(len(p),-1,8)
    b=y.reshape(len(p),-1,8)
    rows=[[changes(regions(v,int(sign)),regions(u,int(sign))) for v,u in zip(i,j)]
          for i,j,sign in zip(a,b,p)]
    m=np.array(rows).reshape(*x.shape[:-1],9)
    print('strict flip, tie resolved, created, first-rule disagree/fix/harm, last-rule same')
    print(m.reshape(-1,9).mean(0))
    return m


def decisions(names,values):
    print('arms, Y, acc0, acc1, strictOK, tie, strictErr, correct0/1, support counts 0,1,2,3')
    for name,r in zip(names,np.moveaxis(values,-2,0)):
        v=r.reshape(-1,9)
        print(f'{name:15s}',v[:,:-1].mean(0),np.bincount(v[:,-1].astype(int),minlength=4))


def bank(features,y):
    # Competitors receive training labels on four of five start folds, never the test fold.
    out=np.zeros((4,len(y),y.shape[-1]))
    for fold in range(5):
        train=np.arange(len(y))%5!=fold
        test=~train
        if not train.any() or not test.any():
            continue
        x=features.copy()
        x-=x[train].mean(0)
        x/=np.maximum(x[train].std(0),1e-12)
        x=np.clip(x,-4,4)
        for i,z in enumerate((x[:,:2],x,np.c_[x,x*x])):
            z=np.c_[np.ones(len(z)),z]
            penalty=.05*train.sum()*np.eye(z.shape[1])
            penalty[0,0]=0
            coef=np.linalg.solve(z[train].T@z[train]+penalty,z[train].T@y[train])
            out[i,test]=z[test]@coef
        distance=np.square(x[train,:5][None]-x[test,:5][:,None]).sum(2)
        idx=np.argsort(distance,axis=1)[:,:12]
        out[3,test]=y[train][idx].mean(1)
    return out


def best_stump(x,y):
    best=(np.inf,None,'')
    for k,v in x.items():
        ix=v.argsort()
        if len(v)<=1 or v.min()==v.max():
            continue
        u=y[ix].mean(1)
        left=np.cumsum(u)[:-1]
        size=np.arange(1,len(u))
        right=u.sum()-left
        quality=left**2/size+right**2/(len(u)-size)
        quality[np.diff(v[ix])==0]=-np.inf
        i=quality.argmax()
        pred=np.where(v<=v[ix[i]],left[i]/size[i],right[i]/(len(u)-size[i]))
        mse=np.square(pred[:,None]-y).mean()
        if mse<best[0]:
            best=(mse,pred,f'{k}<={v[ix[i]]:.6g}')
    return best
