"""Pilot decomposition of conditional losses of development learners only."""
import numpy as np
from scipy.special import ndtr
from explore import TMP,area,dev,pairgrid,score

def features(tab):
    x=tab[:,:10]
    i,j,k=tab[:,10:13].astype(int).T
    rows=np.arange(len(x))
    a,b,u=[x[rows,t] for t in [i,j,k]]
    c,d,e=ndtr([a,b,u])
    w=np.zeros_like(x,bool)
    w[rows,i]=w[rows,j]=w[rows,k]=True
    l=np.argsort(np.where(w,-1e4,x))[:,::-1]
    lloc=l[:,0]
    return dict(i=i,j=j,k=k,ij=(10*i+j),ik=(10*i+k),jk=10*j+k,
      k9=k==9,order=i<j,lag=i-j,l=lloc,gap=a-b,
      a=a,b=b,u=u,ratio=b/np.maximum(.05,a),reld=(a-b)/np.maximum(np.abs(b),.05),
      d=(c-d)/(1-e),r=(c-d)/(1-d),z=(d-e)/(1-e),
      u4=b-u,cm=(c-d)/(1-e),sq=(b-u)/np.maximum(a,.05),
      npos=(x>0).sum(-1),energy=np.linalg.norm(x,axis=1),distr=(b-x[rows,l[:,1]])/np.maximum(np.abs(b),.05))

def labels(tab):
    i,j,k=tab[:,10:13].astype(int).T
    rows=np.arange(len(tab))
    a,b,u=[ndtr(tab[rows,t]) for t in [i,j,k]]
    h=ndtr(tab[:,17])
    return np.c_[j,k,i],np.c_[i,i,k],np.c_[np.minimum(b,h)-u,np.minimum(a,h)-np.minimum(b,h),np.maximum(h-a,0)]/(h-u)[:,None]

def acquire(n=64,r=6):
    w=dev(r)
    for name in ('latest','pair'):
        pieces=[]
        for j in range(n):
            seed=2420500+j
            if name=='latest':
                tab=area.block(range(8),seed,near=0,power=1,passes=0)
            else:
                tab=pairgrid(8,seed)[0]
            q,raw,t=area.solve(w,tab,128_000_000,4,True)
            assert (q[...,2]==len(tab)).all()
            pieces.append((tab,raw.reshape(-1,len(tab),4).transpose(1,0,2)))
        tab,y=[np.concatenate(z) for z in zip(*pieces)]
        np.savez(TMP/f'dev_{name}.npz',tab=tab,y=y)
        print(name,tab.shape,y.shape)

def summary(name):
    z=np.load(TMP/f'dev_{name}.npz')
    tab,y=z['tab'],z['y']
    x=features(tab)
    label,pair,size=labels(tab)
    assert np.abs(size.sum(-1)-1).max()<1e-6
    assert np.min(size)>-1e-7
    loss=size[:,None,:]-y[...,:3]
    error=loss.sum(-1)
    base=error.mean(0)
    v=error.var(0)
    rms=np.sqrt((error**2).mean(1))
    print(name,'avg cost',np.mean(y[...,3])+720,'sd',np.std(y[...,3]),'minmax',np.min(y[...,3]),np.max(y[...,3]))
    print('loss band means',loss.mean((0,1)),'std',loss.std((0,1)),'u',error.mean(),'V',v.mean(),'bern',np.mean(base*(1-base)))
    rows=error.reshape(len(error),6,2,-1)
    print('var across rows vs shared vs role',np.var(rows,0).mean(),np.var(rows.mean(1),0).mean(),
          np.var(error.mean(1)),np.var(rows.mean(-1),0).mean())
    print('quartiles',np.quantile(rms,[0,.01,.1,.25,.5,.75,.9,.99,1]))
    for tag,r in x.items():
        unique=np.unique(r)
        bins=r if len(unique)<=100 else np.digitize(r,np.quantile(r,np.arange(.1,1,.1)))
        groups=np.unique(bins)
        split=[error[bins==s] for s in groups]
        val=1-np.sum([len(h)*np.var(h,0).mean() for h in split])/(len(r)*v.mean())
        print(tag,round(val,3),'sd',np.round([np.sqrt(h.var(0).mean()) for h in split],2) if len(groups)<13 else [],
              'm',np.round([h.mean() for h in split],2) if len(groups)<13 else [])
    impulses=[(x['k'],(x['i']<x['j']).astype(int)),(x['u'],x['gap']),(x['b'],x['gap']),(x['b'],x['r']),
              (x['d'],x['u']),(x['z'],x['d']),(x['k'],x['r'])]
    for aa,bb in impulses:
        g=lambda a:np.digitize(a,np.quantile(a,np.arange(.2,1,.2)))
        a,b=g(aa),g(bb)
        split=[error[(a==i)&(b==j)] for i in range(5) for j in range(5)]
        print('split',np.round(np.quantile(aa,np.arange(.2,1,.2)),2),np.round(np.quantile(bb,np.arange(.2,1,.2)),2),
              'v',round(1-np.sum([len(h)*np.var(h,0).mean() for h in split if len(h)])/(len(a)*v.mean()),3),
              np.round([h.mean() if len(h) else np.nan for h in split],2).reshape(5,5))

if __name__=='__main__':
    import sys
    if 'acquire' in sys.argv: acquire(2 if 'quick' in sys.argv else 48)
    for name in ['latest','pair']: summary(name)
