"""Cluster by initialization. Preserve both futures, landmarks and all intervention pairs."""
import numpy as np
from functools import lru_cache
from base import BOOT,geometry,exact

NB=20000
CHECKS=[]

@lru_cache(maxsize=2)
def resamples(n):
    rng=np.random.default_rng(BOOT)
    weights=np.zeros((NB,n))
    for i in range(0,NB,500):
        ids=rng.integers(n,size=(500,n))+n*np.arange(500)[:,None]
        weights[i:i+500]=np.bincount(ids.ravel(),minlength=n*500).reshape(500,n)
    return weights

def number(x):
    return f'{x:.7g}'

def quantiles(label,x):
    x=np.asarray(x)
    if x.size:
        print(label,'n',x.size,'min p10 p25 p50 p75 p90 max',np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
    else:
        print(label,'n 0')

def bound(label,value,op,x):
    state='undefined' if not np.isfinite(value) else ('PASS' if (value>x if op=='>' else value<x) else 'MISS')
    print('registered',label,number(value),op,number(x),state)
    CHECKS.append((label,state))
    return state

def show(label,v,b,details=''):
    valid=np.isfinite(b)
    lo,hi=np.quantile(b[valid],[.025,.975]) if valid.any() else (np.nan,np.nan)
    print(label,number(v),f'[{number(lo)},{number(hi)}]',details,
          '' if valid.all() else 'undefined resamples '+str((~valid).sum()))
    return float(v)

def divide(a,b):
    with np.errstate(invalid='ignore',divide='ignore'):
        return np.asarray(a)/b

class Panel:
    def __init__(self,group):
        self.seeds,self.group=np.unique(np.asarray(group).ravel(),return_inverse=True)
        self.n=len(self.seeds)
        self.size=len(self.group)
    def total(self,values):
        v=np.broadcast_to(np.asarray(values).reshape(-1),self.size)
        return np.bincount(self.group,weights=v,minlength=self.n)
    def estimate(self,x,y=1,cond=True):
        c=np.asarray(cond).ravel()
        u=self.total(np.asarray(x).ravel()*c)
        v=self.total(np.asarray(y).ravel()*c)
        if not self.n:
            return np.nan,np.full(NB,np.nan)
        m=resamples(self.n)
        return float(divide(u.sum(),v.sum())),divide(m@u,m@v)
    def value(self,label,x,cond=True,den=1):
        c=np.broadcast_to(np.asarray(cond).ravel(),self.size)
        v,b=self.estimate(x,den,cond)
        return show(label,v,b,f'n={c.sum()}/{self.size} starts={len(np.unique(self.group[c]))}/{self.n}')
    def contrast(self,label,x,a,b):
        v,p=self.estimate(x,1,a)
        w,q=self.estimate(x,1,b)
        return show(label,v-w,p-q)
    def median(self,x,cond=True):
        c=np.broadcast_to(np.asarray(cond).ravel(),self.size)
        a=np.asarray(x).ravel()[c]
        if not len(a):
            return np.nan,np.full(NB,np.nan)
        order=np.argsort(a)
        y=a[order]
        ids=self.group[c][order]
        weights=resamples(self.n)
        out=np.empty(NB)
        for i in range(0,NB,250):
            cumulative=np.cumsum(weights[i:i+250,ids],axis=1)
            n=cumulative[:,-1,None]
            lo=(cumulative<np.ceil(n/2)).sum(1)
            hi=(cumulative<(np.floor(n/2)+1)).sum(1)
            out[i:i+250]=np.where(n.ravel()>0,(y[lo]+y[np.minimum(hi,len(y)-1)])/2,np.nan)
        return np.median(a),out
    def med(self,label,x,cond=True):
        return show(label,*self.median(x,cond))
    def meddiff(self,label,x,a,b):
        v,u=self.median(x,a)
        w,q=self.median(x,b)
        return show(label,v-w,u-q)

SCORE=('both','acc0','acc1','strictCorrect','ties','strictWrong','correct0','correct1','support','win0','win1')
CHANGE=('strictFlip','resolve','create','flip0','repair0','hurt0','flip1','repair1','hurt1')

def regions(w,p):
    weights=w.reshape(-1,8)
    poles=np.broadcast_to(np.asarray(p),w.shape[:-1]).reshape(-1)
    return [geometry.regions(x,int(q)) for x,q in zip(weights,poles)]

def scores(reg):
    a=np.array([geometry.mass(x) for x in reg])
    support=np.array([geometry.support(x) for x in reg])
    s=a[:,0,0]+a[:,1,2]
    return np.stack([support==3,s+a[:,0,1],s+a[:,1,1],s,a[:,:,1].sum(1),
                     a[:,0,2]+a[:,1,0],a[:,0,0],a[:,1,2],support,a[:,:,0].sum(1),a[:,:,2].sum(1)],1)

def decisions(w,p):
    from paths import support
    result=scores(regions(w,p)).reshape(*w.shape[:-1],len(SCORE))
    np.testing.assert_array_equal(result[...,0],support(w))
    return result

def compare(w,v,p):
    return np.array([geometry.changes(x,y) for x,y in zip(regions(w,p),regions(v,p))]).reshape(*w.shape[:-1],len(CHANGE))

def minority(label,panel,sc):
    m=np.minimum(sc[:,9],sc[:,10])
    both=sc[:,0]>0
    panel.value(label+' mean smaller strict region',m)
    if both.any():
        quantiles(label+' smaller strict region given both',m[both])
        panel.value(label+' mass <.001 given both',m<.001,both)

def edits_table(label,panel,w,v,p,extra=False):
    """Report the full transition between two arms and both fixed tie conventions."""
    a=decisions(w,p)
    b=decisions(v,p)
    change=compare(w,v,p)
    print(label,'mean scores before/after',a.mean(0),b.mean(0))
    print('transition',change.mean(0))
    if extra:
        minority('before',panel,a)
        minority('after',panel,b)
    names=[0,1,2,3,4,9,10] if extra else [0,1,2]
    for j in names:
        panel.value('delta '+SCORE[j],b[:,j]-a[:,j])
    panel.value('strict answer reversed',change[:,0])
    for j in (3,6):
        panel.value('fraction of changed answers involving tie rule '+str(int(j==6)),
                    change[:,j]-change[:,0],den=change[:,j])
    return change
