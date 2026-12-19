"""Sealed panels and arm scores. Reuse prefix computations across H and L."""
from functools import cache
import sys
from time import process_time

import numpy as np
from scipy.special import logsumexp
from az.field import unpack
from experiments.reversal import cases
from spec import FIRST,PATHS,STEPS,load,save

QUARTET=('D','R10','H','L','Pair','old2H','I','Hgap','Lgap','power','normD')
NATURAL=('acc','CE','middle','one','three','rms','R9','H9','L9','D9')
FIELDS=QUARTET+NATURAL


@cache
def panels(dev,rep,n=4096):
    seed=(972820 if dev else 973120)+rep
    q=cases(9,1,seed,n)
    x=np.random.default_rng(seed+2).normal(size=(n*2,10))
    q9=cases(9,1,seed+5,n)
    y=np.concatenate((q9.prefix[:,None].repeat(2,axis=1),q9.suffix[None].repeat(2,axis=0)),axis=-1)
    y[...,[8,9]]=y[...,[9,8]]
    t9=np.where(q9.target==8,9,q9.target)
    return q,x,x.argsort(1),y,q9.mass,t9


def run(w,x):
    h=np.maximum(w.Wi*x[...,0,None],0)
    for i in range(1,x.shape[-1]):
        h=np.maximum(h@w.Wh.T+x[...,i,None]*w.Wi,0)
    return h


def quartet(z,mass,target):
    high,low=mass
    weight=np.minimum(high,low)
    q=high*low/(high+low)
    val=np.take_along_axis(z,target[...,None],axis=3)
    margin=(val-np.take_along_axis(z,target[::-1,...,None],axis=3))[...,0]
    ok=(z>=val).sum(-1)==1
    joint=ok.all((0,1))
    pair=(margin>0).all((0,1))
    assert (~joint|pair).all()
    def weighted(x,y):
        return np.dot(x,y)/np.sum(x)
    d=np.dot(q,margin.sum((0,1)))/(2*len(q))
    rel=margin.mean(0)
    old2H=(z[:,0].argmax(-1)==target[:,1]).mean(0)
    power=np.sqrt(np.mean(np.var(z,axis=-1)))
    return (d,weighted(joint,weight),weighted(ok[:,0].mean(0),high),weighted(ok[:,1].mean(0),low),
            weighted(pair,weight),weighted(old2H,high),weighted(rel.sum(0),weight),
            weighted(rel[0],high),weighted(rel[1],low),power,d/power)


def one(row,panel,extra):
    w=unpack(row.astype(float),16,10)
    q,x,order,x9,mass9,t9=panel
    h=run(w,q.prefix)
    final=np.maximum((h@w.Wh.T)[:,None]+w.Wi*q.suffix[None],0)
    r=quartet(final@w.Wo.T,q.mass,q.target)
    if not extra:
        return r+(np.nan,)*len(NATURAL)
    z=run(w,x)@w.Wo.T
    a,b,c=order[:,-1],order[:,-2],order[:,-3]
    choice=z.argmax(1)
    ce=(logsumexp(z,axis=1)-z[np.arange(len(z)),b]).mean()
    d9,r9,h9,l9,*_=quartet(run(w,x9)@w.Wo.T,mass9,t9)
    return r+((choice==b).mean(),ce,(choice[b==9]==9).mean(),(choice==a).mean(),
              (choice==c).mean(),np.sqrt(np.var(z,axis=1).mean()),r9,h9,l9,d9)


def score(w,fork,dev=False):
    base=np.zeros((2,len(FIELDS)))
    scores=np.full((*w.shape[:2],2,len(FIELDS)),np.nan)
    for rep in range(2):
        panel=panels(dev,rep)
        base[rep]=one(fork,panel,True)
        for i,j in np.ndindex(*w.shape[:2]):
            step=STEPS[j]
            if i>=len(PATHS) and step>256:
                continue
            extra = step in (32,256,1024,2048)
            scores[i,j,rep]=one(w[i,j],panel,extra)
            assert np.isfinite(scores[i,j,rep,:len(FIELDS) if extra else len(QUARTET)]).all()
    return base,scores


def single(seed,replay=False):
    x=load('fork',seed)
    w=load('out',seed)['w']
    dev=seed<FIRST
    base,scores=score(w,x['row'][0],dev)
    return save('score',seed,replay,base=base,scores=scores)


if __name__=='__main__':
    first,count,*args=sys.argv[1:]
    for seed in range(int(first),int(first)+int(count)):
        t=process_time()
        val=single(seed,'--check' in args)
        print('score',seed,val,'CPU',round(process_time()-t,4),flush=True)
