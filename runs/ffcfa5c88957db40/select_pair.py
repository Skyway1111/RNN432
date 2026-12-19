"""Predict high-risk singleton columns without reading any routed outcome."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import sys
import time

import numpy as np
from scipy.special import ndtr,log_ndtr

from design import atoms,folded_covariance,transport
from engine import CACHE,schedule
from experiment import N,H,stream
from law import EYE,adjoint,forecast,folded,grid,stats
from run import SPLITS,block,digest,gather,rows,starts

AGE=1536
K=96
REPS=24


def rng(i,sel,rep,stage,dev=False):
    return np.random.default_rng([2229000+10000*dev,i,sel,rep,stage])


def coins(i,sel,rep,dev):
    return rng(i,sel,rep,0,dev).choice(np.array([-1,1],np.int8),N)


@cache
def half_normal():
    x,w=np.polynomial.legendre.leggauss(48)
    x=4*(x+1)
    return x,4*w*np.sqrt(2/np.pi)*np.exp(-.5*x*x)


def crossing(mean,center,var):
    # Conditional on |difference|, the midpoint must be within half of it of zero.
    z,weight=half_normal()
    d=.5*np.sqrt(var)[:,None]*z
    scale=np.sqrt(max(1.e-36,center))
    return (ndtr((d-abs(mean))/scale)-ndtr((-d-abs(mean))/scale))@weight


def project(q,C,sites,H=N):
    k,l=sites
    qa,qb=q[:H,k],q[:H,l]
    v=np.maximum(C[:H].diagonal(axis1=-2,axis2=-1),0)
    c=C[:H,k,l]
    x,y=v[:,k],v[:,l]
    charge=2*np.sum(qa**2*x+qb**2*y)
    K=folded_covariance(C[:H])[:,k,l]
    def totals(f):
        return np.maximum(0,charge+2*np.array([qa*qb@u for u in (-f,f,2*c,-2*c)]))
    variance=totals(K)
    diag=totals(4/np.pi*np.sqrt(x*y))
    delta=2/np.sqrt(np.pi)*(qa*np.sqrt(x)-qb*np.sqrt(y))
    # The other parameters keep their full native covariance, independently of these two.
    others=q.copy()
    others[:H,sites]=0
    center=np.einsum('ti,tij,tj->',others,C,others)+.25*variance[2]
    return variance,diag,delta,center


def selection(row,dev):
    state=row['state']
    i=int(row['idx'])
    L=forecast(state,AGE,N+H,lambda w,k:stats(w,grid(stream(2223000,i,AGE,k,0,dev),12),1024))
    np.testing.assert_array_equal(L.w[-1],row['w'])
    F=adjoint(L,EYE)
    total=transport(F,L.C)
    w=L.w[-1]
    mass,score,J=atoms(w)
    choices=[]
    for sel,u in enumerate((w,state[0])):
        m,z,_=atoms(u)
        ind=(-z[:4]).argsort(1,kind='stable')[:,:2]
        a,b=np.sort(ind,axis=1).T
        j=np.arange(4)
        difference=z[j,a]-z[j,b]
        g=J[j,a]-J[j,b]
        sd=np.sqrt(np.maximum(1e-36,((g@total)*g).sum(1)))
        x=difference/sd
        with np.errstate(divide='ignore'):
            rank=np.log(m[:4])+(np.log(2)+log_ndtr(x)+log_ndtr(-x) if not sel else -np.log(.01+abs(difference)))
        k=rank.argmax()
        choices.append((sel,k,a[k],b[k],rank[k]))
    result=[]
    for sel,j,a,b,rank in choices:
        ids=np.array([20+4*a+j,20+4*b+j])
        g=J[j,a]-J[j,b]
        q=g@F
        variance,diag,kick,center=project(q,L.C,ids)
        mean=score[j,a]-score[j,b]
        single=center+.25*variance
        z=mean/np.sqrt(single.clip(min=1.e-36))
        pred=2*ndtr(z)*ndtr(-z)
        result.append(dict(idx=i,selector=sel,column=j,pair=np.array([a,b]),rank=rank,sites=ids,
                           mass=mass[j],mean=mean,variance=variance,diag=diag,kick=kick,center=center,
                           single=single,independent=pred,paired=crossing(mean,center,variance)))
    return result


def enrich(row):
    i=int(row['idx'])
    sel=int(row['selector'])
    state=row['state']
    k,l=row['sites']
    g=EYE[k]-EYE[l]
    dev=bool(row['dev'])
    s=stats(state[0],grid(stream(2223000,i,AGE,0,0,dev),12),1024)
    L=forecast(state,AGE,N+H,lambda w,k:s,N+H,mode='gn',freeze=True)
    v,_,d,_=project(adjoint(L,g),L.C,row['sites'])
    # No feedback. Exact momentum and rate schedule, frozen v and covariance.
    rates=schedule(AGE,N+H)
    discount=.9**np.maximum(0,np.arange(N+H)[None]-np.arange(N)[:,None])
    r=.1*np.triu(discount)@L.A
    naive=np.zeros((N+H,32))
    naive[:N]=-r*g
    v0,_,d0,_=project(naive,L.C,row['sites'])
    orientation=np.stack([coins(i,sel,k,dev) for k in range(REPS)])
    return dict(row,baselines=np.stack([v,v0]),direct=orientation@np.stack([row['kick'],d,d0]).T)


def select(name):
    dev=name=='dev'
    t=time.process_time()
    candidates=[[],[]]
    states={}
    with ThreadPoolExecutor(2) as pool:
        for j in starts(name):
            cases=rows(block(name,'forecast',j))
            states.update({int(p['idx']):p['state'] for p in cases})
            for response in pool.map(lambda p:selection(p,dev),cases):
                for r in response:
                    candidates[r['selector']].append(r)
            print('screen',j,'CPU',round(time.process_time()-t,3),flush=True)
        chosen=[]
        for group in candidates:
            chosen.extend(dict(r,state=states[r['idx']],dev=dev)
                          for r in sorted(group,key=lambda r:-r['rank'])[:(6 if dev else K)])
        out=gather(list(pool.map(enrich,chosen)))
        np.savez(CACHE/f'{name}-column-forecast.npz',**out)
        print('selector seal',digest(out),'n',len(chosen),'reps',REPS,
              'CPU',round(time.process_time()-t,3),flush=True)


if __name__=='__main__':
    select(sys.argv[1])
