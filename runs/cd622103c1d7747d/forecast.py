"""Freeze the full estimator and control arrays before generating references."""
import sys
import time
from functools import cache
import numpy as np
from scipy.special import erfc, erfcx, ndtr, ndtri

from common import CAPS, GROUPS, NSTART, OUT, digest, group, save, sha, unpack
from controls import POINT, regular, same, point
import flow
import line
import policy
import refine

MAIN=('line','flow','refined',*POINT)
VARIANTS=('open','no_split','no_check','neither','no_gain','only_lead','only_T','all_checks','basic',
          'brute','wide','global','flow_open','flow_matched','line_parent')
LAYOUTS=tuple(range(2352200,2352208))
CHECK_CAPS=(3,8)
BIG=2**30


def config(k,name):
    p=line.schedule(k)
    if name in ('no_split','neither'):
        p[16]=0
    if name in ('no_check','neither'):
        p[13:16]=(-1.,-1.,0.)
    if name=='no_gain':
        p[18]=0.
    if name=='only_lead':
        p[15]=0
    if name=='only_T':
        p[20]=0
    if name=='all_checks':
        p[13:15]=10
        p[17]=0
    if name=='basic':
        p=line.schedule(0)
    if name=='brute':
        p[16]*=-1
    return p


@cache
def anchor(k):
    return flow.geometry(flow.multiplicity(int(CAPS[k])))


def as_physical(f):
    i=np.arange(len(f))
    a,b,c,s=f[:,10:14].astype(int).T
    v=f[i,a].astype(float)
    m=np.where(s,v,f[i,c])
    z=(2*m+v)/np.sqrt(10)
    scale=3*np.sqrt(np.pi/10)*erfcx(z)
    return np.column_stack([f,z,1/erfc(z),scale,
                            np.sqrt(2/np.pi)*scale/erfcx(v/np.sqrt(2))]).astype('f')


def as_exponential(g):
    f=g[:,:24].copy()
    a,b,c,s=f[:,10:14].astype(int).T
    i=np.arange(len(f))
    v=f[i,a].astype(float)
    m=np.where(s,v,f[i,c])
    p,q=ndtr(-m),ndtr(-v)
    d=flow.rules()[s,:4].astype(float)
    left=np.where(s,0,v)
    for j in range(3):
        u=np.exp(-d[:,j+1])
        half=np.exp(-.5*(d[:,j]+d[:,j+1]))
        x=-ndtri(p*u*u)
        y=-ndtri(q*u)
        mid=np.where(s,ndtri(q*half)-ndtri(p*half*half),-ndtri(q*half))
        right=np.where(s,x-y,y)
        f[:,15+j]=x
        f[:,18+j]=y
        f[:,21+j]=(mid-left)/(right-mid)
        left=right
    return f


def line_batch(w,k,g,cap,name='line'):
    return line.solve(w,g,config(k,name),cap,wide=name=='wide',trace=True)


def original(w,k,f,r,cap):
    y,c,_=flow.eval_set(w,f,r,cap)
    active=np.empty(len(w))
    for i,a in enumerate(w):
        _,active[i]=policy.detail(a,f,r,c[i])
    return np.column_stack([y,c[:,0],active]),c


def variant(w,k,name):
    f,r=anchor(k)
    g=line.geometry(k)
    if name in ('flow_matched','flow_open'):
        z=as_exponential(g) if name=='flow_matched' else f
        y,c,_=flow.eval_set(w,z,r,BIG)
        return np.column_stack([y,c[:,0],c[:,3]+c[:,4]])
    cap=BIG
    if name in ('global','wide'):
        cap=int(CAPS[k])
        if name=='global':
            g=line.geometry(k,line.SEED,False)
    if name=='line_parent':
        g=as_physical(f)
    y,c,_=line_batch(w,k,g,cap,name)
    return np.column_stack([y,c[:,0],c[:,1]])


def bank(name,k):
    return same(line.geometry(k),k) if name=='strata' else regular(name,k)


def fingerprints(w,k,dev=False):
    # Fix per-ray predictions and every policy delta, including the allocation.
    f,r=anchor(k)
    groups=[]
    for use_parent in ([False,True] if k==8 else [False]):
        g=as_physical(f) if use_parent else line.geometry(k)
        e=f if use_parent else as_exponential(g)
        for label in ('line','no_split','no_check','neither'):
            y,c,z=line.solve(w,g,config(k,label),BIG,rays=True)
            groups.append(digest(g=g,z=z,c=c,y=y))
        y,c,z=flow.eval_set(w,e,r,BIG,rays=True)
        groups.append(digest(g=e,z=z,c=c,y=y))
    return np.array(groups)


def forecasts(gid,n=NSTART,dev=False):
    start=time.process_time()
    w=group(gid,dev)[:n]
    extended=gid in (0,1,2)
    pre=np.zeros((n,9,len(MAIN),3))
    counters=np.empty((n,9,len(line.COUNTERS)),np.int32)
    old_counts=np.empty((n,9,len(flow.COUNTERS)),np.int32)
    rank_counts=np.empty((n,9,6),np.int64)
    extra=np.empty((n,9,len(VARIANTS),3)) if extended else np.empty(0)
    layouts=np.empty((n,9,len(LAYOUTS),2)) if extended else np.empty(0)
    signs=[]
    frozen=[]
    for k,B in enumerate(CAPS):
        cap=int(B)
        grid=line.geometry(k)
        f,r=anchor(k)
        y,c,_=line_batch(w,k,grid,cap)
        pre[:,k,0]=np.column_stack([y,c[:,0],c[:,10]])
        counters[:,k]=c
        pre[:,k,1],old_counts[:,k]=original(w,k,f,r,cap)
        for i,a in enumerate(w):
            val,cost,stats=refine.solve(unpack(a),cap)
            pre[i,k,2]=val,cost,stats[2]
            rank_counts[i,k]=stats[:6]
        for b,name in enumerate(POINT,3):
            z=bank(name,k)
            for i,a in enumerate(w):
                pre[i,k,b]=point(a,z)
            del z
        if extended:
            for t,name in enumerate(VARIANTS):
                extra[:,k,t]=variant(w,k,name)
            for t,seed in enumerate(LAYOUTS):
                alt=line.layout(line.MULT[k],seed,k>=4)
                y,c,_=line.solve(w,alt,line.schedule(k),cap)
                layouts[:,k,t,0]=y
                layouts[:,k,t,1]=c[:,0]
            if k==3:
                for i,a in enumerate(w):
                    h=policy.checks(a,f,r,old_counts[i,k],[2340620 if dev else 2352000,gid,i])
                    signs.append(digest(**h))
                    frozen.append(np.stack([h['flags'].sum(1),h['cost'],
                                  h['flags']@(h['weight']*h['loss']),h['flags']@(h['weight']*h['mid'])]))
        assert ((pre[:,k,:,0]>=0)&(pre[:,k,:,0]<=1)).all()
        assert ((pre[:,k,:-2,1]<=cap)&(pre[:,k,:-2,1]>0)).all()
        print('group',gid,'k',k,'models',n,'CPU',round(time.process_time()-start,2),flush=True)
    # Per-model diagnostic hashes allow direct replay without storing all trajectories.
    rays=[]
    if extended:
        for i,a in enumerate(w):
            rays.append(np.concatenate([fingerprints(a,k,dev) for k in CHECK_CAPS]))
    return dict(model=np.array([sha(x) for x in w]),pred=pre,line=counters,flow=old_counts,
                rank=rank_counts,extra=extra,layouts=layouts,signs=np.array(signs),
                policy=np.array(frozen),rays=np.array(rays))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    dev=sys.argv[1]=='dev'
    for g in ([1] if dev else map(int,sys.argv[1:])):
        a=forecasts(g,int(sys.argv[2]) if dev else NSTART,dev)
        save(OUT/f'pred{g}.npz',**a)
        print('locked',g,digest(**a),flush=True)
