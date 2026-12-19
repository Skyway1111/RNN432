"""A common nonnegative offset that preserves every output contrast, when one exists."""
from fractions import Fraction
from itertools import combinations
import sys

import numpy as np
from scipy.special import betaincinv
import torch

from az import zoo

from az.field import unpack
from cubes import PARITY, route, sample
from triples import COUNT, SAVE, Results, center, digest, stamp, weights

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

BASIS = np.array(list(combinations(range(16),9)))


def exact(a,b):
    """Solve the selected square system over rationals."""
    n=len(b)
    rows=[[Fraction(int(v)) for v in r]+[Fraction(int(y))] for r,y in zip(a,b)]
    for i in range(n):
        j=next((k for k in range(i,n) if rows[k][i]),None)
        if j is None:
            return None
        rows[i],rows[j]=rows[j],rows[i]
        pivot = rows[i][i]
        rows[i]=[v/pivot for v in rows[i]]
        for k in range(n):
            if k!=i:
                z = rows[k][i]
                rows[k]=[v-z*u for v,u in zip(rows[k],rows[i])]
    return np.array([r[-1] for r in rows],dtype=object)


def classify(o):
    den=max(float(v).as_integer_ratio()[1] for v in o.flat)
    m=np.array([[int(v*den) for v in row] for row in o],dtype=object)
    a=m[:-1]-m[-1]
    mats=np.asarray(a,dtype=float)[:,BASIS].transpose(1,0,2)/den
    # A n = 0 with n=1+y, y>=0. The cheapest basic feasible y uses <=9 sites.
    for dual in (False,True):
        b=np.ones(9,dtype=object) if dual else -a.sum(1)
        v=mats.transpose(0,2,1) if dual else mats
        rhs=np.asarray(b,dtype=float)/(1 if dual else den)
        rhs=np.broadcast_to(rhs,(len(v),9))
        try:
            s=np.linalg.solve(v,rhs[:,:,None])[:,:,0]
        except np.linalg.LinAlgError:
            s=np.full_like(rhs,np.nan)
            for j,h in enumerate(v):
                if np.linalg.matrix_rank(h)==9:
                    s[j]=np.linalg.solve(h,rhs[j])
        if dual:
            test=s@np.asarray(a,dtype=float)
            valid=np.where(test.min(1)>0)[0]
            cost=np.linalg.norm(s,axis=1)
        else:
            valid=np.where(s.min(1)>-1e-9)[0]
            cost=s.sum(1)
        for j in valid[cost[valid].argsort()]:
            idx=BASIS[j]
            square=a[:,idx]
            z=exact(square.T if dual else square,b)
            if z is None:
                continue
            if dual:
                if (z@a>0).all():
                    return 'separator',idx,None
            else:
                ray=np.full(16,Fraction(1),dtype=object)
                ray[idx]+=z
                if (ray>0).all():
                    assert (a@ray==0).all()
                    return 'positive',idx,ray.astype(float)
    return 'undecided',[],None


def validate(w,n,panel,t):
    h,d,_,lin = route(w,*panel,t)
    v=(d-lin)/8
    edited=h-PARITY[:,None,None]*v
    deficit=np.maximum(-edited.min(0),0.)
    if t==9:
        # Any nonzero mixed response must have a zero at a corner of its own parity.
        np.testing.assert_allclose(deficit,abs(v),atol=5e-13)
    b=(deficit/n).max(1)[:,None]*n
    fixed=edited+b
    assert fixed.min()>=-1e-11
    x,y,z=[a@w[2].T for a in (h,edited,np.maximum(fixed,0))]
    delta=np.max(abs(center(y)-center(z)))
    mismatch=np.sum(y.argmax(2)!=z.argmax(2))
    assert delta<1e-8
    mag=np.sqrt(np.mean(np.sum(b*b,1))/np.mean(np.sum(h*h,2)))
    ratio=np.sqrt(np.sum(b*b)/np.sum(v*v))
    return (mag,ratio,delta,mismatch,np.sum(x.argmax(2)!=y.argmax(2)))


def run(dev):
    panel=sample(1937895 if dev else 1931001,2048)
    print('lift',digest(*panel),'BASIS',len(BASIS),'offsetRMS/nativeRMS offsetRMS/editRMS maxGapError disagreement changed')
    positive = np.column_stack([np.eye(9),-np.ones((9,7))])
    separated = np.column_stack([np.eye(9),np.ones((9,7))])
    for c,status in ((positive,'positive'),(separated,'separator')):
        assert classify(np.vstack([c,np.zeros(16)]))[0]==status
    counts=[]
    for age in (0,1024,4096):
        result=[]
        for i in range(4 if dev else COUNT):
            if age==0:
                w=unpack(zoo.flat(zoo.initialize((1937100 if dev else 1920000)+i)),16,10)
            elif dev:
                with np.load(SAVE/f'd{i}.npz') as src:
                    w=unpack(src[f'N{age}'][0],16,10)
            else:
                w=weights(i,f'N{age}')
            status,idx,n=classify(w[2])
            result.append(int(status=='positive'))
            print('lift certificate',i,age,digest(*w),status,*idx)
            if n is not None and age==4096:
                for t in (8,9):
                    stamp(f'lift validation {i} {t+1}',validate(w,n,panel,t))
        k,m=sum(result),len(result)
        lo = betaincinv(k,m-k+1,.025) if k else 0
        hi = betaincinv(k+1,m-k,.975) if k<m else 1
        print('exact binomial',age,k,m,lo,hi)
        counts.append(np.array(result))
        Results(len(result)).report('lift.'+str(age),result,.25 if age==4096 else None)
    Results(len(result)).report('lift.increase',counts[2]-counts[0],.30)
    Results(len(result)).report('lift.4096-1024',counts[2]-counts[1])


if __name__=='__main__':
    run('dev' in sys.argv)
