"""Orthogonal small and wide checks. No archive is consulted by the predictors."""
from fractions import Fraction as F
import sys
import math
import numpy as np
from scipy.special import ndtr
from design import D,TMP,inputs,unpack,pulse,drives,classify,two,digest,METHODS
from blind import locked,read
from validate import intervals
from price import call


def gap_points(cuts):
    cuts=sorted(set(cuts))
    yield None,cuts[0],cuts[0]-1
    for l,h in zip(cuts,cuts[1:]):
        yield l,h,(l+h)/2
    yield cuts[-1],None,cuts[-1]+1


def exact_rate(a,d,o,history):
    # Exact affine lines, all rival crossings. Only the final Gaussian CDF is FP64.
    t=[F(-b,m) for b,m in zip(d,a)]
    cuts=t+history
    events=list(cuts)
    for l,h,x in gap_points(t):
        active=[i for i in range(16) if d[i]+x*a[i]>0]
        intercept=[sum(row[i]*d[i] for i in active) for row in o]
        slope=[sum(row[i]*a[i] for i in active) for row in o]
        for j in range(10):
            for k in range(j):
                if slope[j]==slope[k]: continue
                u=F(intercept[k]-intercept[j],slope[j]-slope[k])
                if (l is None or l<u) and (h is None or u<h): events.append(u)
    prob=0.
    for l,h,x in gap_points(events):
        den=x.denominator
        y=[max(0,d[i]*den+x.numerator*a[i]) for i in range(16)]
        z=[sum(p*q for p,q in zip(row,y)) for row in o]
        winner=z.index(max(z))
        label=sorted(range(10),key=(history+[x]).__getitem__)[-2]
        if winner==label:
            prob+=(ndtr(float(h)) if h is not None else 1)-(ndtr(float(l)) if l is not None else 0)
    return prob


def small():
    g=np.random.default_rng(5649109)
    worst=0.
    for i in range(4):
        w=g.integers(-4,5,size=432).astype(float)
        w[:16][w[:16]==0]=1
        o=unpack(w)[2]
        if i==1: o[:2]=o[0]
        if i==2: o[:]=0
        if i==3: w[:8]=-w[8:16]
        d=g.integers(-6,7,size=(32,16)).astype(float)
        d[0,:]=0
        x=np.stack([g.permutation(np.arange(-4,5)) for _ in d]).astype(float)
        x=np.column_stack((x,g.normal(size=len(d))))
        rate=call(w,d,x,-1,1)[0][:,0]
        integral=intervals(w,x,d,9)
        check=np.array([exact_rate(w[:16].astype(int).tolist(),b.astype(int).tolist(),
                                   o.astype(int).tolist(),list(map(F,row[:9]))) for b,row in zip(d,x)])
        worst=max(worst,abs(rate-check).max(),abs(integral[:,3]-check).max())
    print('128 exact-integer score-line cases, ties, all-zero and coincident gates, max FP mass deviation',worst)
    assert worst<5.e-12


def invariance():
    jobs,w,_=locked()
    count=np.zeros((2,len(METHODS)),int)
    total=ties=0
    for (j,age),v in zip(jobs,w):
        if age!=65536: continue
        g=np.random.default_rng([5646300,j])
        x=inputs(j,65536,0,1024)
        clean=read(j,65536,0)[0][0,:len(x)]
        b,d=drives(v,x)
        a,r,o=unpack(v)
        baseline=((d+x[:,-1:]*a).clip(min=0)@o.T).argmax(1)
        total+=len(x)
        for i,order in enumerate((np.arange(16),g.permutation(16))):
            s=np.exp2(g.integers(-4,5,16))
            u=np.concatenate([a[order]*s,(r[np.ix_(order,order)]*s[:,None]/s).ravel(),(o[:,order]/s).ravel()])
            assert order[pulse(u)[0]]==pulse(v)[0]
            q,h=drives(u,x)
            actual=((h+x[:,-1:]*u[:16]).clip(min=0)@unpack(u)[2].T).argmax(1)
            np.testing.assert_array_equal(actual,baseline)
            z,_=classify(u,h,h,x[:,-1])
            count[i]+=(z!=clean).sum(0)
    print('Invariant native',total,'per transform. Prediction changes after exact power-of-two gauge and simultaneous permutation')
    print(METHODS)
    print(count)
    assert not count[0].any()


def retrain():
    from az.learner import initial,advance
    jobs,w,_=locked()
    for j in (0,59):
        s=initial(5640000+j)
        g=np.random.default_rng([5641000,j])
        for t in range(0,65536,128):
            x=g.standard_normal((128,10,1024),dtype=np.float32)
            advance(s,t,x)
            if t+128 in (16384,65536):
                target=w[(jobs==[j,t+128]).all(1)][0]
                np.testing.assert_array_equal(s[0],target)
                print('128-update training chunk replay',j,t+128,digest((s[0],)))


def weights():
    jobs,w,_=locked()
    ages=(16384,65536,1048576)
    for (j,a),v in zip(jobs,w):
        np.testing.assert_array_equal(v,np.load(TMP/f"w{j}.npy")[ages.index(a)])
    print("Reproduced initial-to-checkpoint weights",len(w))


if __name__=='__main__':
    {'small':small,'invariance':invariance,'retrain':retrain,'weights':weights}[sys.argv[1]]()
