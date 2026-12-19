"""Unbiased, score-only point control. Fit its coefficient on the first 32 starts."""
from ctypes import c_longlong
from functools import cache
from time import perf_counter
import sys

import numpy as np
from scipy.special import ndtr, ndtri
from az import field
from az.native import F64, I32, INT, kernel
from audit import P, TILT, integrate, record
from design import K, MULT, PC, PREFIX, lines, schedule
from experiments import conditional_integral as ci
from rules import LINE, NODE, SETUP, inputs, points, trials
from stats import HERE, LEVEL, rng


@cache
def fn():
    return kernel(__file__,"cross",(F64,INT,F64,I32,I32,F64,c_longlong,F64),
                  "-march=native","-mprefer-vector-width=512","-fno-math-errno")


def cross(w,x,idx,spec,t,limit=2**45):
    assert 3 <= spec[:,0].min() and spec[:,0].max()<=12
    assert spec[:,0].sum()==len(t)
    result = np.zeros((len(x),3))
    fn()(w,len(x),x,spec,idx,t,int(limit),result)
    return result


def verify(w,x,idx,spec,t,obs):
    rows = np.repeat(np.arange(len(x)),spec[:,0])
    a,R,O = field.unpack(w,16,10)
    pts = x[rows]
    pts[np.arange(len(pts)),idx[rows,2]] = t[:,0]
    h = np.zeros((len(pts),16))
    for value in pts.T:
        h = np.maximum(h@R.T + value[:,None]*a,0)
    score = h@O.T
    direct = points(w,x,spec,t)
    np.testing.assert_array_equal(obs[:,0],direct[:,0])
    offset = 0
    worst = 0.
    for j,(n,k) in enumerate(spec):
        z = score[offset:offset+n]
        target = t[offset:offset+n,1].astype(int)
        orig = z.argmax(1)
        X = t[offset:offset+n,0]
        mass = t[offset:offset+n,2]
        edges = np.r_[0,mass.cumsum()]
        f = ndtr(x[j,k])
        delta = 0.
        tests = 0
        for i in range(n):
            if 0 < i < n-1 and orig[i-1] == orig[i+1]:
                continue
            tests += 1
            lo,hi = (1,2) if i==0 else (n-3,n-2) if i==n-1 else (i-1,i+1)
            q = target[i]
            rivals = idx[j][idx[j]!=q]
            slope = (z[hi]-z[lo])/(X[hi]-X[lo])
            intercept = z[lo]-slope*X[lo]
            roots = (intercept[rivals]-intercept[q])/(slope[q]-slope[rivals])
            bounds = np.r_[edges[i:i+2],(ndtr(roots)-f)/(ci.TOP-f)]
            knots = np.sort(np.clip(bounds,edges[i],edges[i+1]))
            mid = ndtri(f + (ci.TOP-f)*(knots[:-1]+knots[1:])/2)
            query = np.r_[mid,X[i]]
            y = query[:,None]*slope + intercept
            wins = (y[:,q,None]>y[:,rivals]).all(1)
            delta += np.diff(knots) @ wins[:-1] - mass[i]*wins[-1]
        worst = max(worst,abs(obs[j,2]-delta))
        assert obs[j,1] == direct[j,1]+16+n*6+tests*60
        offset += n
    assert worst < 1e-10
    for budget in (int(obs[:100,1].sum()), int(obs[:100,1].sum())-1):
        ans = cross(w,x,idx,spec,t,budget)
        end = np.searchsorted(np.cumsum(obs[:,1]),budget,side="right")
        np.testing.assert_array_equal(ans[:end],obs[:end])
        assert not ans[end:].any()
    print("Independent secant check rows",len(x),"max correction difference",worst,"counter and stop pass")


def pilot(nb):
    for i, counts in enumerate((np.array([3,3,4,4,4,5,6,7]),P)):
        stats = []
        for b in range(nb):
            unit,idx,q,coef,role,imp = lines(np.full(8,12),rng(5190070,b),TILT)
            x = ndtri(unit*ci.TOP)
            k = idx[:,2]
            spec,t = trials(x,idx,q,rng(5190071,b),counts[k-2],.5,False)
            for s,w in enumerate(inputs()[b]):
                y = cross(w,x,idx,spec,t)
                if b==0 and s==0:
                    verify(w,x,idx,spec,t,y)
                exact = integrate(w,x,idx,2**45)[:,0]
                err = (y[:,0]-exact)*imp
                d = y[:,2]*imp
                cost = y[:,1]+LINE+NODE*spec[:,0]
                stats.append([np.bincount(k,weights=r)[2:]/(12*MULT)
                              for r in [err**2, err*d, d*d, cost, d]])
        m = np.mean(stats,axis=0)
        coeff = -m[1]/m[2]
        print("Pilot models",nb*2,"counts",counts)
        print("k=2..9, variance, optimized variance, coefficient, cost, mean control")
        print(np.stack([m[0], m[0]+coeff*m[1], coeff,m[3],m[4]],1).round(6))
        print("weighted conditional variance relative naive",
              np.sum((m[0]+coeff*m[1])*MULT)/np.sum(m[0]*MULT),flush=True)


if __name__ == "__main__":
    pilot(int(sys.argv[1]))
