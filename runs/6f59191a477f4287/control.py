"""Exploratory cross-fitted point rule. Coefficient and costs from direction 3, starts 0..31."""
from time import perf_counter
import sys
import numpy as np
from scipy.special import ndtri
from audit import P, TILT, REPS, record, rates
from cross import cross, verify
from design import lines, schedule
from experiments import conditional_integral as ci
from rules import LINE, NODE, SETUP, inputs, points, trials
from stats import HERE, LEVEL, rng

ALPHA = np.array([.16,.24,.31,.34,.32,.39,.45,.58])
COST = np.array([9072,8302,9036,8011,6985,6696,5916,4893])


def one(b,rep,n,smoke=False):
    cap = 2160000*n
    root = 5190084 if smoke else 5194100
    result = []
    for is_cv in (True,False):
        counts = schedule(n,COST) if is_cv else rates(n)[2]
        unit,idx,q,coef,_,imp = lines(counts,rng(root,b,rep,n),TILT)
        x = ndtri(unit*ci.TOP)
        k = idx[:,2]-2
        spec,t = trials(x,idx,q,rng(root+1,b,rep,n),P[k],.5,"cell")
        setup = SETUP + LINE*len(x) + (NODE+2)*len(t)
        rows = []
        for s,w in enumerate(inputs()[b]):
            if is_cv:
                obs = cross(w,x,idx,spec,t,cap-setup)
                if smoke:
                    allrows = cross(w,x,idx,spec,t)
                    end = np.searchsorted(allrows[:,1].cumsum(),cap-setup,side="right")
                    np.testing.assert_array_equal(obs[:end],allrows[:end])
                    assert not obs[end:].any()
                    if n==1:
                        verify(w,x,idx,spec,t,allrows)
                baseline = record(obs[:,:2],cap,setup,coef,imp,len(t))
                obs[:,0] += ALPHA[k]*obs[:,2]
                cv = record(obs[:,:2],cap,setup,coef,imp,len(t))
                rows.append([cv,baseline])
            else:
                obs = points(w,x,spec,t,cap-setup)
                rows.append([record(obs,cap,setup,coef,imp,len(t))])
        result.append(np.array(rows))
    return np.concatenate(result,axis=1)


if __name__ == "__main__":
    t0 = perf_counter()
    path = HERE / "control.npz"
    if sys.argv[1] == "smoke":
        for n in LEVEL:
            print(n,schedule(int(n),COST))
            o = one(0,0,int(n),True)
            print("paid fraction", (o[...,1]/(2160000*n)).round(3))
    elif sys.argv[1] == "collect":
        data = []
        for b in range(32,192):
            data.append([[one(b,rep,int(n)) for n in LEVEL] for rep in range(REPS)])
            if b==32 or (b+1)%8 == 0:
                print("control computed",b,"elapsed",round(perf_counter()-t0,3),flush=True)
        np.savez_compressed(path,data=data,starts=2160000+np.arange(32,192))
    elif sys.argv[1] == "recheck":
        with np.load(path) as f:
            d = f["data"]
        for n,j in zip(LEVEL,range(4)):
            for b in (32,191):
                np.testing.assert_array_equal(one(b,0,int(n)),d[b-32,0,j])
        print("control bitwise replay passed")
