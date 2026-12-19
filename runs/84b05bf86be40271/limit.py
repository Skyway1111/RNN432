"""Exhaust the archived finite product on the clean ARC example. No model fitting."""
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
from time import process_time
import sys

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

from coarse import CORNERS, old_marginal
from study import CAPS, COPIES, K, LEVEL, NREF, NCLEAN, ROOT, digest, load, model_id, old, read

POSITIONS = np.array([(i,j,k) for i,j,k in permutations(range(10),3) if max(i,j)<k],np.int32)


def product():
    a,b,c,e,h,p = np.indices((6,7,6,6,6,42)).reshape(6,-1)
    (uf,wf),(ud,wd),(uz,wz),(uy,wy) = map(old_marginal,"FDZY")
    f = betaincinv(7,4,uf)[a]
    d = (1-np.sqrt(1-ud))[b]
    v = uz[c]*(1-d)
    y = f*uy[e]**(1/6)
    free = np.column_stack((f,y,y[:,None]*CORNERS[h]))
    order = (p[:,None]%7+(1+p[:,None]//7)*np.arange(7))%7
    low = np.take_along_axis(free,order.argsort(1),1)
    x = ndtri(np.column_stack((f+(1-f)*(v+d),f+(1-f)*v,f,low)))
    w = wf[a]*wd[b]*wz[c]*wy[e]/(6*42)
    np.testing.assert_allclose(w.sum(),1.,atol=1e-13,rtol=0)
    assert len(x)*len(POSITIONS)==91445760 and x.max()<4.
    mean = w@np.column_stack((v,d,1-v-d))
    m = np.broadcast_to(mean,(len(POSITIONS),3))
    # Integrating the support at fixed positions commutes with pair calibration.
    coef = old.calibrate(POSITIONS,np.full(len(m),1/len(m)),m,np.inf)
    pairs = 10*POSITIONS[:,[0,0,2]]+POSITIONS[:,[1,2,0]]
    res = np.bincount(pairs.ravel(),weights=(m*coef).ravel(),minlength=100)
    np.testing.assert_allclose(res.reshape(10,10),(1-np.eye(10))/90,rtol=0,atol=1e-15)
    return x,w,coef,mean


def perm(t):
    return np.r_[t,[i for i in range(10) if i not in t]].argsort()


def trial():
    x,weight,coef,mean = product()
    print("Nuisance rows",len(x),"range",x.min(),x.max(),"mean true-label masses",mean)
    # Every sampled old rule background must be an atom, up to scalar evaluation rounding.
    z,idx,*_ = old.rule(256)
    sub = np.linspace(0,len(z)-1,128,dtype=int)
    key = {tuple(t) for t in x.round(10)}
    assert len(key)==len(x)
    for j in sub:
        assert tuple(z[j,perm(idx[j]).argsort()].round(10)) in key
    print("Unique atoms verified. Archived lines matched",len(sub))
    w = load("example")
    old.integrate(w,z[:10],idx[:10])
    start = process_time()
    a = old.integrate(w,z,idx)
    print("Projected kernel CPU by archived grid",round((process_time()-start)*len(x)*len(POSITIONS)/len(z),2))
    assert (a[:,3]>0).all()


def compute():
    w = load("example")
    x,weight,coef,mean = product()
    old.integrate(w,x[:1,perm(POSITIONS[0])],POSITIONS[:1])
    def integrate(t):
        grid = np.ascontiguousarray(x[:,perm(t)])
        idx = np.ascontiguousarray(np.broadcast_to(t,(len(x),3)))
        a = old.integrate(w,grid,idx)
        assert (a[:,3]>0).all()
        return np.r_[weight@a[:,:3],a[:,3].sum(),a[:,5].sum()]
    values = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for y in pool.map(integrate,POSITIONS):
            values.append(y)
            if len(values)%24==0:
                print("Exhausted",len(values),"placements CPU",round(process_time(),2),flush=True)
    np.savez_compressed(ROOT/"limit.npz",model=model_id(w),positions=POSITIONS,
                        coef=coef,mean=mean,contrib=np.array(values))


def audit():
    from refine import sweep
    d = read(ROOT/"limit.npz")
    w = load("example")
    x,weight,coef,mean = product()
    np.testing.assert_equal(d["coef"],coef)
    np.testing.assert_equal(d["mean"],mean)
    # Compare all atoms at one orientation per k. Above 4 only role i is possible.
    sf = ndtr(-4.)/ndtr(-x[:,2])
    print("k, calibrated old, bounded after restoring line mass, maximum extension, full role discrepancy")
    for k in range(2,10):
        j = np.flatnonzero(POSITIONS[:,2]==k)[0]
        t = POSITIONS[j]
        a = np.ascontiguousarray(x[:,perm(t)])
        idx = np.ascontiguousarray(np.broadcast_to(t,(len(a),3)))
        new = sweep(w,a,idx,4.)
        assert (new[:,3]>0).all()
        y = (weight*(1-sf))@new[:,:3]
        target = d["contrib"][j,:3]
        np.testing.assert_allclose(y[:2],target[:2],rtol=0,atol=1e-11)
        assert -1.e-11<=target[2]-y[2]<=weight@sf+1.e-11
        print(k,coef[j]@target,coef[j]@y,coef[j,2]*(weight@sf),target-y)


def report():
    from score import totals
    from scipy.stats import beta
    d,o,p = [read(ROOT/f"{k}.npz") for k in ("limit","observed","forecast")]
    np.testing.assert_equal(d["positions"],POSITIONS)
    assert d["model"]==p["model"][-6]==o["model"][-6]
    c = d["contrib"]
    raw = c[:,:3].sum()/len(POSITIONS)
    score = np.sum(c[:,:3]*d["coef"])
    r,v,_,t = totals(o["hist"][-6:])
    assert t[0]==NCLEAN
    ci = 1.96*np.sqrt(v[0]/t[0])
    err = score-r[0]
    print("POST HOC limiting product for clean example, model",d["model"],"digest",digest(d))
    print("91,445,760 archived lines. Sum kernel operations and roots",*c[:,3:].sum(0).astype(np.int64))
    print("Mean label masses",d["mean"],"uncalibrated",raw,"limiting calibration",score)
    print("Reference",r[0],"N",t[0],"bias and approximate 95% limits",err,err-ci,err+ci)
    # x[i] always lies below 4. Even arbitrary changes above 4 affect only the last label.
    uf,wf = old_marginal("F")
    prob = ndtr(-4.)/(1-betaincinv(7,4,uf))
    tail = d["coef"][:,2].sum()*(wf@prob)
    hits = int(o["hist"][-6,:,1].sum())
    lo,hi = beta.ppf([.025,.975],[hits,hits+1],[NCLEAN-hits+1,NCLEAN-hits])
    print("Tail ≤",tail,"exact-binomial reference limits",lo,hi,
          "ideal product bias limits allowing arbitrary x>4",score-tail-hi,score+tail-lo)
    print("Old finite n256",p["forecast"][-6,-1,1,0],"new n256",p["forecast"][-6,-1,0,0])
    print("Pooled bias² contribution to full-cap ratio, corrected by variance of mean residual.")
    for g in range(2):
        s = slice(g*6*COPIES,(g+1)*6*COPIES)
        r,v,_,_ = totals(o["hist"][s])
        e = p["forecast"][s,:,:2,0]-r[:,None,None]
        common = (e.mean(0)**2-v.mean()/(NREF*len(r)))*K[:,None]/v.mean()
        mse = ((e**2).mean(0)-v.mean()/NREF)*K[:,None]/v.mean()
        print(g,"n, new old bias², new old residual dispersion")
        for h,cap in enumerate(CAPS):
            print(cap//LEVEL,*(np.r_[common[h],mse[h]-common[h]]).round(5))


if __name__=="__main__":
    {"trial":trial,"run":compute,"audit":audit,"report":report}[sys.argv[1]]()
    print("CPU",process_time())
