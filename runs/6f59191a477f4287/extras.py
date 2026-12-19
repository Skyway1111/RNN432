"""Pre-scoring secondary diagnostics. Strict-cap hybrid, law repair and fixed-layout comparisons."""
import argparse
from time import perf_counter
import numpy as np
from scipy.special import ndtri

from audit import P, REPS, TILT, integrate, normalized, record
from design import GC, K, MULT, PC, PREFIX, lines
from experiments import conditional_integral as ci
from family_check import fixed
from rules import FAMILY, LINE, NODE, RADIUS, SETUP, inputs, points, trials
from stats import LEVEL, HERE, rng

EARLY = K < 6
PART = MULT[EARLY].sum()/240
PRICE = np.where(EARLY, PREFIX+(PC-PREFIX)*P/8, GC)
RATIO = np.sqrt(np.where(EARLY,1.3,1.)/PRICE)


def plan(n):
    # Neyman allocation with an assumed 30% larger within-role variance for points.
    cap = 2160000*n
    left = cap-2*SETUP
    raw = .94*left*RATIO / np.sum(PRICE*RATIO*MULT)
    reps = np.maximum(1,np.rint(raw)).astype(int)
    while (PRICE*MULT)@reps > .985*left and np.any(reps>1):
        j = np.argmax(np.where(reps>1,reps/raw,-1))
        reps[j] -= 1
    work = PRICE*MULT*reps
    pc = SETUP+int(left*work[EARLY].sum()/work.sum())
    return reps, pc, cap-pc


def solve(b, rep, n, smoke=False):
    root = 5190060 if smoke else 5193100
    pair = inputs()[b]
    reps, cap_p, cap_g = plan(n)
    unit, idx, q, coef, role, imp = lines(reps,rng(root,b,rep,n),TILT)
    x = ndtri(unit*ci.TOP)
    angle = normalized(ndtri(unit),idx)
    k = idx[:, 2]
    # Construct the two blocks separately so the budgeted early calls need no late points.
    early = k < 6
    order = np.argsort(~early,kind="stable")
    ne = int(early.sum())
    k = k[order]
    idx, x, angle, q, coef, imp = (v[order] for v in (idx, x, angle, q, coef, imp))
    early_spec, early_trial = trials(x[:ne],idx[:ne],q[:ne],rng(root+1,b,rep,n),P[k[:ne]-2],.65,"edge")
    pts = len(early_trial)
    # Only the counterfactual point rule uses these separate late offsets.
    late_spec, late_trial = trials(x[ne:],idx[ne:],q[ne:],rng(root+3,b,rep,n),P[k[ne:]-2],.65,"edge")
    spec = np.concatenate([early_spec, late_spec])
    trial = np.concatenate([early_trial, late_trial])
    px = SETUP + ne*LINE + pts*NODE
    gx = SETUP + (len(k)-ne)*LINE
    if n <= 4:
        rx, rs, rt, ri = fixed(n,rng(root+2,b,rep,n))
        setup = SETUP+FAMILY*len(rx)
        if smoke:
            np.testing.assert_array_equal(np.argsort(rx,1)[:, -2],rt[:,1])
            assert np.isfinite(rx).all()
    result = []
    for w in pair:
        # Real capped calls. Counterfactual full arrays below do not enter the forecast.
        p = points(w,x[:ne],early_spec,early_trial,cap_p-px)
        g = integrate(w,x[ne:],idx[ne:],cap_g-gx)
        pstat = record(p,cap_p,px,coef[:ne],imp[:ne],pts)
        gstat = record(g,cap_g,gx,coef[ne:],imp[ne:])
        assert pstat[1]+gstat[1] <= 2160000*n
        h = PART*pstat[0]+(1-PART)*gstat[0]
        # Counterfactual unlimited trials at every k, same histories.
        fullp = points(w,x,spec,trial)
        fullg = integrate(w,x,idx,2**45)
        fulla = integrate(w,angle,idx,2**45,angular=True)
        if smoke:
            for sub, full, limit in [(p,fullp[:ne],cap_p-px),(g,fullg[ne:],cap_g-gx)]:
                end = np.searchsorted(full[:,1].cumsum(),limit,side="right")
                np.testing.assert_array_equal(sub[:end],full[:end])
                assert not sub[end:].any()
        counts = np.bincount(k)[2:]
        group = []
        for full, extra in [(fullg,0),(fullp,NODE*spec[:,0]),(fulla,RADIUS)]:
            miss = np.bincount(k, weights=imp*(1-full[:,0]))[2:]/counts
            work = np.bincount(k, weights=full[:,1]+LINE+extra)[2:]/counts
            group.extend([miss,work])
        if n <= 4:
            f = points(w,rx,rs,rt,2160000*n-setup)
            fstat = record(f,2160000*n,setup,imp=ri,npt=len(rx))
        else:
            fstat = [np.nan]*7   # F is already balanced at n=16,64.
        result.append(np.r_[h,pstat,gstat,fstat,np.array(group).ravel()])
    return np.array(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["smoke","collect","recheck"])
    p.add_argument("start",type=int,nargs="?",default=32)
    p.add_argument("end",type=int,nargs="?",default=192)
    a = p.parse_args()
    for n in LEVEL:
        print("n, repeats, point and Gaussian caps",n,*plan(int(n)),flush=True)
    file = HERE/f"extra-{a.start}-{a.end}.npz"
    tic = perf_counter()
    if a.mode == "smoke":
        for b in [0,13]:
            for n in LEVEL:
                z = solve(b,0,int(n),True)
                print("verified",b,n,round(perf_counter()-tic,2),flush=True)
    elif a.mode == "recheck":
        with np.load(file) as f:
            data = f["data"]
        for b in [a.start,a.end-1]:
            for j,n in enumerate(LEVEL):
                np.testing.assert_array_equal(data[b-a.start,0,j],solve(b,0,int(n)))
        print("Bitwise secondary rerun endpoints",file.name)
    else:
        assert 32 <= a.start < a.end <= 192
        rows = []
        for b in range(a.start,a.end):
            rows.append([[solve(b,r,int(n)) for n in LEVEL] for r in range(REPS)])
            if b == a.start or (b+1)%8 == 0:
                print("computed",2160000+b,"elapsed",round(perf_counter()-tic,2),flush=True)
        np.savez_compressed(file,data=rows, starts=2160000+np.arange(a.start,a.end))
        print("saved",file.name,np.shape(rows))
