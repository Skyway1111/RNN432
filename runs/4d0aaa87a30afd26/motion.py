"""Which moving input overturns a win? Exploratory, labeled after observing example and s0."""
import resource
import sys
import time

import numpy as np

from position import ROOT, SAMPLES, at_tie, draw, forward
from report import mean, show
from trial import BOOT, COPIES, HERE, NAMES, NOISE, SIGMAS, load, noisy

GROUPS = ("loss", "toP", "toR", "toOther", "toOld", "upperToP", "lowerToP")
MOVES = ((-1,0),(0,-1),(-1,-1),(1,0),(0,1))


def effects(w, x, tie, q, k):
    """Input contributions to the q-k change along the joint ReLU secants."""
    h = np.zeros((2,len(q),16))
    slopes = []
    for a,b in zip(x.T,tie.T):
        z = h @ w.Wh.T + np.stack([a,b])[...,None]*w.Wi
        h = np.maximum(z,0)
        g = (z[0] > 0).astype(float)
        cross = (z[0] > 0) != (z[1] > 0)
        g[cross] = (h[0,cross]-h[1,cross])/(z[0,cross]-z[1,cross])
        slopes.append(g)
    v = w.Wo[q]-w.Wo[k]
    contribution = np.empty_like(x)
    for t in range(9,-1,-1):
        v *= slopes[t]
        contribution[:,t] = (v @ w.Wi)*(x[:,t]-tie[:,t])
        v = v @ w.Wh
    return contribution


def analyze(w, draw):
    x,p,q,r = draw
    tie,upper,_,_ = at_tie(x,p,q,r)
    out0 = forward(w,tie)
    keep = out0.argmax(1) == q
    x,p,q,r,tie,upper,out0 = [a[keep] for a in (x,p,q,r,tie,upper,out0)]
    out = forward(w,x)
    k = out.argmax(1)
    win = k == q
    j = np.flatnonzero(~win)
    row = np.arange(len(q))
    delta = .75*np.minimum(x[row,p]-x[row,q],x[row,q]-x[row,r])
    terms = effects(w,x[j],tie[j],q[j],k[j])
    u = np.arange(len(j))
    ap,aq = terms[u,p[j]],terms[u,q[j]]
    init = out0[j,q[j]]-out0[j,k[j]]
    np.testing.assert_allclose(ap+aq+init,out[j,q[j]]-out[j,k[j]],atol=1e-9,rtol=1e-10)
    assert ((ap < 0) | (aq < 0)).all()
    mask = np.stack([~win,k==p,k==r,~win & (k!=p) & (k!=r),~win & (q<p) & (k<p),
                     upper & (k==p),~upper & (k==p)])[:,j]
    fields = [np.ones(len(j)),aq >= 0,ap >= 0,(ap < 0) & (aq < 0),ap,aq,init]
    totals = [len(q),len(j)]
    for sp,sq in MOVES:
        other = x.copy()
        other[row,p] += sp*delta
        other[row,q] += sq*delta
        assert (other[row,p] > other[row,q]).all() and (other[row,q] > other[row,r]).all()
        a = forward(w,other)
        ok = a.argmax(1) == q
        fields += [a[j,q[j]] > a[j,k[j]],ok[j]]
        totals += [(ok & ~win).sum(), (~ok & win).sum()]
    return mask.astype(float) @ np.stack(fields).T, np.array(totals)


def run(b):
    name = NAMES[b]
    start = time.perf_counter()
    ws = [noisy(load(name),s,COPIES,NOISE+b) for s in SIGMAS]
    stats, totals = [],[]
    for j in range(COPIES):
        design = draw(COPIES*b+j)
        vals, counts = zip(*(analyze(w[j],design) for w in ws))
        stats.append(vals)
        totals.append(counts)
    cost = [time.process_time(),time.perf_counter()-start,resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("motion_"+name+".npz"), stats=stats, totals=totals, total=cost)
    print("Motion",name,"CPU_s wall_s peak_KiB",*cost,flush=True)


def report():
    dat, curves = [],[]
    for name in NAMES:
        with np.load(HERE/("motion_"+name+".npz")) as z:
            print("Motion",name,"CPU_s wall_s peak_KiB",*z["total"])
            dat.append(z["stats"])
            curves.append(z["totals"])
    stats,totals = np.stack(dat),np.stack(curves)
    bs = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),size=(10000,len(NAMES)))
    weight = np.concatenate([np.ones_like(bs[:1]),bs]).astype(float)
    print("Exploratory after seeing example and s0. Gaussian",SAMPLES,"[root,i] root",ROOT,
          "as for position control, all W0 rows. k actual wrong class. "
          "Joint ReLU secants split the q-k margin change from tie to actual input as Ap+Aq. "
          "These are signed attributions. Input interventions recompute all gates with ranks preserved. "
          "Dose .75*min(M-S,S-T) in original units. Moves in order -p,-q,-both,+p,+q. "
          "The -q and +p arms widen the upper gap equally. -p and +q narrow it equally.")
    print("Move | base N_W0 N_loss loss_rate then full fixes and harms per W0 row for five moves")
    print("Loss | base group count loss_share only_p_harms only_q_harms both_harm mean_Ap mean_Aq mean_initial_margin")
    print("Cure | base group pair and full restoration rates for each move, pair(-q)-pair(+p), pair(-p)-pair(+q)")
    for s,sigma in enumerate(SIGMAS):
        print("Motion sigma",sigma)
        for b,name in enumerate((*NAMES,"all")):
            sl = slice(None) if name == "all" else slice(b,b+1)
            w = weight[:,sl].reshape(len(weight),-1)
            pop = mean(w,totals[sl,:,s].reshape(w.shape[1],-1))
            print("Move",name,int(pop[0,0]),int(pop[0,1]),show(*(pop[:,1:]/pop[:,:1]).T))
            allv = mean(w,stats[sl,:,s].reshape(w.shape[1],len(GROUPS),-1))
            for g,group in enumerate(GROUPS):
                if name != "all" and g >= 5:
                    continue
                vals = allv[:,g]
                v = vals[:,1:]/vals[:,:1]
                print("Loss",name,group,int(vals[0,0]),show(vals[:,0]/pop[:,1],*v[:,:6].T))
                print("Cure",name,group,show(*v[:,6:].T,v[:,8]-v[:,12],v[:,6]-v[:,14]))
    print("Motion report CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        w = noisy(load("s0"),.004,1,900732)[0]
        a,c = analyze(w,draw(1234567))
        np.testing.assert_allclose(a[0],a[1:4].sum(0),atol=1e-10)
        np.testing.assert_allclose(a[1],a[-2:].sum(0),atol=1e-10)
        np.testing.assert_array_equal(a[0,8::2],c[2::2])
        print("Motion checks passed CPU_s",time.process_time(),"peak_KiB",resource.getrusage(0).ru_maxrss)
    elif sys.argv[1] == "--report":
        report()
    else:
        run(int(sys.argv[1]))
