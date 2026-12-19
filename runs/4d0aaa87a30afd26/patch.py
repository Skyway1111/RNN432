"""Independent exploratory replay on cases where both directions restore an earlier pair."""
import resource
import sys
import time

import numpy as np

from bend import decompose
from position import SAMPLES, at_tie, forward
from report import mean, show
from trial import BOOT, COPIES, HERE, NAMES, NOISE, SIGMAS, load, noisy

ROOT = 318222
SUBSETS = ("old", "bothFull", "toR", "other", "peakP", "peakElse")
ARMS = ("all", "onlyP", "omitP", "peak", "largest", "largestScaled", "sham", "scaledSham")


def sample(i):
    x = np.random.default_rng([ROOT,i]).standard_normal((SAMPLES,10))
    r,q,p = x.argsort(1)[:,-3:].T
    old = q < p
    return x[old],p[old],q[old],r[old]


def gaps(w, x):
    h = np.zeros((2,x.shape[1],16))
    out = []
    for values in x[[0,2]].transpose(2,0,1):
        z = h @ w.Wh.T + values[...,None]*w.Wi
        h = np.maximum(z,0)
        out.append(h.mean(0)-np.maximum(z.mean(0),0))
    return np.stack(out,axis=1)


def inject(w, x, p, q, k, local, terms, logits):
    n = np.arange(len(p))
    # Both g and U are indexed by row, time, hidden unit.
    def top(a):
        return np.unravel_index(a.reshape(len(n),160).argmax(1),(10,16))
    t,j = top(terms)
    read = w.Wo.std(0)
    # Order: all, p only, non-p, peak signed, largest activation, largest scaled, two sets of 15 shams.
    h = np.zeros((36,len(n),16))
    targets = (j[None]+np.arange(1,16)[:,None]) % 16
    scale = read[j]/read[targets]
    picks = [(t,j), top(local), top(local*read)]
    for time,value in enumerate(x[1].T):
        h = np.maximum(h @ w.Wh.T + value[:,None]*w.Wi,0)
        h[0] += local[:,time]
        h[1] += local[:,time]*(p==time)[:,None]
        h[2] += local[:,time]*(p!=time)[:,None]
        for a,(when,who) in enumerate(picks,3):
            h[a,n,who] += local[n,time,who]*(when==time)
        dose = local[n,time,j]*(t==time)
        h[np.arange(6,21)[:,None],n,targets] += dose
        h[np.arange(21,36)[:,None],n,targets] += dose*scale
    y = h @ w.Wo.T
    np.testing.assert_allclose(y[0],(logits[0]+logits[2])/2,rtol=1e-10,atol=1e-9)
    def rates(z):
        return np.vstack([z[:6],z[6:21].mean(0),z[21:].mean(0)])
    pair = rates(y[:,n,q] > y[:,n,k])
    full = rates(y.argmax(2) == q)
    predicted = terms[n,t,j]
    actual = (y[3,n,q]-y[3,n,k])-(logits[1,n,q]-logits[1,n,k])
    return t,pair,full,np.stack([actual>0, actual**2, (actual-predicted)**2, predicted, actual])


def analyze(w, panel):
    x,p,q,r = panel
    initial = forward(w,at_tie(x,p,q,r)[0]).argmax(1)
    rows = np.flatnonzero(initial==q)
    wrong = forward(w,x[rows]).argmax(1)
    old = (wrong!=q[rows]) & (wrong<p[rows])
    j,k = rows[old],wrong[old]
    p,q,r = p[j],q[j],r[j]
    inputs = np.stack([x[j]]*3)
    n = np.arange(len(j))
    d = .75*np.minimum(x[j,p]-x[j,q],x[j,q]-x[j,r])
    inputs[0,n,q] -= d
    inputs[2,n,q] += d
    logits,m,_,terms = decompose(w,inputs,p,q,k)
    keep = (m[0]>0) & (m[1]<0) & (m[2]>0)
    if not keep.any():
        return np.zeros((len(SUBSETS),22)),len(j)
    p,q,r,k = [v[keep] for v in (p,q,r,k)]
    inputs,logits = inputs[:,keep],logits[:,keep]
    t,pair,full,detail = inject(w,inputs,p,q,k,gaps(w,inputs),terms[keep],logits)
    both = (logits[0].argmax(1)==q) & (logits[2].argmax(1)==q)
    assert pair[0].all() and full[0,both].all()
    group = np.stack([np.ones(len(p)),both,r==k,r!=k,t==p,t!=p])
    stats = np.vstack([np.ones(len(p)),pair,full,detail])
    return group @ stats.T,len(j)


def run(b):
    start = time.perf_counter()
    name = NAMES[b]
    ws = [noisy(load(name),s,COPIES,NOISE+b) for s in SIGMAS]
    data,counts = [],[]
    for j in range(COPIES):
        panel = sample(COPIES*b+j)
        a,c = zip(*(analyze(w[j],panel) for w in ws))
        data.append(a)
        counts.append(c)
    total = [time.process_time(),time.perf_counter()-start,resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("patch_"+name+".npz"),stats=data,counts=counts,total=total)
    print("Patch",name,"CPU_s wall_s peak_KiB",*total,flush=True)


def report():
    data,counts = [],[]
    for name in NAMES:
        with np.load(HERE/("patch_"+name+".npz")) as z:
            print("Patch",name,"CPU_s wall_s peak_KiB",*z["total"])
            data.append(z["stats"])
            counts.append(z["counts"])
    data,counts = np.stack(data),np.stack(counts)
    bs = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),size=(10000,len(NAMES)))
    weights = np.concatenate([np.ones_like(bs[:1]),bs]).astype(float)
    print("Exploratory post-selection diagnostic only, fresh",SAMPLES,"Gaussian rows/model [root,i]",ROOT,
          "after inspecting the first bend example. On W0 old losses, condition on q beating k at both q±dose "
          "endpoints. Add local U after ReLU at center, replay all later gates. With all local U injected, "
          "every state equals the endpoint mean by induction. Peak = largest positive propagated q-k term. "
          "Largest = largest local U. Scaled magnitude = U*sd(Wo column). Shams average same positive dose "
          "at each of the other 15 units at the peak time in raw or scaled units. These hidden edits may be "
          "off-manifold. Other than all/onlyP/omitP each arm injects at one site. BothFull requires both "
          "endpoint argmax q. peakP and peakElse split by whether the peak is at p.")
    print("Patch rates | base group count fraction_of_old_losses pair restoration then full, order",*ARMS)
    print("Patch delta | paired full peak minus largest, largestScaled, sham, scaledSham. "
          "Peak positive actual pair shift, R² predicted shift vs zero, mean predicted and actual margin shift.")
    for s,sigma in enumerate(SIGMAS):
        print("Patch sigma",sigma)
        for b,name in enumerate((*NAMES,"all")):
            sl = slice(None) if name == "all" else slice(b,b+1)
            w = weights[:,sl].reshape(len(weights),-1)
            vals = mean(w,data[sl,:,s].reshape(w.shape[1],len(SUBSETS),-1))
            count = w @ counts[sl,:,s].ravel()
            for g,label in enumerate(SUBSETS):
                if name!="all" and g>0:
                    continue
                a = vals[:,g]
                z = a[:,1:]/a[:,:1]
                print("Patch rates",name,label,int(a[0,0]),show(a[:,0]/count,*z[:,:16].T))
                print("Patch delta",name,label,show(*(z[:,11]-z[:,j] for j in range(12,16)),z[:,16],
                                                     1-z[:,18]/z[:,17],z[:,19],z[:,20]))
    print("Patch report CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1]=="--check":
        a,n = analyze(noisy(load("s1"),.004,1,900733)[0],sample(1234567))
        assert n >= a[0,0] > 0 and a[0,0] == a[0,1]
        np.testing.assert_allclose(a[0],a[2]+a[3],atol=1e-10)
        print("Patch smoke passed, CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)
    elif sys.argv[1]=="--report":
        report()
    else:
        run(int(sys.argv[1]))
