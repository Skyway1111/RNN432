"""Do both directions fix the same loss? Localize the bend by an exact midpoint identity."""
import resource
import sys
import time

import numpy as np

from position import SAMPLES, at_tie, forward
from report import mean, show
from trial import BOOT, COPIES, HERE, NAMES, NOISE, SIGMAS, load, noisy

ROOT = 318221
GROUPS = ("all", "toP", "old", "oldR", "oldOther", "rest")


def decompose(w, x, p, q, k):
    row = np.arange(len(q))
    z_path = []
    h = np.zeros((3,len(q),16))
    for v in x.transpose(2,0,1):
        z = h @ w.Wh.T + v[...,None]*w.Wi
        z_path.append(z)
        h = np.maximum(z,0)
    logits = h @ w.Wo.T
    margin = logits[:,row,q]-logits[:,row,k]
    v = w.Wo[q]-w.Wo[k]
    terms = np.empty((len(q),10,16))
    for t in range(9,-1,-1):
        a,b,c = z_path[t]
        mid = (a+c)/2
        # Jensen gap from this gate alone. Others travel through its secant.
        gap = np.where((a>0) != (c>0),np.minimum(abs(a),abs(c))/2,0.)
        terms[:,t] = v*gap
        cross = (mid>0) != (b>0)
        g = (b>0).astype(float)
        g[cross] = (np.maximum(mid[cross],0)-np.maximum(b[cross],0))/(mid[cross]-b[cross])
        v = (v*g) @ w.Wh
    defect = (margin[0]+margin[2])/2-margin[1]
    np.testing.assert_allclose(terms.sum((1,2)),defect,atol=1e-9,rtol=1e-9)
    return logits,margin,defect,terms


def analyze(w, x, ranks):
    p,q,r = ranks
    tie = at_tie(x,p,q,r)[0]
    init = forward(w,tie).argmax(1) == q
    j = np.flatnonzero(init)
    pred = forward(w,x[j]).argmax(1)
    lost = pred != q[j]
    j,k = j[lost],pred[lost]
    p,q,r = p[j],q[j],r[j]
    data = np.stack([x[j]]*3)
    n = np.arange(len(j))
    delta = .75*np.minimum(x[j,p]-x[j,q],x[j,q]-x[j,r])
    data[0,n,q] -= delta
    data[2,n,q] += delta
    assert (data[0,n,q]>x[j,r]).all() and (data[2,n,q]<x[j,p]).all()
    logits,m,gap,unit = decompose(w,data,p,q,k)
    assert np.array_equal(logits[1].argmax(1),k)
    left,right = m[0]>0,m[2]>0
    both = left & right & (m[1] < 0)
    full = both & (logits[0].argmax(1)==q) & (logits[2].argmax(1)==q)
    old = (k < p) & (q < p)
    groups = np.stack([np.ones(len(q),bool), k==p, old, old & (k==r), old & (k!=r), ~old & (k!=p)])
    assert (gap[both] > 0).all()
    t = np.arange(10)
    step = unit.sum(2)
    peak = unit.reshape(len(k),160).argmax(1)//16
    fields = [np.ones(len(j)),left,right,both,full,both*gap,both*step[n,q],both*step[n,p],
              both*(step*((t>q[:,None]) & (t<p[:,None]))).sum(1),
              both*(step*(t>np.maximum(p,q)[:,None])).sum(1),both*(peak==q),both*(peak==p),
              both*(abs(unit).sum((1,2)))]
    sample = None
    example = np.flatnonzero(full & old & (k==r))
    if len(example):
        a = example[0]
        target = np.unravel_index(unit[a].argmax(),unit[a].shape)
        sample = dict(index=j[a], p=p[a],q=q[a],r=r[a],x=x[j[a]],delta=delta[a],margins=m[:,a],
                      step=step[a],largest=target,largest_contribution=unit[a][target])
    return groups.astype(float) @ np.stack(fields).T, sample


def draw(i):
    x = np.random.default_rng([ROOT,i]).standard_normal((SAMPLES,10))
    return x,x.argsort(1)[:,-1:-4:-1].T


def run(b):
    name = NAMES[b]
    start = time.perf_counter()
    ws = [noisy(load(name),s,COPIES,NOISE+b) for s in SIGMAS]
    data,example = [],{}
    for j in range(COPIES):
        x,rank = draw(COPIES*b+j)
        vals = []
        for s,w in enumerate(ws):
            v,record = analyze(w[j],x,rank)
            vals.append(v)
            if not example and record:
                example = dict(copy=j,sigmaIndex=s,**record)
        data.append(vals)
    cost = [time.process_time(),time.perf_counter()-start,resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("bend_"+name+".npz"),stats=data,total=cost,**example)
    print("Bend",name,"CPU_s wall_s peak_KiB",*cost,flush=True)


def report():
    import torch
    from az.model import logits
    print("Exploratory after inspecting example motion. New Gaussian panel",SAMPLES,"[root,i] root",ROOT,
          "all W0 losses. Lower and raise q alone, dose .75*min(M-S,S-T). "
          "Both means strict wins against k on both sides of a strict loss at center. Full requires both argmax q. "
          "Local Jensen defect U_t=(ReLU(z-)+ReLU(z+))/2-ReLU((z-+z+)/2). "
          "J(h_t)=U_t+G_t Wh J(h_prev), where G is the ReLU secant from center to endpoint mean preactivation. "
          "Summing each U_t through later secants and the q-k readout gives the exact midpoint margin defect J.")
    data = []
    for b,name in enumerate(NAMES):
        with np.load(HERE/("bend_"+name+".npz")) as z:
            print("Bend",name,"CPU_s wall_s peak_KiB",*z["total"])
            data.append(z["stats"])
            if "index" in z:
                print("Torch checked first full oldR example",name,{k:z[k].tolist() for k in z.files
                                                                      if k not in ("stats","total")})
                j,s = int(z["copy"]),int(z["sigmaIndex"])
                w = noisy(load(name),SIGMAS[s],j+1,NOISE+b)[j]
                p,q,r = map(int,(z["p"],z["q"],z["r"]))
                x = np.stack([z["x"]]*3)
                x[:,q] += np.array([-1,0,1])*z["delta"]
                np.testing.assert_array_equal(x.argsort(1)[:,-3:],np.tile([r,q,p],(3,1)))
                y = logits([w],torch.from_numpy(x[None]))[0].numpy()
                np.testing.assert_array_equal(y.argmax(1),[q,r,q])
                np.testing.assert_allclose(y[:,q]-y[:,r],z["margins"],atol=1e-10)
    data = np.stack(data)
    bs = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),size=(10000,len(NAMES)))
    weights = np.concatenate([np.ones_like(bs[:1]),bs]).astype(float)
    print("Bend rates | base group losses left right both full. For both only: signed shares J from q,p,between,after "
          "(after = later than both q,p), fraction largest positive term at q,p and sum absolute / J.")
    for s,sigma in enumerate(SIGMAS):
        print("Bend sigma",sigma)
        for b,name in enumerate((*NAMES,"all")):
            sl = slice(None) if name == "all" else slice(b,b+1)
            w = weights[:,sl].reshape(len(weights),-1)
            a = mean(w,data[sl,:,s].reshape(w.shape[1],len(GROUPS),-1))
            for g,group in enumerate(GROUPS):
                if name != "all" and group not in ("all","toP","old","oldR"):
                    continue
                z = a[:,g]
                with np.errstate(invalid="ignore",divide="ignore"):
                    print("Bend rates",name,group,int(z[0,0]),show(*(z[:,1:5]/z[:,:1]).T,
                          *(z[:,6:10]/z[:,5:6]).T,*(z[:,10:12]/z[:,3:4]).T,z[:,12]/z[:,5]))
    print("Bend report CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        a,record = analyze(noisy(load("s1"),.004,1,900733)[0],*draw(1234567))
        np.testing.assert_allclose(a[0],a[1]+a[2]+a[-1],atol=1e-9)
        np.testing.assert_allclose(a[:,5],a[:,6:10].sum(1),atol=1e-9)
        print("Bend smoke passed, CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)
    elif sys.argv[1] == "--report":
        report()
    else:
        run(int(sys.argv[1]))
