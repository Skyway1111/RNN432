"""Exploratory rank-selected control for the attribution on selected losses."""
import resource
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri

from trial import BOOT, COPIES, HERE, NAMES, NOISE, SIGMAS, load, noisy
from report import ci, mean, show

ROOT, SAMPLES = 318219, 1 << 16
SUBSETS = ("all", "W0", "lowerW0", "upperW0")
EDITS = ("shrink", "removeC", "removeI", "impulse", "equalC", "equalI", "equalImpulse")


def draw(i):
    x = np.random.default_rng([ROOT, i]).standard_normal((SAMPLES, 10))
    r, q, p = x.argsort(1)[:, -3:].T
    return x,p,q,r


def at_tie(high,p,q,r):
    n = np.arange(len(p))
    a,b,c = [-np.log(ndtr(-high[n,j])) for j in (p,q,r)]
    upper = a-b < b-c
    d = np.minimum(a-b,b-c)
    tie = high.copy()
    tie[n,q] = np.where(upper,-ndtri(np.exp(d-b)),high[n,r])
    tie[n,p] = np.where(upper,tie[n,q],-ndtri(np.exp(2*d-a)))
    return tie,upper,a,b


def natural(i):
    x,p,q,r = draw(i)
    old = (p > q) & (p > r)
    high = x[old]
    p,q,r = p[old],q[old],r[old]
    n = np.arange(len(p))
    tie,upper,a,b = at_tie(high,p,q,r)
    low = high.copy()
    low[n,p] = -ndtri(np.exp(-b-.25*(a-b)))
    assert np.all((low[n,p] > high[n,q]) & (low[n,p] < high[n,p]))
    other = np.stack([high,low])
    other[:,n,q], other[:,n,r] = other[:,n,r].copy(), other[:,n,q].copy()
    return np.stack([high,low,*other,tie]), n,p,q,r,upper


def forward(w, x):
    y = np.empty_like(x)
    for t in range(0, len(x), 8192):
        a = x[t:t+8192]
        h = np.maximum(0, a[:, :1]*w.Wi)
        for v in a[:, 1:].T:
            z = h @ w.Wh.T
            z += v[:, None]*w.Wi
            h = np.maximum(z, 0, out=z)
        y[t:t+8192] = h @ w.Wo.T
    return y


def analyze(w, design):
    x,n,p,q,r,upper = design
    y = forward(w, x.reshape(-1, 10)).reshape(x.shape)
    a,b,c,d,_ = y[:,n,q] - y[:,n,r]
    da, db = a-b, c-d
    drift, inter = (da+db)/2, (da-db)/2
    response = forward(w, np.eye(10))
    pred = (x[0,n,p]-x[1,n,p])*(response[p,q]-response[p,r])
    won = y[-1].argmax(1) == q
    groups = np.stack([np.ones_like(won), won, won & ~upper, won & upper])
    correct = y[0].argmax(1) == q
    fields = [np.ones(len(n)), ~correct, y[0].argmax(1) == r, a < 0, da*db > 0, drift**2, inter**2,
              drift*pred > 0, (drift-pred)**2, pred*drift, pred**2, drift, inter]
    mag = np.minimum(abs(drift), abs(inter))
    def edit(delta):
        out = y[0].copy()
        out[n,q] -= delta/2
        out[n,r] += delta/2
        return out.argmax(1) == q
    for hit in (y[1].argmax(1) == q, edit(drift), edit(inter), edit(pred),
                *(edit(np.copysign(mag,z)) for z in (drift,inter,pred))):
        fields += [hit & ~correct, ~hit & correct]
    return groups.astype(float) @ np.stack(fields).T


def run(b):
    name = NAMES[b]
    start = time.perf_counter()
    ws = [noisy(load(name),s,COPIES,NOISE+b) for s in SIGMAS]
    data = []
    for j in range(COPIES):
        design = natural(COPIES*b+j)
        data.append([analyze(w[j],design) for w in ws])
    cost = [time.process_time(),time.perf_counter()-start,resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("position_"+name+".npz"),stats=data,total=cost)
    print("Position",name,"CPU_s wall_s peak_KiB",*cost,flush=True)


def report():
    dat = []
    for name in NAMES:
        with np.load(HERE/("position_"+name+".npz")) as z:
            print("Position",name,"CPU_s wall_s peak_KiB",*z["total"])
            dat.append(z["stats"])
    allrows = np.stack(dat)
    bs = np.random.default_rng(BOOT).multinomial(COPIES,np.full(COPIES,1/COPIES),size=(10000,len(NAMES)))
    weight = np.concatenate([np.ones_like(bs[:1]),bs]).astype(float)
    print("Exploratory, registered after seeing the example. Fresh natural Gaussian rows",SAMPLES,
          "per direction, [root,i] root",ROOT,"paired across sigma. Select q,r<p by ranks alone. "
          "W0 additionally requires q winning at its nearest tie. k=r fixed even if the network chooses another position. "
          "Quarter-gap shrink and old swap as above. C and I are effects on q-r. Impulse predicts C by "
          "(M-Mshrink)*(lq(e_p)-lr(e_p)), the limiting slope as M grows by homogeneity. "
          "Remove predicted or actual components by opposite half-edits to high logits q,r. "
          "Equal: use each sign with min(|C|,|I|) for identical per-row edit norm. Count full decisions.")
    print("Pos | base group count highError toR_share pairError sameSign_dA_dB E[C²]/E[C²+I²] "
          "impulse_sign_accuracy_vs_C R²_vs_zero cosine mean_C mean_I")
    print("Edit | fixes and harms as fractions of the group followed by net gain x1000 and pointwise paired 95% intervals.")
    print("Diff | raw and equal-norm C minus I gains x1000, equal C minus equal impulse gain x1000.")
    for s,sigma in enumerate(SIGMAS):
        print("Position sigma",sigma)
        for b,name in enumerate((*NAMES,"all")):
            sl = slice(None) if name == "all" else slice(b,b+1)
            w = weight[:,sl].reshape(len(weight),-1)
            raw = allrows[sl,:,s].reshape(w.shape[1],len(SUBSETS),-1)
            vals = mean(w,raw)
            for g,group in enumerate(SUBSETS):
                if name != "all" and g > 1:
                    continue
                count = vals[0,g,0]
                v = vals[:,g]/vals[:,g,:1]
                _,err,to_r,pair,agree,c2,i2,sign,resid,cross,p2,c,i = v[:,:13].T
                print("Pos",name,group,int(count),show(err,to_r/err,pair,agree,c2/(c2+i2),
                      sign,1-resid/c2,cross/np.sqrt(c2*p2),c,i))
                plus,minus = v[:,13::2], v[:,14::2]
                gain = (plus-minus)*1000
                for k,method in enumerate(EDITS):
                    print("Edit",name,group,method,f"{plus[0,k]:.7f}",f"{minus[0,k]:.7f}",ci(gain[:,k]))
                print("Diff",name,group,show(gain[:,1]-gain[:,2],gain[:,4]-gain[:,5],gain[:,4]-gain[:,6]))
    print("Position report CPU_s peak_KiB",time.process_time(),resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        from az.model import logits
        import torch
        x,n,p,q,r,u = design = natural(1234567)
        w = load("example")
        np.testing.assert_array_equal(x[0].argsort(1),x[1].argsort(1))
        np.testing.assert_array_equal(x[-1,n,q],np.where(u,x[-1,n,p],x[-1,n,r]))
        expected = logits([w],torch.from_numpy(x[0,:512][None]))[0].numpy()
        np.testing.assert_allclose(forward(w,x[0,:512]),expected,atol=1e-10)
        stats = analyze(w,design)
        np.testing.assert_allclose(stats[1],stats[2]+stats[3],rtol=1e-10,atol=1e-10)
        print("Position checks passed, CPU_s",time.process_time(),"peak_KiB",resource.getrusage(0).ru_maxrss)
    elif sys.argv[1] == "--report":
        report()
    else:
        run(int(sys.argv[1]))
