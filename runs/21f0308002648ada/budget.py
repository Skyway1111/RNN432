"""Exploratory whole-model risk. Fixed arithmetic, randomized outer histories."""
import sys
from time import process_time, perf_counter

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from common import ROOT, archive, copies, persist
from radius import GAUSS, Ray, hits, linear, scores

METHODS = "iid sobol center median gauss uniform minimum secant sharePoint shareMin shareLine".split()
CAP = 2880*np.array([1024,4096,16384])
REF = 2**19
REPS = 8


def minimum(a, b, y, q, k):
    """Interpolate just the two observed worst margins, ignoring rival identity."""
    def margin(logits):
        z = logits.copy()
        target = z[:, np.arange(len(y)), y].copy()
        z[:, np.arange(len(y)), y] = -np.inf
        return target - z.max(2)
    l, h = margin(a), margin(b)
    t = q[:,0] - np.divide(l*(q[:,1]-q[:,0]), h-l, out=np.zeros_like(h), where=h!=l)
    edge = np.clip(t,0,1)**k
    low = hits(a,y)
    high = hits(b,y)
    return np.where(low==high, low, low*edge + high*(1-edge))


def sample(w, key):
    n = CAP[-1]//2880
    g = np.random.default_rng(key)
    t0 = perf_counter()
    iid = g.standard_normal((n,10))
    engine = qmc.Sobol(10, scramble=True, bits=52, rng=g)
    x = ndtri(engine.random_base2(int(np.log2(n))))
    ray = Ray(x)
    geom = ray.geom
    active = ray.active
    one = ray.inputs(.5)
    center = ray.x.copy()
    center[ray.dest] = geom[-1][ray.i]
    q = np.column_stack([np.array([GAUSS,1-GAUSS,.5])**(1./ray.k[:,None]),ray.q])
    g0, g1, s0, s1 = (ray.inputs(u) for u in (GAUSS,1-GAUSS,.25,.75))
    setup = perf_counter()-t0
    direct = hits(scores(w,iid), np.argsort(-iid,1)[:,1])
    old = hits(scores(w,x), np.argsort(-x,1)[:,1])
    a,b = scores(w,g0),scores(w,g1)
    sec = linear(ray.rank,ray.k,q,a,b)[:,:,0]
    gauss = .5*(hits(a,ray.y)+hits(b,ray.y))
    mini = minimum(a,b,ray.y,q,ray.k)
    mid = .5*(hits(scores(w,s0),ray.y)+hits(scores(w,s1),ray.y))
    cen = hits(scores(w,center),ray.y)
    med = hits(scores(w,one),ray.y)
    point = 2880 + 256 + 2880*active
    # Price a single readout, one changed drive, and only later recurrent calls.
    first = np.full(len(ray.k), 10)
    np.minimum.at(first,ray.i,ray.dest[1])
    assert (first<10).all()
    shared = np.full(n,2880+256)
    shared[active] += 176+(9-first)*272
    def fold(z,price):
        if z.shape[1] == len(ray.k):
            u = old.copy()
            u[:,active] = z
        else:
            u = z
        paid = np.cumsum(np.broadcast_to(price,n))
        count = np.searchsorted(paid,CAP,side="right")
        assert (count>0).all() and (paid[count-1]<=CAP).all()
        return np.cumsum(u,axis=1)[:,count-1]/count,paid[count-1],count
    # Gaussian and outer designs are free for direct methods as in dense iid.
    data = [fold(direct,2880),fold(old,2880),fold(cen,3072),fold(med,3072),
            fold(gauss,point),fold(mid,point),fold(mini,point+64*active),fold(sec,point+256*active),
            fold(mid,shared),fold(mini,shared+64*active),fold(sec,shared+256*active)]
    return (*[np.stack(f) for f in zip(*data)], setup, perf_counter()-t0-setup)


def acquire(start, end):
    t = process_time()
    raw = archive()
    data = []
    for i in range(start,end):
        w = copies(raw[i],i)[:2]
        reps = [sample(w,[5433100,i,j]) for j in range(REPS)]
        data.append([np.stack(a) for a in zip(*reps)])
        if (i+1)%8 == 0:
            print(i+1,"global risk CPU",process_time()-t)
    values,cost,rows,setup,measure = [np.stack(x) for x in zip(*data)]
    persist(f"budget{start}",timings=("setup","measure"),methods=np.array(METHODS),caps=CAP,values=values,cost=cost,rows=rows,
            starts=np.arange(start,end),setup=setup,measure=measure)


def reference(start,end):
    from az.panel import choices
    t = process_time()
    raw = archive()
    ref = []
    for i in range(start,end):
        w = copies(raw[i],i)[:2]
        obs = np.zeros((2,2),int)
        for h in range(2):
            rng = np.random.default_rng([5433200,i,h])
            for _ in range(REF//2//32768):
                x = rng.standard_normal((32768,10))
                a, y = choices(w,x)
                obs[:,h] += (a==y).sum(1)
        ref.append(obs)
        if (i+1)%8==0:
            print(i+1,"direct fresh FP64 reference CPU",process_time()-t)
    persist(f"truth{start}",truth=np.stack(ref),n=REF,starts=np.arange(start,end))


def report():
    from report import bands, ratio
    data,ref = [],[]
    for i in range(0,192,48):
        with np.load(ROOT/f"budget{i}.npz") as z:
            np.testing.assert_array_equal(z["methods"],METHODS)
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            assert (z["cost"] <= CAP).all()
            data.append([z[k] for k in ("values","cost","rows","setup","measure")])
        with np.load(ROOT/f"truth{i}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            ref.append(z["truth"])
    pred,cost,rows,setup,measure = [np.concatenate(x) for x in zip(*data)]
    print("\nExploratory whole-accuracy risk. Replicates",REPS,"caps",CAP,"Nref",REF)
    print("Across both models and all rules incl. unused tails, total setup and assay wall s",setup.sum(),measure.sum())
    p = np.concatenate(ref).sum(-1)[:,:,None]/REF
    v = p*(1-p)/(REF-1)
    err = pred - p[:,None,None]
    loss = (err**2).mean(1) - v[:,None]
    ideal = v*REF/(CAP//2880)
    print("Reference RMS SE",np.sqrt(v.mean(0)).ravel(),"mean ideal iid MSE",ideal.mean(0))
    print("MSE / theoretical iid; pointwise 95% over learners, bias and prices. Columns .002 and .004 by cap.")
    for j,name in enumerate(METHODS):
        print(name,"rows",rows[:,:,j].mean((0,1)).round(2),"mean M",cost[:,:,j].mean((0,1))/1e6,
              "bias ×1000",err[:,:,j].mean((0,1))*1000)
        print(ratio(loss[:,j],ideal,5438011))
    print("Whole-model MSE excess in iid units (negative favors first), simultaneous")
    contrasts = {}
    for a,b in (("secant","uniform"),("secant","minimum"),("secant","sobol"),("shareLine","sharePoint"),("shareLine","sobol")):
        diff = (loss[:,METHODS.index(a)]-loss[:,METHODS.index(b)])/ideal.mean(0)
        contrasts[a+" - "+b] = diff.reshape(len(diff),-1)
    bands(contrasts,5438011,"pooled, two scales x three caps",False)


def pilot():
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439040)[:2]
    t = process_time()
    for j in range(3):
        p,c,n,_,_ = sample(w,[5439041,j])
        assert p.shape == (len(METHODS),2,len(CAP)) and (p>=0).all() and (p<=1).all()
        assert (c<=CAP).all() and (n[-1]>=n[7]).all()
    print("global risk pilot CPU per 8", (process_time()-t)/3*REPS)


if __name__ == "__main__":
    {"report":report,"sample":acquire,"reference":reference,"pilot":pilot}[sys.argv[1]](*map(int,sys.argv[2:]))
