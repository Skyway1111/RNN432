"""Reverse ablation. Quantize the refined measure, holding its integration weights fixed."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from time import process_time
import sys

import numpy as np
from scipy.special import betainc, betaincinv, ndtr, ndtri, roots_jacobi

from refine import LAYOUT, LEVEL, balance, grid, sweep
from study import ALT, CACHE, COPIES, FULL, NREF, ROOT, digest, model_id, panel, read
from az.model import NAMES, load, noisy

FLAGS = ("F","D","Z","Y","L","P","FDZ","YL","FDZYL","FDZYLP")
SEEDS = (LAYOUT,*ALT[:3])
ALPHA = 1/np.sqrt(7)
CORNERS = ((1-ALPHA)*np.arange(1,6)/6+
           ALPHA*(np.arange(1,6)>np.arange(6)[:,None]))


def old_marginal(key):
    order,power = {"F":(6,1.5),"D":(7,1.3),"Z":(6,1.3),"Y":(6,1.)}[key]
    r,w = roots_jacobi(order,0,power-1)
    return ((1+r)/2)**power,w/w.sum()


def project(key,u):
    nodes,w = old_marginal(key)
    return nodes[np.searchsorted(w.cumsum()[:-1],u)]


@lru_cache(16)
def rule(seed,flags):
    n = 256
    x,idx,w,size,_,hi = grid(n,seed)
    m = len(x)
    h = np.arange(m)
    u = ndtr(x)/ndtr(hi)
    free = (-u).argsort(1)
    i,j,k = idx.T
    free = free[(free!=i[:,None])&(free!=j[:,None])&(free!=k[:,None])].reshape(m,7)
    free = free[:,[0,1,6,5,4,3,2]]
    original = u[h[:,None],free]
    f = original[:,0]
    y = original[:,1]/f
    low = original[:,2:]/original[:,1,None]
    d = size[:,1]
    z = size[:,0]/(1-d)
    if "F" in flags:
        f = betaincinv(7,4,project("F",betainc(7,4,f)))
    if "D" in flags:
        d = 1-np.sqrt(1-project("D",d*(2-d)))
    if "Z" in flags:
        z = project("Z",z)
    if "Y" in flags:
        y = project("Y",y**6)**(1/6)
    if "L" in flags:
        # Nearest old spacing vector. By exchangeability each of the six choices has mass 1/6.
        spacing = np.diff(low,axis=1,prepend=0.,append=1.)
        low = CORNERS[spacing.argmax(1)]
    if "P" in flags:
        # Recover the unique affine permutation modulo 7 through the first two assigned slots.
        a = (free<free[:,0,None]).sum(1)
        b = (free<free[:,1,None]).sum(1)
        order = (a[:,None]+(b-a)[:,None]*np.arange(7))%7
        new = np.take_along_axis(np.sort(free,1),order,1)
        assert np.all(new[:,:2]==free[:,:2])
        free = new
    v = (1-d)*z
    sp = np.column_stack([v,d,1-v-d])
    u[h[:,None],idx] = np.column_stack([f+(1-f)*(v+d),f+(1-f)*v,f])
    u[h[:,None],free] = f[:,None]*np.column_stack([np.ones(m),y,y[:,None]*low])
    return ndtri(u*ndtr(hi)),idx,w,balance(idx,w,sp,n),hi


def predict(w,seed):
    out = []
    for mask in FLAGS:
        x,idx,wm,f,hi = rule(seed,mask)
        a = sweep(w,x,idx,hi)
        out.append((np.sum(f*a[:,:3]),wm@a[:,:3].sum(1)))
    return out


def absolute():
    print("Analytic marginal checks independent of W. True law vs replacing the five lowest CDFs by old corners.")
    for r in (1.5,2.,2.5,3.):
        t = ndtr(-r)
        prob = betainc(6,5,np.minimum(1.,t/CORNERS[:,0])).mean()
        print(f"Pr(min < -{r}) true {1-(1-t)**10:.8g} projected {prob:.8g}")
    for k in (128,512):
        v,w = roots_jacobi(k,4,5)
        y = .5*(1+v)
        w /= w.sum()
        a = ndtri(y)
        m = np.exp(-.5*a*a)/np.sqrt(2*np.pi)/y
        x = ndtri(y[:,None,None]*CORNERS)
        print("Jacobi",k,"moments of a random bottom-five value E[X],E[X²] true and projected",
              np.array([w@(-m),w@(1-a*m),w@x.mean((1,2)),w@(x*x).mean((1,2))]))
    f,w = old_marginal("F")
    d,b = old_marginal("D")
    z,a = old_marginal("Z")
    weights = w[:,None,None]*b[None,:,None]*a[None,None,:]
    f = betaincinv(7,4,f)[:,None,None]
    d = (1-np.sqrt(1-d))[None,:,None]
    v = z[None,None,:]*(1-d)
    threshold = (.5-f)/(1-f)
    s = v*(v<threshold)+np.clip(threshold-v,0,d)+(1-v-d)*(v+d<threshold)
    t = np.clip(threshold,0,v)+(1-v)*(v<threshold)
    print("Negative S,T,U true",np.array([11,56,176])/1024,"old independent product",
          [(weights*m).sum() for m in (s,t,f<.5)])
    print("Smallest normalized earlier gap, Pr(smaller)",d.min(),1-(1-d.min())**2)


def trial():
    w = noisy(load("example"),.002,1,2155410)[0]
    a,idx,wm,f,hi = rule(LAYOUT,"")
    b = grid(256)
    print("Max unchanged coordinate and coefficient error",np.max(abs(a-b[0])),np.max(abs(f-b[4])))
    assert np.allclose(a,b[0],rtol=0,atol=2e-10)
    assert np.allclose(f,b[4],rtol=0,atol=2e-16)
    absolute()
    print("Dev",predict(w,LAYOUT))


def forecast():
    ws = [w for g in range(2) for b in range(6) for w in panel(g,b)[:FULL]]
    data = dict(model=np.array([model_id(w) for w in ws]))
    series = []
    for seed in SEEDS:
        rule.cache_clear()
        for mask in FLAGS:
            rule(seed,mask)
        with ThreadPoolExecutor(max_workers=2) as pool:
            series.append(list(pool.map(lambda w:predict(w,seed),ws)))
        print(seed,"CPU",round(process_time(),3),flush=True)
    data["both"] = np.array(series)
    np.savez_compressed(ROOT/"coarse.npz",**data)
    print("Coarsening SHA",digest(data))


def report():
    data = read(ROOT/"coarse.npz")
    p,o = (read(ROOT/f"{k}.npz") for k in ("forecast","observed"))
    ids = np.arange(12*COPIES).reshape(12,COPIES)[:,:FULL].ravel()
    np.testing.assert_equal(data["model"],p["model"][ids])
    assert np.isfinite(data["both"]).all()
    print("Coarsening SHA",digest(data))
    absolute()
    base = np.vstack((p["forecast"][ids,-1,0,0],p["layout"][:-6,:3,-1,0].T))
    assert base.shape==data["both"].shape[:2]
    rng = np.random.default_rng(2144300)
    for g in range(2):
        sl = slice(g*6*FULL,(g+1)*6*FULL)
        y = o["hist"][ids[sl],:,1].sum((1,2))/NREF
        v = y*(1-y)*NREF/(NREF-1)
        a = data["both"][:,sl]
        e = a[:,:,:,0]-base[:,sl,None]
        change = 1000*e.mean(0)
        boot = 0.
        for row in np.split(change,6):
            boot += (rng.multinomial(FULL,np.full(FULL,1/FULL),20000)@row)/(FULL*6)
        lim = np.quantile(boot,[.025,.975],axis=0)
        print("sigma",(.002,.004)[g],"first",FULL,"copies/base. n=256 mean Δ ×1e3 and 95% CI vs new, by layout, bias calibrated/raw, calibrated corrected MSE/full iid.")
        print("New layout biases ×1000",1000*(base[:,sl]-y).mean(1))
        for h,key in enumerate(FLAGS):
            err = a[:,:,h]-y[None,:,None]
            ratio = ((err[:,:,0]**2).mean()-v.mean()/NREF)*80000/v.mean()
            print(key,np.round([change[:,h].mean(),*lim[:,h]],4),
                  np.round(1000*e[:,:,h].mean(1),4),np.round(1000*err.mean((0,1)),4),round(ratio,4))


if __name__=="__main__":
    {"trial":trial,"forecast":forecast,"report":report}[sys.argv[1]]()
    print("CPU",process_time())
