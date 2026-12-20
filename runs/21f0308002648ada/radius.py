"""Integrate the unobserved maximum CDF residual, conditioning on lower ratios."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri

from az.native import F64, I32, INT, kernel
from common import FLAGS, ROOT, archive, copies, persist
from probe import BLOCK, forward, geometry, variants

GAUSS = .5 - 1/np.sqrt(12.)
RULES = "center order one iipair strata anti sobol uniform gauss secant trimmed fifth others".split()
FC = ["secant", "fifth", "others", "nearest"]
HITS = "n fixes losses gross predicted right signedTP fixTP lossTP wrongDirection fp fn".split()


def scores(w, x):
    pad = -len(x)%32
    return forward(w, np.pad(x, ((0,pad),(0,0))))[:, :len(x)]


def hits(z, y):
    return (z.argmax(-1) == y).astype(float)


def linear(rank, k, q, a, b):
    fn = kernel(__file__, "linear", (INT,I32,I32,F64,F64,F64,F64), *FLAGS)
    out = np.empty((*a.shape[:2], 9))
    assert rank.shape == (len(k),10) and q.shape == (len(k),4) and a.shape == b.shape
    for low, high, r in zip(a, b, out):
        fn(len(k), rank, k, q, np.ascontiguousarray(low), np.ascontiguousarray(high), r)
    return out


class Ray:
    def __init__(self, x):
        rank, v, f, low, k, mu = geometry(x)
        self.active = k > 0
        self.x = x[self.active]
        self.geom = [b[self.active] for b in (rank, v, f, low, k, mu)]
        self.rank, v, self.f, _, self.k, _ = self.geom
        self.y = self.rank[:,1]
        self.i, self.j = np.where(np.arange(6) < self.k[:,None])
        self.dest = self.i, self.rank[self.i, self.j+4]
        self.q = 6 * ndtr(v[:,4])/self.f - 5
        self.r = (6 * ndtr(self.x[self.dest])/self.f[self.i]-5)/self.q[self.i]

    def inputs(self, u):
        # u is uniform in the mass coordinate q^K. Ratios require no model advice.
        q = np.power(u, 1./self.k)
        x = self.x.copy()
        x[self.dest] = ndtri(self.f[self.i]*(5 + q[self.i]*self.r)/6)
        return x

    def points(self, w, u):
        return hits(scores(w,self.inputs(u)),self.y)

    def secants(self, w, audit=False):
        x0, x1 = self.inputs(GAUSS), self.inputs(1-GAUSS)
        q = np.column_stack([np.array([GAUSS,1-GAUSS,.5])**(1./self.k[:,None]), self.q])
        a, b = scores(w,x0), scores(w,x1)
        forecasts = linear(self.rank, self.k, q, a, b)
        if audit:
            np.testing.assert_array_equal(np.argsort(-x0,1), self.rank)
            np.testing.assert_array_equal(np.argsort(-x1,1), self.rank)
            np.testing.assert_allclose(self.inputs(self.q**self.k), self.x, atol=1e-12, rtol=1e-12)
            np.testing.assert_array_equal(forecasts[:,:,3],.5*(hits(a,self.y)+hits(b,self.y)))
            audit_line(a, b, q, self.rank, self.k, forecasts)
        return forecasts.transpose(2,0,1)


def audit_line(a, b, q, rank, k, forecasts):
    """Independent candidate root partition + midpoint argmax on each cell."""
    for i in range(min(512,len(q))):
        for j in range(len(a)):
            y = rank[i,1]
            low, high = a[j,i], b[j,i]
            dz = (high-low)/(q[i,1]-q[i,0])
            off = low - q[i,0]*dz
            slope = dz[y]-dz
            ind = slope != 0
            cuts = (off[ind]-off[y])/slope[ind]
            cuts = np.sort(np.r_[0., cuts[(cuts>0)&(cuts<1)], 1.])
            pred = (off + .5*(cuts[1:,None]+cuts[:-1,None])*dz).argmax(1) == y
            mass = np.diff(cuts**k[i]) @ pred
            np.testing.assert_allclose(mass,forecasts[j,i,0],atol=1e-11,rtol=0)


def audit_synthetic():
    n = 6
    k = np.arange(1,7,dtype=np.int32)
    rank = np.tile(np.arange(10,dtype=np.int32),(n,1))
    q = np.column_stack([np.array([GAUSS,1-GAUSS,.5])**(1./k[:,None]), np.full(n,.6)])
    z = np.full((2,n,10), -10.)
    z[:,:,1] = 0
    z[:,:,3] = .2-q[:,:2].T
    z[:,:,4] = q[:,:2].T-.7
    f = linear(rank,k,q,z[:1],z[1:])
    np.testing.assert_allclose(f[0,:,0],.7**k-.2**k,atol=1e-13)
    z[:,:,0] = 0
    assert (linear(rank,k,q,z[:1],z[1:])[0,:,0] == 0).all()
    print("synthetic win interval [.2,.7], K=1..6 and earlier-rival constant tie OK")


def row(w, key, audit=False):
    rng = np.random.default_rng(key)
    ray = Ray(rng.standard_normal((BLOCK,10)))
    f = ray.secants(w,audit)
    _, center, _, order, _, _ = variants(ray.x, ray.geom)
    c, o = [hits(scores(w,x), ray.y) for x in (center, order)]
    u,v,h,t = rng.random((4,len(ray.k)))
    ii = .5*(ray.points(w,h)+ray.points(w,t))
    a = ray.points(w,u/2)
    anti = .5*(a+ray.points(w,1-u/2))
    sobol = .5*(a+ray.points(w,.5+u/2))
    strat = .5*(a+ray.points(w,.5+v/2))
    uniform = .5*(ray.points(w,.25)+ray.points(w,.75))
    pred = np.stack([c,o,ray.points(w,.5),ii,strat,anti,sobol,uniform,f[3],f[0],f[8],f[1],f[2]],2)
    assert np.all((pred >= 0)&(pred <= 1))
    # q itself and an independent redraw have independent conditional hit indicators.
    ref0 = hits(scores(w,ray.x),ray.y)
    ref1 = ray.points(w,rng.random(len(ray.k)))
    delta = pred - ((ref0+ref1)/2)[:,:,None]
    error = (pred-ref0[:,:,None])*(pred-ref1[:,:,None])
    base = np.stack([np.ones_like(ref0),ref0,ref1,.5*(ref0-ref1)**2],2)
    z = np.concatenate([base,delta,error],2)
    risk = np.stack([z.sum(1),z[:,ray.k==1].sum(1),z[:,ray.k>1].sum(1)],1)
    # Three-evaluation diagnostic only: predict the sign of a switch from the compressed hit.
    d, g = c-ref0, c[None]-f[4:8]
    def forecast(mask):
        ref, guess = d[:,mask], g[:,:,mask]
        obs = np.stack(np.broadcast_arrays(np.ones_like(ref),ref>0,ref<0,ref!=0,
                     guess!=0,guess==ref,(guess==ref)&(ref!=0),(guess==ref)&(ref>0),
                     (guess==ref)&(ref<0),ref*guess<0,(ref==0)&(guess!=0),(ref!=0)&(guess==0)))
        return obs.sum(-1).transpose(2,1,0)
    flips = np.stack([forecast(slice(None)),forecast(ray.k==1),forecast(ray.k>1)],1)
    return risk, flips


def acquire(lo, hi, blocks, key=5432000):
    w0 = archive()
    t = process_time()
    data = []
    for i in range(lo,hi):
        w = copies(w0[i],i)[:2]
        trials = [row(w,[key,i,b]) for b in range(blocks)]
        data.append([np.sum(r,0) for r in zip(*trials)])
        if (i+1)%8==0:
            print("radius",i+1,"CPU",round(process_time()-t,3))
    risk, flips = [np.stack(a) for a in zip(*data)]
    persist(f"radius{key}_{lo}",rules=np.array(RULES),fc=np.array(FC),hits=np.array(HITS),
            risk=risk,flips=flips,n=blocks*BLOCK,starts=np.arange(lo,hi))


def pilot():
    audit_synthetic()
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439018)[:2]
    a,b = row(w,5439019,True)
    assert a.shape == (2,3,4+2*len(RULES)) and b.shape == (2,3,4,len(HITS))
    np.testing.assert_allclose(a[:,0],a[:,1:].sum(1),atol=1e-9)
    t = process_time()
    for k in range(4):
        row(w,[5439020,k])
    print("512×2 cell partitions OK, CPU per 65536 rows",process_time()-t)


if __name__ == "__main__":
    if sys.argv[1] == "pilot":
        pilot()
    else:
        acquire(*map(int,sys.argv[1:]))
