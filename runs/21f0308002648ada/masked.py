"""Only rank and bin membership survive inside the top bin. No residual ratios."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtri
from scipy.stats import irwinhall

from az.native import INT,I32,F64,kernel
from common import FLAGS, ROOT, copies, persist
from probe import BLOCK, geometry, learners, order_means
from radius import GAUSS, scores

RULES = "mean order maxHit maxSec maxMin sumHit sumSec sumMin randomSec anti shareMax shareLatin".split()
TARGETS = "delta v5".split()
FIELDS = "n k paid".split()


def lookup(w,x,rank):
    z = scores(w,x)
    y,f = rank[:,1],rank[:,4]
    hit = (z.argmax(-1)==y).astype(float)
    z[:,np.arange(len(x)),f] = -np.inf
    lone = (z.argmax(-1)==y)-hit
    return np.stack([hit,lone],2)


def solve(w,rank,k,q,x0,x1,mode):
    fn = kernel(str(ROOT/"radius.py"),"compact",(INT,INT,I32,I32,F64,F64,F64,F64),*FLAGS)
    z0,z1 = scores(w,x0),scores(w,x1)
    out = np.empty((*z0.shape[:2],6))
    for a,b,r in zip(z0,z1,out):
        fn(len(k),mode,rank,k,q,np.ascontiguousarray(a),np.ascontiguousarray(b),r)
    return out[:,:,:2],out[:,:,2:4],out[:,:,4:6]


class Masked:
    def __init__(self,raw):
        rank,v,f,low,k,mean = geometry(raw)
        active = k>0
        self.rank,self.f,self.k,self.mu = [a[active] for a in (rank,f,k,mean)]
        self.i,self.r = np.where(np.arange(6)<self.k[:,None])
        self.site = self.rank[self.i,4+self.r]
        self.x = raw[active]
        self.x[self.i,self.site] = np.nan
        self.j = self.k[self.i]-self.r

    def node(self,u):
        assert np.all((u>0)&(u<1))
        a = self.x.copy()
        a[self.i,self.site] = ndtri(self.f[self.i]*((5+u)/6))
        return a

    def line(self,w,use_sum,rng=None):
        i,j,k = self.i,self.j,self.k
        if use_sum:
            # S=sum of K ordered uniforms. Best affine predictor of residual at rank j.
            t = 1/np.sqrt(12*k)
            q = np.column_stack([.5-t,.5+t])
            a = j/(k[i]+1)
            shift = 6*j*(k[i]+1-j)*t[i]/((k[i]+1)*(k[i]+2))
            x0,x1 = self.node(a-shift),self.node(a+shift)
        else:
            q = np.array([GAUSS,1-GAUSS])**(1/k[:,None])
            r = j/k[i]
            if rng is not None:
                # Sort only the K-1 active angular uniforms.
                vals = rng.random((len(k),5))
                vals[np.arange(5) >= k[:,None]-1] = 0
                r = np.column_stack([np.ones(len(k)),-np.sort(-vals,axis=1)])[i,self.r]
            x0,x1 = self.node(q[i,0]*r),self.node(q[i,1]*r)
        return solve(w,self.rank,k,np.ascontiguousarray(q),x0,x1,int(use_sum))

    def point(self,w,u):
        b = np.where(np.arange(6)<self.k[:,None], u, 0)
        d = -np.sort(-b,axis=1)
        return lookup(w,self.node(d[self.i,self.r]),self.rank)

    def extra(self,w,rng):
        # Give both controls the most repeated points affordable after prefix reuse.
        k = self.k
        first = np.full(len(k),10)
        np.minimum.at(first,self.i,self.site)
        suffix = 176 + 272*(9-first) + 128
        m = 1 + (6272-2880-128)//suffix
        cost = 2880+128+(m-1)*suffix
        assert np.all((cost<=6272)&(cost+suffix>6272)&(m>=2))
        rows = np.repeat(np.arange(len(k)),m)
        t = np.arange(len(rows)) - np.repeat(np.cumsum(m)-m,m)
        ix, ir = np.where(np.arange(6)<k[rows,None])
        parent = rows[ix]
        rank = self.rank[rows]
        f = self.f[parent]
        q = ((t[ix]+.5)/m[parent])**(1/k[parent])
        linear = q*(k[parent]-ir)/k[parent]
        phase = rng.random((len(k),6))
        sign = rng.choice([-1,1],size=phase.shape)
        u = (phase[rows]+(t/m[rows])[:,None]*sign[rows]) % 1
        u[np.arange(6)>=k[rows,None]] = 0
        latin = -np.sort(-u,axis=1)[ix,ir]
        result = []
        for z in (linear,latin):
            x = self.x[rows]
            x[ix,rank[ix,4+ir]] = ndtri(f*((5+z)/6))
            exact = lookup(w,x,rank)
            result.append(np.add.reduceat(exact,np.cumsum(m)-m,axis=1)/m[None,:,None])
        return *result, m, cost


def batch(w,seed,checking=False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((BLOCK,10))
    b = Masked(x)
    k = b.k
    center = b.x.copy()
    center[b.i,b.site] = b.mu[b.i]
    ordered = center.copy()
    for c in range(2,7):
        subset = np.flatnonzero(k==c)
        ordered[subset[:,None],b.rank[subset,4:4+c]] = order_means(b.f[subset],c)
    hit = lookup(w,center,b.rank)
    order = lookup(w,ordered,b.rank)
    maximum,gm,mm = b.line(w,False)
    total,gs,ms = b.line(w,True)
    rand = b.line(w,False,rng)[0]
    sample = rng.random((len(k),6))
    anti = .5*(b.point(w,sample)+b.point(w,1-sample))
    mx,latin,count,paid = b.extra(w,rng)
    pred = np.stack([hit,order,gm,maximum,mm,gs,total,ms,rand,anti,mx,latin],2)
    assert np.all((pred[:,:,:,0]>=-1e-12)&(pred[:,:,:,0]<=1+1e-12))
    assert np.isfinite(pred).all()
    if checking:
        np.testing.assert_allclose(maximum[:,k==1],total[:,k==1],atol=1e-10)
        np.testing.assert_allclose(gm[:,k==1],gs[:,k==1],atol=1e-10)
        np.testing.assert_allclose(maximum[:,k==1],rand[:,k==1],atol=1e-10)
        # Interpolated minimum need only be below the envelope between nodes.
        # Outside the probes, two correct answers can still miss a loss.
        for method in (3,6):
            print("all/min discrepancy signs",np.bincount(1+np.sign(pred[:,:,method,0]-pred[:,:,method+1,0]).astype(int).ravel()))
    # Both truth vectors independently sample every hidden residual after forecast.
    ref = [b.point(w,rng.random(sample.shape))[:,:,None] for _ in range(2)]
    delta = (pred-hit[:,:,None])*[-1,1]
    truth = (.5*(ref[0]+ref[1])-hit[:,:,None])*[-1,1]
    loss = (pred-ref[0])*(pred-ref[1])
    error = delta-truth
    values = np.stack([delta,error,loss],axis=-1)
    def tab(mask):
        return values[:,mask].sum(1)
    totals = np.stack([tab(slice(None)),tab(k==1),tab(k>1)],1)
    return totals,np.array([len(k),count.sum(),paid.sum(),np.sum(k==1)])


def acquire(kind,lo,hi,blocks):
    w0 = learners(kind)
    key, noise = (5434500,5431000) if kind=="open" else (5434501,5431200)
    t = process_time()
    data = []
    for i in range(lo,hi):
        w = copies(w0[i],i,noise)[:2]
        rows = [batch(w,[key,i,h]) for h in range(blocks)]
        data.append([np.sum(a,0) for a in zip(*rows)])
        if (i+1)%8==0:
            print(i+1,"masked",kind,"CPU",round(process_time()-t,2))
    totals,counts = [np.stack(x) for x in zip(*data)]
    persist(f"masked{kind}{lo}",rules=np.array(RULES),totals=totals,counts=counts,
            starts=np.arange(lo,hi),n=blocks*BLOCK)


def pilot():
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439050)[:2]
    k = np.arange(1,7,dtype=np.int32)
    q = np.column_stack([np.full(6,.25),np.full(6,.75)])
    rank = np.tile(np.arange(10,dtype=np.int32),(6,1))
    p = np.full((1,6,10),-15.)
    p[:,:,1] = 0
    p[:,:,4] = .33-q[:,0]
    r = p.copy()
    r[:,:,4] = .33-q[:,1]
    fn = kernel(str(ROOT/"radius.py"),"compact",(INT,INT,I32,I32,F64,F64,F64,F64),*FLAGS)
    result = np.empty((6,6))
    fn(6,1,rank,k,q,p,r,result)
    np.testing.assert_allclose(result[:,0],1-irwinhall.cdf(.33*k,k),rtol=1e-12)
    np.testing.assert_allclose(result[:,4], result[:,0], atol=1e-12)
    np.testing.assert_allclose(result[:,5], 1-result[:,4], atol=1e-12)
    batch(w,5439051,True)
    t = process_time()
    for i in range(3):
        batch(w,[5439052,i])
    print("Irwin-Hall vs scipy, K=1 equality, minimum and prefix cap checks OK; CPU per 65536", (process_time()-t)/3*4)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        acquire(sys.argv[1],*map(int,sys.argv[2:]))
