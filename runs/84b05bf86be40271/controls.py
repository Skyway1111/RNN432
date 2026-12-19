"""Controls on the same backgrounds and on the published family lattice."""
from functools import cache

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre

from az.estimators import lattice
from az.model import SAMPLE_OPS
from iid import classify
from refine import LEVEL, LINE, SETUP, grid


@cache
def point_grid(n, mode):
    x,idx,_,sp,f,hi = grid(n)
    rng = np.random.default_rng([2144000,n])
    work = SETUP+LINE*len(x)
    blocks = []
    for k in range(2,10):
        ids = np.where(idx[:,2]==k)[0]
        count = len(ids)
        if not count:
            continue
        deg = 5 if k>=8 else 2
        if mode == "gauss":
            p,w = roots_legendre(deg)
            t,wt = .5+.5*p,.5*w
        elif mode == "stagger":
            offsets = np.stack([rng.permutation(count) for _ in range(3*deg)],1).reshape(count,3,deg)
            t = (np.arange(deg)+(offsets+.5)/count)/deg
            wt = np.full(deg,1/deg)
        else:
            raise ValueError(mode)
        z = x[ids]
        mass = sp[ids,:,None]
        # Within each *known* true-label interval use the exact conditional CDF.
        v = np.cumsum(mass,axis=1)-mass*(1-t)
        sf = ndtr(-z[:,k,None,None])
        nodes = -ndtri(sf-v*(sf-ndtr(-hi)))
        coeff = mass*f[ids,:,None]*wt
        keys = idx[ids][:,[1,2,0],None]
        blocks.append((k,z,nodes,coeff,keys,ids))
        work += count*(17+272*(k-1)+10+3*deg*(176+272*(9-k)+30))
    return blocks,int(work)


def points(w,n,mode,detail=False,check=False):
    blocks,work = point_grid(n,mode)
    first = np.stack([w.Wh@np.minimum(0.,w.Wi),w.Wh@np.maximum(0.,w.Wi)])
    p = np.empty((110*n,3))
    for k,z,nodes,coeff,keys,ids in blocks:
        h = z[:,0,None]*first[(z[:,0]>0).astype(int)]
        for t in range(1,k):
            h = np.maximum(0.,h+w.Wi*z[:,t,None])@w.Wh.T
        a = np.maximum(0.,h[:,None,None,:]+nodes[...,None]*w.Wi)
        for t in range(k+1,10):
            a = np.maximum(0.,(a.reshape(-1,16)@w.Wh.T).reshape(a.shape)+w.Wi*z[:,t,None,None,None])
        pred = (a.reshape(-1,16)@w.Wo.T).argmax(-1).reshape(nodes.shape)
        p[ids] = np.sum((pred==keys)*coeff,axis=2)
        if check:
            import torch
            from az.model import logits
            inputs = np.broadcast_to(z[:,None,None,:],(*pred.shape,10)).copy()
            inputs[...,k] = nodes
            expected = logits([w],torch.tensor(inputs).reshape(1,-1,10))[0].argmax(-1)
            np.testing.assert_equal(pred,expected.numpy().reshape(pred.shape))
            np.testing.assert_equal(inputs.argsort(-1)[...,-2],np.broadcast_to(keys,pred.shape))
    return (float(p.sum()),work,p) if detail else (float(p.sum()),work)


@cache
def lattice_grid(n):
    per = SAMPLE_OPS+lattice.NODE_FN*lattice.FN
    budget = n*LEVEL
    if budget//per < len(lattice.FAMS):
        x,q = lattice.latin_inputs(budget//per//90)
    else:
        x,q = lattice.inputs(*lattice.strata(budget,per))
    z = np.pad(x.numpy().T,((0,0),(0,(-len(q))%32)))
    return np.ascontiguousarray(z),q.numpy(),len(q)*per


def qmc(w,n,detail=False):
    x,q,work = lattice_grid(n)
    hits = classify(w,x,-1)[0,:len(q)]==q
    p = float(hits.mean())
    return (p,work,hits.reshape(720,-1).mean(1)) if detail else (p,work)


def trial():
    from az.model import load,noisy,NAMES
    from time import process_time
    for b,name in enumerate(NAMES):
        w = noisy(load(name),.002,1,2153650+b)[0]
        for n in (1,8,256):
            q = qmc(w,n)
            assert q==lattice.estimate(w,n*LEVEL), (q,name,n)
            vals = []
            for mode in ("gauss","stagger"):
                point_grid(n,mode)
                t0 = process_time()
                p,c = points(w,n,mode,check=n!=256)
                t = process_time()-t0
                assert 0<=p<=1 and c<=n*LEVEL
                vals.append((round(p,6),round(c/LEVEL/n,3),round(t,5)))
            print(name,n,"qmc",round(q[0],6),"GL and stagger",vals)
    print("Torch: QMC and small point controls matched. CPU",process_time())


if __name__=="__main__":
    trial()
