"""Frozen public layouts and native cost adapters. Only development weights are read."""
import ctypes as ct
import hashlib
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri
from az import field, model, panel
from az.estimators import lattice, refine, rivals, strata
from experiments import conditional_integral as ci

model.th.set_num_threads(1)
D = Path(__file__).resolve().parent
TMP = D / ".cache"
lib = ct.CDLL(str(TMP / "race.so"))
I, P, U = ct.c_int, ct.c_void_p, ct.c_uint64
for f, args in [(lib.measure, [I,I,P,P,P,I,I,P,U,I,P]), (lib.check_pair, [P,P,I]), (lib.decisions, [P,P,I,P])]:
    f.argtypes = args
    f.restype = None
make = runpy.run_path(str(TMP / "points.py"), dict(np=np, ndtr=ndtr, ndtri=ndtri))["make"]
LADDER = (900000 << np.arange(9)).tolist()
JOINT = [2160000*n for n in ci.LEVELS]
NAMES = (*model.NAMES, "2160000", "2160017", "2160041", "2160069", "2160111", "2160191")


def rng(key, *fields):
    assert 5410000 <= key < 5420000
    return np.random.Generator(np.random.PCG64([key, *fields]))


def models():
    bases = np.vstack(([field.pack(model.load(j)) for j in model.NAMES],
                       panel.terminals()[[int(s)-2160000 for s in NAMES[6:]]]))
    z = np.stack([rng(5411000, j).standard_normal(432) for j in range(len(bases))])
    return np.stack([bases, bases+.002*z, bases+.004*z],1).reshape(-1,432).astype(float)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def key(k):
    # Published fixed identity, no candidate search. SplitMix64 is the layout's internal permutation.
    return int(np.random.PCG64([rivals.SEEDS[k],k]).random_raw())


@dataclass
class Job:
    name: str
    mode: int
    x: object
    n: int
    cap: int = 0
    idx: object = None
    seed: int = 0
    tile: int = 8
    paid: int = 0
    valid: int = 0
    padded: int = 0

    def run(self, w, state, reps=1):
        z = np.zeros(11)
        arg = self.x.ctypes.data if isinstance(self.x, np.ndarray) else self.x
        lib.measure(self.mode, self.tile, w.ctypes.data, arg,
                    None if self.idx is None else self.idx.ctypes.data, self.n, self.cap,
                    state.ctypes.data, self.seed, reps, z.ctypes.data)
        z[:3] /= reps
        return z


def padded(x, labels, wt=None):
    n = len(x)
    y = np.zeros((11+int(wt is not None), (n+15)//16*16), np.float32)
    y[:10,:n] = x.T
    y[10,:n] = labels
    y[10,n:] = -1
    if wt is not None:
        y[11,:n] = wt
    return y


def regular(cap, price):
    setup = 272 if price==2488 else 0
    size = (cap-setup)//price
    x,q = (lattice.latin_inputs(size//90) if size<720 else lattice.inputs(*lattice.strata(cap-setup,price)))
    return padded(x.numpy(),q.numpy()), len(q), setup+price*len(q)


def eight_nodes(x, idx, q, g):
    a,b,k = idx.T
    r = np.arange(len(x))
    u = ndtr(x[r,k])
    start = np.c_[u, ndtr(x[r,b]), ndtr(x[r,a])]
    count = np.ones_like(q,int)
    for _ in range(5):
        count[r,(q*q/(count*(count+1))).argmax(1)] += 1
    i,j = np.divmod(np.repeat(np.arange(q.size),count.ravel()),3)
    rank = np.arange(len(i))-(np.cumsum(count.ravel())-count.ravel()).reshape(q.shape)[i,j]
    m = q[i,j]/count[i,j]
    v = x[i].copy()
    v[np.arange(len(i)),k[i]] = ndtri(start[i,j]+(rank+g.random(len(i)))*m*(ci.TOP-u[i]))
    return v,idx[i,np.array([1,2,0])[j]],m/len(x)


def shifted(n, g):
    m = int(np.sqrt(n))
    i = np.arange(720*n)
    z = (i[:,None]*lattice.roberts(10)+g.random(10))%1
    t = betaincinv(8,3,((i%n)//m+z[:,0])/m)
    a = t+(1-t)*np.sqrt(((i%m)+z[:,1])/m)
    b = t+(a-t)*z[:,9]
    x = np.empty_like(z)
    fams = np.array(lattice.FAMS)[i//n]
    x[i[:,None],fams] = np.stack([a,b,t],1)
    x[i[:,None],lattice.FREE[i//n]] = t[:,None]*z[:,2:9]
    return ndtri(x), fams[:,1]


def share(v, label, weight, idx):
    """Block eight trials at a common time. Zeros pad incomplete groups with zero mass."""
    rows = np.c_[v,label,weight].reshape(len(idx),8,12)
    blocks = []
    work = 2048+720*len(idx)
    nominal = work
    for p in range(2,10):
        g = rows[idx[:,2]==p]
        width = 304+288*(p-2)+8*(240+288*(9-p))
        nominal += len(g)*width
        full = np.pad(g, ((0,-len(g)%16),(0,0),(0,0)))
        work += len(full)*width
        for h in full.reshape(-1,16,8,12):
            blocks.append(np.r_[p,8,h[:,0,:p].T.ravel(),h[:,:,p:].transpose(1,2,0).ravel()])
    return np.concatenate(blocks).astype("f"),len(blocks),nominal,work


def flat(grid):
    chunks = []
    charge = 0
    offset = 0
    while offset < len(grid):
        p,b = map(int,grid[offset:offset+2])
        offset += 2
        x = grid[offset:offset+16*p].reshape(p,16).T
        offset += 16*p
        for _ in range(b):
            z = grid[offset:offset+16*(12-p)].reshape(12-p,16)
            offset += z.size
            chunks.append(np.c_[x,z.T])
        charge += 16*(304+288*(p-2)+b*(240+288*(9-p)))
    assert offset==len(grid)
    v = np.concatenate(chunks)
    v = v[v[:,11]>0]
    return padded(v[:,:10],v[:,10],v[:,11]),len(v),charge


def cases(cap, seed=5412000, pilot=False):
    if cap in JOINT:
        n = cap//2160000
        x,idx,q = ci.histories(n,"joint",rng(seed,0,n))
        v,l,m = eight_nodes(x,idx,q,rng(seed,1,n))
        z,blocks,work,physical = share(v,l,m,idx)
        a = padded(v,l,m)
        u,target = shifted(n,rng(seed,2,n))
        lat = padded(u,target)
        return [
            Job("joint",9,x,len(x),cap,idx,paid=24000+720*len(x),valid=len(x)),
            Job("eight",6,z,blocks,paid=work,valid=len(v),padded=physical),
            Job("flat8",2,a,a.shape[1],paid=2048+720*len(x)+2368*len(v),valid=len(v)),
            Job("shift",0,lat,lat.shape[1],paid=3000*len(u),valid=len(u))]
    k = LADDER.index(cap)
    grid = rivals.geometry(k)
    jobs = [Job("rivals",7,grid,len(grid),cap,seed=key(k),valid=len(grid)),
            Job("generated",8,None,len(grid),cap,seed=key(k),valid=len(grid))]
    for name,price in [("lattice",2488),("family",3000),("lattice2",2488)]:
        a,num,work = regular(cap*(2 if name=="lattice2" else 1),price)
        jobs.append(Job(name,0,a,a.shape[1],paid=work,valid=num,padded=work+2368*(a.shape[1]-num)))
    z,idx,work,order,_,num = make(grid,cap,k)
    actual = 272+650*len(grid)+sum(16*int(nb)*(32+(int(p)-2)*272+256+64+
                               int(j)*3*(16+(9-int(p))*272+160+40)) for p,j,nb in idx)
    jobs.append(Job("stagger",12,z,len(idx),idx=idx,paid=work,valid=num,padded=actual))
    if k<4:
        for rule in ("switch","mass","uniform"):
            g,b,work = strata.layout(cap,rule)
            a,num,charge = flat(g)
            assert work==2048+720*(146<<k)+charge
            jobs.append(Job(rule,6,g,b,paid=work,valid=num,padded=work))
            if rule=="switch":
                jobs.append(Job("unshared",2,a,a.shape[1],paid=2048+720*(146<<k)+2368*num,valid=num))
    return jobs
