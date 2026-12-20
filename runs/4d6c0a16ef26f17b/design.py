"""Sealed panels. Do not import the scoring code while forecasting."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from az.native import kernel, F64, INT, I32

D = Path(__file__).resolve().parent
TMP = D/'tmp'
AGES = (16384,65536,1048576)
ARMS = ('clean','noise','cross','out','swap','anti')
METHODS = ('min','pulse','shared','fixed','one2','one3','one5','one7','one9',
           'pack1','pack2','pack3','pack6','trio','stale','sameUnit')
EARLY = ('min/refresh','min/static','min/moving','min/zero','pack6/refresh','pack6/moving',
         'exact/moving','pulse/refresh','one3/refresh','one5/refresh','pack2/refresh')
FLAGS = ('-march=native','-ffp-contract=off','-fno-math-errno')
N = 8192


def unpack(w):
    return w[:16],w[16:272].reshape(16,16),w[272:].reshape(10,16)


def pulse(w):
    a,r,_ = unpack(w)
    h = a.clip(min=0)
    response = []
    for _ in range(9):
        v = r@h
        response.append(-v/a)
        h = v.clip(min=0)
    return np.argsort(np.mean((np.array(response)-1)**2,0),kind='stable')[:2]


def variants(w,j):
    assert w.shape==(432,) and w.dtype==float
    p,q = pulse(w)
    a,r,_ = unpack(w)
    task = [w, w+.004*np.random.default_rng([5643000,j]).normal(size=432), w,w]
    swap = np.zeros_like(r)
    swap[p] = a[p]*r[q]/a[q]-r[p]
    swap[q] = a[q]*r[p]/a[p]-r[q]
    for sign in [1,-1]:
        v = w.copy()
        v[16:272] += sign*swap.ravel()
        task.append(v)
    assert np.all([np.all(t[:16]!=0) and np.isfinite(t).all() for t in task])
    return task


def inputs(j,age,panel,n=N):
    return np.random.default_rng([5642000,j,age,panel]).normal(size=(n,10))


def drives(w,x):
    a,r,_ = unpack(w)
    h = (x[:,0:1]*a).clip(min=0)
    for v in x[:,1:8].T:
        h = (h@r.T+v[:,None]*a).clip(min=0)
    b = h@r.T
    return b,(b+x[:,8:9]*a).clip(min=0)@r.T


def threshold(w,base):
    a = w[:16]
    p = pulse(w)[0]
    t = -base/a
    dist = abs(t)
    dist[:,p] = np.inf
    q = dist.argmin(1)
    rows = np.arange(len(q))
    diff = t[rows,q]-t[:,p]
    change = np.zeros_like(t)
    change[:,p] = -diff*a[p]
    change[rows,q] = diff*a[q]
    u = base+change
    v = base-change
    assert np.isfinite(u).all() and np.isfinite(v).all()
    return (u,v),q


def classify(w,b,old,x):
    fn = kernel(D/'forecast.cpp','panel',(INT,INT,F64,F64,F64,F64,I32,F64),*FLAGS)
    y = np.empty((len(b),len(METHODS)),np.int32)
    s = np.zeros(4*len(METHODS)+3)
    fn(len(b),int(pulse(w)[0]),w,b,old,np.ascontiguousarray(x),y,s)
    assert y.min()>=0 and y.max()<10
    return y.astype(np.uint8),s


def two(w,b,x,z):
    fn = kernel(D/'suffix.cpp','suffix',(INT,INT,F64,F64,F64,F64,I32,I32),*FLAGS)
    y = np.empty((len(b),len(EARLY)),np.int32)
    flags = np.empty_like(y)
    fn(len(b),int(pulse(w)[0]),w,b,np.ascontiguousarray(x),np.ascontiguousarray(z),y,flags)
    assert y.min()>=0 and y.max()<10 and flags.min()>=0 and flags.max()<2
    return y.astype(np.uint8),flags.astype(np.uint8)


def forecast(w,j,x):
    b,old = drives(w,x)
    edits,q = threshold(w,old)
    early,flag = two(w,b,*x[:,8:].T)
    pred,stats,ids = [],[],[]
    for u,v in enumerate(variants(w,j)):
        d = old if u==0 else edits[u-2] if u in (2,3) else drives(v,x)[1]
        p,s = classify(v,d,old,x[:,-1])
        pred.append(p)
        stats.append(s)
        ids.append(pulse(v))
    return np.array(pred),np.array(stats),early,flag,np.array(ids),q.astype(np.uint8)


def digest(arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
