"""CPU trainer and gate assays."""
from ctypes import CDLL, c_int
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.special import ndtr, logsumexp

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
P = 432
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
RNG = np.random.default_rng
step = CDLL(str(CACHE/"recurrent.so")).step
U16 = np.ctypeslib.ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")
step.argtypes = [F32, c_int, c_int, c_int, c_int, F32, c_int, c_int, F32, c_int, U16, F32]
step.restype = None


_rng_lock = Lock()


def init(seed):
    from az.zoo import initialize, flat
    s = np.zeros((3, P), np.float32)
    with _rng_lock:  # torch.random.fork_rng changes process state.
        s[0] = flat(initialize(seed))
    return s


def matrices(w):
    return w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)


def batches(rng, n, b=1024):
    return rng.standard_normal((n, 10, b), dtype=np.float32)


# Adjacent pairs are upper, lower. Frozen and yoked variants read the reference arrays.
PAIRS = ("", "V", "B", "A", "F", "Y", "G", "I", "S", "R", "Z", "H", "J")
NAMES = ["N"]+[a+b for a in PAIRS for b in "UD"]


def advance(s, t, x, mode=0, j=0, block=1, details=False, mask=None, dose=None):
    n, l, b = x.shape
    assert l == 10 and b%128==0 and s.shape == (3, P) and 0<=j<16 and 0<=mode<len(NAMES)
    r = np.empty((n if details else 0, P+128), np.float32)
    if mask is None:
        assert mode not in (9,10,11,12)
        mask = np.empty((n, b//16), np.uint16)
    if dose is None:
        assert mode not in (11,12,13,14,19,20,23,24)
        dose = np.zeros(n, np.float32)
    assert mask.shape==(n,b//16) and dose.shape==(n,)
    step(s, t, n, block, b, x, mode, int(j), r, int(details), mask, dose)
    return r


def prefix(seed, data, t=8192):
    rng = RNG(data)
    s = init(seed)
    for i in range(0,t,256):
        advance(s,i,batches(rng,min(256,t-i)))
    return s


def hidden(w, x):
    a,r,o = matrices(w.astype(float, copy=False))
    h = np.zeros((11,len(x),16))
    for t,v in enumerate(x.T):
        np.maximum(h[t]@r.T+v[:,None]*a,0,out=h[t+1])
    return h, h[-1]@o.T


def candidates(w, x):
    a,r,o = matrices(w.astype(float))
    h,_ = hidden(w,x)
    m = np.maximum.accumulate(np.maximum(x,0),axis=1)
    dm = np.diff(m,axis=1,prepend=0)
    error = ((h[1:]/np.where(a>0,a,1)-dm.T[...,None])**2).mean(axis=(0,1))
    return np.where(a>0,error,np.inf)


def gate(w, x, j):
    a,r,o=matrices(w.astype(float))
    h,z=hidden(w,x)
    m=np.maximum.accumulate(np.maximum(x,0),axis=1)
    dm=np.diff(m,axis=1,prepend=0)
    err=((h[1:]/np.where(a>0,a,1)-dm.T[...,None])**2).mean(axis=(0,1))
    c=np.where(a>0,err,np.inf).argmin() if np.any(a>0) else -1
    threshold=-(h[:-1]@r[j])/(a[j] if a[j] else 1)
    q=ndtr(threshold)-ndtr((m-dm).T)
    y=x.argsort(1,kind="stable")[:,-2]
    win=z.argmax(-1)
    acc=(y==win).mean()
    ce=(logsumexp(z,axis=1)-z[np.arange(len(x)),y]).mean()
    veto=a[j]*(o[:-1,j].mean()-o[9,j])
    return np.array([c,q.mean(),abs(q).mean(),err[j]**.5,acc,ce,veto,-r[j,j],a[j]])
