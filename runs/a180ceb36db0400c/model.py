"""Population order-two projection and an independent anchored residual estimator."""
import ctypes as ct
import hashlib
from functools import cache
from itertools import combinations
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
CACHE.mkdir(exist_ok=True)
FILES = {3: 'small', 10: 'checkpoints'}
STOPS = (0, *(2**i for i in range(10, 21)))
END = STOPS[-1]
NAMES = ('s0', 's1', 's2', 's3', 's4', 'example')


def weights(name, stop=END, n=10):
    prefix = name if name == 'example' else f'{name}.{stop*1024}'
    path = 'models' if name == 'example' else FILES[n]
    with np.load(f'data/{path}.npz') as archive:
        return tuple(archive[prefix+'.'+k] for k in ('Wi','Wh','Wo'))


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def center(x):
    return x-x.mean(-1,keepdims=True)


def norm2(x):
    return np.einsum('...i,...i->...', x, x)


def forward(w, x):
    wi, wh, wo = w
    h = 0
    for j in range(x.shape[-1]):
        h = np.maximum((h @ wh.T if j else 0) + x[...,j,None]*wi, 0)
    return center(h @ wo.T)


def pairs(n):
    return list(combinations(range(n),2))


def align(x):
    y = np.empty(x.size+8)
    i = (-y.ctypes.data//8)%8
    out = y[i:i+x.size].reshape(-1,10,8)
    out[:] = x.reshape(-1,8,10).transpose(0,2,1)
    assert out.ctypes.data%64 == 0
    return out


@cache
def compiled():
    source = HERE/'pairs.cpp'
    lib = CACHE/(hashlib.sha256(source.read_bytes()).hexdigest()+'.so')
    if not lib.exists():
        subprocess.run(['g++','-shared','-fPIC','-O3','-march=native','-ffp-contract=fast',
                        '-std=c++17',str(source),'-o',str(lib)],check=True)
    call = ct.CDLL(str(lib)).evaluate
    p = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    call.argtypes = (p,ct.c_int,p,p,ct.c_int,p,p)
    call.restype = None
    return call


def substitutions(w, y, x=None, grid=None):
    """Each row at anchor y, all single substitutions, then lexicographic pairs."""
    n = y.shape[1]
    k = 0 if grid is None else len(grid)
    if n != 10:
        blocks = [forward(w,y)]
        for m in (1,2):
            for s in combinations(range(n),m):
                xx = y.copy()
                if k:
                    for pt in np.ndindex((k,)*m):
                        xx[:,s] = grid[list(pt)]
                        blocks.append(forward(w,xx))
                else:
                    xx[:,s] = x[:,s]
                    blocks.append(forward(w,xx))
        vals = np.stack(blocks,1)
        return vals.mean(0) if k else vals
    wi, wh, wo = w
    assert wi.shape==(16,) and wh.shape==(16,16) and wo.shape==(10,16)
    m = np.r_[wi,wh.ravel()]
    b = len(y)//8
    empty = np.empty(0)
    if k:
        out = np.zeros((1+10*k+45*k*k,16))
        compiled()(m,b,align(y),empty,k,np.ascontiguousarray(grid),out)
        h = out/len(y)
    else:
        assert x.shape == y.shape
        out = np.empty((b,56,16,8))
        compiled()(m,b,align(y),align(x),0,empty,out)
        h = out.transpose(0,3,1,2).reshape(-1,56,16)
    return center(h @ wo.T)


def anchors(z):
    n = z.shape[-1]
    c = z[:,0]
    u = z[:,1:n+1].sum(1)
    v = z[:,n+1:].sum(1)
    return c, u-(n-1)*c, v-(n-2)*u+((n-1)*(n-2)//2)*c


def sobol(n,bits,seed):
    u = qmc.Sobol(n,seed=seed,scramble=True,bits=52).random_base2(bits)
    return ndtri(u)


def knots(k):
    return np.linspace(-4.5,4.5,k)


def masses(grid):
    """Exact Gaussian integrals of linear interpolation weights. Clamp both tails."""
    d = np.diff(ndtr(grid))
    mom = -np.diff(np.exp(-grid**2/2)/np.sqrt(2*np.pi))
    right = (mom-d*grid[:-1])/np.diff(grid)
    w = np.r_[d-right,ndtr(-grid[-1])] + np.r_[ndtr(grid[0]),right]
    assert np.all(w>0) and abs(w.sum()-1) < 2e-14
    return w


def thin(raw, n, k):
    """Rebuild a coarser table from every other knot, preserving endpoints."""
    assert k%2
    u = raw[1:1+n*k].reshape(n,k,n)[:,::2]
    v = raw[1+n*k:].reshape(-1,k,k,n)[:,::2,::2]
    return np.concatenate([raw[:1],u.reshape(-1,n),v.reshape(-1,n)])


def orthogonal(raw,n,k):
    w = masses(knots(k))
    u = raw[1:1+n*k].reshape(n,k,n)
    v = raw[1+n*k:].reshape(-1,k,k,n)
    u = u-np.einsum('ikd,k->id',u,w)[:,None]
    v = v-np.einsum('ijkd,j->ikd',v,w)[:,None]
    v -= np.einsum('ijkd,k->ijd',v,w)[:,:,None]
    return raw[0], u, v


def lookup(table, x):
    c, u, v = table
    n, k = u.shape[:2]
    q = np.clip((x+4.5)*((k-1)/9),0,k-1)
    ix = np.minimum(q.astype(np.int64),k-2)
    a = q-ix
    z = np.broadcast_to(c, x.shape).copy()
    for i in range(n):
        r = ix[:,i]
        z += u[i,r]*(1-a[:,i,None]) + u[i,r+1]*a[:,i,None]
    out = z.copy()
    for t,(i,j) in enumerate(pairs(n)):
        r,s = ix[:,i],ix[:,j]
        x1,x2 = a[:,i,None], a[:,j,None]
        lo = (1-x2)*v[t,r,s]+x2*v[t,r,s+1]
        hi = (1-x2)*v[t,r+1,s]+x2*v[t,r+1,s+1]
        out += (1-x1)*lo+x1*hi
    return z,out

