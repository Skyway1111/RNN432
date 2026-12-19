"""Exploratory global pure three-input addback, with direct mixed-difference check."""
import ctypes as ct
from functools import cache
from itertools import combinations
import hashlib
import subprocess
from time import process_time

import numpy as np
from model import CACHE,HERE,align,center,forward,knots,masses,norm2,sobol,substitutions,weights


@cache
def kernels():
    src = HERE/'three.cpp'
    sha = hashlib.sha256(src.read_bytes()+(HERE/'pairs.cpp').read_bytes()).hexdigest()
    path = CACHE/(sha+'.so')
    if not path.exists():
        subprocess.run(['g++','-shared','-fPIC','-O3','-march=native','-ffp-contract=fast',
                        '-std=c++17',str(src),'-o',str(path)],check=True)
    lib = ct.CDLL(str(path))
    p = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i = ct.c_int
    lib.summed.argtypes = (p,i,p,p,p)
    lib.tensor.argtypes = (p,i,p,i,i,i,i,p,p)
    lib.interpolate.argtypes = (i,p,p,i,p)
    lib.summed.restype = lib.tensor.restype = lib.interpolate.restype = None
    return lib


def pack(w):
    assert w[0].shape==(16,) and w[1].shape==(16,16) and w[2].shape==(10,16)
    return np.r_[w[0],w[1].ravel()]


def order3(w,x,y,z):
    """Unbiased estimate of sum of pure degree-three terms, given X."""
    assert len(x)%8==0 and x.shape==y.shape and x.shape[1]==10
    agg = np.empty((len(x)//8,16,8))
    kernels().summed(pack(w),len(x)//8,align(y),align(x),agg)
    a = center(agg.transpose(0,2,1).reshape(-1,16) @ w[2].T)
    return a-8*z[:,11:].sum(1)+36*z[:,1:11].sum(1)-120*z[:,0]


def tensor(w,ys,subset,grid):
    k = len(grid)
    assert ys.shape[1:]==(10,8) and 0<=subset[0]<subset[1]<subset[2]<10
    out = np.zeros((k,k,k,16))
    kernels().tensor(pack(w),len(ys),ys,*subset,k,grid,out)
    return center((out @ w[2].T)/(8*len(ys)))


def pure(a,grid):
    m = masses(grid)
    for i in range(3):
        a = a-np.expand_dims(np.tensordot(m,a,axes=(0,i)),i)
    return a


def unit(x,grid):
    k = len(grid)
    return np.clip((x-grid[0])*((k-1)/(grid[-1]-grid[0])),0,np.nextafter(float(k-1),0.))


def add(a,pts,output):
    k = len(a)
    assert a.shape==(k,k,k,10) and pts.shape==(len(output),3) and output.shape[1]==10
    kernels().interpolate(len(output),np.ascontiguousarray(pts),np.ascontiguousarray(a),k,output)


def addbacks(w,x,seeds,bits,k,subsets=None):
    """Stream a triple at a time. The same multilinear function scores all rows."""
    ys = [align(sobol(10,bits,seed)) for seed in seeds]
    grid = np.linspace(-4,4,k)
    coarse = grid[::2]
    pts = [unit(x,g) for g in (grid,coarse)]
    result = {a:np.zeros(x.shape) for a in ('scr0','scr1','halfgrid')}
    digest = hashlib.sha256()
    for s in (combinations(range(10),3) if subsets is None else subsets):
        raw = [tensor(w,y,s,grid) for y in ys]
        for panel,a in enumerate(raw):
            digest.update(a.tobytes())
            add(pure(a,grid),pts[0][:,s],result[f'scr{panel}'])
        c = (raw[0][::2,::2,::2]+raw[1][::2,::2,::2])/2
        add(pure(c,coarse),pts[1][:,s],result['halfgrid'])
    result['H'] = (result['scr0']+result['scr1'])/2
    return result,digest.hexdigest()


def check():
    rng = np.random.default_rng(962050)
    w = weights('s0')
    x,y = rng.normal(size=(2,16,10))
    z = substitutions(w,y,x)
    direct = order3(w,x,y,z)
    exact = np.zeros_like(x)
    for s in combinations(range(10),3):
        for m in range(4):
            for a in combinations(s,m):
                v = y.copy()
                v[:,a] = x[:,a]
                exact += (-1)**(3-m)*forward(w,v)
    np.testing.assert_allclose(direct,exact,atol=1e-9)
    g = knots(5)
    for s in ((0,1,2),(2,6,9),(7,8,9)):
        a = tensor(w,align(y),s,g)
        for key in np.ndindex((5,5,5)):
            v = y.copy()
            v[:,s] = g[list(key)]
            np.testing.assert_allclose(forward(w,v).mean(0),a[key],atol=1e-10)
        p = pure(a,g)
        for i in range(3):
            np.testing.assert_allclose(np.tensordot(masses(g),p,axes=(0,i)),0,atol=1e-11)
        out = np.zeros_like(x)
        pts = unit(x,g)[:,s]
        add(p,pts,out)
        from scipy.interpolate import interpn
        np.testing.assert_allclose(out,interpn((g,g,g),p,x[:,s]),atol=1e-10)
    print('C++ all 120 triple differences vs independent 960 forwards, tensors, integration, interpolation OK')
    x,y = rng.normal(size=(2,8192,10))
    y0 = process_time()
    a = order3(w,x,y,substitutions(w,y,x))
    print('8192 direct CPU',process_time()-y0,'RMS',np.sqrt(np.mean(a*a)))
    chosen = list(combinations(range(10),3))[::10]
    for k in (25,33):
        y0 = process_time()
        h,_ = addbacks(w,x,[962051,962052],8,k,chosen)
        print(k,'12 triples dev CPU',process_time()-y0,
              'scramble/signal RMS',np.sqrt(norm2(h['scr0']-h['H']).mean()/norm2(h['H']).mean()))


if __name__=='__main__':
    check()
