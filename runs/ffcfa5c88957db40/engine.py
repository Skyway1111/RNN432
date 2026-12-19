"""Simulation, exact Gaussian pair masses and boundary probes."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
CACHE.mkdir(exist_ok=True)
I = ct.c_int
D, C = (np.ctypeslib.ndpointer(t, flags='C_CONTIGUOUS') for t in (np.float64,np.int8))


def library(name, *flags):
    src = HERE/f'{name}.cpp'
    obj = CACHE/f'{name}.so'
    dependencies = (src, HERE/'kernel.cpp') if name in ('couple','challenge') else (src,)
    if not obj.exists() or obj.stat().st_mtime_ns < max(p.stat().st_mtime_ns for p in dependencies):
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',
                        *flags,src,'-o',obj], check=True)
    return ct.CDLL(str(obj))


_evolve = library('kernel', '-ffast-math', '-fopenmp-simd', '-mprefer-vector-width=512').evolve
_evolve.argtypes = (I,I,I,D,D,C,D)
_evolve.restype = None


@lru_cache(maxsize=64)
def schedule(t,n):
    u = t+np.arange(n)
    lr = .02*np.minimum(u/16384,1)*np.maximum(.01,.01**(2*u/2**20))
    return np.column_stack((lr,1/(1-.9**(u+1)),1/(1-.999**(u+1))))


def draw(rng,steps,pools=1):
    return rng.normal(size=(steps,pools,3,1024))


def evolve(state,t,x,route=None):
    n,k,a,b = x.shape
    assert (a,b)==(3,1024) and k in (1,2)
    if route is None:
        assert k == 1
        route = np.ones((*state.shape[:-2],n,32),np.int8)
    state = np.array(np.broadcast_to(state,(*route.shape[:-2],3,32)), order='C', copy=True)
    assert route.shape[-2:] == (n,32)
    _evolve(state.size//96,n,k,state,x,np.ascontiguousarray(route,np.int8),schedule(t,n))
    assert np.isfinite(state).all()
    return state


def prefix(init,rng,age):
    state = np.stack([init,np.zeros(32),np.zeros(32)])
    for t in range(0,age,128):
        state=evolve(state,t,draw(rng,min(128,age-t)))
    return state


_sphere = library('sphere')
_pairs = _sphere.pairs
_pairs.argtypes = (I,D,D,D)
_pairs.restype = None
_edge = _sphere.edges
_edge.argtypes = (I,D,D)
_edge.restype = I


def pairs(left,right):
    a,b = np.broadcast_arrays(left,right)
    out = np.zeros((*a.shape[:-1],8,3,3,3))  # region, truth, left, right
    _pairs(a.size//32,np.ascontiguousarray(a),np.ascontiguousarray(b),out)
    assert np.max(abs(out.sum((-1,-2,-3,-4))-1)) < 1e-10
    return out


def edges(w):
    cap = 512
    assert w.shape==(32,)
    while True:
        x = np.zeros((cap,38))
        n = _edge(cap,np.ascontiguousarray(w),x)
        if n<=cap:
            return x[:n]
        cap = n


def flux(w):
    x = edges(w)
    return (np.eye(3)[x[:,0].astype(int)%3]*x[:,2,None]).T @ x[:,6:]


def batched(w,x):
    fn=library('kernel','-ffast-math','-fopenmp-simd','-mprefer-vector-width=512').batches
    fn.argtypes=(I,D,D,D)
    fn.restype=None
    g=np.empty((*x.shape[:-2],32))
    fn(g.size//32,w,x,g)
    return g
