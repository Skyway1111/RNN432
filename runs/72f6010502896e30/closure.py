"""ReLU impulses, affine rival crossings and normal integration. No score inputs."""
import ctypes as ct
from pathlib import Path
from functools import cache
import numpy as np


CACHE=Path(__file__).resolve().parent/'.cache'
P,I=ct.c_void_p,ct.c_int
CAPS=900_000<<np.arange(9)
TAGS=('work','done','roots','pieces','arcs','skipped','stopped')
SEEDS=(2401139,2401564,2402155,2402935,2403095,2403605,2404084,2404600,2405134)
FULL=1<<30

@cache
def kernel():
    f=ct.CDLL(str(CACHE/'crossing.so')).solve
    f.argtypes=[P,P,I,I,P,P,I]
    f.restype=ct.c_double
    return f

@cache
def geometry(k):
    return native(k,SEEDS[k],12 if k<2 else 4)

def solve(w,g,cap,record=False,kind=0,trace=False):
    assert w.shape==(432,) and w.dtype==np.float64 and w.flags.c_contiguous
    assert g.shape==(len(g),21) and g.dtype==np.float32 and g.flags.c_contiguous
    assert 8192+650*len(g)<cap<2**31 and kind in (0,1,2,3)
    c=np.empty(len(TAGS),np.int32)
    z=np.zeros((len(g),3),'f') if record else None
    y=kernel()(w.ctypes.data,g.ctypes.data,len(g),int(cap),c.ctypes.data,z.ctypes.data if record else None,
               kind if record or trace or kind else -1)
    assert 0<=y<=1 and c[0]<=cap and 0<c[1]<=len(g),(y,c)
    return y,c,z

def estimate(w,budget):
    if isinstance(w,np.ndarray) and w.shape==(432,):
        v=np.ascontiguousarray(w,dtype=float)
    else:
        if tuple(map(np.shape,w))!=((16,),(16,16),(10,16)):
            raise ValueError('expected Wi, Wh and Wo of M16,10')
        v=np.concatenate([t.ravel() for t in w],dtype=float)
    k=int(np.searchsorted(CAPS,budget,side='right'))-1
    if k<0: raise ValueError('minimum cap 900000')
    y,c,_=solve(v,geometry(k),int(CAPS[k]))
    return y,int(c[0])

@cache
def builder():
    f=ct.CDLL(str(CACHE/'place.so')).layout
    f.argtypes=[I,ct.c_uint64,I,ct.c_double,ct.c_double,P,P]
    f.restype=None
    return f

def raw(seed,k):
    return int(np.random.Generator(np.random.PCG64([seed,k])).bit_generator.random_raw())

def native(k,seed,mode=0,cut=4.5,audit=False):
    from math import erfc,sqrt
    n=1<<k
    g=np.empty((110*n,21),'f')
    a=np.empty((11,len(g))) if audit else None
    builder()(n,raw(seed,k),mode,cut,1-.5*erfc(cut/sqrt(2.)),g.ctypes.data,a.ctypes.data if audit else None)
    return (g,a) if audit else g
