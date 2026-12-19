"""Physical gap line. No score or sample inputs."""
import numpy as np
from functools import cache
from pathlib import Path
import ctypes as ct

CACHE = Path(__file__).resolve().parent / '.cache'
I,P = ct.c_int,ct.c_void_p


def fn(dll, name, args, result=None):
    f = getattr(ct.CDLL(str(CACHE/(dll+'.so'))), name)
    f.argtypes = args
    f.restype = result
    return f

COUNTERS=('work','faces','tie','watch','shifts','split','same','layers','saved','signs','active','follow')


def rule(lo=(.055,.19,.48,.9),hi=(.03,.16,.45,.9),tied=.08,follow=.075,falling=.5,
         split=6,skip=0,gain=.2,decay=0.,rivals=1):
    assert len(lo)==len(hi)<=6
    return np.array([*lo,*([0]*(6-len(lo))),*hi,*([0]*(6-len(hi))),
                    len(lo),tied,follow,falling,split,skip,gain,decay,rivals],np.float32)


@cache
def engine(wide=False):
    return fn('long' if wide else 'affine','physical',[P,I,P,I,P,I,I,P,P,P])


def solve(w, g, config, cap=2**30, rays=False, wide=False, trace=False):
    assert w.shape[-1]==432 and w.dtype==np.float64 and w.flags.c_contiguous
    assert g.flags.c_contiguous and g.dtype==config.dtype==np.float32
    assert g.shape==(len(g),28) and config.shape==(21,) and config.flags.c_contiguous
    y=np.empty(w.shape[:-1])
    c=np.zeros((*y.shape,len(COUNTERS)),np.int32)
    r=np.full((*y.shape,2*len(g),2),-1.,np.float32) if rays else None
    engine(wide)(w.ctypes.data, y.size, g.ctypes.data, len(g), config.ctypes.data, int(cap), int(trace),
                 c.ctypes.data, y.ctypes.data, r.ctypes.data if rays else None)
    if not ((y>=0)&(y<=1)&(c[...,0]>0)&(c[...,0]<=cap)).all():
        raise ArithmeticError('invalid estimate or charge')
    return y,c,r


@cache
def builder():
    return fn('grid','construct',[I,I,I,P])


def layout(m,seed,conditional=True):
    assert m in (2,4) or (m>0 and m%8==0)
    g=np.zeros((45*m,28),np.float32)
    builder()(m,seed,int(conditional),g.ctypes.data)
    return g

# Only the coverage and the refinement schedule depend on the cap.
MULT = (2,4,8,16,24,48,72,144,288)
CAPS = 900000 << np.arange(9)
FIRST = ((.06,.22,.7),(.03,.16,.7))


def schedule(k):
    if k<3:
        return rule(*FIRST,.02,.01,0,0,1,0)
    if k==3:
        return rule(*FIRST,.02,.01,.45,1,1,0)
    if k<=5:
        return rule(*FIRST,.035,.035,.5,3,0,.12)
    if k==6:
        return rule(*FIRST,.06,.06,.5,3,0,.25)
    return rule(tied=.065,follow=.065,gain=.15)

SEED=2341123


@cache
def geometry(k, seed=SEED, stratified=True):
    return layout(MULT[k],seed,k>=4 and stratified)


def estimate(weights, budget):
    """Accuracy and charged operations for (Wi,Wh,Wo), or 432 contiguous weights."""
    if isinstance(weights,np.ndarray) and weights.shape==(432,):
        w=np.ascontiguousarray(weights,dtype=float)
    else:
        if tuple(map(np.shape,weights))!=((16,),(16,16),(10,16)):
            raise ValueError('expected Wi, Wh and Wo for the 16 by 10 network')
        w=np.concatenate([x.ravel() for x in weights],dtype=float)
    k=int(np.searchsorted(CAPS,budget,side='right'))-1
    if k<0:
        raise ValueError('minimum budget 900000')
    y,c,_=solve(w,geometry(k),schedule(k),CAPS[k])
    return float(y),int(c[0])
