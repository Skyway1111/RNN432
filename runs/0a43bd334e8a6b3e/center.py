"""Live score intervals under a physical one-coordinate intervention."""
import ctypes as c
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TMP = HERE / ".tmp"
P,I,U = c.c_void_p,c.c_int,c.c_uint64

@cache
def native(name="curve"):
    f=c.CDLL(str(TMP/f"{name}.so")).calculate
    f.argtypes=(P,I,P,I,I,I,P,P)
    f.restype=U
    return f

def solve(weights,tab,cap=512_000_000,mode=0,detail=False,name="curve"):
    ws=np.ascontiguousarray(weights,dtype=np.float64)
    t=np.ascontiguousarray(tab,dtype=np.float64)
    assert ws.shape[-1]==432 and t.shape==(len(tab),22)
    assert 2048+len(tab)*720<cap<2**31
    z=np.empty((*ws.shape[:-1],10))
    d=np.full((*ws.shape[:-1],len(tab),4),np.nan) if detail else None
    ns=native(name)(ws.ctypes.data,ws.size//432,t.ctypes.data,len(t),cap,mode,
                    z.ctypes.data,None if d is None else d.ctypes.data)
    assert np.isfinite(z).all() and (z[...,1]<=cap).all()
    return z,d,ns

NAMES=("accuracy","spent","done","inactive","roots","pieces","active","partial","saved","mass")
CAPS=(900_000,1_800_000,3_600_000,7_200_000)
def pack(tab):
    count=(len(tab)+15)//16
    x=np.zeros((count,162),'f')
    for r in range(count):
        rows=tab[16*r:16*r+16]
        x[r,:160].reshape(10,16)[:,:len(rows)]=rows[:,:10].T
        x[r,160:].view('i')[:]=int(rows[:,12].min()),len(rows)
    return x

@cache
def engine(name="hinges"):
    f=c.CDLL(str(TMP/f"{name}.so")).calculate
    f.argtypes=(P,I,P,I,I,P,P,P)
    f.restype=U
    return f

def compute(weights,tab,cap=512_000_000,detail=False,name='hinges',blocks=None):
    ws=np.ascontiguousarray(weights,dtype=np.float64)
    t=np.ascontiguousarray(tab,dtype=np.float64)
    assert ws.shape[-1]==432 and t.shape==(len(tab),22)
    assert 13312+len(tab)*720<=cap<2**31 and (t[:,12]>=2).all()
    z=np.empty((*ws.shape[:-1],len(NAMES)))
    d=np.full((*ws.shape[:-1],len(tab),4),np.nan) if detail else None
    if blocks is None:blocks=pack(t)
    ns=engine(name)(ws.ctypes.data,ws.size//432,t.ctypes.data,len(t),cap,blocks.ctypes.data,
                    z.ctypes.data,None if d is None else d.ctypes.data)
    if not np.isfinite(z).all() or np.max(z[...,1])>cap:
        raise ArithmeticError("invalid estimate or work")
    return z,d,ns

@cache
def layout(n,kind='primary'):
    import layout as rules
    with np.load(HERE/'indices.npz') as z:
        index=z[f"{kind}{n}"]
    t=rules.build(index,scheme="boost")
    return t,pack(t)

def estimate(weights,budget):
    """Runner-up probability and scalar arithmetic charged for this input."""
    if budget not in CAPS or tuple(map(np.shape,weights))!=((16,),(16,16),(10,16)):
        raise ValueError('expected Wi,Wh,Wo for M16,10 and 900000 times 1,2,4 or 8')
    t,x=layout(int(budget//CAPS[0]))
    z,_,_=compute(np.concatenate([np.ravel(w) for w in weights]),t,int(budget),blocks=x)
    return float(z[0]),int(z[1])
