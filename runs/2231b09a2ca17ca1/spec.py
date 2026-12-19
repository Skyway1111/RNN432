"""Rank-swap interventions. Arrays in ARC flat order, slots zero-based."""
from pathlib import Path
from hashlib import sha256

import numpy as np
from az import field, impulse

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'.cache'
DEV = 2320000
INIT = 2322000
TRAIN = 2324000
PROBE = 2327000
TEST = 2329000
SMALL = 2331000
BOOT = 2333000
END = 1 << 20
MODES = ('N','D','A','B','C','H','F','L','R','U','P','Q','X','Y','G','Z','I')


def rates():
    t = np.arange(END, dtype=float)
    return (.01 * np.minimum(t/16384,1.) * np.maximum(.01**(2*t/END),.01)).astype('f')


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def put(file, **data):
    if file.exists():
        prev = load(file)
        assert data.keys() == prev.keys()
        for k,v in data.items():
            np.testing.assert_array_equal(v,prev[k],err_msg=k)
        tag = 'REPEAT'
    else:
        tmp = file.with_suffix('.partial.npz')
        np.savez(tmp,**data)
        tmp.rename(file)
        tag = 'SAVE'
    print(tag,file.name,digest(*data.values()))


def load(file):
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


def unpack(w):
    return field.unpack(w.astype(float),16,10)


def sites(w):
    """Pulse-positive record receiver and dominant off-diagonal sender from #1800."""
    a,r,o = w
    gamma,u = impulse.pulse(w)
    loss = ((gamma-1)**2).mean(1)
    c = np.where(a>0,loss,np.inf).argmin() if np.any(a>0) else loss.argmin()
    power = (u[1:]**2).mean(0)*r[c]**2
    power[c] = -1
    return c,power.argmax()


def mate(x,mode,coin=None):
    if mode=='D':
        return x.copy()
    order = (-x).argsort(axis=1,kind='stable')
    y = np.take_along_axis(x,order,1)
    rows = np.arange(len(y))
    near = (y[:,0]-y[:,1] <= y[:,1]-y[:,2])
    if mode=='A': i,j = 1,0
    elif mode=='B': i,j = 1,2
    elif mode=='C': i,j = 1,np.where(near,0,2)
    elif mode=='H': i,j = 1,np.where(near,2,0)
    elif mode=='F': i,j = 1,6+coin
    elif mode=='L': i,j = 8,9
    elif mode=='R': i,j = 1,np.where(coin<2,0,2)
    else: raise ValueError(mode)
    k,l = order[rows,i],order[rows,j]
    out = x.copy()
    out[rows,k],out[rows,l] = x[rows,l],x[rows,k]
    bad = (y[:,1:]==y[:,:-1]).any(1)
    out[bad] = x[bad]
    return out



def masks(seed,n):
    # Independent balanced assignment to slots. One ten-bit mask per training start.
    order = np.random.default_rng(seed).random((n,10)).argsort(axis=1)
    return (1<<order[:,:5]).sum(1).astype(np.int32)


def colors(mask):
    return 2*((mask[...,None]>>np.arange(10))&1)-1
