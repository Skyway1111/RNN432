from pathlib import Path
import ctypes as ct
import os
import numpy as np
from common import sha, unpack, save, load, digest, starts, classify, speed, P, I

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'.cache'
OUT=Path(os.environ.get('RUN_OUT',CACHE/'data'))
CAPS=900_000<<np.arange(9)
BASES=('example','s0','s1','s2','s3','s4')
SIGMA=np.array([.002,.004])

def rng(*key):
    return np.random.Generator(np.random.PCG64(key))

def bases():
    with np.load('data/models.npz') as z:
        return np.stack([np.concatenate([z[name+'.'+a].ravel() for a in ('Wi','Wh','Wo')])
            for name in BASES]).astype(float)

def models(n,root=2400000):
    w=bases()
    eps=np.stack([[rng(root,b,i).standard_normal(432) for i in range(n)] for b in range(6)])
    return w[:,None,None]+SIGMA[None,None,:,None]*eps[:,:,None]

def dev(n=4,extra=0):
    sample=models(n).reshape(-1,432)
    if not extra: return sample
    z=np.stack([rng(2400001,i).standard_normal(432) for i in range(extra)])
    return np.concatenate([sample,(starts()[:extra,None]+SIGMA[None,:,None]*z[:,None]).reshape(-1,432)])

N=192
BREAK=64
GROUPS=tuple(range(17))
METHODS=('sweep','line','flow','refined','stagger','lattice','stagger2','lattice2')
DIAG=('three','frozen','once')
DIAG_K=(0,3,8)

def panel(group,dev=False):
    if group<12:
        b,s=divmod(group,2)
        return models(N,2400340 if dev else 2410000)[b,:,s].copy()
    if group<15:
        if dev: w=starts()
        else:
            with np.load(CACHE/'fresh.npz') as a:
                w=a['W'].astype(float)
                np.testing.assert_array_equal(a['init'],2322000+np.arange(len(w)))
        if group==12:return w
        eps=np.stack([rng(2400341 if dev else 2418000,i).standard_normal(432) for i in range(len(w))])
        return w+SIGMA[group-13]*eps
    z=np.stack([rng(2400342 if dev else 2418001,41,i).standard_normal(432) for i in range(BREAK)])
    return starts()[41]+SIGMA[group-15]*z

def partial(g,held=48):
    return held if g<12 else (64 if g<15 else BREAK)
