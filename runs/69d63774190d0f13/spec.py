"""Fixed design and replay-safe arrays."""
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
START, DEV, GROUP, N = 5470000, 5478000, 64, 192
AGES = (16384, 65536, 131072)
TIMES = (0, 8, 128, 1024, 8192)
B = 1024

def read(name):
    with np.load(CACHE/(name+'.npz'), allow_pickle=False) as f:
        return dict(f)

def digest(*xs):
    h = sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def save(name, **obs):
    dst = CACHE/(name+'.npz')
    if dst.exists():
        old = read(name)
        assert old.keys()==obs.keys()
        for k,v in obs.items():
            np.testing.assert_array_equal(v, old[k],err_msg=k)
        action = 'exact replay'
    else:
        tmp = CACHE/(name+'.partial.npz')
        np.savez(tmp, **obs)
        tmp.replace(dst)
        action = 'saved'
    print(action,name,digest(*obs.values()))

def split(w):
    return w[...,:16], w[...,16:272].reshape(*w.shape[:-1],16,16), w[...,272:].reshape(*w.shape[:-1],10,16)

def address(w):
    a,_,o = split(w)
    c = o[...,:9,:].mean(-2)-o[...,9,:]
    s = a.clip(0)*c.clip(0)
    return s.argmax(-1),s.max(-1)

def rate(t):
    return .01*np.minimum(1,t/16384)*np.maximum(.01,.01**(2*t/2**20))
