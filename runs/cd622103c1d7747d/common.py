from functools import cache
from pathlib import Path
import ctypes as ct
import hashlib
import numpy as np
from line import CACHE, CAPS, P, I, fn
import os

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get('RUN_OUT', CACHE/'study'))
STREAM = np.random.default_rng
L = ct.c_uint64


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def load(path):
    with np.load(path) as z:
        return dict(z)


def save(path, **data):
    temporary = Path(path).with_suffix('.partial.npz')
    np.savez_compressed(temporary, **data)
    temporary.replace(path)


@cache
def starts():
    with np.load(CACHE/'ordinary.npz') as z:
        assert z['steps'][-1] == 1048576
        np.testing.assert_array_equal(z['init'], 2160000 + np.arange(192))
        return z['W'].astype(np.float64)


def panel(root, j=0):
    noise = np.stack([STREAM([root, i, j]).standard_normal(432) for i in range(192)])
    return starts()[None] + np.array([.002,.004])[:,None,None]*noise


def unpack(w):
    assert w.shape == (432,) and w.dtype == np.float64 and w.flags.c_contiguous
    return w[:16], w[16:272].reshape(16,16), w[272:].reshape(10,16)


speed = fn('direct', 'speed', [P,P,I,P,I,I], I)
audit = fn('direct', 'audit', [P,P,I,P], I)
oldiid = fn('old/.cache/iid', 'iid', [P,I,I,P,L,I,I,P,P])


def classify(w, x):
    n = x.shape[1]
    assert x.shape == (10,n) and not n % 8 and x.dtype == w.dtype == np.float64
    assert x.flags.c_contiguous and w.flags.c_contiguous and w.shape == (432,)
    a = np.empty((4,n), np.int32)
    h = audit(w.ctypes.data, x.ctypes.data, n, a.ctypes.data)
    assert h == (a[0] == a[1]).sum()
    return a


def scalar(w, x):
    a,r,o = unpack(w)
    h = np.zeros((16,x.shape[1]))
    cost = np.full(x.shape[1],160,dtype=int)
    for t,v in enumerate(x):
        h = np.maximum(0, a[:,None]*v + r@h)
        if t:
            cost += np.count_nonzero(h, axis=0)*(16 if t < 9 else 10)
    t,q,p = x.argsort(axis=0)[-3:]
    return np.stack([(o@h).argmax(axis=0), q, 100*p + 10*q + t, cost])


def draw(w, n, key):
    state = STREAM(key).bit_generator.random_raw((4,8))
    assert n % 16 == 0 and w.shape == (432,) and w.flags.c_contiguous and w.dtype == np.float64
    return speed(w.ctypes.data, None, n, state.ctypes.data, 0, 8)


def old(w, cap, rays=False):
    import flow
    return flow.eval_set(w, *flow.geometry(flow.multiplicity(int(cap))), int(cap), rays=rays)

NSTART = 192
GROUPS = (0,1,2,3,4,5,6,7,8)
NOISE = (0.,.002,.004,.002,.004,.002,.004,.002,.004)


def group(g,dev=False):
    if g==0:
        return starts()
    return panel(2340000 if dev else 2350000,(g-1)//2)[(g-1)%2]


def digest(**data):
    h=hashlib.sha256()
    for key,a in sorted(data.items()):
        x=np.ascontiguousarray(a)
        h.update(f'{key} {x.shape} {x.dtype}'.encode())
        h.update(x)
    return h.hexdigest()
