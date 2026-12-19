from pathlib import Path
from hashlib import sha256
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE/'.cache'
CACHE.mkdir(exist_ok=True)
END = 2**20
NAMES = ['s0','s1','s2','s3','s4','example']


def weights(name, stop=END):
    if name.startswith('f'):
        path = CACHE/(name+'.npz')
        pre = str(stop)
    elif name=='example':
        assert stop==END
        path = 'data/models.npz'
        pre = name
    else:
        path = 'data/checkpoints.npz'
        pre = f'{name}.{stop*1024}'
    with np.load(path) as z:
        return tuple(z[f'{pre}.{field}'].astype(float) for field in ('Wi','Wh','Wo'))


def choices(w, x):
    """Double-precision recurrence. Only the selected index leaves this function."""
    wi,wh,wo = w
    y = np.empty(len(x),dtype=np.int32)
    for i in range(0,len(x),4096):
        v = x[i:i+4096]
        h = np.maximum(v[:,0,None]*wi,0)
        for j in range(1,10):
            h = np.maximum(h @ wh.T + v[:,j,None]*wi,0)
        y[i:i+4096] = (h @ wo.T).argmax(1)
    return y


def normal(seed,n):
    return np.random.default_rng(seed).standard_normal((n,10))


def digest(*arr):
    h = sha256()
    for a in arr:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()[:16]
