"""Trial constants and paired, independent input streams."""
from hashlib import sha256
from pathlib import Path
import numpy as np

HOME = Path(__file__).resolve().parent
CACHE = HOME/'.cache'
R = slice(16,272)
AGES = (16384,32768)
FIRST = 5490000

def rng(seed):
    root = seed[0] if isinstance(seed,(tuple,list)) else seed
    assert FIRST <= root <= 5499999
    return np.random.Generator(np.random.PCG64(seed))

def stream(i,t,j):
    return rng([5491000+i,t,j])

def rate(t):
    return .01*min(1.,t/16384)*max(.01,.01**(2*t/1048576))

def unpack(w):
    return w[:16], w[R].reshape(16,16), w[272:].reshape(10,16)

def load(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def store(path,**data):
    h=sha256()
    for k,v in data.items():
        if np.asarray(v).dtype.kind!='U':
            assert np.isfinite(v).all(), k
        h.update(np.ascontiguousarray(v))
    if path.exists():
        old=load(path)
        assert old.keys()==data.keys()
        for k in data: np.testing.assert_array_equal(old[k],data[k],err_msg=k)
        verb='replay'
    else:
        tmp=path.with_suffix('.partial.npz')
        np.savez(tmp,**data)
        tmp.replace(path)
        verb='saved'
    print(verb,path.name,h.hexdigest())
