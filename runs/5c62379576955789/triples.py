"""Orthogonal supervision, shared panels and timed experiment utilities."""
from functools import cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from az.native import F64, INT, kernel

HOME = Path(__file__).resolve().parent
SAVE = HOME/'.cache'
SAVE.mkdir(exist_ok=True)
TARGET = np.eye(10)


def digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()[:20]


def normal(seed, n):
    return np.random.default_rng(seed).standard_normal((n, 10))


def answer(x):
    return x.argsort(axis=1, kind='stable')[:, -2]


@cache
def compiled():
    return kernel(__file__, "groups", (INT, F64, F64, INT), "-march=native")


def groups(x, full=False):
    out = np.zeros((len(x), 2+int(full), 10))
    u = np.ascontiguousarray(ndtr(x, dtype=np.float64))
    compiled()(len(x), u, out, int(full))
    return out


def hidden(w, x):
    a, r, _ = w
    h = np.zeros((len(x), len(a)))
    for t in x.T:
        h = np.maximum(h @ r.T + t[:, None]*a, 0)
    return h


def score(w, x):
    return hidden(w, x) @ w[2].T


def center(z):
    return z-z.mean(-1, keepdims=True)


def pair(y, t):
    return np.einsum('bi,bki->bk', y, t).mean(0)


def measure(w, x, t):
    z = center(score(w, x))
    y = z.argmax(1)
    s = np.mean((t*t).sum(2), axis=0)
    scale = np.sqrt(np.mean((z*z).sum(1)))
    raw = pair(z, t)/s
    obs = pair(TARGET[y], t)/s
    return np.r_[np.mean(y==answer(x)), scale, raw, raw/scale, obs]


if __name__ == '__main__':
    import torch
    from time import process_time
    from itertools import combinations
    from az import zoo
    from az.orders import project
    torch.set_num_threads(1)
    print('versions', np.__version__, torch.__version__)
    x = normal(1937000, 4096)
    t = groups(x, True)
    tt = groups(x)
    np.testing.assert_allclose(t[:,:2], tt, atol=1e-13)
    alt = project(x,3)[0][:,-1]
    print('vs independent subset sum', np.max(abs(t[:,2]-alt)))
    np.testing.assert_allclose(t[:,2], alt, atol=3e-13)
    a = np.r_[np.arange(8),9,8]
    np.testing.assert_allclose(groups(x[:,a])[:,::-1,:][:,:,a], tt, atol=2e-14)
    np.testing.assert_allclose(t.sum(-1), 0, atol=2e-14)
    start = process_time()
    for i in range(256):
        groups(x[:1024].astype(np.float32))
    print('per batch ms', 1000*(process_time()-start)/256)
    x = normal(1937001, 65536)
    t = groups(x, True)
    print('E||T||²', np.mean((t*t).sum(2),0),'cross',pair(t[:,0],t),
          'label', pair(TARGET[answer(x)], t))
    for seed in (0,1):
        for age in (0,1024,2048,4096,8192,16384,65536,2**20):
            w = zoo.checkpoint(seed, 1024*age)
            print('dev', seed, age, digest(*w), np.round(measure(w,x,t), 6))
