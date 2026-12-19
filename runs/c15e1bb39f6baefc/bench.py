"""Small forward-pass timing and independent screen of quartet cancellations."""
import time
import numpy as np
import torch as th
from az.model import trace
from az.zoo import checkpoint
from cases import panels
from core import WIDTH, setup


def mat(w, x):
    a, r, o = w
    h = np.zeros((len(x), len(a)))
    for u in x.T:
        h = np.maximum(h @ r.T + u[:, None]*a, 0)
    return h @ o.T


def col(w, x):
    a, r, o = w
    h = np.zeros((len(a), len(x)))
    for u in x.T:
        h = np.maximum(r @ h + a[:, None]*u, 0)
    return (o @ h).T


def tmat(w, x):
    a, r, o = map(th.from_numpy, w)
    h = th.zeros(len(x), len(a), dtype=th.double)
    for u in th.from_numpy(x).T:
        h = th.addmm(u[:, None]*a, h, r.T).relu_()
    return (h @ o.T).numpy()


if __name__ == '__main__':
    setup()
    for n, d in WIDTH.items():
        x, y, tests = panels(n, 16384)
        w = checkpoint(0, 2**22, (d, n))
        for key, (quad, a, b) in tests.items():
            z = np.sin(quad) @ np.random.default_rng(0).normal(size=(n, n))
            i = np.arange(len(z))
            delta = (z[i, a]-z[i, b]).reshape(4, -1)
            print('cancellation', n, key, abs(delta.sum(0)).max())
            assert abs(delta.sum(0)).max() < 1e-12
        ref = trace(w, th.from_numpy(x))[0].numpy()
        for size in (1024, 4096, 16384):
            for fn in (mat, col, tmat):
                z = fn(w, x[:size])
                np.testing.assert_allclose(z, ref[:size], rtol=1e-12, atol=1e-12)
                t = time.process_time()
                for j in range(131072//size):
                    fn(w, x[:size])
                print(n, size, fn.__name__, 's/1M', round((time.process_time()-t)*1e6/131072, 3))
