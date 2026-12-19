"""Absolute rank teachers and exact integration for ARC (4,3)."""
from itertools import product

import numpy as np
from scipy.special import ndtr, ndtri
import torch

from az import field, median
from az.native import F64, INT, kernel

PAIRS = ('LD', 'NZ', 'PQ')
SIGNS = np.array(list(product([-1., 1.], repeat=3)))


def ordered(x):
    if x.shape[1] == 3:
        y = x
        ids = np.broadcast_to(np.arange(3), x.shape)
    else:
        ids = np.argsort(x, axis=1, kind='stable')[:, -4:]
        tail = ndtr(-np.take_along_axis(x, ids, 1))
        y = .5*tail[:, :1] - tail[:, 1:]
        ids = ids[:, 1:]
    order = np.argsort(np.abs(y), axis=1, kind='stable')[:, ::-1]
    return np.take_along_axis(ids, order, 1), np.take_along_axis(y, order, 1)


def labels(x):
    ids, y = ordered(x)
    a, b, c = ids.T
    out = {'A': a, 'B': b, 'C': c}
    for (i, j), s in zip(PAIRS, np.cumprod(np.sign(y), 1).T):
        out[i] = np.where(s > 0, b, c)
        out[j] = np.where(s > 0, c, b)
    return out


def cubes(x):
    """Enumerate all 8 sign assignments, common absolute ordered quantile ranks."""
    ids, y = ordered(x)
    value = np.abs(y)[None] * SIGNS[:, None]
    if x.shape[1] > 3:
        v = np.partition(x, -4, axis=1)[:, -4, None]
        value = -ndtri(.5*ndtr(-v)-value)
    out = np.tile(x, (8, 1, 1))
    out[:, np.arange(len(x))[:, None], ids] = value
    return out.reshape(-1, x.shape[1])


def batch(x, coin=None):
    if x.shape[1] == 3:
        y = x
        ids = torch.argsort(x.abs(), dim=1, descending=True, stable=True)
        s = x.gather(1, ids) < 0
    else:
        a, idx = x.sort(dim=1, descending=True, stable=True)
        t = torch.special.erfc(a[:, :4].double()/np.sqrt(2))
        y = .5*t[:, 3:4]-t[:, :3]
        order = torch.argsort(y.abs(), dim=1, descending=True, stable=True)
        ids = idx[:, :3].gather(1, order)
        s = y.gather(1, order) < 0
    a, b, c = ids.T
    u, v, w = s.T
    out = {'A': a, 'B': b, 'C': c}
    for (i, j), neg in zip(PAIRS, (u, u^v, u^v^w)):
        out[i], out[j] = torch.where(neg, c, b), torch.where(neg, b, c)
    if coin is not None:
        out['U'], out['V'] = torch.where(coin, b, c), torch.where(coin, c, b)
    return out


def integrate(weights, k=3):
    p = np.ascontiguousarray(weights, dtype=np.float64)
    assert k in (1, 2, 3) and p.shape[-1] == 32 and np.isfinite(p).all()
    out = np.zeros((*p.shape[:-1], 39))
    kernel(__file__, 'signs', (INT, INT, F64, F64))(p.size//32, k, p, out)
    np.testing.assert_allclose(out[..., 0], 1, atol=2e-12, rtol=0)
    np.testing.assert_allclose(out[..., 3:6].sum(-1), 1, atol=2e-12, rtol=0)
    return median.Integral(out[..., 1].astype(int), out[..., 2], out[..., 3:6],
                           out[..., 6], out[..., 7:])


def force(p, x, y, pair='PQ'):
    """One contribution per receiver via BOTH recurrent uses. Order [ordinary, gate-edited]."""
    n = x.shape[1]
    d = int(round((np.sqrt((n+1)**2+4*len(p))-n-1)/2))
    w = field.unpack(p, d, n)
    h, _ = field.states(w, x)
    u = w.Wo[y[pair[0]]] - w.Wo[y[pair[1]]]
    active = h[-1] > 0
    gate = abs(h[-2] @ w.Wh.T) < abs(x[:, -1, None]*w.Wi)
    last = (active*u)[None]*np.stack((np.ones_like(u), 2*gate-1))
    dr = np.zeros((2, d, d))
    for t in range(n-1, 0, -1):
        dr += last.transpose(0, 2, 1) @ h[t]
        last = (last @ w.Wh)*(h[t] > 0)
    return dr/len(x), np.array([gate.mean(), (gate & active).sum()/max(1, active.sum()),
                                ((u*active*gate)**2).sum()/max(1e-30, ((u*active)**2).sum())])
