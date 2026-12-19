"""Integrate the three population gradients in blocks. Each row is a new scrambled design."""
import sys
import time
import resource
from functools import lru_cache

import numpy as np
from scipy.special import softmax, ndtri
from scipy.stats import qmc

from az.field import unpack
from az.zoo import initialize, flat
from spec import A, CACHE, FIRST, FORECAST, LIMIT, PILOT, RATES, SOBOL, digest


@lru_cache(maxsize=512)
def design(i):
    points = qmc.Sobol(10, scramble=True, seed=SOBOL+i).random_base2(8)
    x = ndtri(points)
    x = np.r_[x, -x]
    return x, np.eye(10)[x.argsort(1)[:, -2]]


def field(w, arm, batch, rows=False):
    """Per-example BPTT. Include all cross-time terms in the second moment."""
    x, y = batch
    h = np.zeros((11, len(y), 16))
    for j, token in enumerate(x.T):
        h[j+1] = np.maximum(h[j] @ w.Wh.T + token[:, None]*w.Wi, 0)
    z = h[-1] @ w.Wo.T
    if arm == 'T':
        error = A*(y-softmax(z/A, axis=1))
    else:
        error = (A if arm == 'K' else 1)*(y-.1) - (softmax(z, axis=1)-.1)
    local = np.empty_like(h[1:])
    back = error @ w.Wo
    for j in range(9, -1, -1):
        local[j] = back * (h[j+1] > 0)
        if j:
            back = local[j] @ w.Wh
    g = np.empty((len(y), 432))
    g[:, :16] = np.einsum('bn,tbn->bt', x, local.transpose(2,1,0))
    g[:, 16:272].reshape(-1,16,16)[:] = local.transpose(1,2,0) @ h[:-1].transpose(1,0,2)
    g[:, 272:].reshape(-1,10,16)[:] = error[:, :, None] * h[-1, :, None, :]
    if rows:
        return g
    mu = g.mean(0)
    v = np.einsum('ij,ij->j', g, g)/len(y)
    return mu, mu*mu*(1023/1024) + v/1024


def predict(w0, arm):
    b1, b2 = .9**8, .999**8
    m = v = 0.
    w, path = w0.copy(), []
    for i in range(FORECAST[-1]//8):
        g, s = field(unpack(w, 16, 10), arm, design(i))
        if i == 0:
            path.append(g)
        m = b1*m+(1-b1)*g
        v = b2*v+(1-b2)*s
        t = 8*(i+1)
        step = (m/(1-.9**t))/(np.sqrt(v/(1-.999**t)) + 1e-8)
        w = w + RATES[0,t-8:t].sum()*(step-.001*w)
        if t in FORECAST:
            path.append(w)
    return np.stack(path)


def check():
    import torch as th
    net = initialize(PILOT).double()
    x, y = [v[:32] for v in design(0)]
    for arm in 'NKT':
        pred = field(unpack(flat(net), 16, 10), arm, (x,y), rows=True)
        z = net[1](net[0](th.tensor(x[..., None]))[1][0])
        label = th.tensor(y)
        if arm == 'K':
            label = A*label+(1-A)/10
        loss = th.nn.functional.cross_entropy(z/A if arm == 'T' else z, label, reduction='none')
        errors = []
        for i, f in enumerate(loss):
            grads = th.autograd.grad(f*(A**2 if arm == 'T' else 1), tuple(net.parameters()), retain_graph=True)
            errors.append(abs(pred[i]+th.nn.utils.parameters_to_vector(grads).numpy()).max())
        m, v = field(unpack(flat(net), 16, 10), arm, (x,y))
        np.testing.assert_allclose(v, pred.var(0)/1024 + m*m, atol=1e-15)
        assert max(errors) < 1e-12
        print('Pilot per-row stock autograd and moments', arm, 'max abs', max(errors))
    path = predict(flat(net), 'K')
    assert np.isfinite(path).all()
    print('Pilot K 512 blocks complete', path.shape)


if __name__ == '__main__':
    start = time.monotonic()
    if sys.argv[1] == 'check':
        check()
    else:
        out = []
        for seed in range(FIRST, FIRST+LIMIT):
            initial = flat(initialize(seed))
            row = np.stack([predict(initial, arm) for arm in 'NKT'])
            assert np.isfinite(row).all()
            out.append(row)
            if len(out)%4 == 0:
                print(f'forecast {seed} wall={time.monotonic()-start:.2f}s CPU={time.process_time():.2f}s')
        data = np.stack(out)
        np.save(CACHE/'forecast.npy', data)
        print('NKT forecast shape/hash', data.shape, digest([data]))
    print(f'CPU={time.process_time():.3f}s RSS={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.1f}MiB')
