"""Population Adam forecast. Never read training examples, outputs, or checkpoints."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import ndtri, softmax
from scipy.stats import qmc

from az.field import pack, unpack
from az.zoo import flat, initialize
from core import BATCH, FIRST, LAST, WIDTH, rate, setup, teachers, times


@lru_cache(maxsize=1024)
def design(n, block):
    x = ndtri(qmc.Sobol(n, scramble=True, seed=929500+block).random_base2(8))
    x = np.vstack([x, -x])
    return x, teachers(x)


def moment(w, x, y):
    """Mean descent and expected square of one iid minibatch mean."""
    a, r, o = w
    m, n = x.shape
    h = np.zeros((n+1, m, len(a)))
    for t in range(n):
        h[t+1] = np.maximum(h[t] @ r.T + x[:, t:t+1] * a, 0)
    adj = -softmax(h[-1] @ o.T, axis=1)
    adj[np.arange(m), y] += 1
    d = np.empty_like(h[1:])
    d[-1] = (adj @ o) * (h[-1] > 0)
    for t in range(n-2, -1, -1):
        d[t] = (d[t+1] @ r) * (h[t+1] > 0)
    ga = np.einsum('tmi,mt->mi', d, x)
    gr = d.transpose(1, 2, 0) @ h[:-1].transpose(1, 0, 2)
    mean = pack((ga.mean(0), gr.mean(0), adj.T @ h[-1]/m))
    second = pack((np.square(ga).mean(0), np.square(gr).mean(0), (adj**2).T @ (h[-1]**2)/m))
    return mean, mean**2+(second-mean**2)/BATCH


def predict(n, start, arm, stop=None):
    p, first, second = start, 0, 0
    snapshots = []
    t = block = 0
    checkpoints = set(times(n))
    while t < (stop or LAST[n]):
        x, labels = design(n, block)
        g, h = moment(unpack(p, WIDTH[n], n), x, labels[arm])
        if not t:
            initial = g/(np.sqrt(h)+1e-8)
        step = 8 if t < 4096 else 16
        b, c = .9**step, .999**step
        first = b*first+(1-b)*g
        second = c*second+(1-c)*h
        delta = first/(1-.9**(t+step))/(np.sqrt(second/(1-.999**(t+step)))+1e-8)
        eta = sum(rate(n, i) for i in range(t, t+step))
        p = p*(1-.001*eta)+eta*delta
        t += step
        block += 1
        if t in checkpoints:
            snapshots.append(p)
    return np.stack(snapshots), initial


def freeze(n, count, dest):
    t = time.process_time()
    data = []
    for seed in range(FIRST, FIRST+count):
        p = flat(initialize(seed, (WIDTH[n], n)))
        data.extend(predict(n, p, k) for k in 'NZ')
    forecast, initial = [np.stack(v).reshape(count, 2, *v[0].shape) for v in zip(*data)]
    assert forecast.shape[2] == len(times(n)) and np.isfinite(forecast).all()
    print('frozen', n, forecast.shape, 'sha256(forecast,initial)',
          sha256(forecast.tobytes()+initial.tobytes()).hexdigest(),
          'cpu_s', round(time.process_time()-t, 3), flush=True)
    np.savez_compressed(dest/f'future{n}.npz', w=forecast, initial=initial)
    design.cache_clear()


if __name__ == '__main__':
    setup()
    for width in WIDTH:
        freeze(width, int(sys.argv[1]), Path(sys.argv[2]))
