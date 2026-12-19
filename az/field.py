"""Predict early weight changes by integrating the population gradient on a sparse time grid."""
from functools import cache, lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri, softmax
from scipy.stats import qmc

from az.model import W


def pack(w):
    return np.concatenate([p.ravel() for p in w])


def unpack(p, d, n):
    return W(p[:d], p[d:d*(d+1)].reshape(d, d), p[-d*n:].reshape(n, d))


@cache
def terms(n):
    """Gaussian runner-up moments and coefficients of its degree-one and degree-two label projections."""
    def density(x):
        return n*(n-1) * np.exp(-x*x/2)/np.sqrt(2*np.pi) * ndtr(x)**(n-2) * ndtr(-x)

    m, v = [quad(lambda x: density(x)*x**i, -12, 12, epsabs=1e-14)[0] for i in (1, 2)]
    if n == 3:
        assert abs(m) < 1e-12 and abs(v-1+np.sqrt(3)/np.pi) < 1e-12
        m = 0.
    b = n*(v-1)/(2*(n-1)*(n-2)) if n > 2 else 0.
    return m, v, m/(n-1), b


def center(x):
    return x - x.mean(-1, keepdims=True)


def signals(x):
    """Centered teaching signals. The quadratic coefficient accounts for the degree-one Jacobian."""
    n = x.shape[1]
    _, _, a, b = terms(n)
    u = center(x)
    p = (n-1)*ndtr(-x)*ndtr(x)**(n-2)
    linear = a*u
    quadratic = b*(n+2)/(n+1)*center(u*u)
    last = np.zeros_like(p)
    last[:, -1] = n/(n-1)*(p[:, -1]-1/n)
    return {
        "linear": linear,
        "quadratic": quadratic,
        "sum": linear + quadratic,
        "additive": n/(n-1)*center(p),
        "last": center(last),
        "max": np.eye(n)[x.argmax(1)] - 1/n,
        "label": np.eye(n)[x.argsort(1)[:, -2]] - 1/n,
    }


@lru_cache(maxsize=512)
def grid(n, seed):
    """One scrambled Sobol design and its antithetic copy, shared across methods."""
    z = qmc.Sobol(n+1, scramble=True, seed=seed).random_base2(8)
    x = ndtri(z[:, :n])
    x = np.concatenate([x, -x])
    uniform = np.eye(n)[(z[:, -1]*n).astype(int)]
    return x, signals(x), np.tile(uniform, (2, 1))


def direction(w, design, part):
    """Mean descent and its square, optionally adding per-example noise from a reference target."""
    x, targets, reference = design
    wi, wh, wo = w
    h = [np.zeros((len(x), len(wi)))]
    for token in x.T:
        h.append(np.maximum(h[-1] @ wh.T + token[:, None]*wi, 0))
    p = softmax(h[-1] @ wo.T, axis=-1)
    target = targets[part] - (p - 1/x.shape[1])
    if reference is None:
        back = target[None] @ wo
    else:
        noise = reference-p
        back = np.stack([target, noise]) @ wo
    grads = np.empty((len(back), len(x), len(wo), len(wi)))
    for j in reversed(range(len(wo))):
        grads[:, :, j] = back * (h[j+1] > 0)
        if j:
            back = grads[:, :, j] @ wh
    gt = grads.swapaxes(2, 3)
    prev = np.stack(h[:-1], 1)
    ga = (gt[0] @ x[..., None])[..., 0].mean(0)
    gr = grads[0, :, 1:].reshape(-1, len(wi)).T @ prev[:, 1:].reshape(-1, len(wi))/len(x)
    go = target.T @ h[-1]/len(x)
    g = pack(W(ga, gr, go))
    if reference is None:
        return g, g*g
    ha = (gt[1] @ x[..., None])[..., 0]
    hr = gt[1] @ prev
    vo = (noise*noise).T @ (h[-1]**2)/len(x)
    proxy = pack(W((ha*ha).mean(0), (hr*hr).mean(0), vo))
    return g, g*g + proxy/1024


def forecast(w, part, stops, seed=768990, block=8, design=grid):
    """Each block takes one direction from a new design and uses the sum of the scheduled rates."""
    d, n = len(w.Wi), len(w.Wo)
    if any(t%block or t <= 0 for t in stops) or sorted(set(stops)) != list(stops):
        raise ValueError("stops must be increasing positive multiples of block")
    t = np.arange(stops[-1])
    rates = .04/np.sqrt(d)*np.minimum(t/16384, 1)*np.maximum(.01**(2*t/2**20), .01)
    p = pack(w)
    mean = var = 0
    b, c = .9**block, .999**block
    rows = []
    for i in range(0, stops[-1], block):
        g, v = direction(unpack(p, d, n), design(n, seed+i//block), part)
        mean = b*mean + (1-b)*g
        var = c*var + (1-c)*v
        step = (mean/(1-.9**(i+block))) / (np.sqrt(var/(1-.999**(i+block))) + 1e-8)
        rate = rates[i:i+block].sum()
        p = p*(1-.001*rate) + rate*step
        if i+block in stops:
            rows.append(p)
    return np.stack(rows)
