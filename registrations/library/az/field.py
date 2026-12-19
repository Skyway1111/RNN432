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


def states(w, x):
    wi, wh, wo = w
    h = np.zeros((len(wo)+1, len(x), len(wi)))
    for j, token in enumerate(x.T):
        h[j+1] = np.maximum(h[j] @ wh.T + token[:, None]*wi, 0)
    return h, softmax(h[-1] @ wo.T, axis=-1)


def backward(w, h, adj, mask=None):
    """Propagate logit derivatives through the shared recurrent states."""
    wi, wh, wo = w
    back = adj @ wo
    grads = np.empty((*back.shape[:-1], len(wo), len(wi)))
    for j in reversed(range(len(wo))):
        grads[..., j, :] = back * ((h[j+1] > 0) if mask is None else mask[j])
        if j:
            back = grads[..., j, :] @ wh
    return grads


def direction(w, design, part):
    """Mean descent and its square, optionally adding per-example noise from a reference target."""
    x, targets, reference = design
    h, p = states(w, x)
    target = targets[part] - (p - 1/x.shape[1])
    if reference is None:
        grads = backward(w, h, target[None])
    else:
        noise = reference-p
        grads = backward(w, h, np.stack([target, noise]))
    gt = grads.swapaxes(2, 3)
    prev = np.ascontiguousarray(h[:-1].swapaxes(0, 1))
    ga = (gt[0] @ x[..., None])[..., 0].mean(0)
    wi = w.Wi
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


def minibatch(w, x, h, adj, batch=1024):
    """Mean and expected square of a batch average under an empirical example distribution."""
    d = backward(w, h, adj)
    ga = np.einsum("mti,mt->mi", d, x)
    gr = d.swapaxes(1, 2) @ h[:-1].swapaxes(0, 1)
    g = pack(W(ga.mean(0), gr.mean(0), adj.T @ h[-1]/len(x)))
    v = pack(W((ga*ga).mean(0), (gr*gr).mean(0), (adj*adj).T @ (h[-1]**2)/len(x)))
    return g, g*g+(v-g*g)/batch


def forecast(w, part, stops, seed=768990, block=8, design=grid):
    """Each block takes one direction from a new design and uses the sum of the scheduled rates."""
    d, n = len(w.Wi), len(w.Wo)
    if any(t%block or t <= 0 for t in stops) or sorted(set(stops)) != list(stops):
        raise ValueError("stops must be increasing positive multiples of block")
    t = np.arange(stops[-1])
    rates = .04/np.sqrt(d)*np.minimum(t/16384, 1)*np.maximum(.01**(2*t/2**20), .01)
    schedule = ((block, rates[i:i+block].sum()) for i in range(0, stops[-1], block))
    return evolve(w, stops, schedule, lambda model, j: direction(model, design(n, seed+j), part))


def evolve(w, stops, schedule, moments):
    """Advance the AdamW moments over blocks of (updates, total learning rate)."""
    d, n = len(w.Wi), len(w.Wo)
    p = pack(w)
    mean = var = t = 0
    rows = []
    for j, (block, rate) in enumerate(schedule):
        g, v = moments(unpack(p, d, n), j)
        b, c = .9**block, .999**block
        mean = b*mean + (1-b)*g
        var = c*var + (1-c)*v
        t += block
        step = (mean/(1-.9**t)) / (np.sqrt(var/(1-.999**t)) + 1e-8)
        p = p*(1-.001*rate) + rate*step
        if t in stops:
            rows.append(p)
    if len(rows) != len(stops):
        raise ValueError("schedule must visit every stop")
    return np.stack(rows)
