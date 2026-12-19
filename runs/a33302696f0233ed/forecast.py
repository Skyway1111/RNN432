"""Mechanistic response from a single fork, with numerical population integration as a rival."""
import sys

import numpy as np

from arms import edited, GAIN, online, select, top
from base import data, digest, ETA, log, NSTEP, OBSIX, RID, save
from field import contrast, curvature, evolve, sobol


def stabilize(h, p):
    root = np.sqrt(p)
    s = h*root[:, None]*root
    lam, q = np.linalg.eigh(s)
    limit = 36/max(ETA)
    changed = lam > limit
    if changed.any():
        h = ((q*np.minimum(lam, limit)) @ q.T)/root[:, None]/root
    return h, np.array([changed.sum(), lam[-1]*max(ETA)])


def response(p, h, g):
    d, m = np.zeros((2, len(p)))
    out = []
    for eta in ETA:
        m = .9*m+.1*(g+h @ d)
        d = d*(1-.001*eta)-eta*p*m
        out.append(d)
    return np.stack(out)


def adapt(p, h, x, o, free=None):
    """Compensating motion only. The forcing acts after the step at t."""
    if free is None:
        free = np.setdiff1d(np.arange(len(p)), o)
    a = h[np.ix_(free, free)]
    u = x[:, o] @ h[np.ix_(o, free)]
    y = np.zeros_like(x)
    d, m = np.zeros((2, len(free)))
    for i in range(1, len(ETA)):
        m = .9*m+.1*(a @ d+u[i-1])
        d = d*(1-.001*ETA[i])-ETA[i]*p[free]*m
        y[i, free] = d
    return y


def ridge(p, h, o, free):
    r = np.zeros((len(p), len(o)))
    design = h[np.ix_(free, free)]+np.diag(1/(GAIN*p[free]))
    r[free] = -np.linalg.solve(design, h[np.ix_(free, o)])
    return r


def predict(seed, b, debug=False):
    fork = b['fork']
    w, _, v = fork.astype(np.float64)
    p = 1/(np.sqrt(v/(1-.999**NSTEP))+1e-8)
    pair = contrast(w)
    g = pair.mean(axis=0)
    h, k = curvature(w, sobol(1724002, 14))
    k *= (p @ h.diagonal())/(p @ k.diagonal())
    h, sh = stabilize(h, p)
    k, sk = stabilize(k, p)
    d, dk = response(p, h, g), response(p, k, g)
    o = top(RID, g*d[-1])
    xf = np.zeros_like(d)
    xf[:, o] = -d[:, o]
    y = adapt(p, h, xf, o)
    model = select(seed, w, p, g, h, k, d[-1], dk[-1], y[-1])
    assert np.array_equal(model['M_O'], o)
    out = dict(**model, g=pair, p=p, stats=np.stack((sh, sk)), hdiag=h.diagonal(),
               d=d[OBSIX], dk=dk[OBSIX], di=response(p, np.diag(h.diagonal()), g)[OBSIX])
    n, z = (evolve(fork, a) for a in 'NZ')
    c = evolve(fork, 'Z', n, o)
    s = evolve(fork, 'Z', n, o, z, model['S_S'])
    for a, path in zip(('N', 'Z', 'C', 'S'), (n, z, c, s)):
        out['f_'+a] = path[OBSIX]
    # K with its own contrast forecast, and K and H with identical forcing.
    xk = np.zeros_like(d)
    xk[:, o] = -dk[:, o]
    out['yk'] = adapt(p, k, xk, o)[OBSIX]
    out['yk_same'] = adapt(p, k, xf, o)[OBSIX]
    out['first'] = (-p*(xf @ h))[OBSIX]
    free = np.setdiff1d(np.arange(len(p)), o)
    out['ridge'] = ridge(p, h, o, free)
    out['ridge4'] = ridge(p, h, o, model['S_S'])
    out['ridgeK'] = ridge(p, k, o, free)
    out['diag'] = -h[:, o]/(h.diagonal()+1/(GAIN*p))[:, None]
    out['diag'][o] = 0
    arm = dict(edited(model, np.zeros_like(d), d))
    for key, (edit, free) in online(model).items():
        x = arm[edit]-d
        mi = np.flatnonzero((x != 0).any(0))
        dy = adapt(p, h, x, mi, free)
        out['y_'+key] = dy[OBSIX]
        if key == 'C':
            np.testing.assert_allclose(y, dy, atol=1e-14)
        arm[key] = arm[edit]+dy
    out['quad'] = np.stack([quadratic(g, h, d, e) for e in arm.values()])
    if debug:
        verify(p, h, g, d, y, model, xf)
    return out


def quadratic(g, h, d, e):
    """Linear Δα and GGN ΔCE_Z, KL for edited response e versus ordinary d."""
    a = e[OBSIX]-d[OBSIX]
    delta = a @ g
    q = .5*(a*(a @ h)).sum(1)
    return np.stack((delta, delta+q+(a*(d[OBSIX] @ h)).sum(1), q), axis=1)


def verify(p, h, g, d, y, model, x):
    o = model['M_O']
    # Direct restriction to the unmasked entries must equal acute + compensation.
    mask = np.setdiff1d(np.arange(len(g)), o)
    sub = response(p[mask], h[np.ix_(mask, mask)], g[mask])
    np.testing.assert_allclose(d[:, mask]+y[:, mask], sub, atol=1e-12)
    q = np.sqrt(p)
    l, v = np.linalg.eigh(q[:, None]*h*q)
    impulse = response(np.ones_like(q), np.diag(l), v.T @ (q*g))
    np.testing.assert_allclose(d, q*(impulse @ v.T), atol=1e-12)
    pool = np.setdiff1d(RID, o)
    chosen = []
    rhs = h @ x[-1]
    a = h+np.diag(1/(GAIN*p))
    for j in model['S_S']:
        scores = []
        for k in pool:
            if k in chosen:
                scores.append(-np.inf)
                continue
            idx = chosen+[k]
            scores.append(rhs[idx] @ np.linalg.solve(a[np.ix_(idx, idx)], rhs[idx]))
        assert pool[np.argmax(scores)] == j
        chosen.append(j)
    log('restricted vs full decomposition, spectral errors',
        np.max(abs(d[:, mask]+y[:, mask]-sub)), np.max(abs(d-q*(impulse @ v.T))))


def store(seed, debug=False):
    out = predict(seed, data('fork', seed), debug)
    save('pred', seed, **out)
    log('forecast', seed, digest(*out.values()))


if __name__ == '__main__':
    for seed in range(*map(int, sys.argv[1:])):
        store(seed, seed%1000 == 0)
