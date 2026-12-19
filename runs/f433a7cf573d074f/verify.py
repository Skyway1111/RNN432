"""Independent verification by splitting intervals at every hidden-layer zero."""
from itertools import combinations

import numpy as np
from scipy.special import ndtr
from az.model import W, NAMES, load, noisy
from eliminate import LEVEL, rule, integrate, estimate, solve, locations


def direct(w, x, ijk, high=4.):
    """Recompute point values on every new grid. No slope jumps or native code."""
    i, j, k = ijk
    edges = np.array([x[k], high])
    for t in range(k, 10):
        h = np.zeros((len(edges), 16))
        for l in range(t+1):
            v = edges[:, None] if l == k else x[l]
            z = h @ w.Wh.T+v*w.Wi
            h = np.maximum(z, 0)
        a, r = np.nonzero(z[:-1]*z[1:] < 0)
        f = z[a, r]/(z[a, r]-z[a+1, r])
        edges = np.unique(np.r_[edges, edges[a]+f*(edges[a+1]-edges[a])])
    h = np.zeros((len(edges), 16))
    for t in range(10):
        v = edges[:, None] if t == k else x[t]
        h = np.maximum(h @ w.Wh.T+v*w.Wi, 0)
    z = h @ w.Wo.T
    m = np.diff(z, axis=0)/np.diff(edges)[:, None]
    c = z[:-1]-edges[:-1, None]*m
    hi = np.r_[edges[1:-1], np.inf]
    result = []
    for q, left, right in ((j, x[k], x[j]), (k, x[j], x[i]), (i, x[i], np.inf)):
        a, d = c-c[:, q, None], m-m[:, q, None]
        root = np.divide(-a, d, out=np.zeros_like(d), where=d != 0)
        lower = np.maximum.reduce([edges[:-1], np.full(len(m), left), np.where(d < 0, root, -np.inf).max(1)])
        upper = np.minimum.reduce([hi, np.full(len(m), right), np.where(d > 0, root, np.inf).min(1)])
        bad = (d == 0) & ((a > 0) | ((a == 0) & (np.arange(10) < q)))
        ok = (upper > lower) & ~bad.any(1)
        result.append((ndtr(-lower[ok])-ndtr(-upper[ok])).sum()/ndtr(-x[k]))
    return np.array(result)


def independent(ws, n=8, samples=64):
    x, ix, _, _, _ = rule(n)
    idx = np.linspace(0, len(x)-1, samples, dtype=int)
    errors = []
    for w in ws:
        fast = integrate(w, x[idx], ix[idx])[:, :3]
        slow = np.array([direct(w, x[b], ix[b]) for b in idx])
        errors.append(np.abs(fast-slow).max())
    print("Endpoint re-split, lines", len(ws)*samples, "max absolute mass error", max(errors))
    assert max(errors) < 3e-9


def validate():
    for n in (1, 2):
        triples = locations(n)[-110:]
        early = triples[triples[:, 2] <= 5]
        for i, j in combinations(range(6), 2):
            assert sum(i in a and j in a for a in early) == 2
    spacing = np.eye(6)/np.sqrt(7)+(1-1/np.sqrt(7))/6
    np.testing.assert_allclose(spacing.T @ spacing/6, (1+np.eye(6))/42)
    ws = [noisy(load(name), .002, 1, 2098800+i)[0] for i, name in enumerate(NAMES)]
    independent(ws)
    maxima = np.zeros(4)
    rng = np.random.default_rng(2098899)
    for n in range(1, 9):
        x, ix, w0, sp, f = rule(n)
        np.testing.assert_allclose(sp.sum(1), 1)
        labels = ix[:, [1, 2, 0]]
        np.testing.assert_allclose(np.bincount(labels.ravel(), weights=(f*sp).ravel()), .1, atol=1e-13)
        u = x[np.arange(len(x)), ix[:, 2]]
        assert np.all(np.sort(x, axis=1)[:, -4] == u)
        assert np.all(np.sort(x, axis=1)[:, -3] == u)
        np.testing.assert_allclose(estimate(W(*(0*a for a in ws[0])), n*LEVEL)[0], .1)
        bound = np.sum(f.max(1)*ndtr(-4)/ndtr(-u))
        maxima[3] = max(maxima[3], bound)
        for w in ws:
            order = rng.permutation(16)
            d = np.geomspace(.05, 20, 16)
            alt = W(d*w.Wi[order], d[:, None]*w.Wh[order][:, order]/d,
                    2*w.Wo[:, order]/d+rng.normal(size=16))
            p, cost, counts = solve(w, n*LEVEL)
            assert counts[0] == len(x) and cost <= n*LEVEL and 0 <= p <= 1
            same = solve(alt, n*LEVEL)[0]
            b = solve(w, n*LEVEL, high=8.)[0]
            dense = integrate(w, x, ix, sparse=False)
            p_dense = np.sum(f*dense[:, :3])
            assert np.all(dense[:, :3] <= sp + 1e-10)
            maxima[:3] = np.maximum(maxima[:3], np.abs(np.array([same, p_dense, b])-p))
            assert abs(b-p) <= bound+1e-12
    assert maxima[:2].max() < 1e-10
    print("Pair incidence, six-spacing moments, class mass, constant tie and probability checks passed")
    print("Max |delta| gauge, dense, extend knots 4->8, largest deterministic tail bound", maxima)
    cap = 150000
    p, charge, stats = solve(ws[0], cap)
    assert charge == cap and 0 < stats[0] < stats[1] and 0 <= p <= 1
    print("Deliberate cap exhaustion, charge and lines", cap, stats[:2])


if __name__ == "__main__":
    validate()
