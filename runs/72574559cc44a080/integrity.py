"""Cross-check factorial hybrids, equivalent parameterizations and exact finite sign calls."""
from copy import copy
from itertools import permutations
import sys

import numpy as np
from scipy.stats import binom

from panel import Audit, HERE, Panel, learners, rng, independent, reorder
from report import load
from verify import data, rows


def metamorphic(ws, i):
    r = rng([5189400, i])
    p = Panel(1024, [5189401, i])
    swapped = copy(p)
    swapped.a, swapped.b = p.b, p.a
    swapped.orders = np.roll(p.orders, len(p.x), 0)
    error = 0
    for j, w in enumerate(ws):
        base = Audit(p, w, {})
        ix = r.permutation(16)
        c = np.exp2(r.integers(-3, 4, 16))
        Wi = w[:16][ix]*c
        R = w[16:272].reshape(16, 16)[ix][:, ix]*c[:, None]/c
        scale = [2., .125, 8., .25][j]
        out = (w[272:].reshape(10, 16)[:, ix]+r.normal(size=16))*scale/c
        alt = Audit(p, np.r_[Wi, R.ravel(), out.ravel()], {})
        for case, multiplier in [(alt, scale), (Audit(swapped, w, {}), 1.)]:
            assert np.array_equal(base.y, case.y)
            for x, y in [(base.d, case.d), (base.t, case.t)]:
                error = max(error, np.max(np.abs(y/multiplier-x)/(1+np.abs(x))))
            for k in 'CQUXJPGV':
                x = base.scales[k]
                y = case.scales[k]
                error = max(error, np.max(np.abs(y/multiplier-x)/(1+np.abs(x))))
    assert error < 1e-10
    return error


def coupled(i):
    r = rng([5189402, i])
    n = 127
    d, t, f, g = r.integers(0, 17, (4, n))
    w = r.integers(1, 32, n)
    p = w/w.sum()
    assert abs(independent(d, t, p)-p@(d[:, None] > t[None, :])@p) < 1e-12
    t, g = t+r.random(n), g+r.random(n)
    a = np.repeat(np.arange(n), w)
    a = a[np.argsort((d-t)[a])]
    b = np.repeat(np.arange(n), w)
    b = b[np.argsort((f-g)[b])]
    for reverse in (False, True):
        v = b[::-1] if reverse else b
        np.testing.assert_allclose(reorder(d, t, f, g, p, reverse),
                                   [(f[v] > t[a]).mean(), (d[a] > g[v]).mean()], atol=1e-12)


def game(ws, i, z):
    """All 120 paths, true score reconstructed against all nine rivals."""
    x, label, weight = [q.numpy() for q in rows(5180000+i, 8192)]
    n = len(x)
    a, b = label[:, 0], label[:, 1]
    order = np.broadcast_to(np.arange(10), (n, 10))
    rest = order[(order != a[:, None]) & (order != b[:, None])].reshape(n, 8)
    design = np.array([[1, 1, 1, 1], [-1, 1, -1, 1], [-1, 1, 1, -1], [1, 1, -1, -1.]])
    views = []
    for w in ws:
        v, r, o = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
        h = np.zeros((n, 4, 16))
        for token in x.transpose(2, 0, 1)[:-1]:
            h = np.maximum(h@r.T+token[:, :, None]*v, 0)
        delta = (h[:, 0]-h[:, 1])@r.T
        e = v*(x[:, 0, 9]-x[:, 2, 9])[:, None]
        last = np.maximum(h@r.T+x[:, :, 9, None]*v, 0)@o.T
        diff = np.abs(o[a]-o[b])
        q = np.sqrt(np.var(last, axis=2).mean(1))
        scales = dict(Q=q, U=np.sqrt(weight@(q*q)), C=np.sum(diff*abs(delta), axis=1)/4,
                      X=np.sum(diff*abs(e), axis=1)/4,
                      J=np.sum(diff*np.minimum(abs(e), abs(delta)), axis=1)/4)
        zi = np.take_along_axis(last, np.c_[a, b, rest][:, None, :], axis=2)
        zi -= zi[:, :, :2].mean(2, keepdims=True)
        coef = np.linalg.solve(design, (zi[:, :, 0]-zi[:, :, 1]).T)
        views.append((scales, coef, zi[:, :, 2:]))
    err = 0
    checks = 0
    for start, prefix in zip(views[:2], ('WF.', 'MF.')):
        for scale in 'CQUXJ':
            opts = []
            for scales, coef, outsider in [start, views[2]]:
                u = np.broadcast_to(scales[scale], (n,))
                opts.append((coef/u, outsider/u[:, None, None]))
            value = np.empty(32)
            for mask in range(32):
                terms = [opts[(mask >> j) & 1][0][j] for j in range(4)]
                gap = (design@np.stack(terms)).T/2
                actual = np.where(label == a[:, None], gap, -gap)
                rest = opts[mask >> 4][1]
                value[mask] = weight@((actual > -actual) & (actual > rest.max(2))).all(1)
            parts = np.zeros(5)
            for path in permutations(range(5)):
                mask = 0
                for j in path:
                    nxt = mask | (1 << j)
                    parts[j] += value[nxt]-value[mask]
                    mask = nxt
            for part, name in zip(parts/120, ('D', 'bias', 'order', 'high', 'rival')):
                err = max(err, abs(part-z[prefix+scale+'.five.'+name][i]))
                checks += 1
    assert err < 1e-10
    return err, checks


def signs():
    with np.load(HERE/'finite.npz') as f:
        counts, observed = f['counts'], f['signs']
        a, b = counts[..., 0], counts[..., 1]
        valid = a >= 0
        cut = .05/(2*a.size)
        left = valid & (binom.cdf(a, a+b, .5) < cut)
        right = valid & (binom.sf(a-1, a+b, .5) < cut)
        np.testing.assert_array_equal(observed, right.any(1).astype(int)-left.any(1))
        print('independent binomial calls agree', observed.size)
        for i in np.where(observed[:, 0] <= 0)[0]:
            last = np.where(valid[i, :, 0])[0][-1]
            print('nonpositive or unresolved', f['seeds'][i], 'n', f['ns'][i],
                  'gained, lost', counts[i, last, 0])
        for v in [observed[:176], observed[176:]]:
            g = v[v[:, 0] == 1]
            print('positive gain only', len(g), 'below / above / unresolved for C Q U* G iidRMS flip50')
            print(np.array([(g[:, 1:7] == sign).sum(0) for sign in [1, -1, 0]]))


def transfer(ws, n):
    z = load('stress')
    result = np.empty((n, 3, 3))
    for i, triple in enumerate(ws[:n]):
        x, eta = rng([5189500, i]).standard_normal((2, 8192, 10))
        for j, (lab, w) in enumerate(zip('WMF', triple)):
            a, r, o = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
            h = np.zeros((len(x), 16))
            for t in x.T:
                h = np.maximum(h@r.T+t[:, None]*a, 0.)
            scores = h@o.T
            lead = scores.argmax(1)
            scales = [z[lab+'.scale.'+k][i] for k in ('flip10', 'flip50', 'iidRMS')]
            for k, scale in enumerate(scales[:2]):
                result[i, j, k] = ((scores+scale*eta).argmax(1) != lead).mean()
            top = scores[np.arange(len(x)), lead].copy()
            scores[np.arange(len(x)), lead] = -np.inf
            result[i, j, 2] = np.sqrt(np.mean((top-scores.max(1))**2))/scales[2]
    for part in (result[:176], result[176:]):
        if len(part):
            print('Independent Gaussian calibration transfer n', len(part), 'rows W M F, flip10 flip50 RMS ratio')
            print(part.mean(0))
            print('SD', part.std(0))


def run(quick):
    _, ws = learners()
    us = data().numpy()
    np.testing.assert_array_equal(ws[:, 1:], us)
    z = load('main')
    examples = [0] if quick else [0, 1, 174, 175, 176, 177, 302, 303]
    checks, gauge, error = 0, 0, 0
    for i in examples:
        coupled(i)
        gauge = max(gauge, metamorphic(ws[i], i))
        e, n = game(us[i], i, z)
        error = max(e, error)
        checks += n
    print('starts (zero-indexed)', examples, 'gauge worst relative error', gauge)
    print('all-rival permutation Shapley', checks, 'worst absolute error', error)
    transfer(us, 2 if quick else len(us))
    if not quick:
        signs()


if __name__ == '__main__':
    run('quick' in sys.argv)
