"""Exploratory independent scales, zero-overlap controls and score-level boost rescues."""
from types import SimpleNamespace

import numpy as np
from panel import S, T, ST, Panel, Audit, factorial, positive, rng


def local(z):
    best = np.sort(z, axis=-1)[..., -3:]
    return best[..., 2]-best[..., 1], best[..., 2]-best[..., 0]


def iid(w, x, eta):
    """Unrelated sequences, independent Gaussian directions in score space."""
    a, r, o = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
    h = np.zeros((len(x), 16))
    for t in x.T:
        h = np.maximum(h@r.T+t[:, None]*a, 0.)
    z = h@o.T
    i, lead = np.arange(len(x)), z.argmax(1)
    slope = eta-eta[i, lead, None]
    gaps = z[i, lead, None]-z
    dose = np.divide(gaps, slope, out=np.full_like(gaps, np.inf), where=slope > 0).min(1)
    flip10, flip50 = np.quantile(dose, [.1, .5])
    assert np.isfinite(flip50) and flip10 > 0
    for sigma, rate in [(flip10, .1), (flip50, .5)]:
        assert abs(((z+sigma*eta).argmax(1) != lead).mean()-rate) < .001
    gap = local(z)[0]
    return dict(iidRMS=np.sqrt(np.mean(gap**2)), iidMedian=np.median(gap),
                flip10=flip10, flip50=flip50)


def secant(s):
    x, y, wi, o = s.drive
    dx = x-y
    gap = np.abs(dx)
    span = s.p.overlap(x, y, wi, o)[1]
    fallback = ((x+s.p.h[:, None]*wi > 0).astype(float)-(x+s.p.l[:, None]*wi > 0))
    k = np.divide(span*np.sign(wi), gap, out=fallback, where=gap != 0)
    return k


def gate_controls(s, cal, perm, sample, out):
    x, y, wi, o = s.drive
    p = s.p
    g = (o[p.a]-o[p.b])*(x-y)/4
    k = secant(s)
    assert np.max(abs((g*k).sum(1)-s.d)/(1+s.scales['Q'])) < 1e-11
    b = np.sign(g*wi)*np.abs(o[p.a]-o[p.b])/4
    cap = b*np.minimum(abs(x-y), abs(wi)*(p.h-p.l)[:, None])
    hi, lo = np.maximum(cap, 0).sum(1), np.minimum(cap, 0).sum(1)
    bound = np.maximum(hi, -lo)
    out['zeroBound'] = p.w@(bound == 0)
    for key, replacement in dict(avg=cal.p.w@secant(cal), perm=k[perm], weighted=k[sample],
                                 sat=np.sign(wi)).items():
        d = (g*replacement).sum(1)
        ok = d > s.t
        out[key+'.joint'] = p.w@ok
        out[key+'.changed'] = p.w@(ok != s.y)
        out[key+'.outside'] = p.w@((d > hi+1e-10) | (d < lo-1e-10))
        out[key+'.impossible'] = p.w@(ok & (hi <= s.t))
    return positive(bound)


def boost(s, out):
    """Split a physical edit in raw logit units. Restore each nuisance term alone."""
    x, y, wi, o = s.drive
    p = s.p
    x1, y1 = x+(x-y)/8, y-(x-y)/8
    h = p.final(x1, y1, wi)
    z = (h.reshape(-1, 16)@o.T).reshape(4, -1, 10)
    d = p.overlap(x1, y1, wi, o)[0]
    ok, t, _, _, _, m, outside, _ = p.summary(z, d)
    terms = (d, (ST*m).mean(0), (T*m).mean(0), (S*m).mean(0), np.maximum(outside, 0.))
    factual = SimpleNamespace(terms=terms, y=ok)
    factorial(s, factual, 1., 1., out, 'boost')
    out['actual'] = p.w@ok
    out['score'] = p.w@(d > s.t)
    out['both'] = p.w@((t > s.t) & (d > s.d))
    for j, name in enumerate(['D', 'bias', 'order', 'high', 'rival']):
        tmp = list(terms)
        tmp[j] = s.terms[j]
        D, bias, order, high, hurdle = tmp
        y = (D+ST*bias+T*order+S*high > hurdle).all(0)
        out['restore.'+name] = p.w@y


def probe(ws, i, pilot):
    n = 4096
    keys = [5186000+i, 5187000+i, 5188000+i, [5188500, i]]
    if pilot:
        keys = [5189300+i*4+j for j in range(4)]
    p, cal = Panel(n, keys[0]), Panel(n, keys[2])
    r = rng(keys[1])
    x, eta = r.standard_normal((2, 2*n, 10))
    q = rng(keys[3])
    perm = q.permutation(n)
    sample = q.choice(n, n, p=p.w)
    results, views = {}, {}
    for w, lab in zip(ws[1:], 'WMF'):
        s, ref = Audit(p, w, {}), Audit(cal, w, {})
        row = dict(Y=p.w@s.y)
        scales = iid(w, x, eta)
        gap, third = local(s.hidden@s.drive[-1].T)
        gap_cal = local(ref.hidden@ref.drive[-1].T)[0]
        g, wg = gap_cal.ravel(), np.tile(cal.w/4, 4)
        j = g.argsort()
        scales.update(G=np.sqrt(np.mean(gap**2, 0)), G3=np.sqrt(np.mean(third**2, 0)),
                      calRMS=np.sqrt(wg@(g*g)), calMedian=g[j[np.searchsorted(wg[j].cumsum(), .5)]],
                      tight=gate_controls(s, ref, perm, sample, row))
        assert all(np.all(u > 0) for u in scales.values())
        row.update({'scale.'+key: np.average(np.broadcast_to(u, p.w.shape), weights=p.w)
                    for key, u in scales.items()})
        views[lab] = {key: (s.d/u, s.t/u) for key, u in scales.items()}
        boost(s, row)
        results.update({lab+'.'+k: v for k, v in row.items()})
    for first in 'WM':
        gain = results['F.Y']-results[first+'.Y']
        results[first+'F.gain'] = gain
        for k, (d0, t0) in views[first].items():
            d1, t1 = views['F'][k]
            results[first+'F.'+k] = (gain+p.w@(d1 > t0)-p.w@(d0 > t1))/2
    return results
