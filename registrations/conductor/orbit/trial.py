"""Pilot and paired confirmation for the single pulse rule."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from scipy.special import log_ndtr, ndtri_exp

from az import field, model
from response import Memory, leaders, pulse, replace, threshold

ROOT = Path(__file__).parent
RULES = 'pulse max flat shift parity second top2 fit'.split()
FIRST = 882500
CAL = 882532
DEV = 882449


def gaussian(seed, n=4096):
    return np.random.default_rng(seed).normal(size=(n, 10))


def reflect(x):
    y = x.copy()
    b, a = x[:, :-1].argsort(1)[:, -2:].T
    i = np.arange(len(x))
    hi, lo = x[i, a], x[i, b]
    s = log_ndtr(-lo)
    y[i, a] = -ndtri_exp(s + np.log(-np.expm1(log_ndtr(-hi)-s)))
    assert np.all(y[i, a] > lo)
    return y, 8-a


def fit(w, c, x):
    m = leaders(x)
    h = field.states(w, x)[0]
    tau = h[:-1] @ (-w.Wh[c]/w.Wi[c])
    return np.stack([np.linalg.lstsq(np.column_stack((m.second[k], m.gap[k])), tau[k], rcond=None)[0]
                     for lag in range(9) for k in [m.lag == lag]])


def top_two(w, c, m):
    k = np.arange(9)[:, None, None]
    p = np.arange(10)[:, None]
    j = 8-k
    x = (j == m.lag)*(m.second+m.gap) + (j == m.lag2)*m.second
    h = np.zeros((*p.shape[:1], m.gap.shape[1], len(w.Wi)))
    for v in x:
        h = (h @ w.Wh.T + v[..., None]*w.Wi).clip(0)
    return h @ (-w.Wh[c]/w.Wi[c])


def predictions(w, c, m, gamma, weights):
    p = np.arange(len(gamma)) % 2
    parity = np.array([gamma[p == i].mean() for i in (0, 1)])[p]
    a, b = weights[m.lag].transpose(2, 0, 1)
    return dict(pulse=threshold(m, gamma), max=m.second+m.gap, flat=m.second + gamma.mean()*m.gap,
                shift=threshold(m, np.roll(gamma, 1)), parity=threshold(m, parity), second=m.second,
                top2=top_two(w, c, m), fit=a*m.second+b*m.gap)


def choice(z, y, goal):
    a = z.argmax(1)
    same = a == y
    return np.array([len(a), (a == goal).sum(), same.sum(), (y != goal).sum(),
                     (same & (y != goal)).sum(), (same & (y == goal)).sum()])


def changed(base, actual, forecast):
    b = actual != base
    return np.array([b.sum(), (forecast != base).sum(), (b & (forecast == actual)).sum()])


def move(w, c, x, h, z, t, d, t0=None):
    """Intervene on only the final drive of one gate."""
    a = w.Wi[c]
    old = h[-1, :, c] if t0 is None else (a*(x[:, -1]-t0)).clip(0)
    new = (a*(x[:, -1]-(t+d))).clip(0)
    return (z + (new-old)[:, None]*w.Wo[:, c]).argmax(1)


def intervention(w, c, x, h, hv, lag, step, z, states):
    a, r, o = w
    b = -r[c]/a[c]
    t = h[-2] @ b
    g = states*b
    pred = g[lag]*step[:, None]
    raw = (hv[-2]-h[-2])*b
    j = np.argmax((g*g).mean(0))
    who = np.arange(len(a))
    values = dict(rank=np.stack([(raw*raw).sum(0), (pred*pred).sum(0), ((raw-pred)**2).sum(0)]))
    base = z.argmax(1)
    targets = dict(self=who==c, others=who!=c, strongest=who==j, total=who>=0)
    if c in (12,15):
        targets['partner'] = who == 27-c
    for name, select in targets.items():
        d = raw[:, select].sum(1)
        p = pred[:, select].sum(1)
        actual = move(w, c, x, h, z, t, d)
        guess = move(w, c, x, h, z, t, p)
        tally = []
        for ix in (lag >= 0, lag == 0, lag >= 2):
            real, estimate = d[ix], p[ix]
            tally.append(np.r_[real@real, estimate@estimate, (real-estimate)@(real-estimate),
                              changed(base[ix], actual[ix], guess[ix])])
        values[name] = np.stack(tally)
    return values


def trial(w, x, weights, cb=None, inspect=False):
    gamma, states = pulse(w)
    rms = np.sqrt(np.mean((gamma-1)**2, 1))
    c = rms.argmin()
    m = leaders(x)
    h = field.states(w, x)[0]
    z = h[-1] @ w.Wo.T
    y = z.argmax(1)
    truth = x.argsort(1)[:, -2]
    tau = h[:-1] @ (-w.Wh[c]/w.Wi[c])
    levels = predictions(w, c, m, gamma[c], weights)
    assert list(levels) == RULES
    out = {}
    audit = {}
    for k, t in levels.items():
        zz = replace(w, x, [c], t[:, :, None])
        out['replace/'+k] = choice(zz, y, truth)
        out['error/'+k] = ((t-tau)**2).sum(1)
        if inspect:
            audit[k] = zz
    last = tau.copy()
    last[-1] = levels['pulse'][-1]
    out['replace/last'] = choice(replace(w, x, [c], last[:, :, None]), y, truth)
    G = np.flatnonzero(rms < .8)
    ts = m.second[:, :, None]+m.gap[:, :, None]*gamma[G].T[m.lag]
    out['replace/group'] = choice(replace(w, x, G, ts), y, truth)
    v, lag = reflect(x)
    hv = field.states(w, v)[0]
    future = (hv[-1] @ w.Wo.T).argmax(1)
    step = v[np.arange(len(x)), 8-lag].clip(0) - x[np.arange(len(x)), 8-lag].clip(0)
    t = tau[-1]
    d = (h[-2]-hv[-2]) @ w.Wh[c] / w.Wi[c]
    actual = move(w, c, x, h, z, t, d)
    level = levels['pulse'][-1]
    coef = gamma[c, lag]
    for k, resp in [('pulse', coef), ('max', np.ones(len(x))), ('flat', np.full(len(x), gamma[c].mean())),
                    ('shift', gamma[c, lag-1]), ('fit', weights[lag, 1])]:
        p = resp*step
        estimate = move(w, c, x, h, z, t, p)
        out['causal/'+k] = np.r_[d@d, (p-d)@(p-d), changed(y, actual, estimate), changed(y, future, estimate)]
    blind = move(w, c, x, h, z, level, coef*step, level)
    out['causal/blind'] = np.r_[d@d, (coef*step-d)@(coef*step-d), changed(y, actual, blind), changed(y, future, blind)]
    # The conditional slopes use the reflected pair, preserving all other inputs.
    out['slope'] = np.stack([np.bincount(lag, a, minlength=9) for a in (d*step, step*step, d*d)])
    for key, site in [('main', c), ('other', cb if cb is not None else c)]:
        if key == 'other' and cb is None:
            continue
        ed = intervention(w, site, x, h, hv, lag, step, z, states)
        if site == c:
            np.testing.assert_array_equal(ed['total'][0,3:], out['causal/pulse'][2:5])
        out.update({key+'/'+k: a for k, a in ed.items()})
    assert all(np.isfinite(a).all() for a in out.values())
    if inspect:
        return out, (z, v, c, tau, audit, actual, t, d, lag, step)
    return out


def run(dev):
    start = process_time()
    cal = gaussian(DEV if dev else CAL, 2**14)
    for name in model.NAMES:
        w = model.load(name)
        gamma, states = pulse(w)
        c = np.mean((gamma-1)**2, 1).argmin()
        weights = fit(w, c, cal)
        rows = [trial(w, gaussian(s), weights, 15 if name=='s4' else None)
                for s in ([DEV] if dev else range(FIRST, CAL))]
        file = ROOT / (('dev-' if dev else 'test-') + name + '.npz')
        np.savez(file, **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
        print(name, c, 'rows', len(rows), 's', round(process_time()-start, 2),flush=True)

if __name__ == '__main__':
    run(sys.argv[1]=='dev')
