"""Exploratory fixed readout edits on disjoint calibration and test quartets."""

import numpy as np
from scipy.special import ndtr
from panel import Audit, Panel, ST, rms

DOSES = [.005, .02, .10]
NAMES = ['D', 'lowerT', 'margin', 'pureD', 'pureT', 'sham']


def contrast(p, h, o):
    return ((o[p.a]-o[p.b])*(ST[:, :, None]*h).mean(0)).sum(1)


def train(s, row, quick):
    p, i, h = s.p, s.p.i, s.hidden
    o = s.drive[-1]
    z = h@o.T
    q = .10*s.scales['Q']
    width = s.d-s.t
    weights = p.w*np.exp(-.5*(width/q)**2)/(np.sqrt(2*np.pi)*q)

    def gradient(a, b, v):
        g = np.zeros_like(o)
        np.add.at(g, a, weights[:, None]*v)
        np.add.at(g, b, -weights[:, None]*v)
        return g

    gd = gradient(p.a, p.b, (h*ST[:, :, None]).mean(0))
    y = np.where(ST > 0, p.a, p.b)
    old = np.where(ST < 0, p.a, p.b)
    other = z.copy()
    other[:, i, p.a] = other[:, i, p.b] = -np.inf
    k = np.arange(4)[:, None]
    true = z[k, i, y]
    pair = true-z[k, i, old]
    outside = 2*(true-other.max(2))
    margin = np.minimum(pair, outside)
    j = margin.argmin(0)
    np.testing.assert_allclose(margin[j, i], width, rtol=1e-10, atol=1e-10)
    within = pair[j, i] <= outside[j, i]
    rival = np.where(within, old[j, i], other[j, i].argmax(1))
    gm = gradient(y[j, i], rival, h[j, i]*np.where(within, 1., 2.)[:, None])
    gt = gm-gd
    flat = h.reshape(-1, 16)
    cov = flat.T@(h*p.w[None, :, None]).reshape(-1, 16)/4
    inv = np.linalg.pinv(cov, rcond=1e-12, hermitian=True)
    dd = np.sum(gd*(gd@inv))
    tt = np.sum(gt*(gt@inv))
    cross = np.sum(gt*(gd@inv))
    row['cosine'] = cross/np.sqrt(dd*tt)
    row['normRatio'] = np.sqrt(dd/tt)
    row['pairBind'] = weights@within/weights.sum()
    moves = {}
    gradients = [gd, gt, gm, gd-gt*(cross/tt), gt-gd*(cross/dd), np.roll(gm, 1, axis=0)]
    for key, g in zip(NAMES, gradients):
        direction = g@inv
        step = direction*s.scales['U']/np.sqrt(np.sum(direction*(direction@cov))/10)
        moves[key] = step
        row[key+'.gradD'] = np.sum(step*gd)
        row[key+'.gradT'] = np.sum(step*gt)
        if quick:
            def probe(eps):
                moved = o+eps*step
                d = contrast(p, h, moved)
                width = d-p.summary(h@moved.T, d)[1]
                return p.w@ndtr(width/q)
            e = 1e-8
            numeric = (probe(e)-probe(-e))/(2*e)
            np.testing.assert_allclose(numeric, np.sum(step*gm), atol=3e-5, rtol=1e-5)
    assert abs(row['pureD.gradT']) < 1e-7 and abs(row['pureT.gradD']) < 1e-7
    return moves


def measure(s, moves, row):
    p, h = s.p, s.hidden
    z = h@s.drive[-1].T
    row['Y'] = base = p.w@s.y
    for key, step in moves.items():
        dz = h@step.T
        dd = contrast(p, h, step)
        row[key+'.rms'] = np.sqrt(p.w@(rms(dz)**2))/s.scales['U']
        for dose in DOSES:
            name = f'{key}.{dose}.'
            d = s.d+dose*dd
            ok, t = p.summary(z+dose*dz, d)[:2]
            neg = p.summary(z-dose*dz)
            actual = p.w@ok-base
            row[name+'actual'] = actual
            row[name+'odd'] = (actual-(p.w@neg-base))/2
            row[name+'D'] = p.w@(d > s.t)-base
            row[name+'T'] = p.w@(s.d > t)-base
            row[name+'flip'] = p.w@(s.y != ok)


def probe(w, i, quick):
    a = 5189900 if quick else 5189800
    cal, test = Panel(4096, [a, i]), Panel(4096, [a+1, i])
    sample = {}
    for label, model in zip('WF', w[[1, 3]]):
        row = {}
        moves = train(Audit(cal, model, {}), row, quick)
        measure(Audit(test, model, {}), moves, row)
        sample.update({label+'.'+k: v for k, v in row.items()})
    return sample
