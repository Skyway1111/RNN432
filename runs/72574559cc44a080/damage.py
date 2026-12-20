"""Choose a readout dose on a second panel by loss of currently correct quartets."""

import numpy as np

from panel import Panel, Audit, ST
from edit import train, contrast


def limits(s, step, both):
    p = s.p
    z = s.hidden@s.drive[-1].T
    dz = s.hidden@step.T
    true = np.where(ST > 0, p.a, p.b)
    cells = np.arange(4)[:, None]
    value = z[cells, p.i, true, None]-z
    slope = dz[cells, p.i, true, None]-dz
    value[cells, p.i, true] = 1.
    top = np.divide(-value, slope, out=np.full_like(value, np.inf), where=slope < 0).min((0, 2))
    if not both:
        return top
    low = np.divide(-value, slope, out=np.full_like(value, -np.inf), where=slope > 0).max((0, 2))
    dead = ((slope == 0) & (value <= 0)).any((0, 2))
    low[dead] = np.inf
    np.testing.assert_array_equal((low < 0) & (top > 0), s.y)
    return low, top


def assay(w, cal, fit, test):
    moves = train(Audit(cal, w, {}), {}, False)
    a, b = Audit(fit, w, {}), Audit(test, w, {})
    out = dict(Y=test.w@b.y, calibration=fit.w@a.y)
    for key, step in moves.items():
        exits = limits(a, step, False)[a.y]
        k = exits.argsort()
        mass = fit.w[a.y][k].cumsum()
        if len(mass):
            d = exits[k[np.searchsorted(mass, .05*mass[-1])]]
        else:
            d = np.inf
        out[key+'.skipped'] = float(not np.isfinite(d))
        dose = d if np.isfinite(d) else 0.
        out[key+'.dose'] = dose
        out[key+'.fitHarm'] = fit.w[a.y]@(exits <= dose)
        low, high = limits(b, step, True)
        actual = (low < dose) & (dose < high)
        z = b.hidden@(b.drive[-1]+dose*step).T
        np.testing.assert_array_equal(test.summary(z), actual)
        out[key+'.rescued'] = test.w@(actual & ~b.y)
        out[key+'.lost'] = test.w@(~actual & b.y)
        out[key+'.delta'] = test.w@actual-out['Y']
        out[key+'.score'] = test.w@(b.d+dose*contrast(test, b.hidden, step) > b.t)-out['Y']
    return out


def probe(w, i, quick):
    base = 5189900 if quick else 5189800
    cal = Panel(4096, [base, i])
    fit, test = [Panel(8192, [base+j, i]) for j in [2, 3]]
    result = {}
    for lab, model in zip('WF', w[[1, 3]]):
        row = assay(model, cal, fit, test)
        result.update({lab+'.'+k: v for k, v in row.items()})
    return result
