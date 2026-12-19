"""Can isolated inputs predict a recurrent gate and the effects of edits to its inputs?

Finding: research/findings/gate_memory.md
"""
import numpy as np
from scipy.special import log_ndtr, ndtri_exp

from az import field, impulse, model

FIRST, CAL = 882500, 882532
RULES = 'pulse max flat shift parity second top2 fit'.split()


def gaussian(seed, n=4096):
    return np.random.default_rng(seed).normal(size=(n, 10))


def reflect(x):
    """Reflect the largest prefix value's quantile conditional on the remaining inputs."""
    y = x.copy()
    b, a = x[:, :-1].argsort(1)[:, -2:].T
    i = np.arange(len(x))
    hi, lo = x[i, a], x[i, b]
    s = log_ndtr(-lo)
    new = -ndtri_exp(s + np.log(-np.expm1(log_ndtr(-hi)-s)))
    assert np.all(new > lo)
    y[i, a] = new
    return y, 8-a, new.clip(0)-hi.clip(0)


def fit(w, c):
    x = gaussian(CAL, 16384)
    m = impulse.leaders(x)
    h = field.states(w, x)[0]
    tau = h[:-1] @ (-w.Wh[c]/w.Wi[c])
    features = np.stack([m.second, m.gap], -1)
    return np.stack([np.linalg.lstsq(features[k], tau[k], rcond=None)[0] for k in (m.lag == i for i in range(9))])


def predictions(w, c, m, gamma, weights):
    p = np.arange(len(gamma)) % 2
    parity = np.array([gamma[p == i].mean() for i in (0, 1)])[p]
    a, b = weights[m.lag].transpose(2, 0, 1)
    return dict(pulse=m.threshold(gamma), max=m.second+m.gap, flat=m.second+gamma.mean()*m.gap,
                shift=m.threshold(np.roll(gamma, 1)), parity=m.threshold(parity), second=m.second,
                top2=impulse.two_inputs(w, m, c), fit=a*m.second+b*m.gap)


def choice(z, y, goal):
    a = z.argmax(1)
    same = a == y
    return np.array([len(a), (a == goal).sum(), same.sum(), (y != goal).sum(), (same & (y != goal)).sum()])


def changed(base, actual, forecast):
    return np.array([(actual != base).sum(), (forecast != base).sum(),
                     ((actual != base) & (forecast == actual)).sum()])


def perturb(w, c, last, z, level, delta):
    """Change one final activation by the difference of two ramps."""
    drive = w.Wi[c]*(last-level)
    jump = (drive-w.Wi[c]*delta).clip(0)-drive.clip(0)
    return (z + jump[:, None]*w.Wo[:, c]).argmax(1)


def contributions(w, c, last, h, dh, lag, step, z, states, partner=None):
    b = -w.Wh[c]/w.Wi[c]
    t = h @ b
    gain = states*b
    pred = gain[lag]*step[:, None]
    raw = dh*b
    strongest = np.argmax((gain*gain).mean(0))
    who = np.arange(len(b))
    values = dict(rank=np.stack([(raw*raw).sum(0), (pred*pred).sum(0), ((raw-pred)**2).sum(0)]))
    base = z.argmax(1)
    j = strongest
    actual = perturb(w, c, last, z, t, raw[:, j])
    for key, est in [('flat', gain[:, j].mean()*step), ('shift', gain[lag-1, j]*step)]:
        guess = perturb(w, c, last, z, t, est)
        values[key] = np.r_[np.sum((raw[:, j]-est)**2), changed(base, actual, guess)]
    targets = dict(self=who == c, others=who != c, strongest=who == strongest)
    if partner is not None:
        targets['partner'] = who == partner
    for name, select in targets.items():
        d, p = raw[:, select].sum(1), pred[:, select].sum(1)
        actual = perturb(w, c, last, z, t, d)
        guess = perturb(w, c, last, z, t, p)
        tally = []
        for ix in (lag >= 0, lag == 0, lag >= 2):
            real, estimate = d[ix], p[ix]
            tally.append(np.r_[real@real, estimate@estimate, (real-estimate)@(real-estimate),
                               changed(base[ix], actual[ix], guess[ix])])
        values[name] = np.stack(tally)
    return values


def trial(w, x, weights, partner=None):
    gamma, states = impulse.pulse(w)
    rms = np.sqrt(np.mean((gamma-1)**2, 1))
    c = rms.argmin()
    m = impulse.leaders(x)
    h = field.states(w, x)[0]
    z = h[-1] @ w.Wo.T
    y = z.argmax(1)
    truth = x.argsort(1)[:, -2]
    tau = h[:-1] @ (-w.Wh[c]/w.Wi[c])
    levels = predictions(w, c, m, gamma[c], weights)
    out = {}
    for key, t in levels.items():
        zz = impulse.replace(w, x, [c], t[:, :, None])
        out['replace/'+key] = choice(zz, y, truth)
        out['error/'+key] = ((t-tau)**2).sum(1)
    last = tau.copy()
    last[-1] = levels['pulse'][-1]
    out['replace/last'] = choice(impulse.replace(w, x, [c], last[:, :, None]), y, truth)
    group = np.flatnonzero(rms < .8)
    ts = m.second[:, :, None] + m.gap[:, :, None]*gamma[group].T[m.lag]
    out['replace/group'] = choice(impulse.replace(w, x, group, ts), y, truth)

    v, lag, step = reflect(x)
    hv = field.states(w, v)[0]
    future = (hv[-1] @ w.Wo.T).argmax(1)
    dh = hv[-2]-h[-2]
    d = dh @ (-w.Wh[c]/w.Wi[c])
    actual = perturb(w, c, x[:, -1], z, tau[-1], d)
    coef = gamma[c, lag]
    for key, resp in [('pulse', coef), ('max', 1.), ('flat', gamma[c].mean()),
                      ('shift', gamma[c, lag-1]), ('fit', weights[lag, 1]), ('blind', coef)]:
        p = resp*step
        ref = levels['pulse'][-1] if key == 'blind' else tau[-1]
        estimate = perturb(w, c, x[:, -1], z, ref, p)
        out['causal/'+key] = np.r_[d@d, (p-d)@(p-d), changed(y, actual, estimate), changed(y, future, estimate)]
    out['slope'] = np.stack([np.bincount(lag, a, minlength=9) for a in (d*step, step*step, d*d)])
    for key, site, other in [('main', c, partner), ('other', partner, c)]:
        if site is not None:
            edges = contributions(w, site, x[:, -1], h[-2], dh, lag, step, z, states, other)
            out.update({key+'/'+k: a for k, a in edges.items()})
    assert all(np.isfinite(a).all() for a in out.values())
    return out


def collect(name):
    w = model.load(name)
    gamma, _ = impulse.pulse(w)
    c = np.mean((gamma-1)**2, 1).argmin()
    weights = fit(w, c)
    rows = [trial(w, gaussian(s), weights, 15 if name == 's4' else None) for s in range(FIRST, CAL)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def f1(v):
    return 2*v[:, -1]/(v[:, -2]+v[:, -3])


def interval(v):
    return np.r_[v[0], np.quantile(v[1:], [.025, .975])].round(6)


def report(rows):
    n = CAL-FIRST
    draws = np.random.default_rng(882533).integers(n, size=(20000, n))
    counts = np.vstack([np.ones(n), [np.bincount(v, minlength=n) for v in draws]])
    checks = []

    def calc(key, index=None, ids=model.NAMES):
        x = np.sum([rows[name][key] for name in ids], 0)
        return counts @ (x if index is None else x[:, index])

    def test(name, v, lo=-np.inf, hi=np.inf):
        a, b = np.quantile(v[1:], [.025, .975])
        ok = lo < a and b < hi
        checks.append(ok)
        print('PASS' if ok else 'MISS', name, *np.round([v[0], a, b], 7), lo, hi)

    def agreement(rule='pulse', ids=model.NAMES, wrong=False):
        x = calc('replace/'+rule, ids=ids)
        return x[:, 4]/x[:, 3] if wrong else x[:, 2]/x[:, 0]

    print('PCG64 4096 rows per block', FIRST, 'through', CAL-1, 'calibration', CAL,
          '16384 rows, 20000 paired block percentile draws seed 882533')
    for name in model.NAMES:
        w = model.load(name)
        gamma, states = impulse.pulse(w)
        h = field.states(w, gaussian(CAL, 16384))[0][-2]
        c = np.mean((gamma-1)**2, 1).argmin()
        print(name, 'site', c, 'gamma', gamma[c].round(6))
        data = rows[name]
        ref = data['replace/pulse'].sum(0)
        print('baseline', ref[0]-ref[3], 'of', ref[0])
        print('rule, accuracy, same choice, same given mistake, final threshold RMSE')
        for k in [*RULES, 'last', 'group']:
            q = data['replace/'+k].sum(0)
            rmse = np.sqrt(data['error/'+k][:, -1].sum()/q[0]) if k in RULES else None
            print(k, *np.round([q[1]/q[0], q[2]/q[0], q[4]/q[3]], 6), round(rmse, 6) if k in RULES else '-')
        a, b, _ = data['slope'].sum(0)
        print('measured', np.round(a/b, 6))
        print('causal, actual, predicted, same destination, F1, relative drive SSE, full-prefix F1')
        for k in ('pulse', 'max', 'shift', 'flat', 'fit', 'blind'):
            q = calc('causal/'+k, ids=[name])
            print(k, *q[0, 2:5].astype(int), *np.round([f1(q[:, 2:5])[0], q[0, 1]/q[0, 0], f1(q)[0]], 6))
        for role in (['main', 'other'] if name == 's4' else ['main']):
            true, pred, err = data[role+'/rank'].sum(0)
            j = pred.argmax()
            print('target', c if role == 'main' else 15, 'strongest true, predicted, power captured, relative SSE',
                  true.argmax(), j, true[j]/true.max(), err[j]/true[j])
            b = abs(w.Wh[c if role == 'main' else 15])
            print('exploratory: largest by weight, weight x input, x state SD, x mean pulse',
                  b.argmax(), (b*abs(w.Wi)).argmax(), (b*h.std(0)).argmax(), (b*states.mean(0)).argmax())
            for k in ('flat', 'shift'):
                v = calc(role+'/'+k, ids=[name])
                print('strongest', k, 'relative SSE', v[0, 0]/true[j], 'F1', interval(f1(v)))
            for k in ('self', 'others', 'strongest', 'partner'):
                if role+'/'+k in data:
                    q = calc(role+'/'+k, 0, [name])
                    print(k, 'RMS', round(np.sqrt(q[0, 0]/ref[0]), 6), 'changes', int(q[0, 3]), 'F1', interval(f1(q)))

    print('A. Substitute throughout. Estimate, paired 95% interval, required bounds')
    for name, bound in zip(model.NAMES, [.97, .80, .94, .97, .50, .88]):
        test('match '+name, agreement(ids=[name]), bound, .67 if name == 's3' else np.inf)
    test('match', agreement(), .86)
    test('wrong example', agreement(ids=['example'], wrong=True), .80)
    test('wrong', agreement(wrong=True), .67)
    for name in ('example', 's0', 's3', 's4'):
        test('gain over M '+name, agreement(ids=[name])-agreement('max', [name]), .018 if name == 'example' else .10)
    for k in ('max', 'flat', 'shift', 'parity'):
        test('gain over '+k, agreement()-agreement(k), .012 if k == 'parity' else .06)
    test('disagreement over top2', (1-agreement())/(1-agreement('top2')), hi=.90)
    for k, limit in [('max', .27), ('parity', .65)]:
        test('threshold SSE vs '+k, calc('error/pulse', -1)/calc('error/'+k, -1), hi=limit)
    for k in RULES:
        print('pooled', k, 'agreement', interval(agreement(k)), 'on errors', interval(agreement(k, wrong=True)),
              'gain over', interval(agreement()-agreement(k)))

    print('B. Change only one final threshold')
    u = calc('causal/pulse')
    for k, limit in [('max', .38), ('flat', .60)]:
        test('delta SSE vs '+k, u[:, 1]/calc('causal/'+k, 1), hi=limit)
    test('F1', f1(u[:, 2:5]), .72)
    for name in ('example', 's4'):
        test('F1 '+name, f1(calc('causal/pulse', ids=[name])[:, 2:5]), .8)
    test('F1 gain vs max', f1(u[:, 2:5])-f1(calc('causal/max')[:, 2:5]), .06)
    test('F1 full donor', f1(u), hi=.45)
    for k in ('pulse', 'max', 'shift', 'flat', 'fit', 'blind'):
        v = calc('causal/'+k)
        print('pooled', k, 'tally', v[0, 2:].astype(int), 'F1', interval(f1(v[:, 2:5])), 'full', interval(f1(v)))

    print('C. Which connections carry the change?')
    for j, role in [(12, 'main'), (15, 'other')]:
        a, b = [calc(role+'/'+k, 0, ['s4']) for k in ('partner', 'self')]
        test('cross/self SSE '+str(j), a[:, 0]/b[:, 0], 3)
        test('cross/self count '+str(j), a[:, 3]/b[:, 3], 1.5)
        test('cross F1 '+str(j), f1(a), .65)
    for q, j in [(1, 0), (2, 2)]:
        a, b = [calc('main/'+k, q, ['example', 's1', 's2'])[:, 0] for k in ('self', 'others')]
        test('RMS ratio lag '+str(j), np.sqrt(a/b if q == 1 else b/a), 3)
    print('Registered', sum(checks), 'of', len(checks))


if __name__ == '__main__':
    report({name: collect(name) for name in model.NAMES})
