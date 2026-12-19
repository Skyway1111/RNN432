"""Forecast a single changed batch, two fresh streams and the probability of a decision reversal.

Finding: research/findings/pulse.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cache
from hashlib import sha256

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, owens_t

from az import field, jumps, response, zoo
from experiments.gate_jumps import panel
from experiments.momentum import gradient
from experiments.reversal import advance

DEV = range(865000, 865012)
SEEDS = range(867000, 867128)
AGE = 4096
TIMES = np.array([1, 4, 8, 16, 32, 64])
ARMS = [(1., 1024, 'ABC'), (.5, 1024, 'ABC'), (1., 256, 'AC'), (1., 4096, 'AC')]


def batches(seed, n):
    streams = [torch.Generator().manual_seed(seed+k) for k in (3000000, 4000000)]
    for _ in range(TIMES[-1]):
        x = [torch.randn(4096, n, generator=g) for g in streams]
        yield [(v, v.sort(dim=1, stable=True).indices[:, -2]) for v in x]


def train(state, seed, n):
    """A and C are independent. B uses C's first batch and all later A batches."""
    plans = [(rate, count, name, deepcopy(state)) for rate, count, names in ARMS for name in names]
    out = []
    for t, batch in enumerate(batches(seed, n)):
        for rate, count, name, arm in plans:
            x, labels = batch[int(name == 'C' or name == 'B' and t == 0)]
            arm[1].param_groups[0]['lr'] *= rate
            zoo.update(arm, x[:count], labels[:count])
        out.append(np.stack([zoo.flat(arm[0]) for _, _, _, arm in plans]))
    np.testing.assert_array_equal(out[0][[1, 4]], out[0][[2, 5]])
    return np.stack(out)


@cache
def design(n, seed, order):
    x = panel(n, seed, order)
    return x, x.argsort(1, kind='stable')[:, -2]


def moments(w, s, basis):
    x, y = design(len(w.Wo), 867810, 14)
    a = b = 0.
    for i in range(0, len(x), 2048):
        z = x[i:i+2048]
        rows = jumps.rows(w, z, *jumps.residuals(w, z, y[i:i+2048]))
        projected = (rows*s) @ basis
        a += projected.sum(0)
        b += np.einsum('mi,mi->i', projected, projected)
    g = a/len(x)
    return g, (b/len(x)-g*g).clip(0)/1024


def forecast(seed, size, state):
    d, n = size
    w = field.unpack(state[0], d, n)
    s = response.scale(state[2], AGE)
    H, K = response.curvature(w, panel(n, 867800, 13))
    lam, U = response.modes(H, s)
    alt, V = response.modes(K, s)
    alt *= lam.sum()/alt.sum()
    diag = (U*U) @ lam
    rates = response.rates(d, AGE, TIMES[-1])
    assert lam.max()*rates.max() < 38
    grad, noise = moments(w, s, U)

    def first(x, y):
        z = x[:1024].double().numpy()
        return jumps.rows(w, z, *jumps.residuals(w, z, y[:1024].numpy())).mean(0)

    a, b = (first(*row) for row in next(batches(seed, n)))
    delta = s*(b-a)
    paths = []
    for rate in (rates, .5*rates):
        def shock(values, basis):
            return (response.pulse(values, rate, AGE)*(delta @ basis)) @ basis.T

        clipped = np.maximum(0., 1-rate[1:, None]*(lam+.001))
        damped = -rate[0]*np.vstack([np.ones_like(lam), clipped]).cumprod(0)
        diagonal = np.where(delta == 0, 0., response.pulse(diag, rate, AGE)*delta)
        paths.append(np.stack([shock(lam, U), shock(lam*0, U), shock(alt.clip(max=36/rate.max()), V),
                               diagonal, response.pulse(lam[:1], rate, AGE)*delta,
                               (damped*(delta @ U)) @ U.T]))
    return lam.clip(0), U, s, grad, noise, rates, np.stack(paths)


def probability(delta, pair, independent, shared=0.):
    """Single-stream reversal and disagreement between streams, integrating one shared drift."""
    total = independent+shared
    z = delta/np.sqrt(np.maximum(total, 1.e-24))
    tie = pair[:, :1] > pair[:, 1:]
    p = np.where(total > 1.e-24, ndtr(-z), (delta < 0) | ((delta == 0) & tie))
    if np.any(shared):
        ratio = np.sqrt(independent/np.maximum(independent+2*shared, 1.e-30))
        diff = np.where(total > 1.e-24, 4*owens_t(z, ratio), 0.)
    else:
        diff = 2*p*(1-p)
    return np.stack([p, diff])


@cache
def test_rows(n, dev):
    seed, count = (867870, 2048) if dev else (867900, 4096)
    return np.random.default_rng(n+seed).standard_normal((count, n))


def features(state, size, f, x):
    d, n = size
    p, m, _ = state
    lam, U, s, g, noise, rates, _ = f
    gap, pair, J = response.pair_features(field.unpack(p, d, n), x)
    Q = (J*s) @ U
    Q2 = Q**2
    u = (m*s) @ U
    w = (p/s) @ U
    h0, hg, hw = response.transfer(lam, d, AGE, TIMES).transpose(1, 0, 2)
    a = rates[0]*lam
    estimate = -.5*a*u
    cov = response.variance(lam, rates, AGE)[TIMES-1]
    exact = Q2 @ (cov*noise).T
    future = Q2 @ (cov*(lam/1024)).T
    shared = Q2 @ (hg**2*(.5*a*lam/1024)).T
    old = np.broadcast_to(gap[:, None], future.shape)
    offset = old+Q @ (h0*u+hw*w).T
    mu = offset+Q @ (hg*g).T
    delayed = offset+Q @ (hg*estimate).T

    def predict(z, var=future, drift=0.):
        return probability(z, pair, var, drift)

    stationary = predict(delayed, future, shared)
    q = stationary[0]
    mixed = estimate.copy()
    bins = np.floor(np.log10(np.maximum(a, 1.e-6)))
    for k in np.unique(bins):
        take = bins == k
        prior = response.stationary(a[take], lam[take]/1024)[0]
        r = np.clip(1-prior.sum()/max(u[take] @ u[take], 1.e-30), 0, 1)
        mixed[take] += r*(u[take]-estimate[take])
    cut = np.where(a < .01, u, estimate)
    scale = np.sqrt(Q2.sum(1))[:, None]
    odds = dict(empirical=predict(mu, exact), known=predict(mu), copy=predict(offset), stationary=stationary,
                blend=predict(offset+Q @ (hg*mixed).T, future, shared),
                cut=predict(offset+Q @ (hg*cut).T, future, shared), noise=predict(old, future, shared),
                future=predict(old), norm=predict(old, scale**2*(rates[0]/1024)), fixed=predict(mu, 0.),
                copyfix=predict(offset, 0.), zero=np.zeros_like(stationary), iid=np.stack([q, 2*q*(1-q)]))
    odds['no-delay'] = predict(offset, future, shared)
    b0, bg, bw = response.transfer(lam*0, d, AGE, TIMES).transpose(1, 0, 2)
    straight = old+Q @ (b0*u+bg*g+bw*w).T

    def margin(z, divide=True):
        return np.where(scale > 1.e-12, z/scale.clip(1.e-12) if divide else z, 1.e10)

    controls = dict(gap=margin(old, False), normfit=margin(old), copyfit=margin(offset), common=margin(mu, False),
                    scaled=margin(mu), straight=margin(straight), lagfit=margin(delayed))
    return pair, odds, controls


def outcomes(actual, size, x, pair):
    def labels(p):
        w = field.unpack(p, *size)
        z = advance(w, np.zeros((len(x), size[0])), x) @ w.Wo.T
        a, b = np.take_along_axis(z, pair, axis=1).T
        rise = (a < b) | ((a == b) & (pair[:, 0] > pair[:, 1]))
        winner = z.argmax(1)
        return np.stack([rise, winner != pair[:, 0], winner == pair[:, 1], a == b], 1)

    return np.stack([np.stack([labels(actual[t-1, i]) for t in TIMES], 1) for i in (0, 2)])


def fit(rows):
    """One positive gap scale per method, size and horizon on the development starts."""
    target = np.concatenate([y for y, _ in rows])
    result = {}
    for name in rows[0][1]:
        v = np.concatenate([r[name] for _, r in rows])

        def scale(j):
            def error(log):
                return np.mean((ndtr(-v[:, j]*np.exp(-log))-target[:, j])**2)

            return np.exp(minimize_scalar(error, bounds=(-16, 6), method='bounded').x)

        result[name] = np.array([scale(j) for j in range(len(TIMES))])
    return result


def crossing(x):
    flips = x[1:]*x[0] < 0
    return np.where(flips.any(0), np.argmax(flips, axis=0)+2, len(x)+1)


def observe(state, size, f, actual, odds, y):
    d, n = size
    lam, U, s, g, noise, rates, paths = f
    second = gradient(field.unpack(state[0], d, n), *design(n, 867820, 16))
    z = dict(estimate=np.stack([lam*rates[0], (state[1]*s) @ U, g, (second*s) @ U, noise, lam/1024]))
    for i, factor in enumerate([1., .5]):
        p = paths[i]
        p = np.concatenate([p, paths[1-i, :1]*(factor/(1.5-factor)), np.broadcast_to(p[0, 0], p[:1].shape)])
        diff = actual[:, 3*i+1]-actual[:, 3*i]
        e, v = (diff/s) @ U, p @ U
        z[f'{i}flips'] = np.stack([crossing(e), crossing(v[0])])
        z[f'{i}top'] = np.stack([np.sign(a[0, 0]*a[:, 0]) for a in (e, v[0])])
        z[f'{i}toptr'], z[f'{i}toppred'] = e[:, 0], v[0, :, 0]
        z[f'{i}first'] = np.array([np.linalg.norm(e[0]-v[0, 0]), np.linalg.norm(e[0])])
        a, b = (p*s)[:, :, d:d+d*d], diff[:, d:d+d*d]
        z[f'{i}sse'] = np.sum((a-b)**2, 2)
        z[f'{i}norm'] = np.sum(b**2, 1)
        z[f'{i}hit'] = (.5+.5*np.sign(a)*np.sign(b)).mean(2)
        z[f'{i}ties'] = (b == 0).mean(1)
        z[f'{i}weighted'] = np.sum((v-e)**2*lam, 2)
        z[f'{i}W'] = np.sum(e**2*lam, 1)
    k = 0
    for i, (factor, count, names) in enumerate(ARMS):
        e = ((actual[:, k+len(names)-1]-actual[:, k])/s) @ U
        eta = rates*factor
        v = response.variance(lam, eta, AGE)
        no = response.variance(lam*0, eta, AGE)
        scalar = response.variance(np.full_like(lam, lam.mean()), eta, AGE)
        eq = 19*eta[0]/(count*(19-.5*lam*eta[0]))
        c = noise*1024/count
        columns = [e**2, 2*v*c, 2*v*lam/count, 2*no*c, 2*scalar*c, np.broadcast_to(eq*(lam > 1.e-12), v.shape)]
        if 'B' in names:
            signal = ((actual[:, k+1]-actual[:, k])/s) @ U
            h = response.pulse(lam, eta, AGE)**2
            columns.extend([signal**2, 2*h*c, 2*h*lam/count])
        for key, q in [('H', lam), ('P', 1.)]:
            z[f'{i}var{key}'] = np.stack([(col*q).sum(1) for col in columns])
        k += len(names)

    a, b = np.stack(list(odds.values()), 1).astype('f').astype(float)
    exact, whole = y[..., 0].mean(0), y[..., 1].mean(0)
    other = y[0, ..., 0] ^ y[1, ..., 0]

    def brier(v, target):
        return (v**2-2*v*target+target).mean(1)

    z['loss'] = np.stack([a.mean(1), np.broadcast_to(exact.mean(0), a.shape[::2]), brier(a, exact), brier(a, whole),
                          b.mean(1), np.broadcast_to(other.mean(0), b.shape[::2]), brier(b, other)], 2)
    z['events'] = y.mean((0, 1))
    z['extra'] = (y[..., 1] & ~y[..., 0]).mean((0, 1))
    return z


def trial(job):
    seed, size, net, coeff = job
    dev = coeff is None
    state = zoo.prefix((seed, net), AGE)[0]
    initial = zoo.snapshot(state)
    f = forecast(seed, size, initial)
    x = test_rows(size[1], dev)
    pair, odds, controls = features(initial, size, f, x)
    if not dev:
        for k, v in controls.items():
            p = ndtr(-v/coeff[k])
            odds[k] = np.stack([p, 2*p*(1-p)])
    actual = train(state, seed, size[1])
    y = outcomes(actual, size, x, pair)
    if dev:
        return y[..., 0].mean(0), controls
    digests = [sha256(v.tobytes()).hexdigest() for v in (initial, f[-1], np.stack(list(odds.values())).astype('f'), actual)]
    return digests, observe(initial, size, f, actual, odds, y), tuple(odds)


def collect(size):
    for key in [(867800, 13), (867810, 14), (867820, 16)]:
        design(size[1], *key)

    def jobs(seeds, coeff=None):
        return [(s, size, zoo.initialize(s, size), coeff) for s in seeds]

    with ThreadPoolExecutor(2) as pool:
        coeff = fit(list(pool.map(trial, jobs(DEV))))
        print('size', size, 'development scales', coeff, flush=True)
        rows = []
        for seed, (hashes, row, names) in zip(SEEDS, pool.map(trial, jobs(SEEDS, coeff))):
            print('seed, prefix, forecast, odds, paths', seed, *hashes, flush=True)
            rows.append(row)
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}, names


@cache
def weights(n):
    ix = np.random.default_rng(867850).integers(n, size=(20000, n))
    return np.vstack([np.ones(n), [np.bincount(v, minlength=n) for v in ix]])/n


def avg(x):
    return weights(len(x)) @ x.reshape(len(x), -1).mean(1)


def interval(v):
    lo, hi = np.quantile(v[1:], [.025, .975])
    return f'{v[0]:.7g} [{lo:.7g},{hi:.7g}]'


def steady(z, check):
    a, u, g, h, c, t = z['estimate'].transpose(1, 0, 2)
    U, G, C = response.stationary(a, c)
    F, D, _ = response.stationary(a, t)
    print('P1 eta*lambda maximum', a.max())
    for lo, hi in [(0, .001), (.001, .1), (.1, 38), (.1, 1), (1, 5), (5, 38)]:
        mask = (a >= lo) & (a < hi)
        if not mask.any():
            continue

        def total(x):
            return avg((x*mask).sum(1))

        b, y = total(u*u), total(g*h)
        with np.errstate(invalid='ignore', divide='ignore'):
            cos = total(u*(g+h)/2)/np.sqrt(np.maximum(0, b*y))
            pred = total(C)/np.sqrt(total(U)*total(G))
            raw = [total(u*x)/np.sqrt(b*total(x*x)) for x in (g, h)]
            ratio, q = b/total(U), y/total(G)
            print('range', lo, hi, 'count', mask.sum(), 'U G vs residual law', interval(ratio), interval(q),
                  'cosine, predicted', interval(cos), interval(pred))
            print('raw cosines', *map(interval, raw), 'U G vs Fisher', interval(b/total(F)), interval(y/total(D)))
        if lo == .1 and hi == 38:
            check('P1 momentum ratio', ratio, .72, 1.30)
            check('P1 gradient ratio', q, .62, 1.40)
            check('P1 cosine', cos, hi=0.)
            check('P1 cosine error', cos-pred, -.15, .15)
        if lo == 0:
            for name, v in zip(('cross', 'first', 'second'), (cos, *raw)):
                check('P1 slow '+name, v, .8)
            check('P1 slow momentum ratio', ratio, 6.)


def pulse_scores(z, d, check):
    print('P2 GGN, inertia, uniform, diagonal, scalar, overdamped, other rate, constant')
    flips = []
    for i, rate in enumerate((1., .5)):
        first = z[f'{i}first']
        print('rate', rate, 'first residual', interval(avg(first[:, 0])/avg(first[:, 1])))
        for start, end in [(2, 8), (2, 16), (2, 32), (17, 64)]:
            sl = slice(start-1, end)
            hit = z[f'{i}hit'][:, :, sl].mean(-1)
            norm = avg(z[f'{i}norm'][:, sl])
            err = z[f'{i}sse'][:, :, sl].mean(-1)
            loss = z[f'{i}weighted'][:, :, sl].mean((0, 2))/z[f'{i}W'][:, sl].mean()
            print(start, end, 'ties', z[f'{i}ties'][:, sl].mean(), 'recurrent signs', hit.mean(0).round(6))
            print('relative SSE recurrent', (err.mean(0)/norm[0]).round(5), 'output', loss.round(5))
            if end == 16:
                sse = avg(err[:, 0])/norm
                if i == 0:
                    keep = sse
                    check('P2 recurrent signs', avg(hit[:, 0]), {2: .70, 4: .80, 16: .85}[d], sizes=(2, 4, 16))
                    for k, t, name in [(1, .15, 'inertia'), (2, .055, 'uniform'), (3, .07, 'diagonal')]:
                        check('P2 vs '+name, avg(hit[:, 0]-hit[:, k]), t)
                    check('P2 recurrent SSE', sse, hi=.25 if d == 16 else .45, sizes=(4, 16))
                else:
                    check('P2 half SSE', sse, hi=.17)
                    check('P2 half vs full', avg(hit[:, 0]-hit[:, 6]), .07)
        obs, pred = z[f'{i}top'].transpose(1, 0, 2)
        majority = np.sign(obs.sum(0)-obs)
        times = z[f'{i}flips'][:, :, 0]
        flips.append(times)
        error = abs(times[:, 0]-times[:, 1])
        median = np.array([np.median(np.delete(times[:, 0], k)) for k in range(len(times))])
        signed = np.sign(obs[:, 1:16])
        accuracy, control = [avg(.5+.5*signed*np.sign(v[:, 1:16])) for v in (pred, majority)]
        print('first reversal actual predicted', times.mean(0), 'MAE', interval(avg(error)), 'exact', interval(avg(error == 0)))
        print('within one vs step 3, held-out median', interval(avg(abs(times[:, 0]-3) <= 1)),
              interval(avg(abs(times[:, 0]-median) <= 1)))
        print('top sign fit vs majority', interval(accuracy), interval(control))
        check('P2 within one '+str(rate), avg(error <= 1), .77)
        if not i:
            check('P2 top signs', accuracy, .77)
            check('P2 top vs majority', accuracy-control, .07)
        unit = z[f'{i}toppred'][:, :1]
        for key in ('toptr', 'toppred'):
            tr = z[f'{i}'+key]
            print('top response', key, (unit*tr).mean(0)[:16]/np.mean(unit**2))
    delay = flips[1]-flips[0]
    print('delay measured, predicted', interval(avg(delay[:, 0])), interval(avg(delay[:, 1])))
    check('P2 delay', avg(delay[:, 0]), .7)
    check('P2 delay error', avg(delay[:, 0]-delay[:, 1]), -.5, .5)
    return keep


def variation(z, check):
    print('P3 independent variance and ratios to residual, Fisher, inertia, scalar, stationary Fisher')
    print('Last two columns are the pulse divided by residual and Fisher forecasts at batch 1024')
    for i, label in enumerate(('1024', '1024 half', '256', '4096')):
        for key in ('P', 'H'):
            w = z[f'{i}var{key}']
            for l, h in [(0, 8), (8, 16), (16, 64)]:
                a = w[:, :, l:h].mean(2)
                b = a.mean(0)
                pulse = [(b[6]/b[7:]).round(6)] if len(b) > 6 else []
                print(label, key, l+1, h, b[0], (b[0]/b[1:6]).round(6), *pulse)
            check(f'P3 {label} {key}', avg(a[:, 0])/avg(a[:, 1]), .7, 1.35)
    for k, label in enumerate(('observed', 'forecast')):
        ratio = avg(z['1varH'][:, k, 16:])/avg(z['0varH'][:, k, 16:])
        print('output reduction', label, interval(1-ratio))
        check('P3 reduction '+label, 1-ratio, .30)


def choices(z, names, check):
    print('P4 step, pair reversal, changed winner, rival wins, tie, nonpair change')
    print(np.column_stack([TIMES, z['events'].mean(0), z['extra'].mean(0)]))
    print('pair forecast observed Brier, any-change Brier, disagreement forecast observed Brier, pair Brier by time')
    loss = z['loss']
    for name, row in zip(names, loss.mean(0)):
        print(name, row.mean(0).round(7), row[:, 2].round(6))

    def metric(k, j=2):
        return avg(loss[:, names.index(k), :, j])

    st, kn = metric('stationary'), metric('known')
    for k, t in [('gap', .005), ('normfit', .005), ('copyfit', .002), ('no-delay', .002)]:
        check('P4 stationary vs '+k, metric(k)-st, t)
    check('P4 shared vs iid', metric('iid', 6)-metric('stationary', 6), .005)
    check('P4 stationary disagreement', metric('stationary', 4)-metric('stationary', 5), -.025, .025)
    check('P4 known', kn, hi=.080)
    check('P4 known vs stationary', st-kn, .018)
    check('P4 known vs fixed', metric('fixed')-kn, .012)
    check('P4 known vs stationary any', metric('stationary', 3)-metric('known', 3), .010)
    for name, j in [('crossing', 0), ('disagree', 4)]:
        check('P4 known '+name, metric('known', j)-metric('known', j+1), -.025, .025)
    for k in ('empirical', 'scaled'):
        check('P4 known vs '+k, metric(k)-kn, -.002, .002)
    check('P4 small known vs stationary', st-kn, .001, sizes=(4,))


def report(data):
    costs, results = {}, []
    for size, z, names in data:
        d, n = size
        print('size', d, n, 'starts', len(z['estimate']))

        def check(label, v, lo=-np.inf, hi=np.inf, sizes=(16,)):
            if not sizes or d in sizes:
                low, high = np.quantile(v[1:], [.025, .975])
                results.append(lo < low and high < hi)
                print('primary', d if sizes else 'all', label, interval(v), (lo, hi), 'PASS' if results[-1] else 'MISS')

        steady(z, check)
        costs[d] = pulse_scores(z, d, check)
        variation(z, check)
        choices(z, names, check)
    check('P2 SSE d2 minus d4', costs[2]-costs[4], 0., sizes=())
    print('passed', sum(results), 'of', len(results))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.set_printoptions(precision=8, linewidth=160)
    report((size, *collect(size)) for size in zoo.FILES)
