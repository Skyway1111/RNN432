"""Which changes does Adam's first moment predict, and which does it cause?

Finding: research/findings/momentum.md
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cache
from hashlib import sha256

import numpy as np
import torch
from scipy.special import logsumexp, ndtri
from scipy.stats import qmc

from az import field, response, zoo
from experiments.reversal import advance
from experiments.tiny_sectors import measure

SEEDS = range(865000, 865048)
AGES = (512, 1024, 2048, 4096, 8192, 16384)
STOPS = (1, 4, 16, 64, 256)
ARMS = 'NDVZRCBA'
MODELS = ('full', 'copy', 'impulse', 'inertia', 'diag', 'scrambled', 'uniform', 'low', 'ridge',
          'reset', 'reverse', 'add', 'fixed')


def design(n):
    x, y = [ndtri(qmc.Sobol(n, scramble=True, seed=s+n).random_base2(k))
            for s, k in [(865700, 14), (865740, 16)]]
    return x, y, y.argsort(axis=1, kind='stable')[:, -2]


def gradient(w, x, y):
    d = len(w.Wi)
    value = 0
    for i in range(0, len(x), 4096):
        q = x[i:i+4096]
        h, dz = field.states(w, q)
        dz[np.arange(len(q)), y[i:i+len(q)]] -= 1
        v = field.backward(w, h, dz)
        r = v.swapaxes(0, 1).reshape(-1, d).T @ h[:-1].reshape(-1, d)
        value += field.pack((np.einsum('mti,mt->i', v, q), r, dz.T @ h[-1]))
    return value/len(x)


def predict(state, size, j, seed, panels):
    d, n = size
    age = AGES[j]
    p, m, v = state
    w = field.unpack(p, d, n)
    H, K = response.curvature(w, panels[0])
    g = gradient(w, *panels[1:])
    s = response.scale(v, age)
    rates = response.rates(d, age, STOPS[-1])
    cap = 36/rates.max()
    values, U = response.modes(H, s)
    V = np.eye(len(p))

    def components(eigenvalues, basis):
        h = response.transfer(eigenvalues.clip(0, cap), d, age, STOPS)
        y = h*(np.stack((s*m, s*g, p/s)) @ basis)
        return (y @ basis.T*s).swapaxes(0, 1)

    def copy(eigenvalues, basis):
        a, _, b = components(eigenvalues, basis)
        return a+b

    M, G, W = components(values, U)
    M0, G0, W0 = components(values*0, V)
    K = K*(s*s @ np.diag(H))/(s*s @ np.diag(K))
    alt, Q = response.modes(K, s)
    flip = np.random.default_rng(2870000+seed+n*100+j*1000).choice([-1., 1.], len(p))
    h = response.transfer(values.clip(0, cap), d, age, STOPS)
    h0 = response.transfer(values*0, d, age, STOPS)[:, 0]
    x = rates.cumsum()[np.asarray(STOPS)-1, None]*values

    def filtered(f):
        return (f*(s*m @ U)) @ U.T*s

    paths = (M+G+W, M+W, M, M0+W0, copy(np.diag(H)*s**2, V), copy(values, U*flip[:, None]),
             copy(alt, Q), filtered(h0*(x < 1))+W0, filtered(h0/(1+x))+W0, G+W, -M+G+W,
             M+filtered(h[:, 1])+W, M0+G0+W0)
    return np.stack(paths, 1), np.array([values.max(), alt.max()])*rates.max()


def logits(net, x):
    return net[1](net[0](x[..., None])[1][0])


def intervene(state, rng, seed, j):
    net, opt, _ = state
    arms = {k: deepcopy(state) for k in ARMS+'T'}
    origin = zoo.flat(net)
    n = net[1].out_features
    stream = torch.Generator().manual_seed(seed+2000000+j*25000)
    carry = [opt.state[p]['exp_avg'] for p in net.parameters()]
    for k in 'ZCRB':
        model, adam, _ = arms[k]
        for p in model.parameters():
            m = adam.state[p]['exp_avg']
            if k in 'ZC':
                m.zero_()
            else:
                m.neg_()
    rows = []
    for i in range(1, STOPS[-1]+1):
        x = torch.randn(1024, n, generator=rng)
        y = x.sort(dim=1, stable=True).indices[:, -2]
        with torch.no_grad():
            target = logits(net, x).softmax(1)
        for k in 'NZR':
            zoo.update(arms[k], x, y)
        fresh = torch.randn(1024, n, generator=stream)
        zoo.update(arms['T'], fresh, fresh.sort(dim=1, stable=True).indices[:, -2])
        for k in 'DVCBA':
            model, adam, schedule = arms[k]
            adam.zero_grad(set_to_none=True)
            if k == 'V':
                for p in model.parameters():
                    p.grad = torch.zeros_like(p)
            else:
                z = logits(model, x)
                z.backward((z.detach().softmax(1)-target)/len(x))
                if k == 'A':
                    for p, m in zip(model.parameters(), carry):
                        p.grad.add_(m)
            adam.step()
            schedule.step()
        if i in STOPS:
            rows.append(np.stack([zoo.flat(a[0])-origin for a in arms.values()]))
    out = np.stack(rows)
    np.testing.assert_array_equal(out[0, 1], out[0, 2])
    return out


def run(job):
    seed, net, size, panels = job
    rng = torch.Generator().manual_seed(seed+1000000)
    state = zoo.training(net)
    snapshots, forecasts, stability, trials = [], [], [], []
    for step in range(1, AGES[-1]+1):
        x = torch.randn(1024, size[1], generator=rng)
        zoo.update(state, x, x.sort(dim=1, stable=True).indices[:, -2])
        if step in AGES:
            j = AGES.index(step)
            snapshots.append(zoo.snapshot(state))
            paths, limit = predict(snapshots[-1], size, j, seed, panels)
            forecasts.append(paths)
            stability.append(limit)
            trials.append(intervene(state, rng.clone_state(), seed, j))
            np.testing.assert_array_equal(zoo.snapshot(state), snapshots[-1])
    return tuple(map(np.stack, (snapshots, forecasts, stability, trials)))


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


@cache
def panel(n):
    x = np.concatenate([np.random.default_rng(k+n).normal(size=(4096, n)) for k in (865800, 865850)])
    return x, x.argsort(axis=1)[:, -2]


def decide(job):
    size, origin, paths = job
    d, n = size
    x, y = panel(n)
    rows = []
    choices = []
    for diff in paths:
        w = field.unpack(origin+diff, d, n)
        z = np.concatenate([advance(w, np.zeros((4096, d)), q) @ w.Wo.T for q in np.split(x, 2)])
        c = z.argmax(1)
        choices.append(c)
        term = logsumexp(z, axis=1)
        ix = np.arange(len(x))
        row = [(c == y).mean(), (term-z[ix, y]).mean(), np.exp(z[ix, c]-term).mean()]
        if n == 2:
            mass, acc, mirrored = measure(w)
            row += [*mass, acc, mirrored]
        rows.append(row)
    choices = np.stack(choices)
    truth = choices[0]
    for ref in (choices[-1], choices[ARMS.index('Z')]):
        moved = choices != ref
        exact = (choices == truth) & moved
        rows = np.column_stack([rows, moved.mean(1), exact.mean(1)])
    return rows


def interval(v):
    if not np.isfinite(v[0]):
        return '-'
    if not np.isfinite(v).all():
        return f'{v[0]:.5f}[undefined]'
    l, u = np.quantile(v[1:], [.025, .975])
    return f'{v[0]:.5f}[{l:.5f},{u:.5f}]'


def report(size, states, pred, limits, actual):
    n = len(states)
    rows = np.random.default_rng(865610).integers(n, size=(20000, n))
    weights = np.vstack([np.ones(n), [np.bincount(x, minlength=n) for x in rows]])/n
    d, length = size
    rec = slice(d, d*(d+1))
    print('Width, length', size, 'seeds', SEEDS, 'data +1M, independent +2M +25000 per age index.')
    print('CPU FP32 AdamW, batch 1024. FP64 scrambled Sobol H 16384 rows, gradient 65536, seeds 865700+n, 865740+n.')
    print('Trials', ARMS+'T', 'forecasts', *MODELS)
    print('Paired bootstrap over starts, 20000 samples seed 865610, pointwise 95%.')
    print('Undefined intervals have a zero denominator in one or more resamples.')
    print('SHA256 states, forecasts, training, repeat', *(digest(x) for x in
          (states, pred, actual[:, :, :, :-1], actual[:, :, :, -1:])))
    print('Ages', *AGES, 'cap counts H, uniform', (limits > 36).sum(0).tolist())

    def avg(x):
        return weights @ x.reshape(n, -1).mean(1)

    def sign(x, y):
        return avg(.5+.5*np.sign(x[:, rec])*np.sign(y[:, rec]))

    def fit(x, y):
        a, b, c = (avg(u) for u in (x*x, x*y, y*y))
        return [sign(x, y), np.sqrt(a/c), b/np.sqrt(a*c), (a-2*b+c)/c]

    def check(name, value, goal):
        lo, hi = goal if isinstance(goal, tuple) else (goal, np.inf)
        a, b = np.quantile(value[1:], [.025, .975])
        print('Primary', name, goal, interval(value), 'pass' if lo < a and b < hi else 'miss')

    prev = {}
    for j, age in enumerate(AGES):
        for h, horizon in enumerate(STOPS):
            f = dict(zip(MODELS, pred[:, j, h].swapaxes(0, 1)))
            a = dict(zip(ARMS+'T', actual[:, j, h].swapaxes(0, 1)))
            N, D, V, Z, R, C, B, A, T = a.values()
            dc, effect = D-C, N-Z
            if horizon != 64:
                print(age, horizon, 'N signs D V copy full repeat, N-Z signs D-C M',
                      *(round(sign(x, N)[0], 5) for x in (D, V, f['copy'], f['full'], T)),
                      round(sign(dc, effect)[0], 5), round(sign(f['impulse'], effect)[0], 5))
                if age != 4096:
                    continue
            else:
                print(age, horizon, 'R sign, pooled all-weight RMS ratio, cosine and relative squared error')
                print('Mean square N, N-Z', interval(avg(N*N)), interval(avg(effect*effect)))
                print('Zero fractions R, N and N-Z', avg(N[:, rec] == 0)[0], avg(effect[:, rec] == 0)[0])
                s = {}
                for k, x in {**a, **f}.items():
                    s[k] = fit(x, N)
                    print('N', k, *map(interval, s[k]))
                b = {}
                for k, x in [('D-C', dc), ('(D-B)/2', (D-B)/2), ('(N-R)/2', (N-R)/2),
                             ('M', f['impulse']), ('V', V), ('uniform', f['uniform'])]:
                    b[k] = fit(x, effect)
                    print('N-Z', k, *map(interval, b[k]))
                for k, y in [('copy', D), ('inertia', V), ('reset', Z), ('reverse', R), ('add', A), ('impulse', dc)]:
                    print('own', k, *map(interval, fit(f[k], y)))
                for key in ('inertia', 'diag', 'scrambled', 'uniform', 'low', 'ridge'):
                    print('copy minus', key, 'R sign', interval(s['copy'][0]-s[key][0]))
                prev[age] = s['D'][0], b['D-C'][0]
                if d == 16 and age == 4096:
                    check('copy', s['copy'][0], .69)
                    for k in ('inertia', 'diag', 'scrambled'):
                        check('copy-'+k, s['copy'][0]-s[k][0], .13 if k == 'inertia' else .10)
                    check('D', s['D'][0], .69)
                    check('D-V', s['D'][0]-s['V'][0], .13)
                    check('D-copy', s['D'][0]-s['copy'][0], (-.035, .035))
                    check('copy vs D', sign(f['copy'], D), .82)
                    check('full', s['full'][0], .70)
                    check('D-C vs N-Z', b['D-C'][0], .71)
                    check('effect gain', b['D-C'][0]-b['V'][0], .10)
                    check('M vs N-Z', b['M'][0], .65)
                    check('Z', s['Z'][0], .82)
                    check('D/N', s['D'][1], (.09, .19))
                    check('A/N', s['A'][1], (.65, 1.6))
            print(age, horizon, 'choices on 2 x 4096 iid seed 865800+n and 865850+n')
            table = {**a, **f, 'Z+DC': Z+dc, 'Z+M': Z+f['impulse'], 'Z+V': Z+V, 'start': 0*N}
            paths = np.stack(list(table.values()), axis=1)
            panel(length)
            jobs = [(size, p, q) for p, q in zip(states[:, j, 0], paths)]
            with ThreadPoolExecutor(2) as pool:
                results = np.stack(list(pool.map(decide, jobs)))
            values = dict(zip(table, results.swapaxes(0, 1)))
            print('Accuracy loss confidence', 'exact masses 0 tie 1 accuracy mirror' if length == 2 else '',
                  'then move rate exact recall precision F1 vs start and vs Z')
            for k, v in values.items():
                stats = weights @ v
                line = []
                for ix in (-4, -2):
                    moves, exact = stats[:, ix], stats[:, ix+1]
                    changed = weights @ values['N'][:, ix]
                    with np.errstate(invalid='ignore', divide='ignore'):
                        ratios = exact/changed, exact/moves, 2*exact/(changed+moves)
                    line.extend([round(moves[0], 6), round(exact[0], 6), *map(interval, ratios)])
                print(k, *stats[0, :-4].round(6), *line)
            for u, v in [('N', 'Z'), ('N', 'R'), ('D', 'C'), ('N', 'start'), ('D', 'start'), ('V', 'start')]:
                delta = weights @ (values[u][:, :3]-values[v][:, :3])
                print('delta', u, v, *map(interval, delta.T))
    if d == 16:
        check('age1024', prev[1024][0]-prev[16384][0], .12)
        check('age4096', prev[4096][0]-prev[16384][0], .08)
        check('effect1024', prev[1024][1], .83)
    if d == 4:
        check('n3-D', prev[4096][0], .65)
        check('n3-effect', prev[4096][1], .70)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for size in zoo.FILES:
        panels = design(size[1])
        jobs = [(seed, zoo.initialize(seed, size), size, panels) for seed in SEEDS]
        with ThreadPoolExecutor(2) as pool:
            results = tuple(map(np.stack, zip(*pool.map(run, jobs))))
        report(size, *results)
