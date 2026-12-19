"""Registered contrasts, failure audit and trajectories. No fitting or seed selection."""
from functools import cache
from pathlib import Path

import numpy as np

import pulse as p

ROOT = Path(__file__).resolve().parent


@cache
def resamples(n):
    ix = np.random.default_rng(785102).integers(n, size=(20000, n))
    weights = np.zeros_like(ix, dtype=float)
    np.add.at(weights, (np.arange(len(ix))[:, None], ix), 1/n)
    return weights


def interval(v):
    if len(v) == 1:
        return v[0], np.nan, np.nan
    return (v.mean(), *np.quantile(resamples(len(v)) @ v, [.025, .975]))


def fmt(v):
    return ' '.join(f'{x:.6f}' for x in v)


def test(label, v, op='>', threshold=0., primary=False):
    good = np.isfinite(v)
    if not good.all():
        summary = fmt(interval(v[good])) if good.any() else 'NA'
        print(f'UNRESOLVED {label} {op}{threshold:g} available {good.sum()}/{len(v)} {summary}')
        return
    mean, low, high = interval(v)
    if op == '>':
        ok = (low if primary else mean) > threshold
    elif op == '<':
        ok = mean < threshold
    else:
        assert op == 'abs<'
        ok = abs(mean) < threshold
    print('PASS' if ok else 'MISS', label, f'{op}{threshold:g}', fmt((mean, low, high)))


def bounds(label, left, right):
    if not (np.isfinite(left).all() and np.isfinite(right).all()):
        low = np.nan_to_num(left, nan=0.)-np.nan_to_num(right, nan=1.)
        high = np.nan_to_num(left, nan=1.)-np.nan_to_num(right, nan=0.)
        print('  range if failed proportions anywhere in [0,1]', label, fmt([low.mean(), high.mean()]))


def displacement(w, ref):
    s = np.sign(w)*np.sign(ref)
    def cos(x, y):
        return (x*y).sum(1)/(np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1))
    out = {}
    for name, block in [('', slice(None)), ('Wi', slice(16)), ('Wh', slice(16, 272)), ('Wo', slice(272, None))]:
        x, y = w[:, block], ref[:, block]
        out['sign'+name] = .5+.5*s[:, block].mean(1)
        out['cos'+name] = cos(x, y)
        out['norm'+name] = np.linalg.norm(x, axis=1)/np.linalg.norm(y, axis=1)
    return out


def metrics():
    weights, results = {}, {}
    with np.load(ROOT/'data.npz') as raw:
        n = len(raw['seeds'])
        table = raw['weights'].astype(float)
        for j, key in enumerate(p.KEYS):
            weights[key] = table[:, j]
    with np.load(ROOT/'extradata.npz') as raw:
        extra = len(raw['seeds'])
        table = raw['weights']
        for j, key in enumerate(p.MORE):
            if key[0] != 'N':
                v = np.full((n, 432), np.nan)
                v[:extra] = table[:, j]
                weights[key] = v
    for (a, t), w in weights.items():
        if t:
            start = 2048 if a.startswith(('L', 'V', 'J')) else 0
            base = weights['N', start]
            results[a, t] = displacement(w-base, weights['N', t]-base)
        else:
            results[a, t] = {}
    with np.load(ROOT/'scores.npz') as raw:
        keys = list(zip(raw['names'], raw['steps']))
        for off in (0, 10):
            v = raw[f'values{off}']
            for col, j in enumerate(raw[f'index{off}']):
                for k, field in enumerate(raw['fields']):
                    results[keys[j]][field+('2' if off else '')] = v[:, col, k]
    return results, n, extra


def predictions(g, sub):
    def a(name, step, field):
        return g[name, step][field]
    def d(name, other, step, field):
        return a(name, step, field)-a(other, step, field)
    print('\nRegistered primary, PASS requires lower pointwise 95% limit > threshold')
    test('512 M sign', a('M', 512, 'sign'), '>', .85, True)
    test('512 M-S sign', d('M', 'S', 512, 'sign'), '>', .04, True)
    for suffix in ('', '2'):
        if suffix:
            print('Independent inputs at the same saved weights, sensitivity only')
        test('512 M agree', a('M', 512, 'agree'+suffix), '>', .70, True)
        test('512 M-D agree', d('M', 'D', 512, 'agree'+suffix), '>', .15, True)
        for field, threshold in [('order', .08), ('pair4', .01)]:
            test('4096 LC-LM '+field, d('LC', 'LM', 4096, field+suffix), '>', threshold, True)
            bounds(field, a('LC', 4096, field+suffix), a('LM', 4096, field+suffix))
    print('\nRegistered secondary, evaluated on point means')
    test('512 M-C sign', d('M', 'C', 512, 'sign'))
    test('512 A sign', a('A', 512, 'sign'), '>', .88)
    test('512 M-R agree', d('M', 'R', 512, 'agree'), 'abs<', .10)
    test('512 M-N acc', d('M', 'N', 512, 'acc'), 'abs<', .03)
    test('1024 M signWh', a('M', 1024, 'signWh'), '>', .80)
    test('2048 N-M order', d('N', 'M', 2048, 'order'), '>', .08)
    bounds('2048 N-M order', a('N', 2048, 'order'), a('M', 2048, 'order'))
    test('M 512-2048 agree', a('M', 512, 'agree')-a('M', 2048, 'agree'), '>', .15)
    bounds('M 512-2048 agree', a('M', 512, 'agree'), a('M', 2048, 'agree'))
    test('M 512-LM 2560 agree', a('M', 512, 'agree')-a('LM', 2560, 'agree'), '>', .10)
    bounds('M 512-LM 2560 agree', a('M', 512, 'agree'), a('LM', 2560, 'agree'))
    test('4096 E-N acc', d('E', 'N', 4096, 'acc'), 'abs<', .03)
    test('4096 E-M agree', d('E', 'M', 4096, 'agree'), '>', .05)
    bounds('4096 E-M agree', a('E', 4096, 'agree'), a('M', 4096, 'agree'))
    test('4096 E agree', a('E', 4096, 'agree'), '<', .95)
    for left, right, field, threshold in [('N', 'LM', 'order', .15), ('LF', 'LM', 'order', .12),
                                           ('LK', 'LA', 'order', .08), ('N', 'LM', 'all4', .005),
                                           ('N', 'LM', 'gain', .03), ('LC', 'LM', 'force', 0.)]:
        label = f'4096 {left}-{right} {field}'
        test(label, d(left, right, 4096, field), '>', threshold)
        if field in ('order', 'all4'):
            bounds(label, a(left, 4096, field), a(right, 4096, field))
    test('4096 LM increment sign', a('LM', 4096, 'sign'), '<', .65)
    test('4096 LM increment cosWh', a('LM', 4096, 'cosWh'), '<', .50)
    test('4608 N-LM order', d('N', 'LM', 4608, 'order'), '>', .05)
    bounds('4608 N-LM order', a('N', 4608, 'order'), a('LM', 4608, 'order'))
    test('6144 LM order deficit shrinks >half',
         .5*d('N', 'LM', 4096, 'order')-d('N', 'LM', 6144, 'order'))
    test('6144 LM agree', a('LM', 6144, 'agree'), '<', .80)
    print('\nExploratory follow-up after signed failures, point forecasts on first', sub)
    early = d('JC', 'JM', 2176, 'order')[:sub]
    test('2176 JC-JM order', early)
    test('3072 J deficit shrinks >half', .5*early - d('JC', 'JM', 3072, 'order')[:sub])
    for left, right in [('VC', 'VM'), ('VK', 'VA')]:
        gap = d(left, right, 4096, 'order')[:sub]
        test(f'4096 {left}-{right} order', gap, '>', .05)
        test(f'4608 {left}-{right} order gap shrinks', gap - d(left, right, 4608, 'order')[:sub])
    for field in ('force', 'pair4'):
        test('4096 VC-VM '+field, d('VC', 'VM', 4096, field)[:sub])


def safety(path, arms):
    with np.load(ROOT/path) as raw:
        seeds, names, dates = raw['seeds'], raw['names'], raw['steps']
        health, failure = raw['health'], raw['failure']
        trainers = raw['arms']
        print('\nHealth', path, 'first/last seed', seeds[0], seeds[-1])
        print('Tripped guard before applying update. Count / started, Wilson 95%, first/median/last step, '
              'mean CE and signed loss on stopping batches. Peaks and batch counts cover completed intervals only.')
        print('arm stops n lower upper first median last stop_CE stop_loss peak_grad peak_logit min_objective negative_batches peak_weight')
        total = 0
        for j, arm in enumerate(trainers):
            ix = (names == arm) & (dates > 0)
            h = health[:, ix]
            stop = failure[:, j]
            bad = stop[:, 0] > 0
            k, n = bad.sum(), len(bad)
            _, start, _, end = arms[arm]
            total += np.where(bad, stop[:, 0]-1-start, end-start).sum()
            z, r = 1.959963984540054, k/n
            mid = (r + z*z/(2*n))/(1+z*z/n)
            span = z*np.sqrt(r*(1-r)/n + z*z/(4*n*n))/(1+z*z/n)
            stats = (np.r_[np.quantile(stop[bad, 0], [0, .5, 1]), stop[bad, 2:4].mean(0)]
                     if k else np.full(5, np.nan))
            print(arm, k, n, fmt([max(0., mid-span), min(1., mid+span), *stats,
                                   np.nanmax(h[:, :, 2]), np.nanmax(h[:, :, 3]), np.nanmin(h[:, :, 6]),
                                   np.nansum(h[:, :, 7]), np.nanmax(h[:, :, 8])]))
        print('Actual optimizer updates excluding tripped steps', int(total))
        print('Stopped attempts: seed arm first_failed_update max_abs_logit CE signed_loss grad2')
        for i, j in zip(*np.nonzero(failure[..., 0])):
            print(seeds[i], trainers[j], fmt(failure[i, j]))
        for j, name in enumerate(trainers):
            when = failure[:, j, 0]
            fail = when > 0
            if fail.any():
                release = arms[name][2]
                print('Tripped during pulse', name, (fail & (when <= release)).sum(), 'after release',
                      (when > release).sum(), 'on restored updates', (when[when > release]-release).astype(int).tolist())
                print('Completed without a stop', name, seeds[~fail].tolist())
        if 'LM' in trainers:
            counts = []
            for name in ('LM', 'LA'):
                guard = failure[:, list(trainers).index(name), 0]
                counts.append(np.where((guard > 0) & (guard <= 4096), guard-2049, 2048))
            delay = counts[0]-counts[1]
            print('Exploratory restricted time contrast, completed pulse updates through 4096.')
            print('LM minus LA paired mean and limits', fmt(interval(delay)),
                  'median', np.median(delay), 'positive', (delay > 0).sum(), '/', len(delay))
        audit = raw['audits']
        print('Target audits every 64th batch starting with first, rows per teacher',
              audit.shape[0]*audit.shape[1]*p.BATCH, '. Same designs generated even after a fork stops.')
        print('arm', *raw['teacher_fields'], 'RMS_edit')
        for j, arm in enumerate(raw['teacher_arms']):
            z = audit[:, :, j].reshape(-1, audit.shape[-1])
            vals = np.r_[z[:, :7].mean(0), z[:, 7].min(), z[:, 8:].max(0), np.sqrt(z[:, 1].mean())]
            print(arm, fmt(vals))


def diagnostics(g, extra):
    print('\nAdditional paired estimates, exploratory. Values are differences left minus right.')
    for t, field, pairs in [
        (512, 'agree', [('M', 'S'), ('M', 'C'), ('M', 'A'), ('M', 'F'), ('M', 'R')]),
        (512, 'sign', [('M', a) for a in ['D','A','F','R']]),
        (512, 'cosWh', [('M', a) for a in ['D','A','C','S','F','R']]),
        (512, 'acc', [('M', a) for a in ['D','S','A','C','F']]),
        (1024, 'agree', [('M', a) for a in ['N','S','A','C','F','R']]),
        (2048, 'order', [('C', 'M'), ('S', 'M'), ('K', 'A')]),
        (2176, 'order', [('LC', 'LM'), ('LK', 'LA'), ('LF', 'LM')]),
        (4096, 'agree', [('E', 'R'), ('M', 'R')]),
        (4096, 'order', [('E', 'N'), ('LF', 'N'), ('VC', 'VM'), ('VK', 'VA')]),
        (4096, 'acc', [('VC', 'VM'), ('VK', 'VA')]),
        (4096, 'pair4', [('VK', 'VA')]), (4608, 'order', [('VC', 'VM'), ('VK', 'VA')])]:
        for a, b in pairs:
            diff = g[a, t][field]-g[b, t][field]
            if a.startswith('V'):
                diff = diff[:extra]
            valid = diff[np.isfinite(diff)]
            if len(valid):
                print(t, field, a+'-'+b, len(valid), 'available', fmt(interval(valid)), 'positive', (valid>0).sum())
    print('\nSigned recession slope on shared held-out inputs. Negative means fixed-model empirical CE')
    print('has no lower bound when scaling its readout and using the conditional mean A teacher.')
    print('t arm n negative min median max median_true_CE median_zScale')
    for t, arms in [(512, ['N', 'M', 'A']), (1024, ['N', 'M', 'A']), (1536, ['N', 'M', 'A']),
                    (2048, ['N', 'M', 'A']), (2176, ['N', 'LM', 'LA']), (2560, ['N', 'LM', 'LA']),
                    (3072, ['N', 'LM', 'LA'])]:
        for a in arms:
            v = g[a, t]['margSlope']
            valid = v[np.isfinite(v)]
            if len(valid):
                print(t, a, len(valid), (valid < 0).sum(), fmt([*np.quantile(valid, [0, .5, 1]),
                      np.nanmedian(g[a, t]['CE']), np.nanmedian(g[a, t]['zScale'])]))
    print('\nNatural CE gain and interaction work, exploratory. T=A+B. W_B=mean B dot change in logits.')
    print('t0 t1 gain CI W_B CI W_B/gain (ratio of means) CI')
    for t0, t1 in [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 6144)]:
        ce = g['N', t0]['CE']-g['N', t1]['CE']
        w = g['N', t1]['intWork']-g['N', t0]['intWork']
        draws = resamples(len(w)) @ np.stack((w, ce), axis=1)
        ratio = draws[:, 0]/draws[:, 1]
        print(t0, t1, fmt([*interval(ce), *interval(w), w.mean()/ce.mean(), *np.quantile(ratio, [.025,.975])]))


def common_gradients():
    print('\nExploratory common-state derivative RMS. Eight new Gaussian batches of 1024 per model,')
    print('shared PCG64(785130). Conditional means integrate only P and the sham coin, given x.')
    print('t arm natural_norm edit_norm added_noise_norm mean_edit_norm mean_force_norm '
          'mean_force_cosine edit_noise_dot')
    with np.load(ROOT/'grad.npz') as raw:
        values = raw['values']
        table = values.mean(0)
        weights = resamples(len(values))
        for k, t in enumerate(raw['dates']):
            for j, name in enumerate(raw['arms']):
                x = table[k, j]
                print(t, name, fmt([*np.sqrt(x[:5]), *x[5:]]))
        print('edit RMS / natural RMS with paired intervals, pooling squares')
        for k, t in enumerate(raw['dates']):
            for j, name in enumerate(raw['arms']):
                u = values[:, k, j, :2]
                means = weights @ u
                relative = np.sqrt(means[:, 1] / means[:, 0])
                print(t, name, fmt([np.sqrt(u[:, 1].sum()/u[:, 0].sum()),
                                    *np.quantile(relative, [.025, .975])]))


def mirror(g):
    with np.load(ROOT/'mirror.npz') as raw:
        n = len(raw['seeds'])
        w, values, fields = raw['weights'].astype(float), raw['scores'], list(raw['fields'])
        diag, h = raw['diagnostics'], raw['health']
    with np.load(ROOT/'data.npz') as raw:
        init = raw['weights'][:n, 0].astype(float)
    print('\nExploratory wrong-class reflection, first', n, 'seeds. X fixes target y, clean and edit norms.')
    print('G matches expected squared gradient edit conditional on weights and batch before Adam.')
    print('Both add the same P B as M. Every 64th batch rechecks scaled gradient by autograd.')
    print('Max absolute y, norm2, edit2 errors and relative scaled norm error', diag[:, :, 3:].max((0, 1)))
    print('Gradient scale alpha pooled min/median/max', fmt(np.quantile(diag[:, :, 0], [0,.5,1])))
    print('Peak logit and gradient, per X,G and pulse then release', h[:, :, [3,2]].max(0))
    med = np.median(diag[:, :, 0])
    print('PASS' if med < .6 else 'MISS', 'median alpha <.6', med)
    print('At 512 on each arm, agreement with N on displacement signs and choices, pointwise intervals.')
    for arm in ('R', 'M', 'A', 'S', 'D', 'C', 'F', 'K'):
        print('early', arm, len(g[arm, 512]['sign']),
              fmt([*interval(g[arm, 512]['sign']), *interval(g[arm, 512]['agree'])]))
    for j, (t, ref) in enumerate([(512,'M'), (1024,'E')]):
        k = 3*j
        delta = w[:, k]-init
        x, y = [displacement(w[:, i]-init, delta) for i in (k+1, k+2)]
        for i, row in enumerate([x, y]):
            for field in ('agree', 'wrongAgree', 'acc', 'order'):
                row[field] = values[:, k+i+1, fields.index(field)]
            if t == 512:
                print('early', ('X', 'G')[i], n, fmt([*interval(row['sign']), *interval(row['agree'])]))
        for field in ('sign', 'cosWh', 'agree', 'wrongAgree', 'acc', 'order'):
            base = g[ref, t][field][:n]
            print(f'{t} {ref}, X, G {field} means', fmt([base.mean(), x[field].mean(), y[field].mean()]))
            print(f'{ref}-G {field}', fmt(interval(base-y[field])))
            if t == 512 and field in ('sign','agree'):
                test('512 M-X '+field, base-x[field], '>', .10)
                test('512 G recovers >half M-X '+field, y[field]-.5*(x[field]+base))


def trajectories(g):
    print('\nTrajectories. Means on available checkpoints, never impute a stopped model.')
    print('Agreements vs N on all examples and conditional on N being wrong. First rank=largest.')
    print('Order uses the same ranks at the Gaussian order statistic means. Avalue+Bvalue=accuracy−.1.')
    print('Pair4 and all4 use strict wins in all four cases weighted by min(H,L), k=7.')
    print('gain = binary additive ceiling in loss minus actual pair loss. force = mean HL I/(2(H+L)).')
    print('Irel divides weighted mean I by weighted mean sum of absolute pair margins.')
    print('Weight sign, cos and norm ratio vs N changes since 2048 for L,J,V or since start otherwise.')
    groups = [
        'acc agree wrongAgree order orderAgree top rank Avalue Bvalue CE zScale zMax tie',
        'high low pair4 all4 positive gain force I Irel margWork intWork margSlope',
        'sign signWi signWh signWo cos cosWi cosWh cosWo norm normWi normWh normWo']
    for fields in groups:
        print('\nstep arm n', fields)
        for (arm, t), row in sorted(g.items(), key=lambda pair: pair[0][1]):
            if 'acc' not in row or fields.split()[0] not in row:
                continue
            ix = np.isfinite(row['acc'])
            if ix.any():
                print(t, arm, ix.sum(), fmt([row[k][ix].mean() for k in fields.split()]))


if __name__ == '__main__':
    p.setup()
    values, count, sub = metrics()
    print('Matched M16,10 torch CPU starts', count, 'exploratory follow-up', sub)
    print('Each contrast gives mean and paired training-seed bootstrap 2.5% / 97.5% quantiles,')
    print('20000 PCG64(785102) resamples, pointwise conditional on common held-out inputs.')
    print('Unavailable contrasts describe surviving pairs only. One pair has no interval. No success credited with missing endpoints.')
    predictions(values, sub)
    safety('data.npz', p.ARMS)
    safety('extradata.npz', p.EXTRA)
    mirror(values)
    diagnostics(values, sub)
    common_gradients()
    trajectories(values)
