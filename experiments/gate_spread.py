"""Predict how switching ReLU derivatives changes a training trajectory.

Finding: research/findings/spread.md
"""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
import sys

import numpy as np
import torch

from az import dispersion, field, jumps, response, zoo
from experiments import gate_jumps as gates
from experiments.reversal import advance

AGES = (2048, 4096, 8192)
STEPS = np.array([4, 16, 64])-1
PAIRS = ('j+', 'j-', 'c+', 'c-', 'r+', 'r-')
ARMS = ('X', 'N', 'P', 'Q', 'R', *PAIRS, 'F', *('f'+x for x in PAIRS),
        *('o'+x for x in PAIRS), 'H', 'D', 'B', 'J')
SEEDS = range(875000, 875128)
DOSES = (1., 1/16, 1/1024, 1/4096, 1/16384)
RANK = 80
DESIGNED = range(5, 11)
FIXED = (1, *DESIGNED)
BASE = np.array([0]*24+[1, 2, 0, 0])


def matched_signs(measures, basis, scale, seed):
    """Optimize jump energy, count, or energy per crossing at fixed absolute mode amplitudes."""
    rng = np.random.default_rng(seed)
    start = rng.choice([-1., 1.], (192, RANK))
    mats = []
    for _, q in measures:
        a = q[:, :RANK].copy()
        mats.append(a/np.median(abs(a @ start.T).sum(0)))
    for a in (scale[:, None]*basis[:, :RANK], basis[:, :RANK]/scale[:, None]):
        mats.append(a/np.linalg.norm(a))

    kind = np.arange(6)[:, None]
    direction = (-1.)**kind

    def quality(data, groups=6):
        c, j = (abs(x).sum(0).reshape(groups, -1) for x in data[:2])
        w, m = (np.einsum('ij,ij->j', x, x).reshape(groups, -1) for x in data[2:])
        objective = np.where(kind < 2, j, np.where(kind < 4, c, j/c.clip(min=1e-12)))
        match = np.where(kind < 2, c, j)
        excess = np.maximum(abs(np.log(match))-.018, 0.)*(kind < 4)
        return direction*np.log(objective)-4*excess-.25*(abs(np.log(w))+abs(np.log(m)))

    # Keep four initial sign patterns per objective, then try each coordinate in random order.
    initial = quality([a @ start.T for a in mats], groups=1)
    signs = start[np.argsort(-initial, axis=1)[:, :4]].reshape(-1, RANK).T.copy()
    data = [a @ signs for a in mats]
    best = quality(data).ravel()
    for _ in range(4):
        for i in rng.permutation(RANK):
            alt = [x-2*a[:, i, None]*signs[i] for a, x in zip(mats, data)]
            proposed = quality(alt).ravel()
            improve = proposed > best
            if improve.any():
                signs[i, improve] *= -1
                best[improve] = proposed[improve]
                for x, y in zip(data, alt):
                    x[:, improve] = y[:, improve]
    pick = 4*np.arange(6)+best.reshape(6, 4).argmax(1)
    chosen = signs[:, pick].T*rng.choice([-1., 1.], (6, 1))
    return chosen, np.stack([abs(x).sum(0)[pick] for x in data[:2]], 1)


def design(state, seed, age):
    a, first, dt = gates.shock(state, (16, 10), seed, age, DOSES)
    w = field.unpack(a[0], 16, 10)
    scale = response.scale(a[2], age+1)
    H, _ = response.curvature(w, gates.panel(10, 874940, 12))
    values, U = response.modes(H, scale)
    selection = dispersion.normals(w, gates.panel(10, 874945, 10), scale, U, 874946)
    signs, scores = matched_signs(selection, U, scale, seed+21000000+age)
    correction = 1-.9**(age+1)
    full = -dt[0]*((first[0, 1]-a[1])*scale) @ U/correction
    offset = (signs*np.linalg.norm(full)/np.sqrt(RANK)) @ U[:, :RANK].T
    spec = np.tile(a, (6, 1, 1))
    spec[:, 0] += offset*scale/16
    spec[:, 1] -= offset/scale/(16*dt[0])*correction
    shapes = np.column_stack([np.linalg.norm(spec[:, :2]-a[:2], axis=-1), scores])
    return dict(a=a, first=np.concatenate([first, spec]), dt=dt, H=H, sc=scale, shapes=shapes), values, U


def forecast(state, seed, age):
    model, values, U = design(state, seed, age)
    a, first, dt, scale = (model[k] for k in ('a', 'first', 'dt', 'sc'))
    w = field.unpack(a[0], 16, 10)
    # New boundary samples, independent of the choice of signs.
    measures = dispersion.normals(w, gates.panel(10, 874947, 10), scale, U, 874948)
    z = (first[:, 0]-a[0])/scale @ U
    u = ((first[:, 1]-a[1])*scale) @ U
    mu = np.stack([response.propagate(values, dt[1:], age+1, x, m) for x, m in zip(z, u)])
    smooth = mu**2 @ values
    np.testing.assert_allclose(smooth[5:], np.tile(smooth[5], (6, 1)), atol=2e-15, rtol=1e-9)

    # Use a narrow interval at the decision boundary to estimate changes of winner.
    gap, _, jac = response.pair_features(w, gates.panel(10, 874950, 14))
    k = len(gap)//16
    keep = np.argpartition(gap, k)[:k]
    weight = 1/(2*len(gap)*gap[keep].max())
    X = (jac[keep]*scale) @ U
    projection = X[:, :RANK]
    curves, choices = [], []

    def predict(mean, schedule=dt, batch=1024, factor=1., last=None):
        curve, covariance = dispersion.propagate(values, schedule, age, measures[1], mean,
                                                 batch, RANK, factor=factor, last=last, stops=STEPS+1)
        curves.append(curve)
        g = mean[STEPS] @ X.T
        v = np.stack([np.einsum('ij,ij->i', projection @ V, projection) for V in covariance])
        choices.append(weight*np.stack([dispersion.folded(g, v).sum(1), abs(g).sum(1)]))

    for row in mu:
        predict(row)
    for i in FIXED:
        curves.append(np.column_stack([smooth[i], np.zeros(len(dt))]))
        choices.append(np.stack([choices[i][1]]*2))
    for i in DESIGNED:
        predict(mu[i], last=2)
    half = dt.copy()
    half[1:] *= .5
    slower = response.propagate(values, half[1:], age+1, z[1], u[1])
    changes = [(slower, half, 1024, 1.), (mu[1], dt, 2048, 1.),
               (mu[1], dt, 1024, .25), (mu[1], dt, 1024, 2.)]
    for row in changes:
        predict(*row)
    rivals = []
    for m, times, batch, factor in [(mu[0], dt, 1024, 1.), (mu[1], dt, 1024, 1.), *changes]:
        rivals.append([dispersion.propagate(values, times, age, measures[1], m, batch, RANK, mode, factor)[0]
                       for mode in ('direct', 'diag')])
    paths = np.concatenate([mu, mu[[*FIXED, *DESIGNED]], np.stack([m for m, *_ in changes])])
    delta = paths @ U.T*scale
    metric = np.stack(curves)
    expected = np.einsum('ijk,ijk->ij', delta @ model['H'], delta)
    np.testing.assert_allclose(metric[..., 0]-metric[..., 1], expected, rtol=1e-9, atol=1e-16)
    model.update(local=dispersion.local(mu, measures, values), delta=delta, metric=metric,
                 choices=np.stack(choices), variants=np.array(rivals))
    return model


def reference(model, seed, age):
    """Independent finite-edit reference, then naive Gaussian sampling on the same weights."""
    w = field.unpack(model['a'][0], 16, 10)
    arms = [field.unpack(v[0], 16, 10) for v in model['first']]
    H, scale2 = model['H'], model['sc']**2

    def impact(v, x, y, fixed):
        h, p, f = jumps.residuals(v, x, y)
        count = (f != fixed).sum((0, 2))
        i = np.flatnonzero(count)
        if not len(i):
            return count[i], np.empty(0), np.empty(0)
        args = v, x[i], h[:, i], p[i]
        delta = jumps.rows(*args, f[:, i])-jumps.rows(*args, fixed[:, i])
        move = scale2*delta
        return count[i], np.einsum('ij,ij->i', move, delta), np.einsum('ij,ij->i', move, move @ H)

    def integrate(v, base, opening, rng):
        mass, rows = jumps.crossing_rows(w, v, base, opening, rng, 4096)
        if rows is None:
            return np.zeros(6)
        out = np.zeros(5)
        for x in np.split(rows, 4):
            y = x.argsort(1, kind='stable')[:, -2]
            mask = field.states(w, x)[0][1:] > 0
            k, a, b = impact(v, x, y, mask)
            assert len(k) == len(x)
            out += np.stack([a, b, np.ones_like(k), a*(k > 1), b*(k > 1)]) @ (1./k)
        return np.r_[mass, mass*out/len(rows)]

    exact = []
    for rep in range(2):
        rng = np.random.default_rng(seed+51000000+age*10+rep*1000000)
        x = rng.standard_normal((8192, 10))
        p = jumps.opening(w, x)
        exact.append([integrate(v, x, p, rng) for v in arms])
    iid = np.zeros((len(arms), 3))
    rng = np.random.default_rng(seed+41000000+age)
    for _ in range(16):
        x, y = gates.batch(10, rng)
        mask = field.states(w, x)[0][1:] > 0
        for j, v in enumerate(arms):
            iid[j] += [a.sum() for a in impact(v, x, y, mask)]
    return dict(exact=np.array(exact), iid=iid/16384)


@cache
def evaluation():
    x = np.vstack([np.random.default_rng(i).normal(size=(4096, 10)) for i in (879955, 879956)])
    return x, x.argsort(1)[:, -2]


def winners(params):
    w = field.unpack(params, 16, 10)
    x, _ = evaluation()
    return (advance(w, np.zeros((len(x), 16)), x) @ w.Wo.T).argmax(1)


def check_input(w, x, h, p, f, fixed, live):
    """Changing just the initial derivative can only change the input gradient."""
    mask = f.copy()
    mask[0] = fixed[0]
    cut = jumps.gradient(w, x, h, p, mask)
    back = field.backward(w, h, p, f)[:, 1] @ w.Wh
    diff = np.sign(w.Wi)*(f[0, 0] != fixed[0, 0])*(abs(x[:, 0, None])*back).mean(0)
    np.testing.assert_allclose(live-cut, np.r_[diff, np.zeros(416)], atol=1e-13, rtol=1e-10)


def train(model, seed, age, trial):
    """Identical batches in each pair. I and L are the supplementary first-input interventions."""
    a, first, dt = (model[k] for k in ('a', 'first', 'dt'))
    stream = seed+age*10+trial*1000000
    rng, extra, bits = (np.random.default_rng(stream+i*1000000) for i in (31, 61, 71))
    states = [a]*3+[first[i] for i in (*range(11), *FIXED, *DESIGNED, *([1]*6))]
    path = np.empty((len(dt), len(states), 432))
    path[0] = np.stack(states)[:, 0]
    counts = np.zeros((24, len(dt)-1), dtype=int)
    initial = np.zeros(len(dt)-1, dtype=int)

    for i, rate in enumerate(dt[1:], 2):
        x, y = gates.batch(10, rng)
        xb, yb = gates.batch(10, extra, 3072)
        x2, y2 = np.vstack([x, xb[:1024]]), np.hstack([y, yb[:1024]])
        updated = []
        for j, (tag, state) in enumerate(zip(('A', 'Ah', 'Ad', *ARMS, 'I', 'L'), states, strict=True)):
            w = field.unpack(state[0], 16, 10)
            X, Y = (x2, y2) if tag in ('Ad', 'D') else (x, y)
            h, p, f = jumps.residuals(w, X, Y)
            if tag == 'A':
                ref, fixed = w, f
            if 3 <= j < 27:
                counts[j-3, i-2] = (f != fixed).sum()
            if tag == 'N':
                initial[i-2] = (f[0] != fixed[0]).sum()
                assert np.all((f[0] != fixed[0]) == (np.signbit(w.Wi) != np.signbit(ref.Wi)))
            if tag == 'F' or tag.startswith('f') or (tag.startswith('o') and i > 2):
                f = fixed
            elif tag == 'I':
                f[0] = fixed[0]
            elif tag == 'L':
                f[1:] = fixed[1:]

            if tag == 'B':
                other = field.states(ref, xb)[0][1:] > 0
                g = jumps.gradient(w, x, h, p, fixed)+.25*jumps.correction(w, x, h, p, f, fixed)
                g += .75*jumps.correction(w, xb, *jumps.residuals(w, xb, yb), other)
            else:
                g = jumps.gradient(w, X, h, p, f)
                if tag == 'J':
                    g += jumps.correction(w, x, h, p, f, fixed, 2*bits.integers(2, size=len(x))-1)
                elif tag == 'N' and initial[i-2]:
                    check_input(w, x, h, p, f, fixed, g)
            updated.append(gates.update(state, g, rate/2 if tag in ('Ah', 'H') else rate, age+i))
        states = updated
        path[i-1] = np.stack(states)[:, 0]
    return path, counts, initial


def trial(model, seed, age, rep):
    path, counts, initial = train(model, seed, age, rep)
    trajectory = path[:, :-2]
    actual = trajectory[:, 3:]
    diff = actual-trajectory[:, BASE]
    np.testing.assert_array_equal(actual[1, 5:11], actual[1, 18:24])

    def energy(x):
        z = x.reshape(-1, 432)
        return np.einsum('ij,ij->i', z @ model['H'], z).reshape(x.shape[:-1]).T

    choice = []
    _, truth = evaluation()
    for step in STEPS:
        y = np.stack([winners(p) for p in trajectory[step]])
        v, a = y[3:], y[BASE]
        choice.append(np.stack([(v != a).sum(1), (v == truth).sum(1), (a == truth).sum(1),
                                ((v != a) & (v == truth)).sum(1)]))
    # N, F, I and L versus A, then N-I, L-F and I-F.
    left, right = [4, 14, -2, -1, 4, -1, -2], [0, 0, 0, 0, -2, 14, 14]
    answers = np.vstack([y, winners(path[-1, -2]), winners(path[-1, -1])])
    return dict(energy=energy(diff), err=energy(diff-model['delta'].transpose(1, 0, 2)),
                length=np.sum((diff/model['sc'])**2, axis=2).T,
                switch=energy(actual[:, 5:11]-actual[:, 12:18]),
                once=energy(actual[:, 18:24]-actual[:, 12:18]), count=counts,
                choice=np.stack(choice, 2), sha=np.frombuffer(sha256(trajectory.tobytes()).digest(), dtype='u1'),
                E=energy(path[:, left]-path[:, right]).T, c=np.column_stack([initial, counts[1]]),
                Y=(answers[left] != answers[right]).mean(1))


def prefixes(job):
    state, rng = zoo.prefix(job, AGES[0])
    snapshots = [zoo.snapshot(state)]
    for t in range(AGES[0]+1, AGES[-1]+1):
        x = torch.randn(1024, 10, generator=rng)
        zoo.update(state, x, x.argsort(dim=1, stable=True)[:, -2])
        if t in AGES:
            snapshots.append(zoo.snapshot(state))
    return np.stack(snapshots)


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def summarize(model, ref, trials):
    a, b = model['a'][0, :16], model['first'][:, 0, :16]
    out = {k: model[k] for k in ('local', 'shapes', 'metric', 'choices', 'variants')}
    out.update(ref, signs=(a*b < 0).sum(1), **stack(trials))
    assert all(np.isfinite(x).all() for x in out.values())
    return out


def study(job):
    seed = job[0]
    rows = []
    for age, state in zip(AGES, prefixes(job)):
        model = forecast(state, seed, age)
        refs = reference(model, seed, age)
        rows.append(summarize(model, refs, [trial(model, seed, age, rep) for rep in range(4)]))
    return stack(rows)


class Score:
    """One resampling of initializations, keeping paired interventions, ages and futures together."""

    def __init__(self, n):
        ix = np.random.default_rng(879957).integers(n, size=(20000, n))
        self.weights = np.vstack([np.ones(n), [np.bincount(v, minlength=n) for v in ix]])/n
        self.passed = []

    def mean(self, x):
        return self.weights @ x.reshape(len(x), -1).mean(1)

    def geo(self, x, y):
        def by_age(q):
            return self.weights @ q.reshape(len(q), len(AGES), -1).mean(2)
        return np.exp(np.log(by_age(x)/by_age(y)).mean(-1))

    def check(self, name, x, lo=-np.inf, hi=np.inf):
        low, high = np.quantile(x[1:], [.025, .975])
        mark = ''
        if lo != -np.inf or hi != np.inf:
            ok = lo < low and high < hi
            self.passed.append((name, ok))
            mark = f' ({lo:g},{hi:g}) '+('PASS' if ok else 'MISS')
        print(f'{name:42s} {x[0]:.6g} [{low:.6g},{high:.6g}]{mark}')

    def summary(self):
        missed = [name for name, ok in self.passed if not ok]
        print('passed', len(self.passed)-len(missed), 'of', len(self.passed), 'misses', missed)


def local(data, score):
    avg, check = score.mean, score.check
    signs, exact, iid, shapes = (data[k] for k in ('signs', 'exact', 'iid', 'shapes'))
    read = exact.mean(2)
    guess = data['local'][..., 0, :].copy()
    guess[..., 0] += signs
    print('opposite input signs by age', *ARMS[:11], signs.sum(0))
    bounds = [[(.75, 1.30), (2., np.inf)], [(2., np.inf), (.55, 1.55)], [(-np.inf, .8), (2., np.inf)]]
    for j, age in enumerate(AGES):
        print(age, 'C J JH for forecast, paired intervals, iid. Multiple-crossing shares of J JH')
        y = read[:, j].mean(0)
        table = np.hstack([guess[:, j].mean(0), y[:, :3], iid[:, j].mean(0), y[:, 4:6]/y[:, 1:3]])
        for label, row in zip(ARMS, table):
            print(label, *[f'{x:.7g}' for x in row])
        for k, label in enumerate('jcr'):
            i = 5+2*k
            for col, tag in enumerate(('C', 'J', 'JH')):
                pred = avg(guess[:, j, i, col])/avg(guess[:, j, i+1, col])
                measured = avg(read[:, j, i, col])/avg(read[:, j, i+1, col])
                limits = bounds[k][col] if col < 2 else ()
                check(f'P1 {age} {label} {tag}', measured, *limits)
                check(f'   {age} {label} {tag} predicted/measured', pred/measured)
            for col, tag in enumerate(('W', 'm')):
                pair = shapes[:, j, 2*k:2*k+2, col]
                check(f'   {age} {label} {tag} length ratio', avg(pair[:, 0])/avg(pair[:, 1]))
            other = read[:, j, i:i+2, 0]-signs[:, j, i:i+2]
            check(f'   {age} {label} C excluding input 1', avg(other[:, 0])/avg(other[:, 1]))
        x = read[:, j, 5:, 1]
        print('J MAE/mean for prediction, split reference, iid, then high/low success')
        print(abs(x-guess[:, j, 5:, 1]).mean()/x.mean(),
              abs(exact[:, j, 0, 5:, 1]-exact[:, j, 1, 5:, 1]).mean()/x.mean(),
              abs(iid[:, j, 5:, 1]-x).mean()/x.mean(), np.mean(x[:, ::2] > x[:, 1::2], 0))

    y = read[:, :, 5:, 1]
    loss = avg(abs(guess[:, :, 5:, 1]-y))

    def fitted(v):
        return avg(abs(v*(y.sum((0, 2))/v.sum((0, 2)))[None, :, None]-y))

    check('P1 J MAE/mean', loss/avg(y), hi=.35)
    check('P1 J MAE vs calibrated C', loss/fitted(guess[:, :, 5:, 0]), hi=.60)
    for k, name in enumerate(('W', 'm')):
        for p in (1, 2):
            check(f'J MAE vs calibrated {name}^{p}', loss/fitted(shapes[..., k]**p))
    check('J MAE vs same pair mean', loss/avg(abs((y+y[:, :, [1, 0, 3, 2, 5, 4]])/2-y)))
    check('J MAE vs iid', loss/avg(abs(iid[:, :, 5:, 1]-y)))


def matched(data, score):
    energy, switch, once = (data[k].mean(2) for k in ('energy', 'switch', 'once'))
    early, late = slice(1, 4), slice(16, 64)

    def ratio(a, i, window):
        return score.geo(a[:, :, i, window], a[:, :, i+1, window])

    for k, label in enumerate('jcr'):
        p = 2*k
        x, y = ratio(energy, 5+p, early), ratio(energy, 12+p, early)
        tests = [('N/A', x, 1.04, np.inf), ('F/A', y, .9, 1.1), ('interaction', x/y, 1.05, np.inf),
                 ('N-F', ratio(switch, p, early), 1.45, np.inf),
                 ('O-F 2..16', ratio(once, p, slice(1, 16)), 1.75, np.inf),
                 ('late N-F', ratio(switch, p, late), -np.inf, 1.75)]
        for name, value, low, high in tests:
            limits = (low, high) if label != 'c' else ((-np.inf, 1.8) if name == 'N-F' else ())
            score.check(f'P2 {label} {name}', value, *limits)
        for time, window in [('early', early), ('late', late)]:
            score.check(f'{time} predicted {label}', ratio(data['metric'][..., 0], 5+p, window))


def separation(data, score, seeds):
    avg, check = score.mean, score.check
    power, energy, rivals = (data[k] for k in ('metric', 'energy', 'variants'))
    actual = energy.mean(2)
    print('age, first and last step. E forecast, observed, error from smooth path, scaled length squared')
    blocks = [power[..., 0], actual, data['err'].mean(2), data['length'].mean(2)]
    for i, age in enumerate(AGES):
        for begin, end in ((1, 4), (4, 16), (16, 64)):
            print(age, begin+1, end)
            table = np.stack([a[:, i, :, begin:end].mean((0, -1)) for a in blocks], 1)
            for tag, row in zip(ARMS, table):
                print(tag, *[f'{q:.7g}' for q in row])

    def late(a):
        return a[..., 16:].mean(-1)

    target = late(actual[:, :, 1])
    pred = late(power[:, :, 1, :, 0])
    smooth = late(power[:, :, 1, :, 0]-power[:, :, 1, :, 1])
    direct, diag = late(rivals[:, :, 1, :, :, 0]).transpose(2, 0, 1)
    err = avg(abs(pred-target))
    check('P3 N predicted/observed', avg(pred)/avg(target), .45, 1.65)
    check('P3 N predicted/observed 4096', avg(pred[:, 1])/avg(target[:, 1]), .60, 1.50)
    check('P3 N observed/smooth', avg(target)/avg(smooth), 8.)
    check('P3 N MAE vs direct', err/avg(abs(direct-target)), hi=.80)
    check('P3 N MAE vs smooth', err/avg(abs(smooth-target)), hi=.75)
    check('N MAE vs diag', err/avg(abs(diag-target)))
    check('N MAE vs in-sample mean', err/avg(abs(target.mean(0)-target)))
    check('N MAE vs fitted smooth', err/avg(abs(smooth*(target.mean(0)/smooth.mean(0))-target)))
    split = late(energy[:, :, :2, 1]).mean(2)-late(energy[:, :, 2:, 1]).mean(2)
    check('N split MAE vs mean', avg(abs(split))/avg(target))
    for name, lo, hi in [('D', -np.inf, .62), ('H', -np.inf, .70), ('B', -np.inf, .30), ('J', 2., np.inf)]:
        j = ARMS.index(name)
        effect = avg(late(actual[:, 1, j]))/avg(target[:, 1])
        expected = avg(late(power[:, 1, j, :, 0]))/avg(pred[:, 1])
        check('P3 '+name+'/N at 4096', effect, lo, hi)
        check('P3 '+name+'/N predicted/measured', expected/effect, .45, 2.)
    for i, age in enumerate(AGES):
        worst = np.argmax(abs(target[:, i]-pred[:, i]))
        print(age, 'largest N error, seed, prediction and observed', seeds[worst], pred[worst, i], target[worst, i])
        print('prediction/observed, MAE/mean, fitted scale, fitted/smooth/direct/diag MAE/mean, Pearson and split r')
        for k, name in enumerate(('X', 'N', 'H', 'D', 'B', 'J')):
            j = ARMS.index(name)
            y, f = late(actual[:, i, j]), late(power[:, i, j, :, 0])
            base = f-late(power[:, i, j, :, 1])
            factor = y.sum()/f.sum()
            rows = [f, f*factor, base, *late(rivals[:, i, k, :, :, 0]).T]
            errors = [abs(x-y).mean()/y.mean() for x in rows]
            r = late(energy[:, i, :, j])
            print(name, *np.round([f.mean()/y.mean(), errors[0], factor, *errors[1:], np.corrcoef(f, y)[0, 1],
                                   np.corrcoef(r[:, :2].mean(1), r[:, 2:].mean(1))[0, 1]], 4))


def calibrated_error(weights, y, x):
    """Fit one multiplier per age, omitting every copy of the start being scored."""
    def loss(w):
        numer = (w @ y)[:, None]-w[:, :, None]*y
        denom = (w @ x)[:, None]-w[:, :, None]*x
        return (abs(x*(numer/denom)-y).mean(2)*w).sum(1)

    return np.concatenate([loss(w) for w in np.array_split(weights, 16)])


def risks(data, score):
    avg, check = score.mean, score.check
    choices, count, pred = (data[k] for k in ('choice', 'count', 'choices'))
    times = np.array([4, 8, 16, 32, 64])
    total = (data['local'][:, :, 2:5, :-1, 0]*1024).cumsum(-1)[..., times-2]
    prob = -np.expm1(-total)
    event = count[:, :, :, 2:5].cumsum(-1)[..., times-2] > 0
    observed = event.mean(2)

    def brier(p):
        q = np.broadcast_to(p, observed.shape)
        return avg((event-q[:, :, None])**2)

    print('P Q R first switch by', *times, 'observed then prediction')
    for k, age in enumerate(AGES):
        print(age, np.round(observed[:, k].mean(0), 4), np.round(prob[:, k].mean(0), 4))
    check('P4 Q +64 calibration', avg(prob[:, :, 1, -1]-observed[:, :, 1, -1]), -.1, .1)
    risk = brier(prob)
    check('P4 Brier advantage vs horizon', brier(observed.mean((0, 1, 2)))-risk, 0.)
    check('Brier', risk)
    check('gain vs horizon and dose', brier(observed.mean((0, 1)))-risk)
    check('gain vs all groups', brier(observed.mean(0))-risk)
    check('gain vs clipped linear extrapolation', brier(np.clip(total, 0, 1))-risk)
    for j, arm in enumerate(('P', 'Q', 'R')):
        for h, time in enumerate(times):
            y, p = event[:, :, :, j, h], prob[:, :, j, h]
            print(arm, time, 'event, expected, Brier', y.mean(), p.mean(), ((y-p[:, :, None])**2).mean())

    measured = choices[:, :, :, 0].mean(2)/8192
    print('disagreement measured and forecast at 4,16,64, accuracy and net accuracy change')
    for k, age in enumerate(AGES):
        print(age)
        for j, key in enumerate(ARMS):
            a, b = measured[:, k, j], pred[:, k, j, 0]
            acc = choices[:, k, :, 1, j].mean()/8192
            gap = acc-choices[:, k, :, 2, j].mean()/8192
            print(key, *[f'{q:.7g}' for q in [*a.mean(0), *b.mean(0), acc, gap]])
    for t, lo, hi in [(1, .5, 1.7), (2, .4, 1.8)]:
        y = measured[:, :, 1, t]
        full, smooth = pred[:, :, 1, :, t].transpose(2, 0, 1)
        name = f'P4 N disagreement +{STEPS[t]+1}'
        check(name, avg(full)/avg(y), lo, hi)
        err = avg(abs(full-y))
        check(name+' MAE vs smooth', err/avg(abs(smooth-y)), hi=1. if t == 2 else np.inf)
        scale = np.sqrt(data['metric'][:, :, 1, STEPS[t], 0])
        simple = scale*(y.sum(0)/scale.sum(0))
        check(name+' MAE vs sqrt E', err/avg(abs(simple-y)))
        check(name+' MAE vs fitted constant', err/avg(abs(y.mean(0)-y)))
        if len(y) >= 32:
            print('Exploratory leave-one-start-out calibration')
            scalar = calibrated_error(score.weights, y, scale)
            adjusted = calibrated_error(score.weights, y, full)
            check(name+' raw vs held-out sqrt E', err/scalar)
            check(name+' calibrated vs held-out sqrt E', adjusted/scalar)
            check(name+' held-out constant vs sqrt E', calibrated_error(score.weights, y, np.ones_like(y))/scalar)


def first_input(data, score):
    avg, check = score.mean, score.check
    energy, count, choices = (data[k] for k in ('E', 'c', 'Y'))
    first, total = count[..., 0], count[..., 1]
    events = first > 0
    large = total >= 1024
    assert not (first % 1024).any()
    print('opposing signs, steps, steps with at least 1024 flips, false positives and negatives',
          first.sum()//1024, events.sum(), large.sum(), (large & ~events).sum(), (events & ~large).sum())
    print('suffixes with an event by age', events.any(-1).sum((0, 2)))
    print('at first disagreement', ((total.cumsum(-1) == total) & events).sum((0, 2, 3)))
    check('token one / all gate changes', avg(first)/avg(total), .35)
    late = energy[..., 16:, :].mean(-2)
    assert (late[~events.any(-1), 4] == 0).all()
    for i, age in enumerate(AGES):
        v = late[:, i].mean((0, 1))
        print(age, 'input 1 share', first[:, i].sum()/total[:, i].sum(),
              'E/E(N)', v/v[0], 'changes', choices[:, i].mean((0, 1)))
    for k, key in enumerate(('N', 'F', 'I', 'L', 'N-I', 'L-F', 'I-F')):
        limits = {'I': (.5, np.inf), 'L': (-np.inf, .25)}.get(key, ())
        check('E/E(N) '+key, avg(late[..., k])/avg(late[..., 0]), *limits)
        check('P(choice change) '+key, avg(choices[..., k]))


def report(data, seeds):
    print('starts', len(seeds), 'ages', AGES, 'replicas', data['sha'].shape[2])
    print('SHA256 of paired training trajectories before the first-input supplement, by age and future')
    for seed, row in zip(seeds, data['sha']):
        for age, draws in zip(AGES, row):
            print(seed, age, *(h.tobytes().hex() for h in draws))
    main = Score(len(seeds))
    local(data, main)
    matched(data, main)
    separation(data, main, seeds)
    risks(data, main)
    main.summary()
    print('Supplement on input 1 after the primary outcomes were opened')
    supplement = Score(len(seeds))
    first_input(data, supplement)
    supplement.summary()


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seeds = SEEDS[:2] if '--smoke' in sys.argv else SEEDS
    jobs = [(s, zoo.initialize(s)) for s in seeds]
    with ThreadPoolExecutor(2) as pool:
        report(stack(list(pool.map(study, jobs))), seeds)
