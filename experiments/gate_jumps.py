"""How a small minibatch change spreads through the derivatives of recurrent ReLUs.

Finding: research/findings/jumps.md
"""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
import sys

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtri
from scipy.stats import qmc

from az import field, jumps, response, zoo
from experiments.reversal import advance

SEEDS = range(871000, 871096)
DOSES = (1., .25, .0625, .015625)
AGE = 4096
ARMS = 'NFPLTUKBJVSR'


@cache
def panel(n, seed, order):
    return ndtri(qmc.Sobol(n, scramble=True, seed=seed+n).random_base2(order))


def batch(n, rng, count=1024):
    x = rng.standard_normal((count, n))
    return x, x.argsort(1, kind='stable')[:, -2]


def update(state, g, rate, t):
    w, m, v = state
    m = .9*m+.1*g
    v = .999*v+.001*g**2
    w = (1-.001*rate)*w-rate*m/(1-.9**t)/(np.sqrt(v/(1-.999**t))+1.e-8)
    return np.stack([w, m, v])


def shock(state, size, seed, age=AGE, doses=DOSES):
    """Two independent batches. Each displacement changes only this one update."""
    d, n = size
    schedule = response.rates(d, age, 64)
    w = field.unpack(state[0], d, n)

    def grad(offset):
        x, y = batch(n, np.random.default_rng(seed+offset))
        return jumps.gradient(w, x, *jumps.residuals(w, x, y))

    g, f = grad(3000000), grad(4000000)
    a = update(state, g, schedule[0], age+1)
    b = np.stack([update(state, g+u*(f-g), schedule[0], age+1) for u in doses])
    return a, b, schedule


def forecast(state, size, a, b, schedule):
    d, n = size
    scale = response.scale(state[2], AGE)
    H, _ = response.curvature(field.unpack(state[0], d, n), panel(n, 871400, 12))
    values, U = response.modes(H, scale)
    w, m, _ = b[0]-a
    path = response.propagate(values, schedule[1:], AGE+1, (w/scale) @ U, (m*scale) @ U)
    pred = (path @ U.T)*scale
    np.testing.assert_allclose(w, pred[0], atol=1e-14)
    v = jumps.surface(field.unpack(a[0], d, n), panel(n, 871500, 12 if d == 16 else 14),
                      pred[[0, 3, 7, 15, 31, 63]], scale)
    return v, pred, scale, H


def masks(v, seed):
    scores = v.sum(1)
    n, d, _ = scores.shape

    def largest(col):
        keep = np.zeros((n, d), bool)
        keep.ravel()[np.argsort(-scores[:, :, col].ravel(), kind='stable')[:max(1, n*d//16)]] = True
        return keep

    late = np.zeros((n, d), bool)
    late[-1] = True
    top = largest(3)
    rng = np.random.default_rng(seed+9000000)
    return dict(L=late, T=top, U=largest(0), K=largest(2), S=largest(1),
                R=np.stack([rng.permutation(t) for t in top]))


def train(size, seed, a, start, schedule, selected, repeat=False):
    """All branches see the same 63 batches after the first intervention."""
    d, n = size
    rng, extra, noise = (np.random.default_rng(seed+k*1000000+repeat*10000000) for k in (5, 6, 7))
    states = [start]*len(ARMS)
    path = np.empty((len(schedule), len(ARMS)+1, len(a[0])))
    path[0, 0] = a[0]
    path[0, 1:] = start[0]
    for i, rate in enumerate(schedule[1:], 1):
        x, y = batch(n, rng)
        base = field.unpack(a[0], d, n)
        h0, p0, ref = jumps.residuals(base, x, y)
        a = update(a, jumps.gradient(base, x, h0, p0, ref), rate, AGE+1+i)
        path[i, 0] = a[0]
        for j, (state, arm) in enumerate(zip(states, ARMS)):
            w = field.unpack(state[0], d, n)
            h, p, f = jumps.residuals(w, x, y)
            if arm == 'P':
                g = jumps.gradient(base, x, h0, p, ref)
            elif arm in selected:
                g = jumps.gradient(w, x, h, p, np.where(selected[arm][:, None], ref, f))
            elif arm in 'FB':
                g = jumps.gradient(w, x, h, p, ref)
                if arm == 'B':
                    g += .25*jumps.correction(w, x, h, p, f, ref)
                    x2, y2 = batch(n, extra, 3*len(x))
                    ref2 = field.states(base, x2)[0][1:] > 0
                    g += .75*jumps.correction(w, x2, *jumps.residuals(w, x2, y2), ref2)
            else:
                g = jumps.gradient(w, x, h, p, f)
                if arm in 'JV':
                    signs = 2*noise.integers(2, size=len(x))-1
                    val = jumps.correction(w, x, h, p, f, ref, signs)
                    g += val if arm == 'J' else val*(2*noise.integers(2, size=len(g))-1)
            states[j] = update(state, g, rate, AGE+1+i)
            path[i, j+1] = states[j][0]
    return path


def local(w, v, x, scale):
    y = x.argsort(1, kind='stable')[:, -2]
    h, p, f = jumps.residuals(w, x, y)
    k, q, g = jumps.residuals(v, x, y)
    flips = (f != g).sum((0, 2))
    diff = jumps.rows(v, x, k, q, g)-jumps.rows(w, x, h, p, f)
    delta = np.zeros_like(diff)
    i = np.flatnonzero(flips)
    if len(i):
        row = v, x[i], k[:, i], q[i]
        delta[i] = jumps.rows(*row, g[:, i])-jumps.rows(*row, f[:, i])

    def norm(z):
        return np.einsum('mi,mi->m', z, z)

    jump = norm(scale*delta)
    return np.column_stack([flips, flips > 0, norm(scale*diff), jump, norm(scale*(diff-delta)),
                            norm(delta), jump*(flips == 1), jump*(flips > 1)])


@cache
def nodes(n):
    return leggauss(n)


def integrate(w, v, scale, order=48):
    """Two inputs. Integrate over angle and Rayleigh radius, splitting at every gate, task and decision tie."""
    phi, g = nodes(order)
    length, mass = nodes(4*order//3)
    radius = (length+1)*5
    radial = 5*mass*radius*np.exp(-radius**2/2)
    out = 0.
    for sign in (-1, 1):
        roots = [np.arctan(-(r @ np.maximum(a*sign, 0))/a) for a, r, _ in (w, v)]
        edges = np.unique(np.concatenate([[-np.pi/2, np.pi/2, sign*np.pi/4], *roots]))
        extra = []
        for a, r, o in (w, v):
            c = r @ np.maximum(a*sign, 0)
            active = a*np.tan(.5*(edges[1:]+edges[:-1]))[:, None]+c > 0
            den = active @ (a*(o[1]-o[0]))
            num = -(active @ (c*(o[1]-o[0])))
            tie = np.arctan(np.divide(num, den, out=np.zeros_like(den), where=den != 0))
            extra.extend(tie[(tie > edges[:-1]) & (tie < edges[1:]) & (den != 0)])
        edges = np.unique(np.r_[edges, extra])
        mid = .5*(edges[1:]+edges[:-1])
        half = np.diff(edges)/2
        theta = (mid[:, None]+half[:, None]*phi).ravel()
        weight = (half[:, None]*g).ravel()/(2*np.pi)
        rays = np.column_stack([sign*np.cos(theta), np.sin(theta)])
        x = (rays[:, None]*radius[None, :, None]).reshape(-1, 2)
        out += (weight[:, None]*radial).ravel() @ local(w, v, x, scale)
    return out


def estimate(size, seed, a, b, scale):
    d, n = size
    w = field.unpack(a[0], d, n)
    delta = b[0, 0]-a[0]
    if n > 2:
        count = 2**(19 if n == 3 else 17)
        data = np.random.default_rng(seed+8000000).standard_normal((count, n))
        blocks = np.split(data, count//1024)
    out = []
    for dose in DOSES[:3]:
        v = field.unpack(a[0]+dose*delta, d, n)
        if n == 2:
            obs = integrate(w, v, scale)
            if dose == 1:
                np.testing.assert_allclose(integrate(w, v, scale, 96), obs, atol=1.e-6, rtol=1.e-5)
        else:
            obs = sum(local(w, v, x, scale).sum(0) for x in blocks)/count
        out.append(obs)
    return np.stack(out)


@cache
def test_rows(n):
    x = np.concatenate([np.random.default_rng(seed+n).normal(size=(8192, n)) for seed in (871600, 871700)])
    return x, x.argsort(1)[:, -2]


def choices(size, actual, pred):
    d, n = size
    x, y = test_rows(n)

    def choose(p):
        w = field.unpack(p, d, n)
        return (advance(w, np.zeros((len(x), d)), x) @ w.Wo.T).argmax(1)

    # Pooled across the two panels and both observation times.
    out = np.zeros((len(ARMS), 7))
    for t in (15, 63):
        ref = choose(actual[t, 0])
        guess = choose(actual[t, 0]+pred[t])
        for i, p in enumerate(actual[t, 1:]):
            c = choose(p)
            hit = (c == guess) & (c != ref)
            out[i] += np.mean([c != ref, guess != ref, hit, hit & (c != y), c != y,
                               (c == y) & (ref != y), (c != y) & (ref == y)], 1)/2
    return out


def energy(actual, pred, H):
    """Late displacement and forecast error weighted by the output curvature at the cut."""
    diff = actual[16:, 1:]-actual[16:, :1]
    error = diff-pred[16:, None]
    return np.stack([np.sum((x @ H)*x, 2).mean(0) for x in (diff, error)])


def trial(job):
    seed, size, net = job
    state = zoo.snapshot(zoo.prefix((seed, net), AGE)[0])
    a, b, schedule = shock(state, size, seed)
    surface, pred, scale, H = forecast(state, size, a, b, schedule)
    selected = masks(surface, seed)
    measured, repeat, choice = [], [], []
    hasher = sha256()
    for i, u in enumerate(DOSES):
        path = train(size, seed, a, b[i], schedule, selected)
        hasher.update(path.tobytes())
        measured.append(energy(path, u*pred, H))
        choice.append(choices(size, path, u*pred))
        if i in (0, 2):
            path = train(size, seed, a, b[i], schedule, selected, True)
            hasher.update(path.tobytes())
            repeat.append(energy(path, u*pred, H))
    d, n = size
    x = torch.randn((32768, n), dtype=torch.float64, generator=torch.Generator().manual_seed(seed+27000000))
    w, v = (field.unpack(t[0], d, n) for t in (a, b[0]))
    counts = jumps.conditional_counts(w, v, x.numpy()).sum()
    summary = [np.sign(state[0, :d]).prod(), (w.Wi*v.Wi < 0).sum(), counts]
    return (hasher.hexdigest(), summary, surface[:, 0].sum((0, 1)), estimate(size, seed, a, b, scale),
            np.stack(measured), np.stack(repeat), np.stack(choice))


def collect(size, seeds=SEEDS):
    jobs = [(seed, size, zoo.initialize(seed, size)) for seed in seeds]
    with ThreadPoolExecutor(2) as pool:
        rows = []
        for seed, row in zip(seeds, pool.map(trial, jobs)):
            print('paths', size, seed, row[0], flush=True)
            rows.append(row[1:])
    return tuple(map(np.stack, zip(*rows)))


def report(size, summary, surface, local_obs, main, second, choice):
    d, n = size
    print('model', d, n, 'starts', len(summary), 'arms', ARMS)
    ix = np.random.default_rng(871800).integers(len(summary), size=(20000, len(summary)))
    counts = np.vstack([np.ones(len(summary)), [np.bincount(v, minlength=len(summary)) for v in ix]])
    weights = counts/len(summary)
    passed = []

    def avg(x):
        return weights @ x

    def check(name, value, lower=-np.inf, upper=np.inf):
        lo, hi = np.quantile(value[1:], [.025, .975])
        note = ''
        if np.isfinite(lower) or np.isfinite(upper):
            passed.append(lower < lo and hi < upper)
            verdict = 'PASS' if passed[-1] else 'MISS'
            note = f'  ({lower:g},{upper:g}) {verdict}'
        print(f'{name:27s} {value[0]:.7g} [{lo:.7g},{hi:.7g}]{note}')

    def group(x, same, median=False):
        if median:
            v = np.where(same, x, np.nan)
            return np.r_[np.nanmedian(v), np.nanmedian(v[ix], 1)]
        return avg(x*same)/avg(same)

    print('local forecast, flips, loss, normal, jump, euclidean')
    print(surface.mean(0))
    print('observed per row, flips, any, total, jump, smooth, euclidean, single and multiple jumps')
    print(local_obs.mean(0))
    C, J, S = (local_obs[..., k] for k in (0, 3, 4))
    check('flips / forecast', avg(C[:, 0])/avg(surface[:, 0]), .90, 1.10)
    check('jump / forecast', avg(J[:, 0])/avg(surface[:, 3]), .70, 1.30)
    check('jump ratio 1/16 vs full', avg(J[:, 2])/avg(J[:, 0]), .039, .090)
    check('smooth ratio 1/16 vs full', avg(S[:, 2])/avg(S[:, 0]), .0025, .006)
    print('post hoc input sign reversals', summary[:, 1].sum(), 'conditional count', summary[:, 2].mean())
    check('flips / corrected', avg(C[:, 0])/avg(surface[:, 0]+summary[:, 1]))
    err = avg(abs(surface[:, 3]-J[:, 0]))
    check('jump MAE / mean', err/avg(J[:, 0]), upper=.30 if d == 16 else np.inf)
    for k, label in enumerate(('flips', 'loss', 'normal', 'jump', 'euclidean', 'other start')):
        if k != 3:
            values = surface[:, k] if k < 5 else np.roll(surface[:, 3], 1)
            calibrated = J[:, 0].sum()*values/values.sum()
            check('jump MAE / '+label, err/avg(abs(calibrated-J[:, 0])),
                  upper=.65 if d == 16 and k in (0, 2) else np.inf)
    if d == 2:
        same = summary[:, 0] > 0
        print('input polarity same', same.sum(), 'opposite', (~same).sum())
        print('means by polarity', local_obs[same, 0].mean(0), local_obs[~same, 0].mean(0))
        check('jump same / opposite', group(J[:, 0], same)/group(J[:, 0], ~same), 100.)
        check('median jump/smooth opp', group(J[:, 0]/S[:, 0], ~same, True), upper=.005)

    E, Q = main.transpose(2, 0, 1, 3)
    change, guess, hit = choice.transpose(3, 0, 1, 2)[:3]
    print('main by arm, mean late energy and error, change, predicted, hit, hit wrong, error, fixed, spoiled')
    for j, dose in enumerate(DOSES):
        table = np.column_stack((E[:, j].mean(0), Q[:, j].mean(0), choice[:, j].mean(0)))
        print('dose', dose)
        for arm, row in zip(ARMS, table):
            print(arm, *[f'{x:.8g}' for x in row])
    print('repeat energies, full and 1/16')
    print(second[:, :, 0].mean(0))
    N, F, B, T, R, U, L, jitter = map(ARMS.index, 'NFBTRULJ')

    def ratio(i, j, values=E, k=2):
        return avg(values[:, k, i])/avg(values[:, k, j])

    q = E[:, 2, N]/E[:, 2, F]
    print('N/F energy quantiles', np.quantile(q, [0, .1, .5, .9, 1]))
    if d == 2:
        check('N/F same / opposite', group(q, same, True)/group(q, ~same, True), 2.)
    if d == 16:
        check('full error N/F', ratio(N, F, Q, 0), 1.25)
        check('full energy N/F', ratio(N, F, E, 0), 1.12)
        check('1/16 error N/F', ratio(N, F, Q), 12.)
        check('N energy full / 1/16', avg(E[:, 0, N])/avg(E[:, 2, N]), upper=40.)
        check('F energy full / 1/16', avg(E[:, 0, F])/avg(E[:, 2, F]), 155., 360.)
        for i, limit in ((N, .40), (R, .55), (U, .80), (L, .75), (ARMS.index('K'), np.inf),
                         (ARMS.index('S'), np.inf)):
            check('1/16 energy T/'+ARMS[i], ratio(T, i), upper=limit)
        check('1/16 energy B/N', ratio(B, N), upper=.35)
        check('1/16 energy J/N', ratio(jitter, N), 1.35)
        check('1/16 repeat N/F', ratio(N, F, second[:, :, 0], 1), 5.)
        check('1/16 repeat N/B', ratio(N, B, second[:, :, 0], 1), 1.5)
        check('1/16 disagreement N/F', ratio(N, F, change), 2.)
        check('1/16 disagreement N/B', ratio(N, B, change), 1.4)

    check('1/16 energy N/F', ratio(N, F), {2: -np.inf, 4: 2., 16: 8.}[d])

    def f1(i):
        return 2*avg(hit[:, 2, i])/avg(change[:, 2, i]+guess[:, 2, i])

    for i, arm in enumerate(ARMS):
        check('1/16 change '+arm, avg(change[:, 2, i]))
        check('1/16 F1 '+arm, f1(i))
    check('1/16 F1 F minus N', f1(F)-f1(N), .15 if d == 16 else -np.inf)
    print('passed', sum(passed), 'of', len(passed))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    np.set_printoptions(precision=8, linewidth=160)
    for model in zoo.FILES:
        if len(sys.argv) == 1 or str(model[0]) in sys.argv[1:]:
            report(model, *collect(model))
