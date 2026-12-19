"""Exact sector decisions and population cross-entropy from 1D Gaussian integrals."""
from itertools import pairwise
from math import atan, atan2, copysign, cos, erf, exp, hypot, inf, log, log1p, pi, remainder, sin, sqrt, tan

import numpy as np
from scipy.integrate import quad

from az.model import W
from az.zoo import checkpoint
from experiments.tiny_sectors import sectors
import replay as r


def wedges(w):
    """On x0=±cos(t), x1=sin(t), the signed correct margin is A cos(t)+B sin(t)."""
    a, recurrent, out = w
    for x in (-1, 1):
        b = recurrent @ np.maximum(x*a, 0)
        knots = {-pi/2, pi/2, atan(x), *(atan(-u/v) for u, v in zip(b, a) if v)}
        for lo, hi in pairwise(sorted(knots)):
            y = tan((lo+hi)/2)
            coeff = (1 if y < x else -1)*(out[1]-out[0])*(b+a*y > 0)
            A, B = coeff @ b, coeff @ a
            root = atan(-A/B) if B else inf
            parts = [lo, root, hi] if lo < root < hi else [lo, hi]
            for left, right in pairwise(parts):
                yield x, left, right, A, B


def wedge_loss(lo, hi, A, B):
    k = hypot(A, B)
    if k == 0:
        return (hi-lo)*log(2)/(2*pi)
    half = (hi-lo)/2
    mid = remainder((lo+hi)/2-atan2(B, A), 2*pi)
    # Split log(1+exp(-z)) into (-z)+ and a bounded even term.
    wrong = 0.
    if abs(mid) > pi/2:
        mid = remainder(mid+pi, 2*pi)
        wrong = k*2*cos(mid)*sin(half)/sqrt(8*pi)

    # Rotate onto the absolute margin direction p >= 0. The other Gaussian
    # coordinate lies between p*tan(lo') and p*tan(hi').
    def slope(theta):
        return copysign(inf, theta) if abs(theta) >= pi/2-1e-13 else tan(theta)/sqrt(2)

    low, high = slope(mid-half), slope(mid+half)

    def residual(p):
        return exp(-p*p/2)*log1p(exp(-k*p))*(erf(high*p)-erf(low*p))/sqrt(8*pi)

    end = min(10., 40./k)
    points = [6/abs(s) for s in (low, high) if 6/end < abs(s) < inf]
    value, err = quad(residual, 0, end, points=points, epsrel=1e-11, epsabs=1e-13)
    assert err < 1e-10
    return wrong+value


def loss(w):
    return sum(wedge_loss(lo, hi, A, B) for _, lo, hi, A, B in wedges(w))


def polar_check(w):
    """Independent direct forward in polar coordinates, Rayleigh radius quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def angular(t):
        x0, x1 = x*cos(t), sin(t)
        z = np.maximum(0, w.Wh @ np.maximum(0, w.Wi*x0) + w.Wi*x1)
        m = (w.Wo[1]-w.Wo[0]) @ z * (1 if x1 < x0 else -1)
        scale = min(5., 20/abs(m)) if m else 5.
        radius = (nodes+1)*scale
        even = weights @ (np.log1p(np.exp(-abs(m)*radius))*radius*np.exp(-radius**2/2))*scale
        return (even + max(-m, 0.)*sqrt(pi/2))/(2*pi)

    total = 0.
    for x, lo, hi, A, B in wedges(w):
        width = 16/max(1., hypot(A,B))
        points = [lo+width, hi-width] if width < (hi-lo)/2 else []
        total += quad(angular, lo, hi, epsabs=1e-12, epsrel=1e-11, points=points)[0]
    return total


def check_loss():
    errs = []
    for s in range(5):
        for n in (0, 2**24, 2**30):
            w = checkpoint(s, n, (2, 2))
            value = loss(w)
            mirror = W(-w.Wi, w.Wh, w.Wo[::-1])
            errs.append([abs(value-polar_check(w)), abs(value-loss(mirror))])
    worst = np.max(errs, axis=0)
    assert max(worst) < 1e-9, worst
    return f'15 archived models max abs CE error vs polar={worst[0]:.3g}, vs mirror={worst[1]:.3g}'


def classify(weights):
    side = np.empty(len(weights), dtype=int)
    outcomes = np.empty((len(weights), 5))
    for i, flat in enumerate(weights):
        mass = np.zeros((3, 2))
        signs = set()
        for p, sign, target in sectors(r.unpack(flat)):
            mass[sign+1, target] += p
            signs.add(sign)
        assert abs(mass.sum(0)-.5).max() < 1e-14
        # Determine support before any rounding of angular probabilities.
        side[i] = 2 if signs == {0} else (-1 in signs) - (1 in signs)
        strict = mass[0, 0] + mass[2, 1]
        outcomes[i] = [*mass.sum(1), strict+mass[1, 0], strict+mass[1, 1]]
    return side, outcomes


def evaluate(weights):
    side, outcomes = classify(weights)
    return side, np.c_[outcomes, [loss(r.unpack(w)) for w in weights]]


def interval(name, data):
    # Each row is one independent initialization or a within-seed difference.
    data = np.asarray(data, dtype=float)
    n = len(data)
    rng = np.random.default_rng(432)
    boot = np.concatenate([data[rng.integers(n, size=(500, n))].mean(1) for _ in range(20)])
    lo, hi = np.quantile(boot, [.025, .975])
    print(f'{name:34s} {data.mean(): .6f} [{lo: .6f}, {hi: .6f}] n={n}')


def numbers(row):
    return ' '.join(f'{v:.9g}' for v in row)


def show(name, meta, end, raw_weights=None):
    side, result = end
    print('\n'+name)
    print('seed data_seed arm edited_neuron first_closed stable_closed_through_16384 side strict0 tie strict1 acc mirror CE'
          + (' Wi[2] Wh[4] Wo[4]' if raw_weights is not None else ''))
    for i, ((s, ds, arm, j, f, h), c, row) in enumerate(zip(meta, side, result)):
        tail = '' if raw_weights is None else ' ' + ' '.join(f'{v:.17g}' for v in raw_weights[i])
        print(s, ds, r.ARMS[arm], j, f, h, c, numbers(row)+tail)


def indices(meta):
    original, target, sham = [np.flatnonzero(meta[:, 2] == arm) for arm in range(3)]
    assert np.array_equal(meta[target, 0], meta[sham, 0])
    assert np.array_equal(meta[target, 0], meta[target-1, 0])
    assert (meta[target-1, 2] == 0).all()
    return original, target, sham


def contrast(meta, end, full=True):
    side, metrics = end
    original, target, sham = indices(meta)
    print('arm n side0 both side1 all_tie mean_strict0 tie strict1 acc mirror CE')
    for tag, ix in [('all', original), ('eligible', target-1), ('target', target), ('sham', sham)]:
        print(tag, len(ix), *((side[ix] == c).sum() for c in (1, 0, -1, 2)), numbers(metrics[ix].mean(axis=0)))
    p = np.c_[side == 0, metrics[:, [1,5,3,4]]]
    for tag, ix in [('sham', sham), ('original', target-1)]:
        if not full and tag == 'original':
            break
        delta = p[target] - p[ix]
        for key, diffs in zip(('both', 'tie', 'CE', 'accuracy', 'mirror'), delta.T):
            interval(f'target - {tag} {key}', diffs)
    if full:
        print('paired both: only_target, only_sham, both, neither',
              *((2*(side[target] == 0)+(side[sham] == 0) == k).sum() for k in (2, 1, 3, 0)))


def forecast(meta, path, end, lib):
    s = end[0]
    original, target, sham = indices(meta)
    starts = path[original, 0]
    q = r.predict(r.score(starts))
    naive = r.predict(starts[:, :2])
    observed = s[original]
    match = q == observed
    print('\nHeld-out forecasts, unedited. Rows predicted, columns observed 0-only both 1-only all_tie')
    for v in (1, 0, -1):
        print(v, *((observed[q == v] == c).sum() for c in (1, 0, -1, 2)))
    interval('score 3-way match', match)
    interval('input sign 3-way match', naive == observed)
    interval('lift over input sign', match.astype(int) - (naive == observed))
    interval('always predict both', observed == 0)
    interval('lift over always both', match.astype(int) - (observed == 0))
    interval('one-sided recall incl. direction', match[observed != 0])
    interval('one-sided precision incl. side', match[q != 0])
    interval('readout sign 3-way match', r.predict(starts[:, 6:8]-starts[:, 8:]) == observed)
    interval('score one-sided detection', (q != 0) == (observed != 0))
    eligible = q != 0
    assert np.array_equal(original[eligible], target-1)
    closed = r.closed(path[original, r.STEPS.index(2048)])
    interval('predicted closure at 2048', closed[eligible] == q[eligible])
    # Check both readings of "by 2048" with the predicted sign, including transients.
    ever = []
    for i, direction in zip(target-1, q[eligible]):
        early = r.train(lib, path[i, :1], int(meta[i, 1]), 2048)[:, 0]
        np.testing.assert_array_equal(early[::64], path[i, :len(early[::64])])
        ever.append((r.closed(early) == direction).any())
    interval('predicted closure ever by 2048', ever)
    print('signed closure count through 2048, snapshot count, eligible', sum(ever),
          (closed[eligible] == q[eligible]).sum(), len(ever))
    interval('closure on predicted both at 2048', closed[~eligible] != 0)
    print('eligible n, first any closure by 2048, reopens or changes sign by warmup, stable entries by 2048')
    first, stable = meta[target-1, 4:].T
    print(len(first), ((first >= 0) & (first <= 2048)).sum(),
          ((first >= 0) & (first != stable)).sum(), ((stable >= 0) & (stable <= 2048)).sum())
    print('per-predicted-side paired effects, side n delta_both tie CE acc mirror')
    p = np.c_[s == 0, end[1][:, [1,5,3,4]]]
    for code in (1, -1):
        ix = q[eligible] == code
        print(code, ix.sum(), numbers((p[target[ix]]-p[sham[ix]]).mean(0)))
    return q, observed


def check_path_signs(w):
    products = w[..., 2:6].reshape(*w.shape[:-1], 2, 2)*abs(w[..., None, :2])
    relative = abs(products.sum(-1))/abs(products).sum(-1)
    assert relative.min() > 4*np.finfo(float).eps
    print(f'Min abs(Wh @ abs(a)) / (abs(Wh) @ abs(a)) at 2048, 16384 and 1048576 = {relative.min():.3g}')


def certificate(weights, end):
    q = r.closed(weights)
    d = weights[:, 8:] - weights[:, 6:8]
    certified = (q != 0) & (q[:, None]*d < 0).all(1)
    a = abs(weights[certified, :2])
    b = weights[certified, 2:6].reshape(-1, 2, 2)
    slope = -(b @ a[..., None])[:, :, 0]/a
    expected = .5 + np.arctan(slope.min(1))/(2*pi)
    np.testing.assert_array_equal(q[certified], end[0][certified])
    err = abs(expected-end[1][certified, 1]).max(initial=0)
    assert err < 1e-12
    print(f'certified one-sided {certified.sum()}/{(abs(end[0]) == 1).sum()}, tie formula max error {err:.3g}')


def dense(meta, path, q, observed, start, end):
    original, target, sham = indices(meta)
    print('\nDense replay, exact support. All columns after step are fractions.')
    print('step input_sign_forecast_match current_side_match closed_as_predicted_among_eligible'
          ' closed_among_predicted_both original_both eligible_both target_both sham_both original_tie eligible_tie target_tie sham_tie')
    for i, step in enumerate(r.STEPS):
        w = path[:, i]
        side, m = start if step == 0 else end if step == r.WARM else classify(w)
        closed = r.closed(w[original])
        pred = r.predict(w[original, :2])
        print(step, numbers([(pred == observed).mean(), (side[original] == observed).mean(),
                             (closed[q != 0] == q[q != 0]).mean(), (closed[q == 0] != 0).mean(),
                             *((side[ix] == 0).mean() for ix in (original, target-1, target, sham)),
                             *(m[ix, 1].mean() for ix in (original, target-1, target, sham))]))


def diagnostics(meta, path, start, end):
    original, target, sham = indices(meta)
    origin = path[target-1, 0]
    dist = np.linalg.norm(path[target, 0]-origin, axis=1)
    distance_error = abs(np.linalg.norm(path[sham, 0]-origin, axis=1)-dist)
    norms = np.linalg.norm(path[:, 0], axis=1)
    norm_error = abs(norms[[target, sham]]-norms[target-1])
    print('\nExploratory checks')
    print(f'mean edit norm {dist.mean():.6f}, max |target - sham norm| {distance_error.max():.3g},'
          f' max |parameter norm change| {norm_error.max():.3g}')
    ce0 = start[1][target, 5]-start[1][sham, 5]
    interval('initial target - sham CE', ce0)
    interval('initial target - sham accuracy', start[1][target, 3]-start[1][sham, 3])
    worse = ce0 >= 0
    interval('CE delta if target began worse', (end[1][target, 5]-end[1][sham, 5])[worse])
    interval('sham - original both', (end[0][sham] == 0).astype(int) - (end[0][target-1] == 0))
    print('Initial support strata: n pairs, ending two-sided target, sham')
    for label, ix in [('same strict winners', start[0][target] == start[0][sham]),
                      ('only sham initially two-sided', (start[0][target] != 0) & (start[0][sham] == 0))]:
        print(label, ix.sum(), (end[0][target[ix]] == 0).sum(), (end[0][sham[ix]] == 0).sum())
    print('arm both, of those with acc>=.99 and tie<=.01, median CE among both')
    for name, ix in zip(r.ARMS, (original, target, sham)):
        both = ix[end[0][ix] == 0]
        m = end[1][both]
        print(name, len(both), ((m[:, 3] >= .99) & (m[:, 1] <= .01)).sum(), f'{np.median(m[:,5]):.7g}')
    print('At 2048 among predicted one-sided, then eventual observed side. Columns n correct_side both wrong_side')
    q = r.predict(r.score(origin))
    z = path[target-1, r.STEPS.index(2048)]
    final = end[0][target-1]
    same = r.predict(z[:, :2]) == q
    closed = r.closed(z) == q
    for name, ix in [('closed', closed), ('signs agree, recurrent term positive', same & ~closed),
                     ('input signs fail', ~same)]:
        print(name, ix.sum(), (final[ix] == q[ix]).sum(), (final[ix] == 0).sum(), (final[ix] == -q[ix]).sum())


def persistence(name, meta, early, late):
    print('\nExploratory', name)
    for tag, ix in zip(r.ARMS, indices(meta)):
        changed = ix[early[0][ix] != late[0][ix]]
        print(tag, 'side changed', len(changed), '/', len(ix), 'seeds', meta[changed, 0].tolist(),
              'mean abs tie, CE, acc changes', numbers(abs(early[1][ix]-late[1][ix]).mean(0)[[1,5,3]]))
    contrast(meta, late, full=False)


def report(tmp, blocks, initial, digest, full_steps, lib):
    import resource
    import sys
    import time
    import scipy
    import torch

    t, wall = time.process_time(), time.perf_counter()
    data, costs = {}, []
    print(f"""tiny-basins 3f51cfd4401c6b97 | base 216e425e4713c26538668239e0f5a7ccf2530784
DistRNN(2,2) bias-free ReLU, two iid N(0,1) inputs, target 1 iff x1<x0.
ARC alg-zoo 4433f505a90e85a37d35d34f80f6cccf4a37cef4 recipe, CPU float64 replay.
torch float32 initialization, NumPy PCG64 draws in (update,coordinate,1024) order.
AdamW beta=(.9,.999), eps=1e-8, decay=.001. Zero-based rate .04/sqrt(2) * min(t/16384,1) * max(.01,.01^(2t/1048576)).
Python {sys.version.split()[0]} numpy {np.__version__} scipy {scipy.__version__} torch {torch.__version__}. g++ {r.FLAGS}.
Development s0..4 only. Held-out seeds 260000..260511. All starts incl. edited arms SHA256 {digest}.
Data seed = 1000000 + start. Paired across arms. Alternate replay uses 2000000 + start.
Each interval is the 2.5/97.5 percentiles of 10000 bootstrap means over seeds, PCG64(432), paired for deltas.
No exclusions. Timing below counts every replay, including reruns. RSS in KiB. CE in nats.
Side +1 = only class 0 can win strictly, -1 only class 1, 0 both, 2 all tied.
Accuracy sends ties to 0, mirror to 1. Exact sector signs via experiments/tiny_sectors, angular masses via atan.
CE uses projected Gaussian quadrature (p<=10, |margin|<=40 for even term) plus exact linear wrong-margin moment.
Signed score a-d/2, a=Wi and d=Wo[1]-Wo[0]. Ignore Wh. E[x1 sign(x1-x0)]=1/sqrt(pi).
By inversion symmetry E[ReLU(a*x1) sign(x1-x0)]=a/(2 sqrt(pi)). Thus small-logit CE
= log(2)+sum(a*d)/(4 sqrt(pi))+O(logit^2).
Normalized descent changes a by -sign(d), d by -2sign(a) in rate units. When signs agree the smaller of
|a| and |d|/2 crosses zero first in this approximation. Equal predicted signs q imply side q, else both.
When q*a>0 and Wh|a|<=0, recurrent gradients vanish on q*x0<0 and all data gradients vanish on q*x1<0.
Since z=ReLU(Wh|a| ReLU(q*x0)+|a| q*x1), if q*d<0 too, exact tie mass is 1/2 + atan(min_i(-(Wh|a|)_i/|a_i|)) / (2*pi).
Edit rotates (a_j,d_j/sqrt(2)) by a quarter turn either way at fixed readout mean.
Both distances squared equal 2*a_j^2+d_j^2. Initial predictions and CE can differ.
Choose j maximizing min(abs(other score),abs(rotated score)). Target reverses predicted sign, sham retains it.
Registered: >=.70 signed match, >=.05 over input signs. Closure by 2048 >=.65 of eligible.
At 16384 target minus sham: both >=.20, tie <=-.10, CE <=-.07.
block starts arms steps CPU_s wall_s peak_KiB""")
    for key in blocks:
        with np.load(tmp / f'{key}.npz') as z:
            assert str(z['digest']) == digest
            meta, path, steps = z['meta'], z['weights'], z['steps']
            assert np.array_equal(steps, full_steps[:len(steps)])
            np.testing.assert_array_equal(path[:, 0], [initial[s][0][arm] for s, _, arm, *_ in meta])
            costs.append(z['cost'])
            data[key] = meta, path
            print(key, (meta[:, 2] == 0).sum(), len(meta), steps[-1], numbers(costs[-1]))

    with np.load(tmp / 'torch.npz') as z:
        assert str(z['digest']) == digest
        torch_w = z['weights']
        costs.append(z['cost'])
        print('torch32', 8, len(torch_w), r.WARM, numbers(costs[-1]))

    def group(prefix, n):
        pairs = [d for key, d in data.items() if key.startswith(prefix)]
        return np.concatenate([m for m, _ in pairs]), np.concatenate([p[:, :n] for _, p in pairs])

    meta, path = group('base', len(r.STEPS))
    np.testing.assert_array_equal(meta[meta[:, 2] == 0, 0], list(r.SEEDS))
    np.testing.assert_array_equal(path[:, 0], np.concatenate([w for w, _ in initial.values()]))
    medium = np.concatenate([data[f'base{i:02}'][1] for i in (0, 1)])
    longmeta, longpath = group('long', len(full_steps))
    altmeta, altpath = data['batch']
    repmeta, reppath = data['repeat']
    first = np.isin(meta[:, 0], meta[meta[:, 2] == 1, 0][:8])
    np.testing.assert_array_equal(repmeta, meta[first])
    np.testing.assert_array_equal(reppath, path[first])
    np.testing.assert_array_equal(longmeta, meta[:len(longmeta)])
    np.testing.assert_array_equal(longpath[:, :len(r.LONG)], medium[:len(longmeta)])
    np.testing.assert_array_equal(altmeta[:, [0, 2, 3]], meta[:len(medium), [0, 2, 3]])
    np.testing.assert_array_equal(altpath[:, 0], medium[:, 0])
    print('Exact repeats passed: first eight eligible triplets, all 36 snapshots plus closure times.')
    print('All 32 long replays reproduce every stored snapshot to 65536, plus warmup closure times.')
    start, end = evaluate(path[:, 0]), evaluate(path[:, -1])
    later, last = evaluate(medium[:, -1]), evaluate(longpath[:, -1])
    alt = evaluate(altpath[:, -1])
    worst = max(abs(loss(r.unpack(w))-polar_check(r.unpack(w)))
                for a in (path, longpath) for w in a[:12, -1])
    assert worst < 1e-8, worst
    print(f'24 held-out endpoint polar cross-checks max abs CE error {worst:.3g}')
    q, observed = forecast(meta, path, end, lib)
    contrast(meta, end)
    check_path_signs(np.concatenate([path[:, r.STEPS.index(2048)], path[:, -1], longpath[:, -1]]))
    certificate(path[:, -1], end)
    diagnostics(meta, path, start, end)
    dense(meta, path, q, observed, start, end)
    for name, m, later_end in [('alternate batches at 16384', altmeta, alt),
                               ('through 65536', meta[:len(medium)], later),
                               ('full schedule 1048576', longmeta, last)]:
        persistence(name, m, (end[0][:len(m)], end[1][:len(m)]), later_end)
    certificate(longpath[:, -1], last)
    i, = np.flatnonzero((longmeta[:, 0] == 260018) & (longmeta[:, 2] == 0))
    escape(lib, longpath[i], full_steps)
    torch_end = evaluate(torch_w)
    persistence('torch.float32 autograd vs fused float64 at 16384', repmeta,
                (end[0][first], end[1][first]), torch_end)
    print('\nFull schedule checkpoints. Step, arm, count, changed side vs warmup, mean tie CE accuracy')
    for step, weights in zip(full_steps[len(r.STEPS):], longpath[:, len(r.STEPS):].swapaxes(0, 1)):
        c, metrics = evaluate(weights)
        for tag, ix in zip(r.ARMS, indices(longmeta)):
            print(step, tag, len(ix), (c[ix] != end[0][ix]).sum(), numbers(metrics[ix].mean(0)[[1,5,3]]))
    print('\nInitialization forecasts. Seed arm edit_norm b0 b1 predicted_side input_only_side'
          ' actual_initial_side strict0 tie strict1 acc mirror CE')
    for i, (s, _, arm, *_) in enumerate(meta):
        w = path[i, 0]
        print(s, r.ARMS[arm], numbers([np.linalg.norm(w-initial[s][0][0]), *r.score(w)]),
              int(r.predict(r.score(w))), int(r.predict(w[:2])), start[0][i], numbers(start[1][i]))
    print('Closure times count steps from initialization, either direction. -1 = absent. Stable means uninterrupted to 16384.')
    show('Primary endpoint 16384', meta, end, path[:, -1])
    show('Alternate batches 16384', altmeta, alt)
    show('Persistence 65536', meta[:len(medium)], later)
    show('Full schedule 1048576', longmeta, last, longpath[:, -1])
    print('torch.float32 verification. Closure times in this table belong to the paired float64 run.')
    show('Autograd 16384', repmeta, torch_end)
    cpu, elapsed, _ = np.sum(costs, axis=0)
    peak = max(max(c[-1] for c in costs), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Cost: training blocks CPU={cpu:.3f}s wall={elapsed:.3f}s.'
          f' Analysis CPU={time.process_time()-t:.3f}s wall={time.perf_counter()-wall:.3f}s.'
          f' Peak RSS={peak:.0f} KiB. Excludes startup/compilation and preflight.')


def escape(lib, snapshots, steps):
    """Post hoc trace of the only unedited switch between warmup and the final checkpoint."""
    from scipy.special import expit
    lo, hi = 65536, 131072
    p = r.train(lib, snapshots[0:1], 1260018, hi)[:, 0]
    np.testing.assert_array_equal(p[[lo, hi]], snapshots[[steps.index(lo), steps.index(hi)]])
    a, d = p[:, 1], p[:, 9]-p[:, 7]
    entries = np.flatnonzero((a[lo:-1] > 0) & (a[lo+1:] < 0))+lo+1
    flips = np.flatnonzero((d[lo:-1] < 0) & (d[lo+1:] > 0))+lo+1
    print('\nPost hoc, unedited seed 260018. Last crossings refer to the interval 65536..131072.')
    print('Wi[1] positive to negative steps', *entries)
    print('Wh[1,1] at those entries', numbers(p[entries, 5]))
    print('d[1] negative to positive steps', *flips)
    if not len(entries) or not len(flips):
        print('Late switch not reproduced on this build.')
        return
    step = int(entries[-1])
    print('step Wi[1] Wh[1,1] d[1] strict0 tie strict1 acc mirror CE')
    for t in sorted({lo, step-1, step, step+1, flips[0], flips[-1], 103000, hi}):
        print(t, numbers([a[t], p[t, 5], d[t], *evaluate(p[t:t+1])[1][0]]))
    # Gradient at the input sign switch. Q = x0<0 and x1<0 was fully silent.
    print('step before update, direct and recurrent dL/dWi[1], total, Q contribution, Q firing count, delta Wi[1]')
    for t, batch in r.batches(1260018, step+1):
        for k in range(max(t, step-1), t+len(batch)):
            x, y = batch[k-t]
            w, R, O = r.unpack(p[k])
            z = np.maximum(0, x[:, None]*w) @ R.T + y[:, None]*w
            read = O[1]-O[0]
            margin = np.maximum(0, z) @ read
            g = np.where(y < x, -expit(-margin), expit(margin))
            upstream = (z > 0)*read*g[:, None]
            direct = upstream[:, 1]*y
            recurrent = (x*w[1] > 0)*x*(upstream @ R[:, 1])
            total = direct+recurrent
            quadrant = (x < 0) & (y < 0)
            check = np.empty(10)
            lib.gradient(p[k], batch[k-t], check)
            assert abs(total.mean()-check[1]) < 1e-12
            print(k, numbers([direct.mean(), recurrent.mean(), total.mean(), total[quadrant].sum()/len(x),
                              (quadrant & (z[:, 1] > 0)).sum(), a[k+1]-a[k]]))
    assert p[step, 0] > 0 and p[step, 3] < 0 and p[step, 5] > 0
    limit = -d[step]*(p[step, 5]-1)*(sqrt(2)-1)/(4*sqrt(2*pi))
    print('On Q let X=-x0,Y=-x1. At the last entry, h2[0]=0 and h2[1]=-Wi[1]*(Y+Wh[1,1]*X).')
    print('Integrating (.5-1[Y>X])*(-d[1])*(Y+Wh[1,1]*X) on Q gives the population left limit')
    print('(-d[1])*(Wh[1,1]-1)*(sqrt(2)-1)/(4*sqrt(2*pi)) =', f'{limit:.9g}')
    print('This is one gradient contribution. Earlier crossings reverted, including cases with Wh[1,1]>1.')
