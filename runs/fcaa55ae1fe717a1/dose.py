"""Exploratory test of where (not just whether) a transition occurs."""
import numpy as np

import gauge as g
from run import DOSE

EXTRA = np.array([-3, -2, -1, 1, 2, 3])
GRID = np.arange(-4, 5)/4


def replay(lib, seed, design_row):
    j, count, arms = design_row
    w = arms['U'][0]
    specs = [(w*g.scale(j, 2.**(k/4)), g.ONE, g.ONE) for k in EXTRA]
    path, dense = g.trajectories(lib, seed+1700000, specs, g.STEPS)
    meta = [[seed, j, k, a, d] for k, (a, d) in zip(EXTRA, g.crossing_times(dense, j))]
    return np.array(meta), path, np.empty((0, 22))


def locate(name, order, thresholds, stats):
    """Entries −1/1 are low/high outcomes oriented by the hypothesized switch."""
    inside = slice(1, -1)
    valid = (order != 0).all(1)
    monotone = valid & (np.diff(order, axis=1) >= 0).all(1)
    crossing = monotone & (order[:, 0] != order[:, -1])
    print(name, 'complete / all same / one monotone switch / complete other / unclassifiable at least once',
          valid.sum(), (monotone & ~crossing).sum(), crossing.sum(), (valid & ~monotone).sum(), (~valid).sum())
    hits = []
    for name_rule, th in thresholds.items():
        pred = np.sign(GRID[None, :]-th[:, None])
        if name_rule.startswith('unit'):
            pred[:, 4] = 1 if name_rule == 'unit-high' else -1
        hits.append(((pred == order) & (order != 0))[:, inside].mean(1))
    choices = np.arange(-.875, 1., .25)
    fixed = np.array([(np.sign(GRID[None, inside]-h) == order[:, inside]).mean(1)
                      for h in choices])
    best = fixed.mean(1).argmax()
    print(name, 'optimistic fixed threshold selected and scored on same starts log2(c)', choices[best],
          'mean hit', fixed[best].mean())
    hits = np.stack(hits, 1)
    labels = list(thresholds)
    stats([f'{name} hit {k}' for k in labels]+[f'{name} hit q−{k}' for k in labels[1:]],
          np.c_[hits, hits[:, [0]]-hits[:, 1:]])
    if not crossing.any():
        return
    # With one monotone change the switch is localized to one quarter-octave bin.
    last = (order[crossing] < 0).sum(1)
    lo, hi = GRID[last-1], GRID[last]
    print('Conditional on one monotone switch. Count and fraction locating the switch interval and mean abs log2 distance outside')
    for label, th in thresholds.items():
        v = th[crossing]
        match = (lo < v) & (v < hi)
        if label == 'unit-low':
            match |= lo == v
        if label == 'unit-high':
            match |= v == hi
        print(name, label, len(v), match.sum(), match.mean(), np.maximum(0, np.maximum(lo-v, v-hi)).mean())


def analyze(tmp, t, digest, costs):
    from report import stats, fmt, exact
    files = []
    for key in DOSE:
        with np.load(tmp/f'{key}.npz') as z:
            assert str(z['digest']) == digest
            files.append((z['meta'], z['path']))
            costs[key] = z['cost']
    meta, path = map(np.concatenate, zip(*files))
    a, b = t.pairs()
    u = t.idx('U', t.seed[a])
    j = t.j[a]
    row = np.arange(len(a))
    w = t.start[u]
    np.testing.assert_array_equal(meta[:, 0], np.repeat(t.seed[a], 6))
    np.testing.assert_array_equal(meta[:, 1], np.repeat(j, 6))
    np.testing.assert_array_equal(meta[:, 2], np.tile(EXTRA, len(a)))
    side, result = exact(path[:, -1])
    initial = path[:, 0].reshape(len(a), 6, 10)
    rng = np.random.default_rng(831)
    xy = rng.standard_normal((128, 2))
    maxerr = 0.
    for i in row:
        def trace(z):
            wi, wh, wo = g.unpack(z)
            first = wi*xy[:, :1]
            second = np.maximum(0, first)@wh.T + wi*xy[:, 1:]
            return np.stack((first, second)) > 0, np.maximum(0, second)@wo.T
        gate, logit = trace(w[i])
        for k, v in zip(EXTRA, initial[i]):
            np.testing.assert_array_equal(v, w[i]*g.scale(j[i], 2.**(k/4)))
            mask, out = trace(v)
            np.testing.assert_array_equal(mask, gate)
            maxerr = max(maxerr, abs(logit-out).max())
    assert maxerr < 1e-12
    reverse = np.sign(w[row, j]) == np.sign(g.score(w)[row, 1-j])
    low, high = np.where(reverse, a, b), np.where(reverse, b, a)
    def grid(base, mid):
        values = np.empty((len(a), len(GRID)), int)
        values[:, EXTRA+4] = mid.reshape(-1, 6)
        values[:, [0, 4, 8]] = base[np.stack((low, u, high), 1)]
        return values
    ta, td = grid(t.ta, meta[:, 3]), grid(t.td, meta[:, 4])
    ss = grid(t.side, side)
    race = np.sign(np.where(ta < 0, 2049, ta)-np.where(td < 0, 2049, td))
    s = np.sign(g.score(w)[row, 1-j])[:, None]
    signed = np.where(ss == 0, 1, np.where(ss == s, -1, 0))*np.where(reverse[:, None], -1, 1)
    q = .5*np.log2(g.read(w)[row, j]/(2*w[row, j]))
    bal = np.log2([g.center(v, k) for v, k in zip(w, j)])
    thresholds = {'q': q, 'unit-low': np.zeros_like(q), 'unit-high': np.zeros_like(q),
                  'Euclidean': q+.25, 'balance': bal}
    print('\nExploratory intermediate doses. Added log2(c) = −.75,−.5,−.25,.25,.5,.75. U and extremes reused.')
    print('Feasible starts', len(a), 'extra arms', len(path), 'gate masks identical on 128 points per arm. Max logit error', maxerr)
    print('All extra outcomes checked with integer rays. Mean tie, CE, accuracy', fmt(result.mean(0)[[1, 5, 3]]))
    print('Low predicts a crosses first, q_j=−sign(a_j). High predicts d crosses first, q_j=sign(a_j).')
    print('All rules use same q_other and predict equal signs one-sided, opposite signs bilateral.')
    print('Switch threshold log2(c) q=.5 log2(d/(2a)), unit=0, Euclidean=q+.25, balance=log2(c0).')
    print('Hit means averaged over 7 interior doses and then over seeds. Unknowns miss. Unit ties scored both ways.')
    print('Monotonicity uses all 9 doses. Unknown = no unique first crossing or observed side outside the two predicted.')
    locate('first', race, thresholds, stats)
    locate('signed', signed, thresholds, stats)
    interior = ss[:, 1:-1]
    both = (interior == 0).mean(1)
    hit = (np.sign(GRID[None, 1:-1]-q[:, None]) == signed[:, 1:-1]).mean(1)
    stats(['signed always both', 'signed q minus always both',
           'copy actual unedited support (oracle)'],
          np.c_[both, hit-both, (interior == ss[:, 4:5]).mean(1)])
    print('log2 c, a/d/none-or-simultaneous first counts, only0/both/only1, q first hit, q signed hit')
    for i, k in enumerate(GRID):
        print(k, *((race[:, i] == v).sum() for v in [-1, 1, 0]), *((ss[:, i] == v).sum() for v in [1, 0, -1]),
              fmt([(np.sign(k-q) == obs[:, i]).mean() for obs in (race, signed)]))
    return np.c_[t.seed[a], j, q, bal, ta, td, ss]


def raw(values):
    print('\nRaw dose sweep. seed j log2 c_q log2 c0 first_a[9] first_d[9] side[9], ascending c.')
    for seed, j, q, c0, *observed in values:
        print(int(seed), int(j), f'{q:.12g}', f'{c0:.12g}', *map(int, observed))
