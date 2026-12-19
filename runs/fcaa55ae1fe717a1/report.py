"""Report registered estimates, conditioning, independent checks and raw observations."""
import resource
import sys
import time
from math import pi

import numpy as np
import scipy

import gauge as g
import sectors
import dose
import extra
from run import BASE, LONG, PRECISION, PROJECT


def fmt(values, precision=8):
    return ' '.join(f'{v:.{precision}g}' for v in values)


def stats(labels, x, seeds=None):
    """Ratio of sums by independent seed. Nested arms and event rows stay together."""
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    assert len(labels) == x.shape[1] and np.isfinite(x).all()
    if not len(x):
        print('No observations:', *labels)
        return
    if seeds is None:
        seeds = np.arange(len(x))
    ids, inv, counts = np.unique(seeds, return_inverse=True, return_counts=True)
    total = np.zeros((len(ids), x.shape[1]))
    np.add.at(total, inv, x)
    avg = x.mean(0)
    rng = np.random.default_rng(831)
    boot = []
    for _ in range(40):
        draw = rng.integers(len(ids), size=(250, len(ids)))
        boot.append(total[draw].sum(1)/counts[draw].sum(1)[:, None])
    lo, hi = np.quantile(np.vstack(boot), [.025, .975], axis=0)
    for label, a, l, u in zip(labels, avg, lo, hi):
        print(f'{label:43} {a: .6f} [{l: .6f}, {u: .6f}] n={len(x)} seeds={len(ids)}')
    return avg, lo, hi


def metric(side, results):
    return np.c_[side == 0, results[:, [1, 5, 3, 4]]]


def count(s):
    return ' '.join(str(np.sum(s == c)) for c in [1, 0, -1, 2])


def exact(weights):
    side, result = sectors.evaluate(weights)
    np.testing.assert_array_equal(side, [sectors.support(w) for w in weights])
    return side, result


def certificates(weights, side, result):
    q = g.closed(weights)
    np.testing.assert_array_equal(q, [sectors.closure(w) for w in weights])
    done = (q != 0) & (q[:, None]*g.read(weights) < 0).all(1)
    a = abs(weights[done, :2])
    r = weights[done, 2:6].reshape(-1, 2, 2)
    slope = -(r@a[..., None])[:, :, 0]/a
    expected = .5+np.arctan(slope.min(1))/(2*pi)
    np.testing.assert_array_equal(side[done], q[done])
    err = np.max(abs(expected-result[done, 1]), initial=0)
    assert err < 1e-12
    both = result[side == 0]
    print('one-sided certificate', done.sum(), '/', (abs(side) == 1).sum(),
          f'max tie formula error {err:.3g}. Both with >=.99 accuracy and <=.01 tie',
          ((both[:, 3] >= .99) & (both[:, 1] <= .01)).sum(), '/', len(both))
    ties = np.array([sectors.off_mass(w) for w in weights])
    valid = np.isfinite(ties)
    diff = np.max(abs(ties[valid]-result[valid, 1]), initial=0)
    assert diff < 1e-12
    print('All nonempty active sets have nonzero slope', valid.sum(), '/', len(weights),
          f'max |tie−both gates off| {diff:.3g}')


class Trial:
    def __init__(self, tmp, keys, digest, costs, names=g.NAMES):
        arrays = []
        for key in keys:
            with np.load(tmp/f'{key}.npz') as z:
                assert str(z['digest']) == digest
                arrays.append((z['meta'], z['path'], z['events']))
                costs[key] = z['cost']
        self.meta, self.path, self.events = map(np.concatenate, zip(*arrays))
        self.seed, _, self.j, self.nfeas, arm, self.ta, self.td = self.meta.T
        self.names = np.asarray(names)[arm]
        self.start, self.end = self.path[:, 0], self.path[:, -1]
        self.side, self.result = exact(self.end)
        self.y = metric(self.side, self.result)

    def idx(self, name, subset=None):
        ii = np.flatnonzero(self.names == name)
        if subset is not None:
            ii = ii[np.isin(self.seed[ii], subset)]
            np.testing.assert_array_equal(self.seed[ii], subset)
        return ii

    def pairs(self, group=''):
        a, b = self.idx(group+'B'), self.idx(group+'S')
        np.testing.assert_array_equal(self.seed[a], self.seed[b])
        return a, b

    def rows(self, names):
        print('arm n only0 both only1 all_tie mean_both tie CE acc mirror')
        for name in names:
            ii = self.idx(name)
            print(name, len(ii), count(self.side[ii]), fmt(self.y[ii].mean(0)))

    def comparison(self, label, a, b, full=False):
        np.testing.assert_array_equal(self.seed[a], self.seed[b])
        delta = self.y[a]-self.y[b]
        fields = ['both', 'tie', 'CE', 'acc', 'mirror'][:5 if full else 1]
        stats([label+' '+key for key in fields], delta[:, :len(fields)])
        return delta[:, 0]


def sanity(t, designs, lib):
    u = t.idx('U')
    np.testing.assert_array_equal(t.seed[u], list(g.SEEDS))
    np.testing.assert_array_equal(t.start, [designs[s][2][name][0] for s, name in zip(t.seed, t.names)])
    for kind in ['B', 'S']:
        for a, b in [(kind, 'E'+kind), ('U', 'L'+kind)]:
            y = t.idx(b)
            x = t.idx('D'+a if a != 'U' else a, t.seed[y])
            np.testing.assert_array_equal(t.path[x, :5], t.path[y, :5])
    # Check both untransformed logits, gradients and all preactivations on common inputs.
    rng = np.random.default_rng(831)
    xy = rng.standard_normal((2, 1024))
    xy[:, :5] = [[0, 1, -1, 0, 0], [0, 0, 0, 1, -1]]
    def forward(w):
        a, r, o = g.unpack(w)
        first = xy[0, :, None]*a
        second = np.maximum(first, 0)@r.T + xy[1, :, None]*a
        return np.stack((first, second)), np.maximum(0, second)@o.T
    maxerr = np.zeros(6)
    same = u[t.seed-g.SEEDS.start]
    norms = np.linalg.norm(t.start, axis=1)
    length = np.linalg.norm(t.start-t.start[same], axis=1)
    gradients = np.zeros(len(t.start))
    for ix in np.r_[u, t.idx('B'), t.idx('S'), t.idx('plus'), t.idx('minus'), t.idx('NB'), t.idx('NS')]:
        j, w, orig = t.j[ix], t.start[ix], t.start[same[ix]]
        g0, l0 = forward(orig)
        gates, logits = forward(w)
        div = np.ones(2)
        div[j] = w[j]/orig[j]
        np.testing.assert_array_equal(gates > 0, g0 > 0)
        ge = abs(gates-g0*div).max()
        le = abs(logits-l0).max()
        grad = g.gradient(lib, w, xy)
        gradients[ix] = np.linalg.norm(grad)
        de = np.max(abs(grad*g.scale(j, div[j])-g.gradient(lib, orig, xy)))
        if t.names[ix].startswith('N'):
            maxerr[3:6] = np.maximum(maxerr[3:6], [ge, le, de])
        else:
            maxerr[:3] = np.maximum(maxerr[:3], [ge, le, de])
    print('Gate masks identical on 1024 inputs incl axes for each gauge. Max |preactivation-Dz|, |logits| error, |H grad−grad0|')
    print('dyadic', fmt(maxerr[:3]), 'norm pair vs original', fmt(maxerr[3:6]))
    assert maxerr[1] == maxerr[0] == 0 and maxerr.max() < 1e-12
    n, m = t.pairs('N')
    mid = np.stack([t.start[i]*g.scale(t.j[i], g.center(t.start[i], t.j[i]))
                    for i in t.idx('U', t.seed[n])])
    diff = np.linalg.norm(t.start[n]-mid, axis=1) - np.linalg.norm(t.start[m]-mid, axis=1)
    print('Norm-centered pairs max parameter norm error, edit-distance error vs center',
          fmt([abs(norms[n]-norms[m]).max(), abs(diff).max()]))
    assert max(abs(norms[n]-norms[m]).max(), abs(diff).max()) < 1e-14
    actual = np.r_[u, t.idx('B'), t.idx('S'), n, m, t.idx('plus'), t.idx('minus')]
    init_side, init_res = exact(t.start[actual])
    checked = np.c_[init_side, init_res]
    initial = checked[t.seed-g.SEEDS.start].copy()
    initial[actual] = checked
    delta = initial-initial[same]
    print('Max initial absolute errors signed class, strict0 tie strict1 acc mirror CE vs unedited')
    for keys in [('B', 'S', 'plus', 'minus'), ('NB', 'NS')]:
        d = abs(delta[np.isin(t.names, keys)]).max(0)
        print(*keys, fmt(d))
        assert d.max() < 1e-12
    for a, b in [t.pairs(), (n, m)]:
        np.testing.assert_array_equal(initial[a], initial[b])
    return initial, norms, length, gradients


def forecast(t, initial):
    print('\nSigned forecasts. Hit means exact strict winner set including direction.')
    for name, ix in [('original', t.idx('U')), ('paired B,S', np.r_[t.pairs()[0], t.pairs()[1]])]:
        w, actual = t.start[ix], t.side[ix]
        a, d = w[:, :2], g.read(w)
        u = a*a + w[:, [3, 4]]**2
        v = w[:, [4, 3]]**2 + w[:, 6:8]**2 + w[:, 8:]**2
        candidates = {
            'q': g.predict(g.score(w)), 'input': g.predict(a), 'readout': g.predict(-d),
            'always both': np.zeros(len(ix)), 'initial sector': initial[ix, 0],
            'a−d/sqrt(2)': g.predict(a-d/np.sqrt(2)),
            'larger group norm': g.predict(np.where(u >= v, a, -d))}
        hits = np.stack([p == actual for p in candidates.values()], axis=1).astype(int)
        print(name, 'rows q predicted +1 0 -1, columns actual only0 both only1 all_tie')
        for j in (1, 0, -1):
            print(j, count(actual[candidates['q'] == j]))
        stats(list(candidates)+['q−input', 'q−always both', 'q−group norm'],
              np.c_[hits, hits[:, [0]]-hits[:, [1, 3, 6]]], t.seed[ix])


def contrasts(t, norms, length, gradients):
    print('\nWarmup 16384')
    t.rows(g.NAMES)
    a, b = t.pairs()
    u = t.idx('U', t.seed[a])
    side = g.predict(g.score(t.start[b]))
    assert (side != 0).all()
    y = t.comparison('B−S', a, b, True)
    t.comparison('B−U', a, u, True)
    t.comparison('S−U', b, u)
    print('Paired B vs S counts rows/columns only0 both only1 all_tie')
    for k in [1, 0, -1, 2]:
        print(k, count(t.side[b][t.side[a] == k]))
    ix = np.r_[a, b]
    one = abs(t.side[ix]) == 1
    correct = t.side[ix][one] == np.tile(side, 2)[one]
    print('Raw B,S only')
    certificates(t.end[ix], t.side[ix], t.result[ix])
    print('One-sided sign correct', correct.sum(), '/', len(correct))
    stats(['signed one-sided direction'], correct, t.seed[ix][one])
    observed = t.side[u]
    stats(['B−S strict support changed', 'B−U support changed', 'S−U support changed'],
          np.c_[t.side[a] != t.side[b], t.side[a] != observed, t.side[b] != observed])
    print('Scale and norm checks. High means c_B=2 and low means c_B=.5.')
    w = t.start[u]
    r = np.arange(len(u))
    up = abs(t.start[a, :2][r, t.j[a]]) > abs(w[r, t.j[u]])
    equal = g.predict(g.score(w)) != 0
    flip = np.where(equal, a, b)
    sham = np.where(equal, b, a)
    orig_sign = np.sign(g.score(w)[r, t.j[u]])
    np.testing.assert_array_equal(np.sign(g.score(t.start[flip])[r, t.j[u]]), -orig_sign)
    np.testing.assert_array_equal(np.sign(g.score(t.start[sham])[r, t.j[u]]), orig_sign)
    print('Unoriented flip−sham pools opposite predicted directions')
    t.comparison('unoriented flip−sham', flip, sham)
    stats(['high−low regardless of q', 'larger−smaller parameter norm', 'larger−smaller gradient norm'],
          np.stack([np.where(mask, y, -y) for mask in (up, norms[a] > norms[b], gradients[a] > gradients[b])], 1))
    for label, mask in [('B high', up), ('B low', ~up), ('q initially same, B flips', equal),
                        ('q initially split, S flips', ~equal), ('other +', side > 0), ('other −', side < 0),
                        ('j0', t.j[a] == 0), ('j1', t.j[a] == 1),
                        ('both feasible', t.nfeas[a] == 2), ('one feasible', t.nfeas[a] == 1)]:
        stats([label+' both Δ'], y[mask])
    for label, vals in [('parameter norm', norms), ('edit distance', length), ('grad norm', gradients)]:
        larger = vals[a] > vals[b]
        stats([label+' B', label+' S', label+' B−S'], np.c_[vals[a], vals[b], vals[a]-vals[b]])
        for suffix, mask in [('B larger', larger), ('B smaller/equal', ~larger)]:
            stats([label+' '+suffix+' both Δ'], y[mask])
        for i, mask in enumerate([up, ~up]):
            for j, positive in enumerate([larger, ~larger]):
                ii = mask & positive
                print(label, ['high', 'low'][i], ['larger', 'smaller/equal'][j],
                      ii.sum(), 'B-only S-only', (y[ii] == 1).sum(), (y[ii] == -1).sum())
    n, m = t.pairs('N')
    t.comparison('norm-matched NB−NS', n, m, True)
    ti = np.isin(t.seed[a], t.seed[n])
    stats(['raw B−S for norm subset', 'raw minus norm-pair gain'], np.c_[y[ti], y[ti]-(t.y[n, 0]-t.y[m, 0])])
    plus, minus = t.idx('plus'), t.idx('minus')
    null = t.side[plus] != t.side[minus]
    t.comparison('no flip plus−minus', plus, minus, True)
    stats(['no flip any strict set change'], null)
    outside = t.start[plus, 0]*g.read(t.start[plus])[:, 0] > 0
    for label, mask in [('outside ratio', outside), ('opposite signs', ~outside)]:
        stats([label+' no flip any change'], null[mask])
    for mask, title in [(equal, 'original q same'), (~equal, 'original q split')]:
        stats([title+' B−U', title+' S−U'], (t.y[np.c_[a, b], 0]-t.y[u, 0, None])[mask])
    return y


def mechanism(t, y):
    print('\nMechanism. All rate arms start at the same unedited weights and optimizer state.')
    gains = {}
    for layer in 'DREL':
        x, z = t.pairs(layer)
        gains[layer] = t.comparison(layer+'B−'+layer+'S', x, z, True)
    stats(['D−R gain', 'E−L gain', 'full minus D', 'full minus E', 'full minus D minus R'],
          np.c_[gains['D']-gains['R'], gains['E']-gains['L'],
                y-gains['D'], y-gains['E'], y-gains['D']-gains['R']])
    a, b = t.pairs()
    ix = np.r_[a, b]
    for layer in 'DREL':
        x, z = t.pairs(layer)
        alt = t.side[np.r_[x, z]]
        original = t.side[t.idx('U', t.seed[a])]
        stats([layer+' matches raw dose', layer+' matches unedited'],
              np.c_[alt == t.side[ix], alt == np.tile(original, 2)], t.seed[ix])
    target = g.predict(g.score(t.start[b]))
    at = t.path[:, g.STEPS.index(2048)]
    np.testing.assert_array_equal(g.closed(at), [sectors.closure(w) for w in at])
    print('2048 closure agrees with integer signs on', len(at), 'arms')
    match_a, match_b = g.closed(at[a]) == target, g.closed(at[b]) == target
    stats(['closed as predicted S', 'closed with same sign B', 'closure S−B at 2048'],
          np.c_[match_b, match_a, match_b.astype(int)-match_a])
    print('Closure 2048 B,S counts', match_a.sum(), match_b.sum(), '/', len(a))
    w = t.start[ix]
    j = t.j[ix]
    r = np.arange(len(ix))
    size_a, size_d = abs(w[r, j]), abs(g.read(w)[r, j])/2
    pred_a = size_a < size_d
    ta, td = [np.where(v < 0, 2049, v) for v in (t.ta[ix], t.td[ix])]
    correct = np.where(pred_a, ta < td, td < ta)
    observed = np.sign(at[ix, :2][r, j])
    q = np.sign(g.score(w)[r, j])
    print('First crossing forecast, rows predicted a,d and columns observed a,d,simultaneous,none')
    for label, mask in [('a', pred_a), ('d', ~pred_a)]:
        print(label, *((mask & cond).sum() for cond in [ta < td, td < ta, (ta == td) & (ta < 2049),
                                                        (ta == td) & (ta == 2049)]))
    print('First crossing correct', correct.sum(), '/', len(ix))
    stats(['first race correct', 'a sign at 2048 equals q_j', 'first crossing by 1024'],
          np.c_[correct, observed == q, np.minimum(ta, td) <= 1024], t.seed[ix])
    # Pure weak-logit forecast uses the cumulative rate as the distance traversed.
    steps = np.arange(2048)
    distance = np.cumsum(.04/np.sqrt(2)*steps/16384*.01**(2*steps/2**20))
    expected = np.searchsorted(distance, np.minimum(size_a, size_d))+1
    dt = (np.minimum(ta, td)-expected)[correct]
    print('Correct races. Observed minus forecast timing [updates] p10 p50 p90', fmt(np.quantile(dt, [.1, .5, .9])))
    print('Race confidence min absolute b_j across doses, n, correct first crossings, Δboth')
    conf = np.minimum(*np.split(abs(g.score(w)[r, j]), 2))
    for subset in np.array_split(np.argsort(conf), 4):
        print(fmt([conf[subset].min(), conf[subset].max(), len(subset),
                   np.mean(correct.reshape(2, -1)[:, subset]), y[subset].mean()]))
    print('Snapshot step arm final-support-match both input-sign-match-q_j signed-closure')
    for i, step in enumerate(g.STEPS):
        for tag, indices in [('B', a), ('S', b)]:
            z = t.path[indices, i]
            support = np.array([sectors.support(w) for w in z])
            own = np.arange(len(indices)), t.j[indices]
            own_correct = np.sign(z[:, :2][own]) == np.sign(g.score(t.start[indices])[own])
            print(step, tag, fmt([(support == t.side[indices]).mean(), (support == 0).mean(),
                                  own_correct.mean(), (g.closed(z) == target).mean()]))
    for tag, indices in [('B', a), ('S', b)]:
        print('2048', tag, 'by closure, count, ending only0 both only1 all_tie, ending predicted side')
        for label, mask in [('signed', g.closed(at[indices]) == target),
                            ('other or open', g.closed(at[indices]) != target)]:
            print(label, mask.sum(), count(t.side[indices][mask]), (t.side[indices][mask] == target[mask]).sum())


def quadrant(t):
    print('\nPreviously silent quadrant escape. One first event per raw B or S, through step 2048.')
    e = t.events
    print('Events', len(e), 'distinct starts', len(np.unique(e[:, 0])), 'out of', len(t.idx('B'))*2, 'arms')
    if not len(e):
        return
    seed, arm, j, step, p, closed, a0, d0, r, m, v, limit, size, gq, gc, gt, a1, q1, c1, a, q, c = e.T
    obs = np.sign(limit)
    hit = obs == np.sign(gq)
    sign0 = np.sign(d0)
    print('Hit count', hit.sum(), '/', len(hit), 'limit negative', (obs < 0).sum(),
          'zero', (obs == 0).sum(), 'changed vs zero recurrent', (obs != sign0).sum())
    print('Median abs(p*a_j) at crossing, max, p10 p50 p90 event time, mean |Q| and signed correlation')
    print(fmt([np.median(abs(a0)), abs(a0).max(), *np.quantile(step, [.1, .5, .9]), size.mean(),
               np.corrcoef(limit, gq)[0, 1]]))
    stats(['Q sign match', 'sign without recurrence', 'Q sign hit minus no-recurrence',
           'Q sign matches whole gradient', 'mean abs Q gradient error', 'Q: predicted direction * actual grad',
           'nonQ sham: predicted dir * actual grad', 'signed Qoff-intact step1', 'signed Qoff-intact step256',
           'signed otheroff-intact step256', 'signed Qoff-otheroff step256'],
          np.c_[hit, sign0 == np.sign(gq), hit.astype(int)-(sign0 == np.sign(gq)),
                obs == np.sign(gt), abs(gq-limit), obs*gq, obs*gc,
                obs*(q1-a1), obs*(q-a), obs*(c-a), obs*(q-c)], seed)
    stats(['retained at 256 intact', 'retained Qoff', 'retained otheroff',
           'retained intact minus Qoff', 'retained otheroff minus Qoff'],
          np.c_[a < 0, q < 0, c < 0, (a < 0).astype(int)-(q < 0), (c < 0).astype(int)-(q < 0)], seed)
    print('Exploratory sign-specific retention effects and constant-gradient control')
    stats(['always positive Q sign', 'limit minus always positive', 'signed retention intact−Qoff',
           'signed retention otheroff−Qoff'],
          np.c_[gq > 0, hit.astype(int)-(gq > 0), obs*((a < 0).astype(int)-(q < 0)),
                obs*((c < 0).astype(int)-(q < 0))], seed)
    print('Events by state: n / sign hits / intact,Qoff,otheroff still across at 256 / mean signed Qoff−intact, Qoff−otheroff')
    for label, mask in [('B', arm == 1), ('S', arm == 2), ('preceding closure', closed == p), ('open', closed != p),
                        ('positive limit', obs > 0), ('negative limit', obs < 0), ('Rjj>1', r > 1)]:
        if mask.any():
            print(label, mask.sum(), hit[mask].sum(), *((x[mask] < 0).sum() for x in (a, q, c)),
                  fmt([(obs*(q-a))[mask].mean(), (obs*(q-c))[mask].mean()]))
    where = {(s, a): ix for ix, (s, _, _, _, a, *_) in enumerate(t.meta)}
    pos = np.array([where[key] for key in zip(seed, arm)])
    final = p*t.end[pos, :2][np.arange(len(e)), j.astype(int)]
    print('Retained at warmup', (final < 0).sum(), '/', len(final),
          'events with final bilateral', (t.side[pos] == 0).sum())
    print('Raw support by escape status at 256 intact, n, only0 both only1 all_tie')
    for label, mask in [('retained', a < 0), ('lost', a >= 0)]:
        print(label, mask.sum(), count(t.side[pos][mask]))


def compare_prefix(base, other, label):
    a, b = other.pairs()
    positions = np.stack([base.idx(arm, other.seed[a]) for arm in ('B', 'S')], 1).ravel()
    assert len(other.seed) == len(positions)
    np.testing.assert_array_equal(other.meta[:, [0, 2, 3, 4]], base.meta[positions][:, [0, 2, 3, 4]])
    np.testing.assert_array_equal(other.start, base.start[positions])
    if label == 'full':
        np.testing.assert_array_equal(other.path[:, :len(g.STEPS)], base.path[positions])
        np.testing.assert_array_equal(other.meta, base.meta[positions])
    print('\nExploratory', label)
    other.rows(['B', 'S'])
    other.comparison(label+' B−S', a, b, True)
    certificates(other.end, other.side, other.result)
    for arm, group in [('B', a), ('S', b)]:
        changed = group[other.side[group] != base.side[positions[group]]]
        print('Changed strict set vs primary', arm, len(changed), '/', len(group), 'seeds', *other.seed[changed])
    if label == 'full':
        print('step arm n bilateral changes_vs_warmup tie CE accuracy')
        for i, step in enumerate(g.FULL[len(g.STEPS):], len(g.STEPS)):
            side, result = exact(other.path[:, i])
            for arm, group in [('B', a), ('S', b)]:
                print(step, arm, len(group), (side[group] == 0).sum(), (side[group] != base.side[positions[group]]).sum(),
                      fmt(result[group].mean(0)[[1, 5, 3]]))


def rerun(lib, t, repeat, selected):
    first = np.isin(t.seed, selected[:8])
    np.testing.assert_array_equal(t.meta[first], repeat.meta)
    np.testing.assert_array_equal(t.path[first], repeat.path)
    np.testing.assert_array_equal(t.events[np.isin(t.events[:, 0], selected[:8])], repeat.events)
    for s in selected[:8]:
        raw = np.array([t.idx(name, [s])[0] for name in ['B', 'S']])
        w = t.start[t.idx('U', [s])[0]]
        j = t.j[raw[0]]
        factors = [g.scale(j, z[j]/w[j]) for z in t.start[raw]]
        path, _ = g.trajectories(lib, int(s)+1700000, [(w, h, h) for h in factors], g.STEPS)
        np.testing.assert_array_equal(path*np.array(factors)[:, None], t.path[raw])
    print('First 8 feasible starts repeat:', len(repeat.meta), 'arms identical values, crossing times and forks.')
    print('Both gauges on first 8 also reproduced by Adam rate/epsilon transport on original.')


def raw(t, label):
    print('\nRaw', label)
    print('seed data_seed j #feasible arm first_a first_d side strict0 tie strict1 acc mirror CE Wi[2] Wh[4] Wo[4]')
    for m, name, c, y, w in zip(t.meta, t.names, t.side, t.result, t.end):
        print(*m[:4], name, *m[5:], c, fmt(y, 10), fmt(w, 17))


def projected(t, z):
    print('\nExploratory decomposition of E, on unedited coordinates for the first 1024 updates.')
    print('On each branch take u = ordinary displacement on (a_j,O_0j,O_1j), v = E rate/epsilon version')
    print('on those same moments. dir uses v ||u||/||v||, mag uses u ||v||/||u||. Other coordinates,')
    print('decay and subsequent optimizer unchanged. Equal to local proposed norm, not a fixed norm across histories.')
    z.rows(extra.PROJECT)
    x, y = t.pairs('E')
    gains = []
    for tag in ['dir', 'mag']:
        a, b = z.pairs(tag)
        np.testing.assert_array_equal(z.seed[a], t.seed[x])
        np.testing.assert_array_equal(z.start[np.r_[a, b]], t.start[np.r_[x, y]])
        gains.append(z.comparison(tag+' B−S', a, b, True))
        stats([tag+' matches E'],
              z.side[np.r_[a, b]] == t.side[np.r_[x, y]], z.seed[np.r_[a, b]])
    stats(['dir gain minus mag gain', 'dir gain minus E gain'],
          np.c_[gains[0]-gains[1], gains[0]-t.y[x, 0]+t.y[y, 0]])


def anomalies(t, outlier):
    print('\nPost hoc controls failing the old sufficient condition or high-accuracy check at warmup.')
    print('If d_0 a_0, d_1 a_1 and d.a are all nonzero, every nonempty activation pattern has a')
    print('nonzero slope. Tie mass equals both gates off. For each u=±1 integrate the interval of v satisfying')
    print('R ReLU(a u) + a v <= 0 using max lower and min upper bounds. Slopes checked as exact integers.')
    print('Opposite input signs with same d signs permit one side and <.5 ties. Opposite d signs can still')
    print('give a one-sided classifier if the two active slopes never produce a competing win.')
    print('seed arm step side tie accuracy CE a[2] d[2] R|a|[2]')
    for i, (s, name) in enumerate(zip(outlier.seed, outlier.names)):
        base = t.idx(name, [s])[0]
        np.testing.assert_array_equal(t.path[base], outlier.path[i, :len(g.STEPS)])
        for k in range(len(g.STEPS)-1, len(g.FULL)):
            w = outlier.path[i, k]
            side, result = exact(w[None])
            a, r, _ = g.unpack(w)
            print(s, name, g.FULL[k], side[0], fmt([*result[0, [1, 3, 5]], *a, *g.read(w), *(r@abs(a))]))


def header(digest):
    print(f"""tiny-gauge fcaa55ae1fe717a1 | base f8c1ec11f4931f59763e7967cc2545ec6df5f40d
Development archive s0..4 + tiny-basins 1c25ac7c50a6cd0f2d4807a5d15722e332689300.
Gradient kernel, AdamW, init, CE and rational-sector wrapper adapted from runs/3f51cfd4401c6b97 there.
Upstream ARC alg-zoo 4433f505a90e85a37d35d34f80f6cccf4a37cef4 training.py.
DistRNN(2,2) bias-free ReLU. Gaussian u,v iid. Target position of minimum, i.e. 1 iff v<u.
Torch CPU init float32 seeds 831000..832023, PCG64(seed+1700000) float64 (step,2,1024), same per arm.
Alternate data +2700000. No exclusions. AdamW beta=.9,.999 eps=1e-8 wd=.001. Zero-indexed LR
.04/sqrt(2) * min(t/16384,1) * max(.01,.01^(2t/1048576)). Primary after 16384 updates.
CPU threads 2, BLAS 1, CUDA hidden. Python {sys.version.split()[0]} torch {g.torch.__version__} numpy {np.__version__} scipy {scipy.__version__}
g++ {g.FLAGS}. Design SHA256 (ordered tags, weights, early and late H) {digest}
Uncertainty = percentile 95% from 10000 PCG64(831) bootstrap resamples of independent starts.
Arms, events and differences are paired. Conditional rows resample starts represented there.
No correction for multiple secondary endpoints. An all-equal empirical bootstrap can be degenerate.

Derivation. a=Wi, R=Wh, O=Wo, d=O1−O0. ReLU(Dz)=D ReLU(z) for positive diagonal D.
From h0=0, induction gives h' = D h and identical preactivation signs after a'=Da, R'=D R D^-1,
O'=O D^-1. Every logit, gate and initial per-example loss is invariant, including on gate boundaries.
For scale c at j and all others 1, H is the coordinate multiplier. Dyadic 2 and 1/2 give condition 2
for D, 4 for H (pairwise 4 and 16). Weight transformations are exact.
Ignoring R at small logits, E[sgn(v-u) ReLU(a v)] = a/(2 sqrt(pi)) by inversion symmetry.
CE = log(2)+a.d/(4 sqrt(pi))+O(E[logit difference squared]). Adam sign updates per rate unit
approximately move a by −sign(d), d by −2sign(a). If signs agree, first zero predicted by smaller
|a| vs |d|/2. q=sign(a−d/2) predicts final input signs. Equal q predicts one side q, otherwise both.
Two doses flip q_j iff 1/4 < d_j/(2a_j) < 4 (and other score nonzero required). For iid continuous
uniform initialization, |a| is uniform in units of its bound and |d|/2 triangular. Feasible probability
per neuron .5*integral_0^1 [(1−x/4)^2−max(0,1−4x)^2] dx = 11/32, either 583/1024. Without a
condition bound either sign can win when a*d>0: probability any such neuron = .75.
Choose feasible j maximizing min(|b_j(2)|,|b_j(.5)|), b=a−d/2, ties first. B predicts both, S one
with sign of the untouched neuron. U original. For infeasible starts plus/minus on j=0.
For NB/NS, Uin=a_j^2+R_jk^2, Vout=O_0j^2+O_1j^2+R_kj^2. At c0=(Vout/Uin)^.25 the two sums
are equal. From this center reciprocal doses have identical squared norms and squared edit distances
as each swaps the two terms. Keep c0 in [.5,2] and require the same flip. D conditioning <=4 vs U.
Center may round in float64. The pair about it uses exact powers of two.
Original-coordinate gradient equals H times gauge gradient. First/second Adam moments transform
as m/H and v/H². In U coordinates, normalized rate /H and eps*H at unchanged multiplicative decay
simulate both gauges exactly in real arithmetic. D applies this only to input+readout, R only to Wh.
E applies D only for steps t<1024, L for t>=1024. No moment reset. All start at U.
Side +1 means only class 0 wins strictly, −1 only class 1, 0 both, 2 all tied. Open cones suffice by
continuity. Rational sectors from experiments/tiny_sectors.py. Independent integer check evaluates
the homogeneous margin on every bounding ray of each linear cone, where its extrema in sign occur.
Gaussian mass by angular integration. CE nats by projected Gaussian quadrature plus linear wrong-margin
moment. Accuracy breaks ties to 0, mirror to 1. If p*a>0 componentwise and R|a|<=0, all example
gradients vanish for p*v<0. If also p*d<0, side=p and tie=.5+atan(min_i −(R|a|)_i/|a_i|)/(2*pi).
First crossing times through 2048, −1 if absent. Fork at first j input sign reversal t<=2048 from both
input signs p with other retaining. Q=(p*u<0,p*v<0) used to give zero loss gradient. With X=−p*u,
Y=−p*v, p*a_j approaching zero from below, second activation j on Q is −p*a_j*(Y+R_jj X)_+,
other output gate off pointwise for X,Y>0. Gradient limit in p*a_j equals
−p*d_j E[(.5−1[Y>X])(Y+R_jj X)_+ ; X,Y>0]. Integrate radius and split at theta=pi/4 and
max(0,atan(−R_jj)). For R_jj>=0 this is −p*d_j*(R_jj−1)*(sqrt(2)−1)/(4 sqrt(2 pi)).
Use t weights before next batch. For 256 steps retain full optimizer state, batch and divisor, omit
only Q contribution to a_j (Qoff) or first |Q| other examples' contribution (otheroff), versus intact.
After the first step all gradients are recomputed on the arm's own weights. A matching sign does
not imply incremental predictive power over d alone, escape necessity or stability.

Registered B−S thresholds are both >=.20 and lower >.10, tie <=−.10, CE <=−.07. Each B direction >.10 both gain.
One-sided direction >=.80, unedited q hit >=.70, lift >=.05 vs input. NB−NS >=.12 both.
First crossing >=.75, S−B predicted closure >=.15 at 2048. D,E gains >=.15, D−R,E−L >=.10.
Q next-batch sign >=.80, mean sign(limit)*p*(a_Qoff−a_intact) at +256 >0.
Other contrasts descriptive. Alternate data and full schedule exploratory.""")


def report(tmp, lib, designs, selected, digest):
    start, wall = time.process_time(), time.perf_counter()
    header(digest)
    costs = {}
    t = Trial(tmp, BASE, digest, costs)
    repeat = Trial(tmp, ['repeat'], digest, costs)
    alt = Trial(tmp, ['batch'], digest, costs)
    long = Trial(tmp, LONG, digest, costs)
    outlier = Trial(tmp, ['outlier'], digest, costs)
    single = Trial(tmp, PRECISION, digest, costs)
    project = Trial(tmp, PROJECT, digest, costs, extra.PROJECT)
    print('Independent integer ray support agrees for every stored endpoint.')
    u = t.idx('U')
    np.testing.assert_array_equal(t.seed[t.idx('B')], selected)
    np.testing.assert_array_equal(alt.seed[alt.idx('B')], selected[:64])
    np.testing.assert_array_equal(single.seed, alt.seed)
    np.testing.assert_array_equal(long.seed[long.idx('B')], selected[:16])
    anysign = (t.start[u, :2]*g.read(t.start[u]) > 0).any(1)
    print('Feasibility starts with 0/1/2 possible neurons, any unbounded, norm-pair eligible')
    print(*np.bincount(t.nfeas[u]), anysign.sum(), len(t.idx('NB')))
    stats(['feasible', 'any positive product', 'eligible norm pair'],
          np.c_[t.nfeas[u] > 0, anysign, np.isin(t.seed[u], t.seed[t.idx('NB')])])
    rerun(lib, t, repeat, selected)
    err = max(abs(sectors.polar_check(g.unpack(w))-ce)
              for run in (repeat, long) for w, ce in zip(run.end, run.result[:, -1]))
    assert err < 1e-8
    print(f'Independent polar CE error on repeat and full endpoints, max {err:.3g}')
    initial, norms, length, gradients = sanity(t, designs, lib)
    certificates(t.end, t.side, t.result)
    forecast(t, initial)
    y = contrasts(t, norms, length, gradients)
    mechanism(t, y)
    quadrant(t)
    compare_prefix(t, alt, 'alternate')
    compare_prefix(t, long, 'full')
    print('The float32 verification was extended from the first eight feasible pairs to the first 64.')
    compare_prefix(t, single, 'torch-float32, crossings untracked (−2)')
    extra.check_project(lib)
    projected(t, project)
    values = dose.analyze(tmp, t, digest, costs)
    anomalies(t, outlier)
    extra.late_report(tmp, long, digest, costs)
    print('block CPU_s wall_s peak_KiB')
    for key, cost in costs.items():
        print(key, fmt(cost))
    print('\nRaw starts. seed j #feasible B_scale(0 if absent) c0 q0 q1 side strict0 tie strict1 acc mirror CE Wi[2] Wh[4] Wo[4]')
    for i in u:
        seed, j = t.seed[i], t.j[i]
        w = t.start[i]
        arms = designs[seed][2]
        scale = arms['B'][0][j]/w[j] if 'B' in arms else 0
        print(seed, j, t.nfeas[i], scale, f'{g.center(w, j):.17g}', *np.sign(g.score(w)).astype(int),
              int(initial[i, 0]), fmt(initial[i, 1:], 10), fmt(w, 17))
    raw(t, 'primary 16384')
    raw(alt, 'alternate 16384')
    raw(long, 'full 1048576')
    raw(single, 'torch float32 verification')
    raw(outlier, 'selected controls 1048576')
    raw(project, 'direction and magnitude 16384')
    dose.raw(values)
    print('\nEvents seed arm j t p previous_closure p*a_j p*d_j Rjj p*m v limit countQ gQ gOther gTotal'
          ' pa1_intact pa1_Qoff pa1_otheroff pa256_intact pa256_Qoff pa256_otheroff')
    for s, arm, j, step, p, closed, *values in t.events:
        print(int(s), g.NAMES[int(arm)], int(j), int(step), int(p), int(closed), fmt(values, 12))
    cpu, elapsed, _ = np.sum(list(costs.values()), axis=0)
    peak = max(max(c[-1] for c in costs.values()), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(f'Measured blocks CPU={cpu:.3f}s wall={elapsed:.3f}s, analysis incl. rate replay CPU={time.process_time()-start:.3f}s'
          f' wall={time.perf_counter()-wall:.3f}s, peak {peak:.0f} KiB. Excludes startup, compilation, preflight and extra audits.')
