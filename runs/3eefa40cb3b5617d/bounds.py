"""A prefix-only upper bound. No fit or proposed intervention in this file.

Write f(x) for the score contrast between the two prefix leaders on order 1
minus that on order 2. Then 4D=f(H)-f(L). Preserving D for all H>M and L<S
preserves the derivative of f on each open tail. Each summand in f' is a
fixed signed jump on the interval between its two knots. Distinct subset
sums therefore identify each interval on the tails. A translation of a
nonempty interval can leave it unchanged there only if the interval was and
remains inside [S,M]. Empty intervals have zero allowed shift. This gives
independent bounds on t_i using only the original prefix and weights.
"""
from functools import cache
from itertools import combinations, product

import numpy as np
from scipy.linalg import qr
from cases import swap


def exact_units(array):
    """One power-of-two denominator for binary floats. No approximate equality."""
    pairs = [float(x).as_integer_ratio() for x in array.flat]
    den = max(q for p, q in pairs)
    return np.array([p*(den//q) for p, q in pairs], object).reshape(array.shape), den


@cache
def signed(d):
    return np.array(list(product((-1, 0, 1), repeat=d)), dtype=np.int64)


def independent_sums(c):
    # A nonzero ternary relation would hold modulo the chosen integer too.
    # Non-collision suffices. Every possible collision is treated as unknown.
    mod = 2**55-19
    v = np.array([v % mod for v in c], np.int64)
    x, y = np.split(v, 2)
    a, b = [(signed(len(z))@z) % mod for z in (x, y)]
    return (np.count_nonzero(a) == len(a)-1 and np.count_nonzero(b) == len(b)-1
            and np.intersect1d(a, b).size == 1)


def certify_pairs(net):
    a, _ = exact_units(net.a)
    o, _ = exact_units(net.O)
    result = np.zeros((len(o), len(o)), bool)
    for u, v in combinations(range(len(o)-1), 2):
        result[u, v] = result[v, u] = independent_sums(abs(a)*(o[u]-o[v]))
    return result


def spans(net, data, p):
    """A full rank witness precludes a nonzero additive linear one-pass edit
    which is exactly shared on every leader swap with the prefix memory fixed.
    """
    d = len(net.a)
    diff = p.h[:256, 0]-p.h[:256, 1]
    _, _, pivot = qr(diff.T, pivoting=True, mode='economic')
    pp, _ = swap(data.p[pivot[:d]])
    inputs, _ = exact_units(pp.reshape(2*d, -1))
    a, da = exact_units(net.a)
    r, dr = exact_units(net.R)
    h = np.zeros((2*d, d), object)
    mult = 1
    for value in inputs.T:
        h = np.maximum(h@r.T + mult*value[:, None]*a, 0)
        mult *= dr
    # All states share the same positive denominator da * dx * dr**(n-2).
    # A full rank image over a finite field proves full rank over the reals.
    mod = 1000000007
    mat = ((h[::2]-h[1::2]) % mod).astype(np.int64)
    for k in range(d):
        choices = np.flatnonzero(mat[k:, k])
        if len(choices) == 0:
            return False
        j = k+choices[0]
        mat[[k, j]] = mat[[j, k]]
        mat[k] = mat[k]*pow(int(mat[k, k]), -1, mod) % mod
        mat[k+1:] = (mat[k+1:]-mat[k+1:, k, None]*mat[k]) % mod
    return True


def errors(net, prefixes):
    """Absolute error guard on forward drives. FP64 with a large safety factor."""
    q = len(prefixes)
    p = swap(prefixes)[0].reshape(2*q, -1)
    h = np.zeros((2*q, len(net.a)))
    e = np.zeros_like(h)
    r = abs(net.R.T)
    for x in p.T:
        a = x[:, None]*net.a
        e = 1.001*(e@r)+2e-13*(1.+abs(a)+h@r)
        h = np.maximum(0., h@net.R.T+a)
    return (1.001*(e@r)+2e-13*(1.+h@r)).reshape(q, 2, -1)


def guarded_interval(net, prefixes, p):
    e = errors(net, prefixes)
    x = p.ranks[:, :, None]*net.a
    safety = e.max(1)*2.01+1e-12*(1.+abs(p.r).max(1)+abs(x).max(1))
    lo, hi = p.interval(net)
    low = np.maximum(lo+safety, -p.box+safety)
    high = np.minimum(hi-safety, p.box-safety)
    ok = (low < 0.) & (high > 0.)
    return np.where(ok, low, 0.), np.where(ok, high, 0.), e, safety


def guard(net, data, p, z, e):
    q = data.counts[0]
    drive = e.repeat(2, axis=1)+2e-13*(1.+abs(z)+abs(p.r[:q]).repeat(2, axis=1))
    score = 1.001*drive@abs(net.O.T)+2e-13*(1.+np.maximum(z, 0.)@abs(net.O.T))
    return drive, score


def possible(net, data, p, known, y, z, logits, score_err, safety):
    """Necessary conditions on scored examples only. Never compute a rescue from labels."""
    q = len(z)
    h = p.r[:q]
    x = p.ranks[:q, :, None]*net.a
    lower = -h.min(1)-x.max(1)-safety
    upper = -h.max(1)-x.min(1)+safety
    box = p.box[:q]+safety
    movable = (lower <= 0.) & (upper >= 0.)
    lo = np.where(movable, np.maximum(-box, lower), 0.)
    hi = np.where(movable, np.minimum(box, upper), 0.)
    pos = net.a > 0.
    flag = np.stack((pos, ~pos, pos, ~pos))
    left, right = lo[:, None]*flag, hi[:, None]*flag
    who = np.arange(q)[:, None], np.arange(4), y
    top = (logits+score_err)[who]
    gaps = top[:, :, None]-(logits-score_err)
    gaps[who] = np.inf
    # Concessions to uncertainty always favor reachability.
    uncertain = ~known[tuple(p.positions[:q].T)]
    enough = (gaps.min(2)>0.) | ((right-left).max(2)>0.)
    simple = uncertain | enough.all(1)
    pair = gaps[np.arange(q)[:, None], np.arange(4), y[:, [1, 0, 3, 2]]]
    # Common logit increments on either tail cannot change that tail's order contrast.
    order = (pair[:, :2]+pair[:, 2:] > 0.).all(1)
    for k, row in enumerate(net.O):
        w = net.O[y]-row
        increase = (np.maximum(w, 0.)*right+np.minimum(w, 0.)*left).sum(2)
        gaps[:, :, k] += increase+2e-12*(1.+increase)
    support = uncertain | (simple & order & (gaps.min((1, 2)) > 0.))
    return simple, support, movable


def fixed(z, shift, guard):
    """Sufficient certificate for unchanged mixed terms on a realized quartet."""
    after = z+shift[:, None]
    positive, negative = (z>guard)&(after>guard), (z < -guard)&(after < -guard)
    flat = (positive[:, 0].astype(int)+positive[:, 3]
            == positive[:, 1].astype(int)+positive[:, 2])
    return ((shift == 0.) | ((positive | negative).all(1) & flat)).all(1)
