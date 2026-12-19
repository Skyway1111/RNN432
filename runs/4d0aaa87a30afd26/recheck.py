"""Winner rechecks on two orientations of the same competing-gap tie."""
from typing import NamedTuple

import numpy as np
from scipy.special import betaincinv, ndtri

from az.estimators import race
from az.model import SAMPLE_OPS

LAYOUT, RANDOM = 318211, 318212
REPS, LEVELS = 16, 16
METHODS = ("S", "W", "R", "M", "O", "A")
EDGES = np.array(race.EDGES)
SURV = np.exp(-3 * EDGES)
# Per initial winner: scoring plus bucketing, selection and mask. R uses fresh random keys.
OVERHEAD = np.array([96, 48, 48, 48])
BUCKETS = 18


def layouts(i, copies=2*REPS):
    """Independent stratified blocks of eight within each unordered pair and tie type."""
    rng = np.random.default_rng([LAYOUT, i])
    a, b = np.triu_indices(10, 1)
    f = np.arange(8)
    free = f + (f >= a[:, None]) + (f >= b[:, None]-1)
    order = rng.random((copies, 2, len(a), 8)).argsort(-1)
    other = np.take_along_axis(free[None, None], order, -1).ravel()
    pair = np.tile(np.repeat([a, b], 8, axis=1), 2*copies)
    upper = np.tile(np.repeat([False, True], 360), copies)
    row = np.arange(len(upper))
    slot = np.arange(10)
    low = (slot != pair[0, :, None]) & (slot != pair[1, :, None]) & (slot != other[:, None])
    slots = np.nonzero(low)[1].reshape(-1, 7)
    # Each column is independently randomized, including the seven low positions.
    rank = rng.random((90*copies, 8, 9)).argsort(1)
    u = (rank.reshape(-1, 9) + rng.random((len(row), 9))) / 8
    cdf = betaincinv(8, 3, u[:, 0])
    tail = 1 - cdf
    top = tail * np.where(upper, np.sqrt(u[:, 1]), u[:, 1])
    second = np.where(upper, top, tail)
    x = np.empty((len(row), 10))
    x[row, pair] = -ndtri(second)
    x[row, other] = -ndtri(np.where(upper, tail, top))
    x[row[:, None], slots] = ndtri(u[:, 2:] * cdf[:, None])
    moves = race.increments(np.column_stack((top, second)))
    return race.Faces(x, pair, other, upper, (2-upper)/(1080*copies), moves)


def block(f, n=8, rep=0):
    """One replicate, nested prefix of its two independent blocks."""
    k = np.arange(720 * min(2, (n+7)//8))
    j = k[8*(k//720) + k % 8 < n] + rep*1440
    return race.Faces(f.x[j], f.pair[:, j], f.other[j], f.upper[j], (2-f.upper[j])/(135*n), f.move[j])


class Lines(NamedTuple):
    face: np.ndarray
    p: np.ndarray
    q: np.ndarray
    r: np.ndarray
    c: np.ndarray
    upper: np.ndarray
    start: np.ndarray
    cost: np.ndarray
    bucket: np.ndarray


def orient(f):
    face = np.repeat(np.arange(len(f.x)), 2)
    q = f.pair.T.ravel()
    c = f.pair[::-1].T.ravel()
    upper = f.upper[face]
    p = np.where(upper, c, f.other[face])
    r = np.where(upper, f.other[face], c)
    start = np.minimum(p, q)
    cost = 410 + 256 * (9-start) + 32 * (10-start)
    return Lines(face, p, q, r, c, upper, start, cost, start + 9*upper)


def base_cost(n):
    # 3040 tie and reduction, 1200 Latin layout, beta/inverse-normal transforms and moves.
    return 36000 + 90*n*(SAMPLE_OPS + 160 + 1200)


def scores(l, tie, first, keys, ids, method):
    if method == "R":
        return keys[ids], None
    q, c = l.q[ids], l.c[ids]
    row = np.arange(len(ids))
    risk = tie[ids] - tie[ids, q, None]
    if method == "W":
        # The opposite side cannot also win the tie, so S paid for its .04 step.
        dl = first[ids ^ 1] - tie[ids]
        slope = dl - dl[row, c, None]
        slope[row, c] = slope[row, q]
        risk += (EDGES[2] / EDGES[1]) * slope
    if method == "O":
        risk[row, c] = -np.inf
    risk[row, q] = -np.inf
    challenger = risk.argmax(1)
    return risk[row, challenger], challenger


def priority(bucket, score):
    return np.lexsort((-score, bucket))


def choose(bucket, order, eligible, bins):
    """Within each cost stratum take the highest eighth, round half up."""
    counts = np.bincount(bucket[eligible], minlength=bins)
    offset = np.cumsum(counts) - counts
    active = order[eligible[order]]
    group = bucket[active]
    return active[np.arange(len(active)) - offset[group] < (counts[group]+4)//8]


def dense(w, f, keys):
    """Replay every shifted input once to evaluate many nested subsets in parallel."""
    l = orient(f)
    row = np.arange(len(l.q))
    x = np.tile(f.x[l.face], (3, 1, 1))
    dp, dq = f.move[l.face].cumsum(1).T
    x[:, row, l.p] += dp
    x[:, row, l.q] += dq
    tie = race.anchor(w, f)[1][l.face]
    h = np.zeros((3*len(row), 16))
    for v in x.reshape(-1, 10).T:
        z = h @ w.Wh.T
        z += v[:, None] * w.Wi
        h = np.maximum(z, 0, out=z)
    out = np.concatenate((tie[None], (h @ w.Wo.T).reshape(3, -1, 10)))
    wins = out.argmax(2) == l.q
    stop = np.where(wins.any(0), wins.argmax(0), 3)
    m = out[:, row, l.q, None] - out
    area = np.stack([SURV[j]*race.interval(m[j], m[j+1]-m[j], h, h, l.q)
                     for j, h in enumerate(np.diff(EDGES))])
    s = (area*(np.arange(3)[:, None] < stop)).sum(0) + SURV[stop]*wins.any(0)
    a = area.sum(0) + SURV[3]*wins[3]
    return aggregate(l, keys, out, wins, stop, s, a)


def aggregate(l, keys, out, wins, stop, s, a):
    rep = l.face // 1440
    level = (l.face//720 % 2)*8 + l.face % 8
    nrep = rep[-1]+1
    n = np.arange(1, LEVELS+1)
    weights = 2-l.upper

    def cumulative(values):
        sums = np.bincount(rep*LEVELS+level, values, minlength=nrep*LEVELS)
        return sums.reshape(nrep, LEVELS).cumsum(1)

    est, ops = np.empty((2, len(METHODS), nrep, LEVELS))
    est[0] = cumulative(weights*s)
    est[-1] = cumulative(weights*a)
    ops[0] = base_cost(n) + cumulative(stop*l.cost)
    ops[-1] = base_cost(n) + cumulative(3*l.cost)
    winners = np.flatnonzero(wins[0])
    group = rep[winners]*BUCKETS + l.bucket[winners]
    count = cumulative(wins[0])
    extra = np.empty_like(ops[0])
    selected = np.zeros((4, 1440), dtype=bool)
    rival = np.full((4, 1440), -1)
    for m, method in enumerate(METHODS[1:-1]):
        score, challenger = scores(l, out[0], out[1], keys, winners, method)
        order = priority(group, score)
        ops[m+1] = ops[0] + OVERHEAD[m]*count + 12*BUCKETS
        for t in range(LEVELS):
            take = choose(group, order, level[winners] <= t, nrep*BUCKETS)
            rows = winners[take]
            work = np.bincount(rep[rows], 3*l.cost[rows], minlength=nrep)
            if m == 0:
                extra[:, t] = work
            else:
                assert np.array_equal(extra[:, t], work)
            ops[m+1, :, t] += work
            gain = np.bincount(rep[rows], weights[rows]*(a[rows]-s[rows]), minlength=nrep)
            est[m+1, :, t] = est[0, :, t] + gain
            if t == 7:
                selected[m, rows[rows < 1440]] = True
                if challenger is not None:
                    first = winners < 1440
                    rival[m, winners[first]] = challenger[first]

    est /= 270*n
    first = np.where(selected, a[:1440], s[:1440])
    pred = np.vstack((s[:1440], first, a[:1440]))
    assert (np.diff(ops, axis=2) > 0).all() and np.isfinite(est).all()
    assert np.all((0 <= est) & (est <= 1))
    return est, ops, (pred, selected, rival, wins[:, :1440], stop[:1440])


def advance(w, f, l, pre, dx, ids):
    """Execute only the current knot on active rows, reusing the tie prefix."""
    sort = np.argsort(l.start[ids])
    r = ids[sort]
    x = f.x[l.face[r]].copy()
    row = np.arange(len(r))
    dp, dq = dx[l.face[r]].T
    x[row, l.p[r]] += dp
    x[row, l.q[r]] += dq
    delta = np.where(l.p[r] < l.q[r], dp, dq)
    h = np.empty((len(ids), 16))
    old = 0
    for t, end in enumerate(np.bincount(l.start[r], minlength=10).cumsum()):
        if old:
            h[:old] = h[:old] @ w.Wh.T + x[:old, t, None] * w.Wi
        if end > old:
            h[old:end] = pre[t, l.face[r[old:end]]] + delta[old:end, None]*w.Wi
        np.maximum(h[:end], 0, out=h[:end])
        old = end
    out = np.empty((len(ids), 10))
    out[sort] = h @ w.Wo.T
    return out


def predict(w, f, keys, method):
    """Single estimator including actual stopping and resumption, independent of dense replay."""
    l = orient(f)
    pre, anchor = race.anchor(w, f)
    tie = anchor[l.face]
    won = tie.argmax(1) == l.q
    check = np.full(len(l.q), method == "A", dtype=bool)
    active = check | ~won
    y = np.zeros(len(l.q))
    left = tie.copy()
    moves = np.cumsum(f.move, 1)
    cost = base_cost(len(f.x)//90)
    for j, width in enumerate(np.diff(EDGES)):
        ids = np.flatnonzero(active)
        right = np.full_like(left, np.nan)
        right[ids] = advance(w, f, l, pre, moves[:, j], ids)
        if j == 0 and method in METHODS[1:-1]:
            winners = np.flatnonzero(won)
            score, _ = scores(l, tie, right, keys, winners, method)
            assert np.isfinite(score).all()
            bucket = l.bucket[winners]
            pick = choose(bucket, priority(bucket, score), np.ones(len(winners), bool), BUCKETS)
            more = winners[pick]
            right[more] = advance(w, f, l, pre, moves[:, j], more)
            check[more] = True
            active[more] = True
            ids = np.flatnonzero(active)
            cost += OVERHEAD[METHODS.index(method)-1]*len(winners) + 12*BUCKETS
        if j == 0:
            y[~active] = 1
        cost += l.cost[ids].sum()
        q = l.q[ids]
        m = left[ids, q, None] - left[ids]
        new = right[ids, q, None] - right[ids]
        y[ids] += SURV[j]*race.interval(m, new-m, width, width, q)
        stop = (right[ids].argmax(1) == q) & ((j == 2) | ~check[ids])
        y[ids[stop]] += SURV[j+1]
        active[ids[stop]] = False
        left = right
    return y, int(cost)
