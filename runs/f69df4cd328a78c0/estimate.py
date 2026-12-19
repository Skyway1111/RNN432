"""Estimate raw E, including 44/90 eligibility. No filtering by an auxiliary tie."""
import time
from functools import cache

import numpy as np
from scipy.special import betaincinv, ndtr, ndtri

from az.estimators import lattice
from az.model import SAMPLE_OPS
from forecast import nominate, ranks


MASS = 44/90
TRUTH, LAYOUT, REPEAT = 8624202, 8624203, 8624204
N_REF, REPS = 1 << 19, 8
BUDGETS = (4_320_000, 8_640_000)
METHODS = ("gate", "near", "secant", "latin", "lattice")
# Gate, nearest and secant use prefixes of complete shuffled family blocks.
FAMILIES = np.array([(p, q, r) for p in range(2, 10) for q in range(p)
                     for r in range(10) if r not in (p, q)])
F = len(FAMILIES)
GRIDS = ((1, 1), (1, 2), (2, 2), (2, 3), (3, 3))
KNOTS = np.array([F//2, F, 2*F, 3*F, 4*F])
DIRECT = np.array([F, 2*F, 4*F, 6*F, 9*F])
SETUP = 9000
RANDOM_LINE, GRID_LINE, IID_LINE = 600, 120, 80


def window(y0, y1, x0, x1, target):
    """Where on this affine piece target beats all nine, ties to first index."""
    n = np.arange(len(x0))
    m = y0[n, target, None]-y0
    g = (y1[n, target, None]-y1)-m
    a = np.divide(-m, g, out=np.zeros_like(m), where=g != 0)
    lo = np.maximum(0, np.where(g > 0, a, -np.inf).max(1))
    hi = np.minimum(1, np.where(g < 0, a, np.inf).min(1))
    bad = ((m < 0) | ((m == 0) & (np.arange(10) < target[:, None]))) & (g == 0)
    hi[bad.any(1)] = -1
    return x0 + lo*(x1-x0), x0 + hi*(x1-x0)


def integrate(y, t, b, m, p, q):
    """A dip needs two disjoint q-win intervals. Clip the center by both inverse edit maps."""
    a, l = window(y[0], y[1], t, b, q)
    r, d = window(y[1], y[2], b, m, q)
    inv_minus = lambda v: np.minimum(4*v-3*t, (v+.75*m)/1.75)
    inv_plus = lambda v: np.maximum(4*v-3*m, (v+.75*t)/1.75)
    lo = np.maximum(np.maximum(l, inv_minus(a)), inv_plus(r))
    hi = np.minimum(np.minimum(r, inv_minus(l)), inv_plus(d))
    ix = np.flatnonzero((a < l) & (l < r) & (r < d) & (lo < hi))
    ans = np.zeros(len(q))
    ops = np.full(len(q), 480.)
    if len(ix):
        # Count only center winners earlier than p, excluding q. Ties cannot be counted twice.
        i, j = np.nonzero((np.arange(10) < p[ix, None]) & (np.arange(10) != q[ix, None]))
        u = ix[i]
        for s, (left, right) in enumerate(((t, b), (b, m))):
            a, d = window(y[s][u], y[s+1][u], left[u], right[u], j)
            a, d = np.maximum(a, lo[u]), np.minimum(d, hi[u])
            ans += np.bincount(u, np.maximum(0, ndtr(d)-ndtr(a)), minlength=len(q))
        ans[ix] /= ndtr(m[ix])-ndtr(t[ix])
        ops[ix] += 40+480*(p[ix]-1)
    assert ((ans >= 0) & (ans <= 1+1e-10)).all()
    return ans, ops


def suffix(w, h, at, advance):
    """At t take h(t), then advance all active rows from their own entry points."""
    order = np.argsort(at)
    s = np.empty_like(h)
    end = 0
    for t, count in enumerate(np.bincount(at, minlength=10)):
        if end:
            s[:end] = advance(s[:end] @ w.Wh.T, order[:end], t)
        s[end:end+count] = h[order[end:end+count]]
        end += count
    out = np.empty((len(at), 10))
    out[order] = s @ w.Wo.T
    return out


def shifted(w, x, q, pre, delta):
    h = np.maximum(pre+delta[:, None]*w.Wi, 0)
    return suffix(w, h, q, lambda z, i, t: np.maximum(z + x[i, t, None]*w.Wi, 0))


def replay_cost(q):
    return 256*(9-q)+32*(10-q)+160


def project(w, x, p, q, r, which):
    """Read the class logits only after fixing the site on the median trajectory."""
    n = np.arange(len(x))
    t, s, m = [x[n, a] for a in (r, q, p)]
    if which == "gate":
        _, _, z, v, state, slope, _, _, _, _, site, on = nominate(w, x, p, q, r)
        overhead = 9*272+32+160*7
    else:
        from forecast import center
        z, v, state, slope = center(w, x, q)
        radius = np.divide(abs(z), abs(v), out=np.full_like(z, np.inf), where=v != 0)
        site = radius.reshape(-1, 160).argmin(1)
        on = radius.reshape(-1, 160)[n, site] < .75*np.minimum(s-t, m-s)
        overhead = 160*5
    layer, unit = divmod(site, 16)
    start = z[n, layer, unit]
    vel = v[n, layer, unit]
    b = s-np.divide(start, vel, out=np.zeros_like(vel), where=on)
    assert ((t < b) & (b < m)).all()
    # y = center tangent + suffix response of the single switch.
    gain = np.zeros((len(x), 10))
    if on.any():
        h = np.eye(16)[unit[on]]
        mask = z[on] > 0
        gain[on] = suffix(w, h, layer[on], lambda u, i, j: u*mask[i, j])
    shift = np.stack([t, b, m])-s
    extra = np.maximum(-np.sign(start)*(start+vel*shift), 0)
    y = state @ w.Wo.T + (slope @ w.Wo.T)*shift[..., None] + gain*extra[..., None]
    prob, work = integrate(y, t, b, m, p, q)
    # Charge all ten tangent steps and the full backward pass, including zero prefixes.
    work += SAMPLE_OPS+10*288+160+overhead+160 + on*((9-layer)*272+160)
    return prob, work


def center_and_pre(w, x, q):
    h = np.zeros((len(x), 16))
    pre = np.empty_like(h)
    for t, v in enumerate(x.T):
        z = h @ w.Wh.T + v[:, None]*w.Wi
        pre[q == t] = z[q == t]
        h = np.maximum(z, 0)
    return h @ w.Wo.T, pre


def secant(w, x, p, q, r):
    n = np.arange(len(x))
    t, s, m = [x[n, a] for a in (r, q, p)]
    out, pre = center_and_pre(w, x, q)
    y = [shifted(w, x, q, pre, t-s), out, shifted(w, x, q, pre, m-s)]
    prob, ops = integrate(y, t, s, m, p, q)
    return prob, ops+SAMPLE_OPS+2*replay_cost(q)


def direct(w, x, p, q, r):
    """Exact indicator. Pay for edits only on old errors; stop if the left edit fails."""
    n = np.arange(len(x))
    out, pre = center_and_pre(w, x, q)
    k = out.argmax(1)
    d = .75*np.minimum(x[n, p]-x[n, q], x[n, q]-x[n, r])
    ops = np.full(len(x), SAMPLE_OPS+32)
    hit = (k != q) & (k < p)
    for sign in (-1, 1):
        ix = np.flatnonzero(hit)
        if len(ix):
            y = shifted(w, x[ix], q[ix], pre[ix], sign*d[ix])
            hit[ix] = y.argmax(1) == q[ix]
            ops[ix] += replay_cost(q[ix])+32
    return hit, ops


def reference(w, i, sigma, n=N_REF):
    rng = np.random.default_rng([TRUTH, i, sigma])
    counts = np.zeros(2, dtype=int)
    work, eligible = 0, 0
    for offset in range(0, n, 8192):
        x = rng.standard_normal((min(8192, n-offset), 10))
        p, q, r = ranks(x)
        use = (q < p) & (p >= 2)
        hit, ops = direct(w, *(v[use] for v in (x, p, q, r)))
        counts[2*offset//n] += hit.sum()
        work += ops.sum()
        eligible += use.sum()
    return counts, work, eligible


def design(i, root=LAYOUT, reps=REPS):
    """Randomized, exact-law family strata. Shuffle within each block to allow partial prefixes."""
    rng = np.random.default_rng([root, i])
    order = rng.random((reps, 9, F)).argsort(2).ravel()
    p, q, r = FAMILIES[order].T
    n = np.arange(len(p))
    u = rng.random((len(p), 10))
    a = betaincinv(8, 3, u[:, 0])
    b = a+(1-a)*np.sqrt(u[:, 1])
    x = np.empty((len(n), 10))
    slots = np.arange(10)
    low = (slots != p[:, None]) & (slots != q[:, None]) & (slots != r[:, None])
    x[low] = ndtri(u[:, 2:9]*a[:, None]).ravel()
    x[n, p], x[n, r] = ndtri(b), ndtri(a)
    x[n, q] = ndtri(a+(b-a)*u[:, 9])
    s = ndtri(.5*(a+b))
    return x, p, q, r, s


@cache
def canonical(kt, km):
    # The same family coordinates as az.estimators.lattice; omit ineligible families before evaluation.
    x = lattice.inputs(kt, km)[0].numpy()
    p, q, r = ranks(x)
    use = (q < p) & (p >= 2)
    assert use.sum() == F*kt*km
    return tuple(v[use] for v in (x, p, q, r))


def methods(w, i, root=LAYOUT, reps=REPS):
    tic = time.perf_counter()
    x, p, q, r, s = design(i, root, reps)
    ids = np.arange(len(x)).reshape(reps, -1)[:, :KNOTS[-1]].ravel()
    med = x[ids].copy()
    med[np.arange(len(ids)), q[ids]] = s[ids]
    lines = med, p[ids], q[ids], r[ids]
    times = [(time.perf_counter()-tic)/reps]
    estimates, costs = [], []
    for which in METHODS:
        tic = time.perf_counter()
        if which == "lattice":
            a, c = [], []
            for grid in GRIDS:
                prob, work = direct(w, *canonical(*grid))
                a.append(MASS*prob.mean())
                c.append(SETUP+work.sum()+len(prob)*GRID_LINE)
            estimates.append(np.tile(a, (reps, 1)))
            costs.append(np.tile(c, (reps, 1)))
            times.append(time.perf_counter()-tic)
            continue
        if which == "latin":
            prob, work = direct(w, x, p, q, r)
            count = DIRECT
        else:
            if which == "secant":
                prob, work = secant(w, *lines)
            else:
                prob, work = project(w, *lines, which)
            count = KNOTS
        acc = lambda a: a.reshape(reps, -1).cumsum(1)[:, count-1]
        estimates.append(MASS*acc(prob)/count)
        costs.append(SETUP+acc(work+RANDOM_LINE))
        times.append((time.perf_counter()-tic)/reps)
    est, cost = np.stack(estimates), np.stack(costs)
    assert np.all(np.diff(cost, axis=-1) > 0)
    assert np.all(cost[:, :, 0] < BUDGETS[0]) and np.all(cost[:, :, -1] > BUDGETS[-1])
    return dict(avg=est.mean(1), var=est.var(1), work=cost.mean(1), times=np.array(times))
