"""Exploratory estimator stress test. New randomized designs and reference, fixed noise directions."""
import resource
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri

import estimate as e
from forecast import center
from report import B, mean, mix, show
from trial import BOOT, COPIES, HERE, NAMES, SIGMAS, weights

METHODS = ("G", "U", "near", "S3", "inside", "S5", "S9", "lattice")
BUDGETS = (*e.BUDGETS, 17_280_000, 34_560_000)
REPS = 16
LEVELS = np.array([.25, .5, 1, 2, 3, 4, 5, 6, 8, 12, 16])
GRIDS = tuple((k, m) for k in range(1, 7) for m in (k, k+1) if m <= 6)


def many(knots, y, p, q):
    """Generalize E integration to arbitrary secant grids; intersect disjoint q windows."""
    t, m = knots[0], knots[-1]
    n, k = len(p), len(knots)-1
    l, r = e.window(y[:-1].reshape(-1, 10), y[1:].reshape(-1, 10), knots[:-1].ravel(),
                    knots[1:].ravel(), np.tile(q, k))
    l, r = l.reshape(k, n).T, r.reshape(k, n).T
    win = l < r
    start = win.copy()
    start[:, 1:] &= ~win[:, :-1] | (l[:, 1:] > r[:, :-1])
    rows = (start.sum(1) > 1).nonzero()[0]
    work = np.full(n, 230*k+20.)
    prob = np.zeros(n)
    if len(rows):
        # Each endpoint lies in exactly one window (up to measure zero).
        a, b = np.triu_indices(k, 1)
        h, c = np.nonzero(win[rows[:, None], a] & win[rows[:, None], b])
        i = rows[h]
        work[rows] += 4*len(a)
        work += np.bincount(i, minlength=n)*48
        left, right = a[c], b[c]
        inv_l = lambda v: np.minimum(4*v-3*t[i], (v+.75*m[i])/1.75)
        inv_r = lambda v: np.maximum(4*v-3*m[i], (v+.75*t[i])/1.75)
        lo = np.maximum.reduce([r[i, left], inv_l(l[i, left]), inv_r(l[i, right])])
        hi = np.minimum.reduce([l[i, right], inv_l(r[i, left]), inv_r(r[i, right])])
        ctr, segment = np.nonzero((lo < hi)[:, None] & (knots[:-1, i].T < hi[:, None])
                                   & (knots[1:, i].T > lo[:, None]))
        work += np.bincount(i, minlength=n)*(4*k)
        z, rival = np.nonzero((np.arange(10) < p[i[ctr], None]) & (np.arange(10) != q[i[ctr], None]))
        rr, ss = i[ctr[z]], segment[z]
        x0, x1 = e.window(y[ss, rr], y[ss+1, rr], knots[ss, rr], knots[ss+1, rr], rival)
        x0, x1 = np.maximum(x0, lo[ctr[z]]), np.minimum(x1, hi[ctr[z]])
        mass = np.maximum(ndtr(x1)-ndtr(x0), 0)
        prob = np.bincount(rr, mass, minlength=n).astype(float, copy=False)
        prob[rows] /= ndtr(m[rows])-ndtr(t[rows])
        work += np.bincount(rr, minlength=n)*240
        work[rows] += 40
    assert np.all((prob >= 0) & (prob <= 1+1e-9))
    return prob, work


def local(w, x, p, q, r):
    """Strong simple competitor: largest raw local U, without the backward pass."""
    n = np.arange(len(x))
    t, s, m = (x[n, j] for j in (r, q, p))
    z, v, state, slope = center(w, x, q)
    d = .75*np.minimum(m-s, s-t)
    score = (d[:, None, None]*abs(v)-abs(z)).reshape(-1, 160)
    site = score.argmax(1)
    on = score[n, site] > 0
    layer, unit = divmod(site, 16)
    z0, v0 = (a[n, layer, unit] for a in (z, v))
    b = s-np.divide(z0, v0, out=np.zeros_like(s), where=on)
    response = np.zeros((len(s), 10))
    mask = z[on] > 0
    response[on] = e.suffix(w, np.eye(16)[unit[on]], layer[on], lambda a, i, t: a*mask[i, t])
    delta = np.stack([t, b, m])-s
    affine = z0+v0*delta
    residual = np.maximum(0, affine)-affine*(z0 > 0)
    y = state @ w.Wo.T + delta[..., None]*(slope @ w.Wo.T) + residual[..., None]*response
    prob, ops = e.integrate(y, t, b, m, p, q)
    ops += e.SAMPLE_OPS+10*288+160+160*5+160 + on*((9-layer)*272+160)
    return prob, ops


def secants(w, x, p, q, r, method):
    n = np.arange(len(p))
    t, s, m = (x[n, j] for j in (r, q, p))
    y, pre = e.center_and_pre(w, x, q)
    calc = lambda u: e.shifted(w, x, q, pre, u-s)
    if method == "inside":
        d = .75*np.minimum(s-t, m-s)
        lo, hi = calc(s-d), calc(s+d)
        a = y + ((s-t)/d)[:, None]*(lo-y)
        b = y + ((m-s)/d)[:, None]*(hi-y)
        prob, ops = e.integrate([a, y, b], t, s, m, p, q)
        return prob, ops+e.SAMPLE_OPS+2*e.replay_cost(q)+64
    k = int(method[1:])
    knots = ndtri(np.linspace(ndtr(t), ndtr(m), k))
    knots[0], knots[k//2], knots[-1] = t, s, m
    vals = np.stack([calc(u) if j != k//2 else y for j, u in enumerate(knots)])
    prob, ops = many(knots, vals, p, q)
    return prob, ops+e.SAMPLE_OPS+(k-1)*e.replay_cost(q)+(k+2)*10


def measure(w, i):
    start = time.perf_counter()
    x, p, q, r, s = (v[:REPS*e.F] for v in e.design(i, root=e.REPEAT, reps=2))
    x[np.arange(len(x)), q] = s
    prepared = x, p, q, r
    clock = [time.perf_counter()-start]
    means, variance, cost = [], [], []
    for name in METHODS:
        start = time.perf_counter()
        if name == "lattice":
            a, c = [], []
            for grid in GRIDS:
                ev, work = e.direct(w, *e.canonical(*grid))
                a.append(e.MASS*ev.mean())
                c.append(e.SETUP+work.sum()+len(ev)*e.GRID_LINE)
            means.append(a)
            variance.append(np.zeros(len(a)))
            cost.append(c)
        else:
            if name in ("G", "near"):
                ev, work = e.project(w, *prepared, "gate" if name == "G" else name)
            elif name == "U":
                ev, work = local(w, *prepared)
            elif name == "S3":
                ev, work = e.secant(w, *prepared)
            else:
                ev, work = secants(w, *prepared, name)
            size = np.minimum(e.F, LEVELS*e.F).astype(int)
            rate = e.MASS*ev.reshape(REPS, e.F).cumsum(1)[:, size-1]/size
            charged = (work+e.RANDOM_LINE).reshape(REPS, e.F).cumsum(1)[:, size-1]
            means.append(rate.mean(0))
            variance.append(rate.var(0, ddof=1))
            cost.append(e.SETUP+charged.mean(0)*np.maximum(LEVELS, 1))
        clock.append(time.perf_counter()-start)
    cost = np.array(cost)
    assert (cost[:, 0] < BUDGETS[0]).all() and (cost[:, -1] > BUDGETS[-1]).all()
    assert np.all(np.diff(cost, axis=1) > 0)
    return dict(avg=np.array(means), var=np.array(variance), work=cost, times=np.array(clock))


def run(b):
    start = time.perf_counter()
    for grid in GRIDS:
        e.canonical(*grid)
    samples = []
    for j, models in enumerate(weights(b)):
        i = b*COPIES+j
        rows = [measure(w, i) for w in models[1:]]
        for s, w in enumerate(models[1:]):
            hits, work, num = e.reference(w, 10000+i, s)
            rows[s].update(hits=hits, iid_work=work, iid_n=num)
        samples.append(rows)
    raw = {k: np.array([[a[k] for a in row] for row in samples]) for k in samples[0][0]}
    assert all(np.isfinite(v).all() for v in raw.values())
    total = [time.process_time(), time.perf_counter()-start, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("stress_"+NAMES[b]+".npz"), **raw, total=total)
    print("Stress", NAMES[b], "CPU_s wall_s peak_KiB", *total, flush=True)


def results(data, wt, name):
    w = wt/wt.sum(1, keepdims=True)
    mu = data["hits"].sum(1)/e.N_REF
    noise = mu*(1-mu)/(e.N_REF-1)
    iid_cost = (w @ data["iid_work"])/(w @ data["iid_n"])+e.IID_LINE
    iid_var = w @ (mu*(e.MASS-mu)+noise)
    work = mean(w, data["work"])
    var = data["var"]
    delta = data["avg"]-mu[:, None, None]
    bias2 = delta**2-noise[:, None, None]-var/REPS
    loss = mean(w, bias2+var/np.maximum(1, LEVELS))
    if name == "all":
        print("Stress decomposition mean truth, between-copy SD_pm", 1e6*mu.mean(),
              1e6*np.sqrt(mu.var(ddof=1)-noise.mean()))
        for j, k in enumerate(METHODS):
            if k == "lattice":
                continue
            print("Full", name, k, "ops mean bias_pm rmsBias_pm layoutSD_pm",
                  round(work[0, j, 2]), round(1e6*delta[:, j, 2].mean(), 3),
                  round(1e6*np.sqrt(bias2[:, j, 2].mean()), 3), round(1e6*np.sqrt(var[:, j, 2].mean()), 3))
        print("Stress warm wall ms per 16 blocks, design and methods (lattice all grids)",
              *np.round(1000*data["times"].mean(0), 3))
    for budget in BUDGETS:
        risk = mix(work, loss, budget)[0]
        iid = iid_var*iid_cost/(budget-e.SETUP)
        print("StressRisk", name, budget, show(*(risk.T/iid)))
        if name == "all":
            print("StressRatio", name, budget, show(*(risk[:, 0]/v for v in risk.T[1:])))


def report():
    print("Exploratory after primary results. Raw E. Same weights, fresh PCG64 [", e.REPEAT,
          ",i] randomized layouts, fresh 2^19 Gaussian refs [", e.TRUTH,
          ",10000+i,s]. Deterministic lattice coordinates reused. Pointwise bootstraps as before.")
    print("U=largest local projected U without suffix scoring. inside=secant at median +/-d linearly "
          "extended to T,M. S5/S9 knots uniform in conditional CDF. All secants clip q-win regions "
          "by both inverse edits, then by old winning class. 16 independent blocks of 352. "
          "Expected MSE for m full blocks = (mean-ref)^2-refNoise-s²/16+s²/m. Partial blocks use "
          "their own moments. Adjacent cost mixing only. Grid sizes", LEVELS, GRIDS)
    print("StressRisk | base budget ratio to conditional analytic iid, order", *METHODS,
          ". StressRatio G divided by others. Between-copy SD descriptive, no probability advice.")
    data = []
    for name in NAMES:
        with np.load(HERE/("stress_"+name+".npz")) as z:
            print("Stress", name, "CPU_s wall_s peak_KiB", *z["total"])
            data.append({k: z[k] for k in z.files if k != "total"})
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    bs = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float)
    for s in range(2):
        print("Stress sigma", SIGMAS[s+1])
        for b, name in enumerate((*NAMES, "all")):
            sl = slice(None) if name == "all" else slice(b, b+1)
            raw = {k: np.concatenate([v[k][:, s] for v in data[sl]]) for k in data[0]}
            results(raw, bs[:, sl].reshape(B+1, -1), name)
    print("Stress report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


def check():
    from az.model import load, noisy
    y = np.full((3, 1, 10), -2.)
    y[:, 0, 0], y[:, 0, 1] = [.01, -1., .01], 0.
    assert many(np.arange(3.)[:, None], y, np.array([2]), np.array([0]))[0][0] == 0
    print("PASS empty intersection. Initial audit s2 failed on integer dtype from empty bincount "
          "in a 352-line timing batch. Double accumulation, all full design scores rechecked.")
    rng = np.random.default_rng(20219)
    n = 8192
    t, b, m = np.sort(rng.standard_normal((3, n)), axis=0)
    p = rng.integers(2, 10, n)
    q = np.zeros(n, int)
    vals = rng.standard_normal((3, n, 10))
    vals[:, :, 0] += np.array([4., -2., 4.])[:, None]
    expected = e.integrate(vals, t, b, m, p, q)[0]
    for k in (2, 3, 5):
        split = lambda a, h: np.concatenate([np.linspace(a[0], a[1], h)[:-1], np.linspace(a[1], a[2], h)])
        knots, y = split([t, b, m], k), split(vals, k)
        prob = many(knots, y, p, q)[0]
        np.testing.assert_allclose(prob, expected, atol=1e-9)
    assert (expected > 0).sum() > 50
    w = noisy(load("s1"), .004, 1, 900733)[0]
    data = measure(w, 120015)
    assert np.isfinite(data["avg"]).all()
    print("PASS 8192 affine dip cases subdivided on 3/5/9 knots vs original. "
          "Excluded s1 full design wall_s", sum(data["times"]), "CPU_s peak_KiB",
          time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        check()
    elif sys.argv[1] == "--report":
        report()
    else:
        run(int(sys.argv[1]))
