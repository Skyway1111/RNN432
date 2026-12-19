"""Same projected estimator with active prefixes removed. Independent numerical line checks."""
import resource
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri

import estimate as e
from measure import forward
from report import B, mean, mix, show
from stress import BUDGETS, LEVELS, REPS, secants
from trial import BOOT, COPIES, HERE, NAMES, SIGMAS, weights

GRID = 4096


def fast(w, x0, p, q, r, inspect=False):
    order = q.argsort()
    x, p, q, r = [a[order] for a in (x0, p, q, r)]
    n = np.arange(len(q))
    t, s, m = [x[n, a] for a in (r, q, p)]
    d = .75*np.minimum(s-t, m-s)
    z, v, u = np.zeros((3, len(x), 10, 16))
    h = np.zeros((len(x), 16))
    earliest = np.full(len(x), 10)
    old = 0
    for step, end in enumerate(np.bincount(q, minlength=10).cumsum()):
        h = h @ w.Wh.T + x[:, step, None]*w.Wi
        z[:, step] = h
        h = np.maximum(0, h)
        if old:
            v[:old, step] = (v[:old, step-1]*(z[:old, step-1] > 0)) @ w.Wh.T
        v[old:end, step] = w.Wi
        local = .5*np.maximum(0, d[:end, None]*abs(v[:end, step])-abs(z[:end, step]))
        u[:end, step] = local
        earliest[:end] = np.where((earliest[:end] == 10) & (local > 0).any(1), step, earliest[:end])
        old = end
    perm = earliest.argsort()
    stop = np.bincount(earliest, minlength=11).cumsum()
    active = perm[:stop[9]]
    slots = np.arange(10)
    rival = np.where((slots < p[active, None]) & (slots != q[active, None]), x[active], -np.inf).argmax(1)
    grad = w.Wo[q[active]]-w.Wo[rival]
    best, site = np.zeros(len(x)), np.zeros(len(x), dtype=int)
    for step in range(9, -1, -1):
        ids = perm[:stop[step]]
        c = grad*u[ids, step]
        j = c.argmax(1)
        score = c[np.arange(len(ids)), j]
        chosen = score >= best[ids]
        best[ids[chosen]] = score[chosen]
        site[ids[chosen]] = 16*step+j[chosen]
        if step:
            count = stop[step-1]
            grad = (grad[:count]*(z[ids[:count], step] > 0)) @ w.Wh
    # No positive hinge means a single affine projection. Two disjoint wins are impossible.
    work = e.SAMPLE_OPS-160 + e.replay_cost(q)-160 + 112*(10-q) + 200
    work[active] += 272*(9-earliest[active])+32
    ans = np.zeros(len(x))
    ix = np.flatnonzero(best > 0)
    layer, unit = divmod(site[ix], 16)
    vel = v[ix, layer, unit]
    start = z[ix, layer, unit]
    b = s[ix]-start/vel
    delta = np.stack([t[ix], b, m[ix]])-s[ix]
    mask = z[ix] > 0
    gain = e.suffix(w, np.eye(16)[unit], layer, lambda a, i, j: a*mask[i, j])
    deriv = (v[ix, -1]*mask[:, -1]) @ w.Wo.T
    extra = np.maximum(0, -np.sign(start)*(start+vel*delta))
    y = h[ix] @ w.Wo.T+deriv*delta[..., None]+gain*extra[..., None]
    prob, interval = e.integrate(y, t[ix], b, m[ix], p[ix], q[ix])
    work[ix] += (4*160+(9-layer)*272+interval).astype(int)
    ans[ix] = prob
    if inspect:
        # A different implementation: simulate frozen masks everywhere except the fixed selected site.
        row = np.arange(len(ix))
        held = np.zeros((3, len(ix), 16))
        for j in range(10):
            a = held @ w.Wh.T + (x[ix, j]+delta*(q[ix] == j))[..., None]*w.Wi
            held = a*mask[:, j]
            sel = row[layer == j]
            held[:, sel, unit[sel]] = np.maximum(a[:, sel, unit[sel]], 0)
        np.testing.assert_allclose(held @ w.Wo.T, y, atol=1e-8)
    inverse = order.argsort()
    if inspect:
        return ans[inverse], work[inverse], dense(np.stack([t[ix], b, m[ix]]), y, p[ix], q[ix], prob)
    return ans[inverse], work[inverse]


def dense(knots, y, p, q, expected):
    """Midpoint Gaussian-CDF grid with direct interpolation and full classification."""
    worst = 0.
    for j in range(len(p)):
        a, b = knots[0, j], knots[-1, j]
        x = ndtri(ndtr(a)+(ndtr(b)-ndtr(a))*(np.arange(GRID)+.5)/GRID)
        d = .75*np.minimum(x-a, b-x)
        values = np.stack([x, x-d, x+d])
        k, l, r = np.stack([np.interp(values, knots[:, j], col) for col in y[:, j].T]).argmax(0)
        prob = np.mean((k < p[j]) & (k != q[j]) & (l == q[j]) & (r == q[j]))
        worst = max(worst, abs(prob-expected[j]))
    assert worst < 8/GRID
    return len(p), int((expected > 0).sum()), worst


def check(w, x, p, q, r):
    n = np.arange(len(x))
    y, work, kg = fast(w, x, p, q, r, inspect=True)
    ref, _ = e.project(w, x, p, q, r, "gate")
    np.testing.assert_allclose(y, ref, atol=1e-10)
    t, m = x[n, r], x[n, p]
    grid = ndtri(np.linspace(ndtr(t), ndtr(m), 5))
    inputs = np.stack([x]*5)
    inputs[:, n, q] = grid
    vals = forward(w, inputs.reshape(-1, 10)).reshape(5, -1, 10)
    s5 = secants(w, x, p, q, r, "S5")[0]
    return kg, dense(grid, vals, p, q, s5)


def run(b):
    start = time.perf_counter()
    name = NAMES[b]
    with np.load(HERE/("stress_"+name+".npz")) as z:
        avg, var = z["avg"], z["var"]
    checks, times, costs = [], [], []
    for j, models in enumerate(weights(b)):
        x, p, q, r, s = (v[:REPS*e.F] for v in e.design(b*COPIES+j, root=e.REPEAT, reps=2))
        x[np.arange(len(x)), q] = s
        args = tuple(v[:e.F] for v in (x, p, q, r))
        for i, w in enumerate(models[1:]):
            if j == 0:
                checks.append(check(w, *args))
            tic = time.perf_counter()
            fast(w, *args)
            mid = time.perf_counter()
            secants(w, *args, "S5")
            times.append([mid-tic, time.perf_counter()-mid])
            ev, work = fast(w, x, p, q, r)
            size = np.minimum(e.F, LEVELS*e.F).astype(int)
            rate = e.MASS*ev.reshape(REPS, e.F).cumsum(1)[:, size-1]/size
            charged = (work+e.RANDOM_LINE).reshape(REPS, e.F).cumsum(1)[:, size-1]
            np.testing.assert_allclose(rate.mean(0), avg[j, i, 0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(rate.var(0, ddof=1), var[j, i, 0], rtol=0, atol=1e-14)
            costs.append(e.SETUP+charged.mean(0)*np.maximum(LEVELS, 1))
    total = [time.process_time(), time.perf_counter()-start, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("audit_"+name+".npz"), times=times, checks=checks, total=total,
                        costs=np.array(costs).reshape(COPIES, 2, -1))
    print("Audit", name, "CPU_s wall_s peak_KiB", *total, flush=True)


def repeat():
    from stress import measure
    start = time.perf_counter()
    for b, name in enumerate(NAMES):
        with np.load(HERE/("stress_"+name+".npz")) as saved:
            raw = {k: saved[k] for k in ("avg", "var", "work")}
        for j, models in enumerate(weights(b)):
            for s, w in enumerate(models[1:]):
                observed = measure(w, b*COPIES+j)
                for key in raw:
                    np.testing.assert_array_equal(observed[key], raw[key][j, s])
        print("Recheck full design PASS", name, "48 pairs all 8 methods means, variances and ops", flush=True)
    print("Design replay CPU_s wall_s peak_KiB", time.process_time(), time.perf_counter()-start,
          resource.getrusage(0).ru_maxrss)


def report():
    print("Exploratory same estimator, optimized work. Tangent only from q. Backward only to earliest "
          "possible hinge; skip readout and region integration if no positive hinge. Charge 2720 center, "
          "256*(9-q)+144*(10-q) for tangent and scoring, 200 ordering/indexing, 272*(9-firstLayer)+32 "
          "if any hinge; active lines add 640+272*(9-siteLayer)+intersection cost. Same 600 per context "
          "and 9000 setup. Check all 16-block moments match the original. Warm timings exclude layout.")
    data, times, checked = [], [], []
    for name in NAMES:
        with np.load(HERE/("audit_"+name+".npz")) as a, np.load(HERE/("stress_"+name+".npz")) as z:
            methods = [0, 5, 7]
            item = {k: z[k][:, :, methods] for k in ("avg", "var", "work")}
            item["work"][:, :, 0] = a["costs"]
            item.update({k: z[k] for k in ("hits", "iid_work", "iid_n")})
            data.append(item)
            times.append(a["times"])
            checked.append(a["checks"])
            print("Audit", name, "CPU_s wall_s peak_KiB", *a["total"])
    print("Warm median ms/352 lines fast G S5", np.median(np.concatenate(times), 0)*1000)
    check = np.concatenate(checked)
    print("Independent masked G and S5 direct trajectories, 4096-point CDF integration. Active and "
          "positive lines", check[:, :, :2].sum(0).tolist(), "max abs grid discrepancy", check[:, :, 2].max(0))
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    bs = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float)
    print("Fast | sigma base budget mean G ops/352 then ratios G/iid G/S5 G/lattice")
    for s, sigma in enumerate(SIGMAS[1:]):
        for b, name in enumerate((*NAMES, "all")):
            sl = slice(None) if name == "all" else slice(b, b+1)
            wt = bs[:, sl].reshape(B+1, -1)
            wt = wt/wt.sum(1, keepdims=True)
            values = {k: np.concatenate([v[k][:, s] for v in data[sl]]) for k in data[0]}
            mu = values["hits"].sum(1)/e.N_REF
            noise = mu*(1-mu)/(e.N_REF-1)
            cost = mean(wt, values["work"])
            risk = (values["avg"]-mu[:, None, None])**2-noise[:, None, None]
            risk += values["var"]*(1/np.maximum(LEVELS, 1)-1/REPS)
            risk = mean(wt, risk)
            ic = (wt @ values["iid_work"])/(wt @ values["iid_n"])+e.IID_LINE
            iv = wt @ (mu*(e.MASS-mu)+noise)
            for budget in BUDGETS:
                g, z, l = mix(cost, risk, budget)[0].T
                print("Fast", sigma, name, budget, round(cost[0, 0, 2]),
                      show(g/(iv*ic/(budget-e.SETUP)), g/z, g/l))
    print("Audit report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    elif sys.argv[1] == "--repeat":
        repeat()
    elif sys.argv[1] == "--check":
        from az.model import load, noisy
        w = noisy(load("s1"), .004, 1, 900733)[0]
        x, p, q, r, s = [v[:e.F] for v in e.design(120015, root=318211, reps=1)]
        x[np.arange(e.F), q] = s
        check(w, x, p, q, r)
        print("PASS development gate equivalence and independent line checks. CPU_s peak_KiB",
              time.process_time(), resource.getrusage(0).ru_maxrss)
    else:
        run(int(sys.argv[1]))
