"""Exploratory intervention. Reorder the upper coordinates inside each coarse bin."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr

from design import (CAPS, DONORS, HERE, LAYOUTS, R, TMP, h, histories,
                    learner, make_grid, prefix, solve)
from moments import group, label_projection, stack
from score import load, show

FRESH = list(range(48, 64))
BASE, VARIABLE = np.ones(8, int), h.schedule(CAPS[0], h.GC)
MODES = ("identity", "donor", "actual", "mean", "band", "sham", "dense", "sign", "order", "gap")
VARIABLE_MODES = ("identity", "donor", "actual", "mean", "dense")
BINS = 8


def profile(u, f):
    """Role by upper axis by bin, centered. IID covariance or balanced exact means."""
    n = f.shape[1]
    y = (f-f.mean(1, keepdims=True))/n
    z = np.empty((R, 3, BINS))
    for d in range(3):
        ix = (BINS*u[..., d]).astype(int) + np.arange(R)[:, None]*BINS
        z[:, d] = np.bincount(ix.ravel(), y.ravel(), minlength=BINS*R).reshape(R, BINS)*BINS
    return z


def donor_template():
    responses = []
    for i in DONORS:
        with np.load(TMP / f"rows-{i}-{h.POWER}.npz") as z:
            f = z["f"].reshape(R, -1)
        u = histories(i).reshape(R, -1, 10)
        responses.append(profile(u, f))
    return np.mean(responses, axis=0)


def common_mean(g):
    """Given fourth, average one fourth-place input with six truncated normals."""
    x = g.x.copy()
    q = x[np.arange(len(x)), g.idx[:, 2]]
    lower = (q - 6*np.exp(-.5*q**2)/np.sqrt(2*np.pi)/ndtr(q))/7
    keep = np.zeros_like(x, dtype=bool)
    keep[np.arange(len(x))[:, None], g.idx] = True
    x = np.where(keep, x, lower[:, None])
    return g._replace(x=x)


def probe(w, u, mean=False):
    g = make_grid(u, np.repeat(h.ROLES, u.shape[1], axis=0), h.POWER)
    e, cost = solve(w, common_mean(g) if mean else g)
    return e.reshape(R, -1, 3), h.SETUP+h.LINE*len(e)+cost.sum()


def tables(i, w, donor):
    rng = np.random.default_rng(5524000+i)
    ix = np.arange(BINS**2)
    a, b = np.divmod(ix, BINS)
    oa = np.stack([a, b, (a+b) % BINS], axis=1)
    u = rng.random((R, len(ix), 10))
    for j in range(3):
        perms = rng.permuted(np.broadcast_to(np.arange(BINS), (R, BINS)), axis=1)
        u[..., j] = (perms[:, oa[:, j]] + .5)/BINS
    costs = dict.fromkeys(MODES, 0.)
    e, costs["actual"] = probe(w, u)
    actual = profile(u, e.sum(2))
    c, _ = label_projection(3*e.mean(1), BINS, h.POWER)
    band = c[:, :, :3].transpose(0, 2, 1)
    e, costs["mean"] = probe(w, u, True)
    mean = profile(u, e.sum(2))
    grid = np.full((R, 6, 10), .5)
    for j in range(3):
        grid[:, 2*j:2*j+2, j] = [.1875, .8125]
    e, costs["sign"] = probe(w, grid, True)
    sign = np.diff(e.sum(2).reshape(R, 3, 2), axis=-1) * np.arange(BINS)
    rng = np.random.default_rng(5524100+i)
    u = rng.random((R, 1024, 10))
    e, costs["dense"] = probe(w, u)
    dense = profile(u, e.sum(2))
    identity = np.broadcast_to(np.arange(BINS), actual.shape)
    order = identity.copy()
    reverse = h.ROLES[:, 0] > h.ROLES[:, 1]
    order[reverse, 2] = np.arange(BINS)[::-1]
    gap = identity.astype(float)
    gap[:, 1] = actual[:, 1]
    sham = np.zeros_like(actual)
    for k in range(8):
        use = h.BASE_K == k
        sham[use] = np.roll(actual[use], 1, axis=0)
    for key in ("band", "gap", "sham"):
        costs[key] = costs["actual"]
    return dict(identity=identity, donor=donor, actual=actual, mean=mean, band=band,
                sham=sham, dense=dense, sign=sign, order=order, gap=gap), costs


def permutations(t, reps):
    ans = {}
    for mode in (MODES if np.array_equal(reps, BASE) else VARIABLE_MODES):
        z = np.empty((R, 3, BINS), dtype=int)
        for m in np.unique(reps):
            ix = reps[h.BASE_K] == m
            s = t[mode][ix].reshape(-1, 3, m, BINS//m)
            order = np.argsort(s, axis=-1, kind="stable")
            order += np.arange(m)[None, None, :, None]*(BINS//m)
            z[ix] = order.reshape(-1, 3, BINS)
        ans[mode] = z
    return ans


def predict(u, f, reps, perms):
    estimates = np.zeros(len(perms))
    bound = 0.
    for m in np.unique(reps):
        ix = reps[h.BASE_K] == m
        l = ix.sum()
        q = l*m
        assert q % BINS == 0
        base, report = group(u[ix], f[ix], int(m))
        scale = l/(R**2*m)
        estimates += base['nested']*scale
        bound += report["remainder"]*scale
        n = f.shape[-1]
        y = (f[ix] - f[ix].mean(-1, keepdims=True))/(n-1)
        for j in range(3):
            ind = (u[ix, ..., j]*q).astype(int) + q*np.arange(2*l).reshape(l, 2, 1)
            v = np.bincount(ind.ravel(), y.ravel(), minlength=2*l*q).reshape(l, 2, BINS, -1)*q
            src = np.mean(np.prod(v.mean(0), axis=0))
            for hidx, p in enumerate(perms.values()):
                w = np.take_along_axis(v, p[ix, None, j, :, None], axis=2)
                dst = np.mean(np.prod(w.mean(0), axis=0))
                estimates[hidx] -= scale * l/(l-1)*(dst-src)
    return estimates, bound


def calibrate(i, donor, n=1024):
    w = learner(i)
    t, costs = tables(i, w, donor)
    u = histories(i, n, 5524200)
    e, _ = probe(w, u.reshape(R, -1, 10))
    f = e.sum(2).reshape(R, 2, n)
    out = dict(setup=np.array([costs[name] for name in MODES]))
    for s, reps in enumerate((BASE, VARIABLE)):
        perms = permutations(t, reps)
        out[f"map{s}"] = np.stack(list(perms.values())).astype(np.uint8)
        out[f"pred{s}"], out[f"bound{s}"] = predict(u, f, reps, perms)
    return out


def base_rows(count, reps, rng):
    """Stratify then randomly schedule each visit round as in hybrid.lines."""
    us, ids, order = [], [], []
    for m in np.unique(reps):
        ix = np.flatnonzero(reps[h.BASE_K] == m)
        l = len(ix)
        shape = count, l, m, 10
        bins = np.broadcast_to(np.arange(m)[None, None, :, None], shape)
        subs = rng.permuted(np.broadcast_to(np.arange(l)[None, :, None, None], shape), axis=1)
        v = rng.permuted((bins + (subs + rng.random(shape))/l)/m, axis=2)
        us.append(v.reshape(count, -1, 10))
        ids.append(np.repeat(ix, m))
        order.append(((np.arange(m)+rng.random(shape[:-1]))/m).reshape(count, -1))
    ind = np.argsort(np.concatenate(order, 1), axis=1)
    role = np.concatenate(ids)[ind].ravel()
    u = np.take_along_axis(np.concatenate(us, 1), ind[:, :, None], 1).reshape(-1, 10)
    return u, role


def remap(u, role, table):
    x = u.copy()
    z = u[:, :3]*BINS
    old = z.astype(int)
    new = table[role[:, None], np.arange(3), old]
    x[:, :3] = (new + (z-old))/BINS
    return x


def intervention(i, maps, count=LAYOUTS, seed=5524300):
    w = learner(i)
    result = {}
    for s, reps in enumerate((BASE, VARIABLE)):
        if f"map{s}" not in maps:
            continue
        rng = np.random.default_rng([seed+i, s])
        chunks = []
        for start in range(0, count, 64):
            n = min(count-start, 64)
            u, role = base_rows(n, reps, rng)
            idx = h.ROLES[role]
            weight = 1/reps[h.BASE_K[role]]
            out = []
            for table in maps[f"map{s}"]:
                g = make_grid(remap(u, role, table), idx, h.POWER, weight)
                out.append(prefix(w, g, n, CAPS[0])[:, :5])
            chunks.append(np.stack(out))
        result[f"risk{s}"] = np.concatenate(chunks, 1)
    return result


def score(forecast, obs):
    print("\nExploratory within-coarse reordering. Public i=48..63 .004, paired independent draws.")
    for s, modes in enumerate((MODES, VARIABLE_MODES)):
        print("equal" if s == 0 else "variable", "predicted absolute remainder bound x1e6",
              forecast[f"bound{s}"].mean()*1e6)
        full, cut, paid, done, price = obs[f"risk{s}"].transpose(3, 0, 1, 2)
        v = full.var(-1, ddof=1)
        bias = cut-full
        mse = cut.var(-1, ddof=1) + bias.mean(2)**2 - bias.var(-1, ddof=1)/bias.shape[2]
        pred = forecast[f"pred{s}"]
        print("mode, projected / obs var x1e6, obs/pred, var / identity, strict MSE / identity,",
              "stop frac, paid, setup M (excl sorting), amortization count proxy")
        for k, name in enumerate(modes):
            cost = forecast["setup"][:, MODES.index(name)]
            gain = np.mean(price[:, 0].mean(1)*v[:, 0]-price[:, k].mean(1)*v[:, k])
            price_reps = np.mean(cost*v[:, k])/gain if gain > 0 else np.inf
            print(f"{name:11}", *(round(x, 6) for x in
                  (pred[:, k].mean()*1e6, v[:, k].mean()*1e6, v[:, k].sum()/pred[:, k].sum(),
                   v[:, k].sum()/v[:, 0].sum(), mse[:, k].sum()/mse[:, 0].sum(),
                   np.mean(done[:, k] < 1), paid[:, k].mean(), cost.mean()/1e6, price_reps)))
        contrasts = {f"{name} / identity": (v[:, j], v[:, 0]) for j, name in enumerate(modes) if j}
        contrasts["actual / donor"] = v[:, 2], v[:, 1]
        contrasts["mean / actual"] = v[:, 3], v[:, 2]
        show(contrasts, 5528100+s)
        print("per learner projection and observed ratios to identity for donor, actual, mean, dense")
        for i, row in enumerate(FRESH):
            jj = [modes.index(name) for name in ("donor", "actual", "mean", "dense")]
            print(row, *(pred[i, jj]/pred[i, 0]).round(4), *(v[i, jj]/v[i, 0]).round(4))


if __name__ == '__main__':
    command = sys.argv[1]
    if command == "pilot":
        donor = donor_template()
        t = process_time()
        z = calibrate(3, donor, n=128)
        print("pilot projection", process_time()-t)
        o = intervention(3, z, 16)
        print("pilot paired layouts", process_time()-t)
        for s, reps in enumerate((BASE, VARIABLE)):
            for m in np.unique(reps):
                a = z[f"map{s}"][:, reps[h.BASE_K] == m].reshape(-1, m, 8//m)
                assert np.all(np.sort(a, -1) == np.arange(8).reshape(m, 8//m))
            u, role = base_rows(4, reps, np.random.default_rng(5524400+s))
            assert np.array_equal(remap(u, role, z[f"map{s}"][0]), u)
            for tb in z[f"map{s}"]:
                remapped = remap(u, role, tb)
                assert np.all((0 <= remapped) & (remapped < 1))
                m = reps[h.BASE_K[role]][:, None]
                assert np.array_equal(np.floor(m*u), np.floor(m*remapped))
            assert np.isfinite(o[f"risk{s}"]).all()
    elif command == "forecast":
        donor = donor_template()
        out = []
        for i in FRESH:
            out.append(calibrate(i, donor))
            print("forecast", i, round(process_time(), 3), flush=True)
        np.savez_compressed(TMP/"align-forecast.npz", **stack(out))
    elif command == "test":
        fc = load(HERE/"align-forecast.npz")
        out = []
        for i, learner_id in enumerate(FRESH):
            out.append(intervention(learner_id, {k: v[i] for k, v in fc.items()}))
            print("intervention", learner_id, round(process_time(), 3), flush=True)
        np.savez_compressed(TMP/"align-test.npz", **stack(out))
    elif command == "score":
        score(load(HERE/"align-forecast.npz"), load(HERE/"align-test.npz"))
    else:
        raise ValueError(command)
