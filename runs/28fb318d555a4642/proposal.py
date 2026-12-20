"""One learned gap density for every target network, no target calibration."""
import sys
from time import process_time

import numpy as np

from design import (CAPS, DONORS, HERE, N, R, TEST, TMP, batch_lines, h, histories, make_grid,
                    panel, field, prefix, schedule_control, solve)
from align import base_rows
from moments import group, stack
from score import load, show

TUNE = DONORS + TEST
EVAL = list(range(96, 112))
QUADRATIC = list(range(144, 160))
METHOD = ("flat", "stock", "iid", "across", "within")
SIGMA = (.002, .004)
PAIRS = ((1, 512), (8, 256))
EDGES = np.linspace(0, 1, 33)**1.5


def targets(x, y):
    """Unbiased split estimates, each column a physical gap bin."""
    n = x.shape[-1]
    bins = np.searchsorted(EDGES, x, side="right")-1
    w = np.diff(EDGES)
    sec = np.bincount(bins.ravel(), (y*y).ravel(), len(w))/(x.size*w)
    ix = bins + len(w)*np.arange(R*2).reshape(R, 2, 1)
    a = np.bincount(ix.ravel(), y.ravel(), R*2*len(w)).reshape(R, 2, -1)/(n*w)
    own = np.prod(a, axis=1).mean(0)
    across = (R*np.prod(a.mean(0), axis=0)-own)/(R-1)
    return np.array([sec, sec-across, sec-own])


def train():
    estimates = []
    for i in TUNE:
        x = histories(i)[..., 1]
        with np.load(TMP/f"rows-{i}-1.0.npz") as z:
            estimates.append(targets(x, z["f"]))
    mean = np.mean(estimates, axis=0)
    assert np.all(mean > 0)
    density = np.sqrt(mean)
    density /= (density @ np.diff(EDGES))[:, None]
    return dict(density=density, moment=mean)


def integral(u, idx, mode, fit):
    if mode < 2:
        return make_grid(u, idx, (1., h.POWER)[mode])
    if mode == 5:
        v = u.copy()
        a = u[..., 1]
        v[..., 1] = a*(1+a)/2
        return make_grid(v, idx, 1.)._replace(tilt=(.5+a).ravel())
    density = fit["density"][mode-2]
    cdf = np.r_[0., np.cumsum(density*np.diff(EDGES))]
    cdf[-1] = 1.
    a = u[..., 1]
    ix = np.searchsorted(cdf, a, side="right")-1
    tilt = 1/density[ix]
    v = u.copy()
    v[..., 1] = EDGES[ix] + (a-cdf[ix])*tilt
    g = make_grid(v, idx, 1.)
    return g._replace(tilt=tilt.ravel())


def weights(i):
    base = panel.terminals()[i]
    a = np.random.default_rng(5520100+i).normal(size=432)
    return [field.unpack(base+s*a, 16, 10) for s in SIGMA]


def predict(i, fit, n=256):
    family = weights(i)
    u = histories(i, n, 5526200)
    idx = np.repeat(h.ROLES, n*2, axis=0)
    res = np.empty((len(SIGMA), len(METHOD), 3))
    for j in range(len(METHOD)):
        grid = integral(u, idx, j, fit)
        for k, w in enumerate(family):
            f = solve(w, grid)[0].sum(1).reshape(R, 2, n)
            for d, (m, _) in enumerate(PAIRS):
                risk, _ = group(u, f, m)
                res[k, j, d] = risk["nested"]/(R*m)
            res[k, j, -1] = risk["iid"]
    return res


def test(i, fit, pilot=False, quadratic=False):
    family = weights(i)
    runs = {}
    modes = (1, 4, 5) if quadratic else range(len(METHOD))
    seed = 5527500 if quadratic else 5526100
    for m, count in (((8, 192),) if quadratic else PAIRS):
        if pilot:
            count = 8
        rng = np.random.default_rng([seed+i, m])
        res = np.empty((len(SIGMA), len(modes), count, 2))
        for start in range(0, count, 32):
            a = min(32, count-start)
            u, role = base_rows(a, np.full(8, m), rng)
            idx = h.ROLES[role]
            for j, mode in enumerate(modes):
                grid = integral(u, idx, mode, fit)
                for k, w in enumerate(family):
                    e, price = solve(w, grid)
                    res[k, j, start:start+a, 0] = e.sum(1).reshape(a, -1).mean(1)
                    res[k, j, start:start+a, 1] = price.reshape(a, -1).sum(1)+h.SETUP+h.LINE*R*m
        runs[f"m{m}"] = res
    return runs


def stronger(i, n=256):
    w = weights(i)[1]
    vals = {}
    for cap in CAPS:
        rng = np.random.default_rng([5526400+i, cap])
        reps = schedule_control(cap)+1
        vals[f"b{cap}"] = np.concatenate([
            prefix(w, batch_lines(rng, reps, k), k, cap)
            for k in (min(32, n-s) for s in range(0, n, 32))])
    return vals


def score(fc, z):
    print("\nOne histogram per proposal, no target-specific fits. Training indices 0..7,32..47.")
    print("density bins physical x", *EDGES.round(6))
    for name, d in zip(METHOD[2:], fc["density"]):
        print(f"{name:9}", *d.round(5))
    print("training integrated limiting objectives, columns flat, stock, iid, across, within")
    t = np.diff(EDGES**1.2)*1.25/1.2
    charges = np.vstack([np.diff(EDGES), t, np.diff(EDGES)/fc["density"]])
    print((fc["moment"] @ charges.T).round(7))
    print("Learners 2160096..111. Complete risks x1e6, observed/predicted, relative to stock, price.")
    comp = {}
    for j, (m, count) in enumerate(PAIRS):
        obs = z[f"m{m}"]
        v = np.var(obs[..., 0], -1, ddof=1)
        pred = fc["values"][..., j]
        print("m", m, "N layouts", count)
        for k, scale in enumerate(SIGMA):
            for name, a in zip(METHOD, range(len(METHOD))):
                print(scale, name, *(round(x, 6) for x in
                      (pred[:, k, a].mean()*1e6, v[:, k, a].mean()*1e6,
                       v[:, k, a].sum()/pred[:, k, a].sum(), v[:, k, a].sum()/v[:, k, 1].sum(),
                       obs[:, k, a, :, 1].mean())))
        for a, b in [(4, 2), (4, 1), (3, 1), (1, 0)]:
            comp[f"m{m} {METHOD[a]}/{METHOD[b]}"] = v[:, :, a].mean(1), v[:, :, b].mean(1)
    show(comp, 5528300)
    print("Auxiliary uniform ceiling with stop, 256 draws on original learners. Compare strict MSE.")
    original = load(HERE/"trial.npz")
    terms = {}
    for cap in CAPS:
        def mse(a):
            d = a[..., 1]-a[..., 0]
            return a[..., 1].var(1, ddof=1)+d.mean(1)**2-d.var(1, ddof=1)/d.shape[1]
        v = z[f"b{cap}"]
        est = mse(v)
        print(cap, "count", schedule_control(cap)[0]+1, "stop frac", (v[..., 3]<1).mean(),
              "mean paid", v[..., 2].mean(), "MSE x1e6", est.mean()*1e6)
        terms[f"{cap} variable/ceil"] = mse(original[f"b{cap}-0"]), est
        terms[f"{cap} floor/ceil"] = mse(original[f"b{cap}-1"]), est
    show(terms, 5528301)


def simple_report(z):
    a = z["m8"]
    v = a[..., 0].var(-1, ddof=1)
    print("\nQuadratic transfer i=144..159. Stock, histogram within, quadratic. 192 layouts, m=8.")
    for k, scale in enumerate(SIGMA):
        print(scale, "variances x1e6", *(v[:, k].mean(0)*1e6).round(6),
              "mean active charge", *a[:, k, ..., 1].mean((0, 2)).round(1))
    s, w, q = v.mean(1).T
    show({"quadratic / stock": (q, s), "quadratic / within": (q, w),
          "within / stock": (w, s)}, 5528600)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == "pilot":
        fit = train()
        print("proposals", fit["density"].round(3), flush=True)
        res = predict(2, fit, 32)
        obs = test(2, fit, True)
        extra = stronger(2, 4)
        np.testing.assert_allclose(fit["density"] @ np.diff(EDGES), 1., atol=1e-12)
        assert np.isfinite(res).all() and all(np.isfinite(x).all() for x in (*obs.values(), *extra.values()))
        print("finite", res.shape)
    elif cmd == "forecast":
        fit = train()
        out = []
        for i in EVAL:
            out.append(predict(i, fit))
            print("density forecast", i, round(process_time(), 3), flush=True)
        np.savez(TMP/"proposal-forecast.npz", **fit, values=np.stack(out))
    elif cmd == "test":
        fit = load(HERE/"proposal-forecast.npz")
        for i in (map(int, sys.argv[2:]) if sys.argv[2:] else EVAL):
            j = TEST[EVAL.index(i)]
            np.savez(TMP/f"proposal-{i}.npz", **test(i, fit), **stronger(j))
            print("density layouts", i, j, round(process_time(), 3), flush=True)
    elif cmd == "pack":
        z = stack([load(TMP/f"proposal-{i}.npz") for i in EVAL])
        np.savez_compressed(TMP/"proposal-test.npz", **z)
    elif cmd == "simple-pilot":
        z = test(2, load(HERE/"proposal-forecast.npz"), pilot=True, quadratic=True)
        a = np.linspace(0, 1, 1001)
        np.testing.assert_allclose(np.sqrt(.25+a*(1+a)), a+.5, atol=1e-14)
        assert np.isfinite(z["m8"]).all()
        print("paired quadratic pilot", z["m8"].shape)
    elif cmd == "simple":
        fit = load(HERE/"proposal-forecast.npz")
        for i in (map(int, sys.argv[2:]) if sys.argv[2:] else QUADRATIC):
            np.savez(TMP/f"quad-{i}.npz", **test(i, fit, quadratic=True))
            print("quadratic", i, round(process_time(), 3), flush=True)
    elif cmd == "simple-pack":
        z = stack([load(TMP/f"quad-{i}.npz") for i in QUADRATIC])
        np.savez_compressed(TMP/"quadratic.npz", **z)
    elif cmd == "score":
        score(load(HERE/"proposal-forecast.npz"), load(HERE/"proposal-test.npz"))
        simple_report(load(HERE/"quadratic.npz"))
