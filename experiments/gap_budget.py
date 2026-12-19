"""Winning intervals as the smaller of two rank gaps opens.

Finding: research/angles/gap.md
"""
from functools import cache
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az import panel
from az.estimators import gap, lattice, race_local
from az.field import pack
from az.model import NAMES, SAMPLE_OPS, load, noisy
from az.zoo import checkpoint

DATA = Path(__file__).resolve().parents[1]/"results/experiments/gap_budget.npz"
CAP = np.array(gap.BUDGETS)
HIGH = np.array([14_400_000, 28_800_000, 57_600_000, 100_000_000])
SIGMA = (.002, .004)
METHODS = ("gap", "plain", "straight", "bend", "dense", "frozen", "secant", "lattice")
GROUPS = (*NAMES, "other5", "pool")


def models(key, counts):
    for b in range(len(counts)):
        if key == "main":
            w, seed = load(NAMES[b]), 2060000+b
        elif key == "0":
            w, seed = load(NAMES[b]), 2063000+b
        else:
            w, seed = checkpoint(b, 2**int(key)), 2063100+b
        for s, scale in enumerate(SIGMA):
            for j, m in enumerate(noisy(w, scale, counts.shape[2], seed)):
                ix = b, s, j
                yield ix, m, [2060100, b, j, s] if key == "main" else [2063500, int(key), b, j, s]


def select():
    """Choose one layout by internal stability on development models without references."""
    ws = [gap.pack(w) for sigma in SIGMA for b, name in enumerate(NAMES)
          for w in noisy(load(name), sigma, 12, 2070000+b)]
    seeds = range(2071000, 2071032)
    y = np.array([[[gap._predict(w, *gap.geometry(gap.multiplicity(c), seed), c, gap.LEGACY)[0]
                    for w in ws] for c in CAP] for seed in seeds]).reshape(len(seeds), 4, 2, 6, 12)
    p = y.mean(0)
    err = ((y-p)**2 * (CAP[:, None, None, None]//SAMPLE_OPS)/(p*(1-p))).mean(-1)
    loss = err.mean((1, 2, 3))+.25*err.max((1, 2, 3))
    assert seeds[loss.argmin()] == gap.SEED
    print("Development layout, candidates, chosen, minimum and median loss",
          len(seeds), gap.SEED, round(loss.min(), 6), round(np.median(loss), 6))


@cache
def rules(cap):
    f, r = gap.geometry(gap.multiplicity(cap))
    linear = f.copy()
    linear[:, 21:] = 1
    return [(linear if i == 2 else f, r, int(cap), mode) for i, mode in enumerate(
        (gap.PRIMARY, gap.NO_SPLIT, gap.SECANT, gap.SECANT, gap.DENSE, gap.FROZEN))]


def sparse(w, budget, seed):
    """Give iid the first sign shortcut, skip inactive columns, admit only affordable draws."""
    n = 4608
    while True:
        x = np.random.default_rng(seed).standard_normal((n, 10))
        h = np.maximum(0., x[:, :1]*w.Wi)
        cost = np.full(n, 48+8*32)
        for t in range(1, 10):
            h = np.maximum(0., h@w.Wh.T+x[:, t:t+1]*w.Wi)
            cost += (16 if t < 9 else 10)*(h > 0).sum(1)
        total = 2048+cost.cumsum()
        k = 1+np.searchsorted(total, budget-2512, side="right")
        if k.max() <= n:
            break
        n *= 2
    hits = ((h@w.Wo.T).argmax(1) == x.argsort(1)[:, -2]).cumsum()
    assert np.all((total[k-1] <= budget) & (total[k-1]+2512 > budget))
    return hits[k-1]/k


def conditional(w, f, seed):
    """Independent randomized uniform strata in exp(-3D), two half-panels per orientation."""
    x = np.repeat(f[:, :10], 2, axis=0)
    q = f[:, 10:12].astype(int).ravel()
    p = np.where(f[:, 13:14] > 0, f[:, [11, 10]], f[:, 12:13]).astype(int).ravel()
    j = np.arange(len(x))
    rng = np.random.default_rng(seed)
    for _ in range(2):
        u = (np.arange(64)+rng.random((len(x), 64)))/64
        z = np.repeat(x[:, None, :], 64, axis=1)
        z[j, :, p] = -ndtri(ndtr(-x[j, p])[:, None]*u**(2/3))
        z[j, :, q] = -ndtri(ndtr(-x[j, q])[:, None]*u**(1/3))
        labels, _ = panel.choices(pack(w), z.reshape(-1, 10))
        yield (labels.reshape(u.shape) == q[:, None]).mean(1)


def predict(w, caps, primary, probe):
    raw = gap.pack(w)
    data, rays = [], []
    for cap in caps:
        row = []
        for rule in rules(cap)[:6 if primary else 2]:
            y, stats, z = gap._predict(raw, *rule, probs=probe and cap == CAP[-1])
            if z is not None:
                np.testing.assert_allclose(z.mean(), y, atol=1e-12, rtol=0)
                rays.append(z)
            row.append([y, stats[0]])
        if primary:
            row.append(race_local.solve(w, cap//900000, "secant"))
        row.append(lattice.estimate(w, cap))
        data.append(row)
    return np.array(data), np.array(rays)


def acquire(key, counts, check=False):
    main = key == "main"
    caps = HIGH if key == "0" else CAP
    size = 2**(20 if key in ("main", "0") else 19)
    shape = counts.shape[:-1]
    data = np.empty((*shape, 4, len(METHODS) if main else 3, 2))
    iid = np.empty((*shape, 2, 4)) if main else None
    err = np.empty((*shape[:2], min(shape[2], 128), 8)) if main else None
    for ix, w, ref in models(key, counts):
        b, s, j = ix
        if "--recount" in sys.argv or (j == 0 and (main or check)):
            np.testing.assert_array_equal(panel.reference(w, size, ref, time_major=True), counts[ix])
        probe = main and j < 128
        data[ix], rays = predict(w, caps, main, probe)
        if j == 0:
            for row, cap in zip(data[ix], caps):
                np.testing.assert_array_equal(row[0], gap.estimate(w, cap))
        if not main:
            continue
        iid[ix] = sparse(w, np.stack([data[ix][:, 0, 1], caps]), [2063200, b, j, s])
        if probe:
            f = rules(CAP[-1])[0][0]
            l, r = conditional(w, f, [2060300, b, j, s])
            # Unbiased conditional error and expected model error of one gap per orientation.
            p = counts[ix].sum()/size
            bias2 = (l.mean()-p)*(r.mean()-p)-p*(1-p)/(size-1)
            var = (.5*(l+r)-l*r).mean()/len(l)
            err[ix] = np.r_[((rays-l)*(rays-r)).mean(1), bias2+var, bias2]
    assert np.isfinite(data).all() and np.all(data[..., 0, 1] <= caps)
    return size, data, iid, err


def resample(x, rng):
    """Paired copies across noise scales, budgets and methods within each fixed network."""
    b, s, n, *tail = x.shape
    a = x.swapaxes(1, 2).reshape(b, n, -1)
    z = np.empty((10001, b, a.shape[-1]))
    z[0] = a.mean(1)
    for i in range(1, len(z), 100):
        j = rng.integers(n, size=(100, b, n), dtype=np.int32)
        idx = j+np.arange(100*b).reshape(100, b, 1)*n
        cnt = np.bincount(idx.ravel(), minlength=100*b*n).reshape(100, b, n)
        z[i:i+100] = (cnt.transpose(1, 0, 2)@a).transpose(1, 0, 2)/n
    z = z.reshape(len(z), b, s, *tail)
    return np.concatenate([z, z[:, 1:].mean(1, keepdims=True), z.mean(1, keepdims=True)], 1)


def band(z):
    return "%.4f [%.4f,%.4f]" % (z[0], *panel.interval(z[1:]))


def report(key, counts, size, data, iid, err):
    main = key == "main"
    caps = HIGH if key == "0" else CAP
    p = counts.sum(-1)/size
    v = p*(1-p)*size/(size-1)
    y, cost = np.moveaxis(data, -1, 0)
    mse = (y-p[..., None, None])**2-v[..., None, None]/size
    actual = v[..., None, None]/(cost//SAMPLE_OPS)
    full = v[..., None]/(caps//SAMPLE_OPS)
    print("Panel", key, "models", p.size, "reference rows", size, "caps", caps)
    names = METHODS if main else ("gap", "plain", "lattice")
    print("Noise, method, MSE/iid at full cap and actual spend, overruns, mean ops")
    for s, sigma in enumerate(SIGMA):
        mean = lambda z: z[:, s].mean((0, 1))
        for k, name in enumerate(names):
            m, ops = mean(mse[..., k]), cost[:, s, ..., k]
            print(sigma, name, (m/mean(full)).round(4), (m/mean(actual[..., k])).round(4),
                  (ops > caps).sum(), mean(cost[..., k]).round().astype(int))
    rng = np.random.default_rng(2062000 if main else 2063600+int(key))
    if not main:
        z = resample(np.stack([mse[..., 0], full], -1), rng)
        for s, sigma in enumerate(SIGMA):
            print(sigma, "pool", *map(band, (z[:, -1, s, :, 0]/z[:, -1, s, :, 1]).T))
        return
    sparse_loss = ((iid-p[..., None, None])**2-v[..., None, None]/size).swapaxes(-2, -1)
    z = resample(np.concatenate([mse, actual[..., :1], full[..., None], sparse_loss], -1), rng)
    ratios = z[..., :1]/z[..., len(names):]
    sd = ratios[1:, ..., :2].std(0, ddof=1)
    delta = (ratios[1:, ..., :2]-ratios[0, ..., :2])/sd
    q = np.quantile(abs(delta).reshape(len(delta), -1).max(1), .95)
    upper = ratios[0, ..., :2]+q*sd
    print("95% max standardized deviation", round(q, 4), "across", sd.size, "ratios")
    print("Pointwise intervals. Columns give actual, full, sparse actual, sparse full, simultaneous upper for actual, full")
    for s, sigma in enumerate(SIGMA):
        for b, name in enumerate(GROUPS):
            for k, cap in enumerate(caps):
                print(sigma, name, cap, *(band(row) for row in ratios[:, b, s, k].T), upper[b, s, k].round(4))
        m = (z[:, -1, s, :, :len(names)]/z[:, -1, s, :, len(names)+1, None]).mean(1)
        for i in (1, 2, 5, 6, 7):
            print(sigma, "mean four-cap risk relative to", names[i], band(m[:, 0]/m[:, i]))
    c = resample(err, rng)
    for s, sigma in enumerate(SIGMA):
        d = c[:, -1, s]
        print(sigma, "conditional MSE", names[:6], d[0, :6].round(7), "gap/straight", band(d[:, 0]/d[:, 2]))
        den = full[:, s, :128, -1].mean()
        print(sigma, "7.2M full iid units, gap, single draw, estimated error of ideal conditional means",
              np.round([mse[:, s, :128, -1, 0].mean()/den, *(d[0, 6:]/den)], 4))


def run():
    check = "--check" in sys.argv
    if "--selection" in sys.argv:
        select()
    with np.load(DATA) as cases:
        for key in cases:
            counts = cases[key]
            if check:
                counts = counts[:, :, :1]
            result = acquire(key, counts, check)
            if not check:
                report(key, counts, *result)
            print("Verified", key, flush=True)
    if not check:
        ws = [w for b, name in enumerate(NAMES) for w in noisy(load(name), .002, 8, 2060000+b)]
        panel.timing(ws, CAP, {"gap": gap.estimate}, 2061150)


if __name__ == "__main__":
    run()
