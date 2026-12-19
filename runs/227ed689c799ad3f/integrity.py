"""Numerical premise checks on synthetic weights and development copies."""

from itertools import chain

import area
import grid
import numpy as np
import study
from audit import dense
from scipy.special import ndtr

import data


def support():
    for n in chain(study.LEVELS, study.HIGH):
        x = area.geometry(n)
        i, j, k = x[:, 10:13].astype(int).T
        h = np.arange(len(x))
        f, d, z, r = study.coords(x)
        assert ((i < k) & (j < k) & (i != j)).all()
        free = np.ones((len(x), 10), bool)
        free[h[:, None], x[:, 10:13].astype(int)] = False
        other = x[:, :10][free].reshape(-1, 7)
        assert (other.max(1) == x[h, k]).all()
        assert np.allclose(f + x[:, 16], ndtr(grid.HIGH), rtol=0, atol=1e-15)
        delta = np.diff(np.c_[x[h, k], x[h, j], x[h, i], x[:, 17]], axis=1)
        motion = np.abs(np.diff(np.c_[h * 0, x[:, 14], x[:, 13], h * 0], axis=1))
        mu = d - r * r / (3 * (1 - d))
        p = np.c_[z * (1 - mu), mu, (1 - z) * (1 - mu)]
        a = x[:, 18:21] * p
        by = np.bincount(np.stack([j, k, i], 1).ravel(), weights=a.ravel()) / x[:, -1].sum()
        assert np.all(delta >= motion) and np.all(x[:, 18:] > 0)
        assert np.max(abs(x[:, -1] - a.sum(1))) < 1e-13 and np.max(abs(by - 0.1)) < 1e-13
        assert (x[:, 15] > 0).sum() == n * grid.NEAR
        print(
            "support",
            n,
            "rows",
            len(x),
            "min endpoint separation",
            np.min(delta - motion),
            "max label mass error",
            np.max(abs(by - 0.1)),
            data.digest(x),
        )


def input_trace():
    for b, w in enumerate(data.models(1, 2280650)[:, 0, 0]):
        n = 32768
        x = np.empty((10, n))
        z = np.empty((n, 2), np.int32)
        hits = np.empty(1, np.int32)
        seed = 2280700 + b
        data.iid(
            w.ctypes.data, 1, n, x.ctypes.data, seed, 64, True, z.ctypes.data, hits.ctypes.data
        )
        np.testing.assert_array_equal(z[:, 0], dense(w, x.T).argmax(1))
        np.testing.assert_array_equal(z[:, 1], np.argsort(x, axis=0)[-2])
        assert hits[0] == (z[:, 0] == z[:, 1]).sum() == data.draws(w, n, seed)
        print(
            "iid",
            b,
            n,
            "max |mean|, |cov-I|",
            abs(x.mean(1)).max(),
            abs(np.cov(x) - np.eye(10)).max(),
        )


def equivalent(w, rng):
    a, r, o = data.as_tuple(w)
    q = rng.permutation(16)
    c = np.exp2(rng.integers(-4, 5, 16))
    return np.concatenate([c * a[q], (r[q][:, q] * c[:, None] / c).ravel(), (o[:, q] / c).ravel()])


def check_net():
    tab = area.geometry(8)
    weights = data.models(3, 2280650).reshape(-1, 432)
    rng = np.random.default_rng(2280730)
    change = np.stack([equivalent(w, rng) for w in weights])
    for name in ("sheet", "wide"):
        a, V, _ = area.solve(weights, tab, 7200000, detailed=True, name=name)
        at, _, _ = area.solve(change, tab, 7200000, name=name)
        assert (a[:, 2] == len(tab)).all()
        assert (a[:, 3] == 8 * grid.NEAR).all()
        np.testing.assert_array_equal(V[..., 3].sum(1) + area.SETUP + area.GEOM * len(tab), a[:, 1])
        np.testing.assert_allclose(
            (V[..., :3] * tab[:, 18:21]).sum((1, 2)) / tab[:, 21].sum(), a[:, 0], atol=1e-14, rtol=0
        )
        diff = abs(a[:, 0] - at[:, 0])
        print("permutation, rescaling", name, len(a), "mean, max abs", diff.mean(), diff.max())
        assert diff.max() < (1e-10 if name == "wide" else 1e-4)
    vals = []
    for cap in (82000, 110000, 700000, 825000, 850000, 900000):
        a, V, _ = area.solve(weights, area.geometry(1), cap, detailed=True)
        used = np.nansum(V[..., 3], 1) + a[:, 4] + area.SETUP + 110 * area.GEOM
        assert (used <= cap).all() and np.array_equal(used, a[:, 1])
        assert (np.isfinite(V[..., 3]).sum(1) == a[:, 2]).all()
        vals.append((cap, int(used.max()), int(a[:, 2].min()), int(a[:, 4].max())))
    print("stress cap, max used, min completed, max partial", vals)
    a = area.solve(np.zeros(432), tab, 7200000)[0]
    print("zero network, first output wins", a[0])
    assert abs(a[0] - 0.1) < 1e-5


def point_trace():
    tab = area.geometry(1)
    w = data.models(1, 2280650)[:, 1, 0].copy()
    _, v = study.points(w, 1, True)
    x = study.probes(1)
    idx = tab[:, 10:13].astype(int)
    labels = idx[:, [1, 2, 0]]
    p = np.repeat(tab[:, :10], 15, axis=0)
    p[np.arange(len(p)), np.repeat(idx[:, 2], 15)] = x[:, 3:].ravel()
    count = np.where(idx[:, 2] >= 8, 5, 2)[:, None]
    valid = np.arange(5) < count
    assert np.array_equal(np.argsort(p)[:, -2], np.repeat(labels.ravel(), 5))
    for weight, r in zip(w, v):
        choices = dense(weight, p).argmax(1).reshape(-1, 3, 5)
        hits = ((choices == labels[:, :, None]) & valid[:, None, :]).sum(2)
        np.testing.assert_allclose(hits * x[:, :3] / count, r, atol=1e-12)
    print("point trace dense agreement", len(w) * count.sum() * 3)


if __name__ == "__main__":
    support()
    input_trace()
    check_net()
    point_trace()
