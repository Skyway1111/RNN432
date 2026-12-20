"""Scalar cap accounting for iid and rank-stratified controls."""

from math import isqrt

import numpy as np
from scipy.special import betaincinv, ndtri
from scipy.stats import qmc

from az import panel
from az.estimators import hybrid, lattice
from az.model import SAMPLE_OPS

NODE = 120
DENSE = SAMPLE_OPS
SETUP = 512
FAMILIES = np.array(lattice.FAMS)
FREE = np.array(lattice.FREE)


def sobol(w, seed, caps):
    """Give scrambled Sobol free input construction, like dense iid. Also use complete nets."""
    n = caps // DENSE
    size = int(n.max())
    assert size % 32 == 0
    net = qmc.Sobol(10, scramble=True, bits=52, rng=np.random.default_rng(seed))
    x = ndtri(net.random_base2((size - 1).bit_length())[:size])
    if not np.isfinite(x).all():
        raise ValueError("nonfinite Sobol input")
    pred, y = panel.choices(w, x)
    total = (pred == y).cumsum(-1)
    for count in (n, 1 << np.floor(np.log2(n)).astype(int)):
        p = total[:, count - 1] / count
        rows = np.broadcast_to(count, p.shape)
        yield np.stack([p, rows * DENSE, rows, rows], axis=-1)


def dense_nodes(cap):
    # Complete SIMD blocks plus an explicit unpadded tail.
    groups = 720 if 720 * DENSE + 720 * NODE <= cap else 90
    count = cap // ((DENSE + NODE) * groups)
    if count < 1:
        raise ValueError("budget too small")
    width = isqrt(count)
    shape = (width, count // width)
    return groups, shape


def lattice_grid(cap, shift=None):
    groups, (nt, nm) = dense_nodes(cap)
    n = nt * nm
    ix = np.arange(groups * n)
    factor = np.arange(720) if groups == 720 else lattice.latin_families()
    family = np.repeat(factor, n)
    # Half a cell centers the first point. No zero-probability inverse CDF endpoints.
    offset = 0.5 if shift is None else np.asarray(shift)
    u = (offset + ix[:, None] * lattice.roberts(10)) % 1
    t = betaincinv(8, 3, ((ix % n) // nm + u[:, 0]) / nt)
    m = t + (1 - t) * np.sqrt((ix % nm + u[:, 1]) / nm)
    s = t + (m - t) * u[:, 9]
    x = np.empty_like(u)
    x[ix[:, None], FAMILIES[family]] = np.column_stack((m, s, t))
    x[ix[:, None], FREE[family]] = t[:, None] * u[:, 2:9]
    x = ndtri(x)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x.argsort(1)[:, -1:-4:-1], FAMILIES[family])
    paid = len(x) * (DENSE + NODE)
    assert paid <= cap
    return x, paid


def lattice_forecast(w, grid):
    x, paid = grid
    n = len(x) // 32 * 32
    pred, y = panel.choices(w, x[:n])
    count = (pred == y).sum(-1)
    if n < len(x):
        # Finish partial blocks with dense, unpadded matrix products.
        a = w[..., :16]
        r = w[..., 16:272].reshape(*w.shape[:-1], 16, 16)
        o = w[..., 272:].reshape(*w.shape[:-1], 10, 16)
        h = np.zeros((*w.shape[:-1], len(x) - n, 16))
        for v in x[n:].T:
            h = np.maximum(h @ r.swapaxes(-1, -2) + a[..., None, :] * v[:, None], 0)
        count += ((h @ o.swapaxes(-1, -2)).argmax(-1) == x[n:].argsort(1)[:, -2]).sum(-1)
    p = count / len(x)
    return np.stack([p, np.full_like(p, paid)], -1)


def active(w, seed, cap):
    """Simulate a strict sequential active-column stopping rule, excluding labels and draws from prices."""
    rng = np.random.default_rng(seed)
    block = 16384
    costs = []
    hits = []
    spend = SETUP
    spec = np.tile(np.array([1, 9], np.int32), (block, 1))
    while spend < cap:
        x = rng.standard_normal((block, 10))
        trial = np.column_stack((x[:, 9], x.argsort(1)[:, -2], np.ones(block)))
        success, charge = hybrid.points(w, x, spec, trial, cap - spend).T
        done = np.count_nonzero(charge)
        costs.append(charge[:done])
        hits.append(success[:done])
        spend += int(charge.sum())
        if done < block:
            break
    return np.concatenate(hits), np.concatenate(costs)


def active_curve(w, seed, caps):
    ok, cost = active(w, seed, max(caps))
    cumulative = cost.cumsum() + SETUP
    n = np.searchsorted(cumulative, caps, side="right")
    assert np.all(n > 0) and n.max() == len(cost) and cumulative[-1] <= max(caps)
    return np.stack(
        [ok.cumsum()[n - 1] / n, n, cumulative[n - 1], np.full(len(caps), cost[:16384].mean())], 1
    )


if __name__ == "__main__":
    from time import perf_counter

    from az import field

    w = panel.terminals()[2]
    caps = np.sort(np.r_[900000 << np.arange(9), 2160000 * 4 ** np.arange(4)])
    for cap in caps:
        for shift in [None, np.random.default_rng([5220010, cap]).random(10)]:
            grid = lattice_grid(cap, shift)
            a = lattice_forecast(w, grid)
            assert 0 <= a[0] <= 1 and a[1] <= cap
            xs = grid[0]
            b, c = panel.choices(w, np.pad(xs, ((0, -len(xs) % 32), (0, 0))))
            assert ((b == c)[: len(xs)]).mean() == a[0]
        print(cap, dense_nodes(cap), a[1] / cap)
    high = 2160000
    seed = [5220011, 0]
    hit, cost = active(w, seed, high)
    x = np.random.default_rng(seed).standard_normal((16384, 10))
    n = len(cost)
    pred, label = panel.choices(w, x)
    np.testing.assert_array_equal((pred == label)[:n], hit.astype(bool))
    a, r, o = field.unpack(w, 16, 10)
    h = np.zeros((len(x), 16))
    budget = np.full(len(x), 17 + 12)
    for t in range(10):
        h = np.maximum(0, h @ r.T + x[:, t, None] * a)
        if t > 0:
            budget += 32 + (10 if t == 9 else 16) * (h > 0).sum(1)
    np.testing.assert_array_equal(cost, budget[:n])
    assert SETUP + budget[:n].sum() <= high < SETUP + budget[: n + 1].sum()
    for cap, expected in zip(caps[:6], active_curve(w, seed, caps)):
        ok, paid = active(w, seed, cap)
        np.testing.assert_array_equal([ok.mean(), len(ok), SETUP + paid.sum()], expected[:3])
    t = perf_counter()
    table = active_curve(w, seed, caps)
    print("active", table[[0, -1]], perf_counter() - t)
