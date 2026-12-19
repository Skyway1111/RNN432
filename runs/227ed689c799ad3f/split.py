"""Exploratory P4 intervention on the independent replication panel. No references read."""

import sys
from time import perf_counter_ns

import area
import numpy as np
from crossings import motion, states
from replicate import copies
from study import read, save

import data

RULES = ("original", "aligned", "midpoint", "reflected")
BASE = 8 * area.LEVEL
CAP = 2 * BASE
DETECTION = 7200


def roots(w, x, check=False):
    dx = motion(x)
    h, _ = states(w, x[:, :9], dx[:, :9])
    z, v = h[:, 0], h[:, 1]
    prefix = np.arange(9)[:, None, None] < x[None, :, 12, None]
    e = np.divide(-z, v, out=np.full_like(z, np.inf), where=prefix & (v != 0))
    e = e.transpose(1, 0, 2).reshape(len(x), -1)
    i = np.arange(len(x))
    j = np.argmin(abs(e), 1)
    hit = abs(e[i, j]) < 1
    index = i[hit]
    u = e[index, j[hit]]
    if check and len(index):
        # Every earlier gate is unchanged up to the first crossing of the affine prefix.
        a = x[index, :9] + u[:, None] * dx[index, :9]
        y, _ = states(w, a, dx[index, :9])
        t, k = np.divmod(j[hit], 16)
        np.testing.assert_allclose(y[t, 0, np.arange(len(t)), k], 0, rtol=0, atol=1e-8)
    return index, u


def divide(tab, idx, e):
    z = tab[idx]
    # The probability of a subinterval with midpoint m, half-width r is r*(1-lambda*m).
    new = np.vstack([tab, z])
    factors = []
    for slots, m, r in (
        (idx, 0.5 * (e - 1), 0.5 * (1 + e)),
        (len(tab) + np.arange(len(z)), 0.5 * (e + 1), 0.5 * (1 - e)),
    ):
        a = 1 - z[:, 15] * m
        p = r * a
        factors.append(p)
        new[slots[:, None], z[:, 10:12].astype(int)] += m[:, None] * z[:, 13:15]
        new[slots, 13:15] *= r[:, None]
        new[slots, 15] *= r / a
        new[slots, 18:] *= p[:, None]
    np.testing.assert_allclose(factors[0] + factors[1], 1.0, rtol=0, atol=1e-14)
    return new, factors


def forecast(w, check=False):
    tab = area.geometry(8)
    near = np.flatnonzero(tab[:, 15] > 0)
    t = perf_counter_ns()
    orig, parts, _ = area.solve(w, tab, BASE, detailed=True)
    elapsed = perf_counter_ns() - t
    assert orig[2] == len(tab)
    t = perf_counter_ns()
    q, e = roots(w, tab[near], check)
    overhead = perf_counter_ns() - t
    ids = near[q]
    extra = DETECTION * len(near)
    row = [[orig[0], orig[1], elapsed]]
    pred = [parts[near, :3].sum(1)]
    for cut in (e, 0 * e, -e):
        t = perf_counter_ns()
        grid, (lo, hi) = divide(tab, ids, cut)
        out, v, _ = area.solve(w, grid, CAP - extra, detailed=True)
        elapsed = overhead + perf_counter_ns() - t
        assert out[2] == len(grid) and out[1] + extra <= CAP
        y = v[near, :3].sum(1)
        y[q] = lo * y[q] + hi * v[len(tab) :, :3].sum(1)
        pred.append(y)
        row.append([out[0], out[1] + extra, elapsed])
    return np.array(row), np.array(pred), len(ids)


def batch(b):
    ws = copies(b)
    lock = read(f"repeat{b}")
    assert data.digest(ws) == lock["weights"][0]
    results = []
    for s, x in enumerate(ws):
        for j, w in enumerate(x):
            results.append(forecast(w, check=j == 0))
    a, p, k = [np.array(q).reshape(*ws.shape[:2], *np.shape(q[0])) for q in zip(*results)]
    np.testing.assert_array_equal(a[:, :, 0, 0], lock["y"][:, :, -1, 0])
    np.testing.assert_array_equal(a[:, :, 0, 1], lock["c"][:, :, -1, 0])
    save(
        f"split{b}",
        y=a[..., 0],
        c=a[..., 1].astype(np.int32),
        ns=a[..., 2].astype(np.int64),
        cells=p,
        events=k.astype(np.int32),
    )
    print(
        "split", b, "triggered", k.min(), k.max(), "max charge", a[..., 1].max((0, 1)), flush=True
    )


if __name__ == "__main__":
    for b in map(int, sys.argv[1:]):
        batch(b)
