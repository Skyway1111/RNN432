"""Independent dense and geometric checks. Development copies only unless explicitly replaying."""

import ctypes as ct
import sys

import area
import grid
import numpy as np
from scipy.special import ndtr

import data

PIECES = data.native(data.TMP / "audit.so", "pieces", (data.P, data.P, data.P, data.I), data.I)
LOOKUP = data.native(data.TMP / "sheet.so", "lookup", (ct.c_double,), ct.c_double)


def dense(w, x, dx=None):
    a, r, o = data.as_tuple(w)
    h = np.zeros((len(x), 16))
    jac = np.zeros((len(x), 2, 16)) if dx is not None else None
    for i in range(10):
        z = h @ r.T + x[:, i, None] * a
        h = np.maximum(0, z)
        if jac is not None:
            jac = (jac @ r.T + dx[:, :, i, None] * a) * (z[:, None] > 0)
    if jac is not None:
        return h @ o.T, jac @ o.T
    return h @ o.T


def sweep_pieces(w, row):
    n = 96
    while True:
        out = np.zeros((n, 32))
        k = PIECES(w.ctypes.data, row.ctypes.data, out.ctypes.data, n)
        if k > 0:
            return out[:k]
        n = -k


def check_jac(w, row, pieces):
    i, j, k = row[10:13].astype(int)
    x = np.tile(row[:10], (len(pieces), 1))
    x[:, k] = pieces[:, :2].mean(1)
    dx = np.zeros((len(x), 2, 10))
    dx[:, 0, k] = 1.0
    dx[:, 1, [i, j]] = row[13:15]
    y, a = dense(w, x, dx)
    z = pieces[:, 2:12] + (x[:, k] - pieces[:, 0])[:, None] * pieces[:, 12:22]
    g = pieces[:, 12:].reshape(-1, 2, 10)
    # Aim at interior points. Exact zeros are a distinct one-sided branch.
    assert (np.diff(pieces[:, :2], axis=1) > 0).all()
    eps = np.minimum(1e-6, 1e-3 * np.diff(pieces[:, :2], axis=1))
    h = dx[:, 1]
    finite = (dense(w, x + eps * h) - dense(w, x - eps * h)) / (2 * eps)
    return np.r_[
        np.max(abs(z - y)),
        np.max(abs(g[:, 0] - a[:, 0])),
        np.max(abs(g[:, 1] - a[:, 1])),
        np.max(abs(finite - g[:, 1])),
    ]


GAUSS, WEIGHT = np.polynomial.legendre.leggauss(18)


def vertical(A, B, C, tilt):
    # a+b*x+c*y >= 0. Partition y at changes in the bounds on x.
    z = B == 0
    b = np.flatnonzero(z & (C != 0))
    v = -A[b] / C[b]
    if (z & (C == 0) & (A < 0)).any():
        return 0.0
    a, c = -A[~z] / B[~z], -C[~z] / B[~z]
    upper = B[~z] < 0
    i, j = np.triu_indices(len(a), 1)
    h = c[i] != c[j]
    roots = (a[j[h]] - a[i[h]]) / (c[i[h]] - c[j[h]])
    u = np.unique(np.clip(np.r_[-1.0, 1.0, v, roots], -1.0, 1.0))
    d = np.diff(u) * 0.5
    ys = (u[:-1, None] + d[:, None] * (1 + GAUSS)).ravel()
    w = (d[:, None] * WEIGHT).ravel() * (1 - tilt * ys) * 0.5
    g = a[:, None] + c[:, None] * ys
    good = (A[z, None] + C[z, None] * ys >= 0).all(0)
    l = g[~upper].max(0)
    r = g[upper].min(0)
    return float(((ndtr(r) - ndtr(l)) * good * (r > l)) @ w)


def plane(row, pieces):
    i, j, k = row[10:13].astype(int)
    x = np.r_[row[k], row[j], row[i], row[17]]
    y = np.r_[0.0, row[14], row[13], 0.0]
    m = np.zeros(3)
    for piece in pieces:
        l, r = piece[:2]
        z, s, t = piece[2:].reshape(3, 10)
        base = z - l * s
        for a, q in enumerate((j, k, i)):
            if r < x[a] - abs(y[a]) or l > x[a + 1] + abs(y[a + 1]):
                continue
            A = np.r_[-l, r, -x[a], x[a + 1], base[q] - base]
            B = np.r_[1, -1, 1, -1, s[q] - s]
            C = np.r_[0.0, 0.0, -y[a], y[a + 1], t[q] - t]
            m[a] += vertical(A, B, C, row[15])
    return m / row[16]


def check(n):
    import sweep

    data.setup_rank()
    ws = data.models(n, 2280600).reshape(-1, 432)
    tab = area.block([0], 2280608)
    near = tab[:, 15] > 0
    t = np.linspace(-5, 5, 100001)
    error = np.max(abs(np.fromiter(map(LOOKUP, t), float) - ndtr(t)))
    print("max CDF table error", error, flush=True)
    assert error < 1e-10
    c = area.solve(ws, tab, 900000, 4, True, "wide")[1]
    y = area.solve(ws, tab, 2_000_000, 0, True, "wide")[1]
    ref = np.array(
        [
            sweep.sweep(
                data.as_tuple(w), tab[:, :10], tab[:, 10:13].astype(np.int32), high=grid.HIGH
            )
            for w in ws
        ]
    )
    line = np.abs(c[..., :3] - ref[..., :3]).max()
    print("independent rank sweep", len(ws) * len(tab), line, flush=True)
    assert line < 1e-9
    dj = []
    err = []
    stats = []
    for b, w in enumerate(ws):
        for m in np.flatnonzero(near):
            row = tab[m]
            p = sweep_pieces(w, row)
            dj.append(check_jac(w, row, p))
            if (m + 2 * b) % 3 == 0:
                e = plane(row, p)
                err.append(np.max(abs(e - y[b, m, :3])))
            stats.append(len(p))
    print(
        "Jacobian panels/pieces, max abs (score, X derivative, transverse analytic, transverse central difference)",
        len(dj),
        sum(stats),
        np.max(dj, 0),
        flush=True,
    )
    print("vertical panel checks/max", len(err), max(err), flush=True)
    assert np.max(dj, 0)[:3].max() < 1e-7
    assert max(err) < 1e-8


if __name__ == "__main__":
    check(int(sys.argv[1]))
