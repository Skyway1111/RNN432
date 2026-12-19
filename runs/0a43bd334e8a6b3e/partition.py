"""Split rank bands where the dev networks actually switch the winner."""

from functools import cache
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri
import center, data
from center import TMP, HERE, P, I, U
from cohorts import LEVELS, digest
from explore import dev
from choose import optimize

GRID = 24
TYPES = ("switch", "mass", "uniform", "first_switch", "first_mass", "first_uniform")
engine = data.native(TMP / "switch.so", "switching", (P, I, P, I, P, P, I, P), U)


def structure(n):
    tab = center.layout(n)[0]
    b = np.arange(0, len(tab), 16)
    p = np.minimum.reduceat(tab[:, 12].astype(int), b)
    base = 2048 + 720 * len(tab) + 16 * np.sum(304 + (p - 2) * 288)
    fees = 16 * (240 + 288 * (9 - p))
    count = np.full(len(b), 3)
    load = np.add.reduceat(tab[:, 21] ** 2, b)
    while True:
        left = n * 900000 - base - fees @ count
        take = np.where(
            (fees <= left) & (count < 14),
            load * (1 / count**2 - 1 / (count + 1) ** 2) / fees,
            0,
        )
        if take.max() == 0:
            break
        count[take.argmax()] += 1
    paid = base + fees @ count
    assert 0 < paid <= n * 900000
    return tab, p, count, paid


def geometry(t):
    i, j, k = t[:, 10:13].astype(int).T
    q = np.c_[j, k, i]
    h = np.arange(len(t))
    b = ndtr(np.c_[t[h, k], t[h, j], t[h, i], t[:, 17]])
    size = np.diff(b, axis=1)
    return q, b, size


def pack(tab, p, count, bands, rank, mass):
    q, b, size = geometry(tab)
    h = np.arange(len(tab))[:, None]
    loc = ndtri(b[h, bands] + size[h, bands] * rank)
    truth = q[h, bands]
    w = mass * tab[:, -1, None] / tab[:, -1].sum()
    out = []
    for g, (k, m) in enumerate(zip(p, count)):
        part = slice(16 * g, 16 * g + 16)
        a = tab[part]
        r = np.arange(len(a))
        x = a[:, :10]
        pre = np.zeros((k, 16), "f")
        pre[:, : len(a)] = x[:, :k].T
        rest = np.zeros((m, 12 - k, 16), "f")
        rest[:, : 10 - k, : len(a)] = x[:, k:].T
        rest[:, a[:, 12].astype(int) - k, r] = loc[part, :m].T
        rest[:, -2, : len(a)] = truth[part, :m].T
        rest[:, -1, : len(a)] = w[part, :m].T
        out.extend((np.array([k, m], "f"), pre.ravel(), rest.ravel()))
    return np.concatenate(out)


def evaluate(w, table, counts, detail=False, inactive=None):
    assert (
        w.flags.c_contiguous
        and w.dtype == float
        and table.flags.c_contiguous
        and table.dtype == np.float32
    )
    out = np.empty(w.shape[:-1])
    stride = int(counts.sum()) if detail else 0
    codes = np.empty((out.size, stride), np.uint16) if detail else None
    if inactive is None:
        inactive = np.empty(out.size, "i")
    assert (
        inactive.flags.c_contiguous
        and inactive.dtype == np.int32
        and inactive.size == out.size
    )
    ns = engine(
        w.ctypes.data,
        out.size,
        table.ctypes.data,
        len(counts),
        out.ctypes.data,
        codes.ctypes.data if detail else None,
        stride,
        inactive.ctypes.data,
    )
    assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1.000005
    return out, codes, ns


def signals(codes, count, size):
    raw = np.unpackbits(
        codes.view("u1").reshape(*codes.shape, 2), axis=-1, bitorder="little"
    )
    marks = np.full((len(count), count.max()), -1, int)
    marks[np.arange(count.max()) < count[:, None]] = np.arange(count.sum())
    padded = np.pad(raw, ((0, 0), (0, 1), (0, 0)))
    return (
        padded[:, marks]
        .transpose(1, 3, 2, 0)
        .reshape(-1, count.max(), len(codes))[:size]
    )


def grids(w, tab, p):
    count = np.full(len(p), 3 * GRID)
    ones = np.ones((len(tab), 3 * GRID))
    bands = (ones * np.repeat(np.arange(3), GRID)).astype(int)
    ranks = ones * (np.arange(3 * GRID) % GRID + 0.5) / GRID
    mass = np.repeat(geometry(tab)[2] / tab[:, 16, None] / GRID, GRID, axis=1)
    table = pack(tab, p, count, bands, ranks, mass)
    y, codes, _ = evaluate(w, table, count, True)
    raw = signals(codes, count, len(tab)).reshape(len(tab), 3, GRID, -1)
    check = (
        raw.mean(2)
        * (mass[:, ::GRID] * GRID * tab[:, -1, None] / tab[:, -1].sum())[..., None]
    ).sum((0, 1))
    np.testing.assert_allclose(y.ravel(), check, atol=2e-6)
    return raw


def boundaries(tab, count, grid):
    # E[p(1-p)] times squared Gaussian mass is the extra variance of one within-bin draw.
    labels, _, mass = geometry(tab)
    mass /= tab[:, 16, None]
    m = np.repeat(count, 16)[: len(tab)]
    b = np.zeros((len(tab), m.max()), int)
    lo = np.zeros_like(b, float)
    span = np.zeros_like(b, float)
    if grid is not None:
        avg = np.cumsum(grid, axis=2, dtype=np.float32).reshape(
            -1, GRID, grid.shape[-1]
        )
        avg = np.pad(avg, ((0, 0), (1, 0), (0, 0)))
        sums = avg.mean(-1)
        cross = avg @ avg.transpose(0, 2, 1) / grid.shape[-1]
        sq = cross.diagonal(axis1=1, axis2=2)
        d = np.arange(GRID + 1)
        width = d[None, :] - d[:, None]
        second = sq[:, :, None] + sq[:, None, :] - 2 * cross
        value = (
            (sums[:, None, :] - sums[:, :, None]) * width - second + 0.025 * width**2
        )
        value = (
            value.reshape(len(tab), 3, GRID + 1, GRID + 1)
            * (mass[:, :, None, None] / GRID) ** 2
        )
    for i in range(len(tab)):
        if grid is None:
            c = np.ones(3, int)
            for j in range(m[i] - 3):
                c[np.argmax(mass[i] ** 2 / (c * (c + 1)))] += 1
            pieces = [
                (j, a / n, (a + 1) / n) for j, n in enumerate(c) for a in range(n)
            ]
        else:
            v = value[i]

            def best(j, a, z):
                if z <= a + 1:
                    return 0.0, a
                x = v[j, a, a + 1 : z] + v[j, a + 1 : z, z]
                k = x.argmin()
                return v[j, a, z] - x[k], a + 1 + k

            parts = {(j, 0, GRID): best(j, 0, GRID) for j in range(3)}
            for _ in range(m[i] - 3):
                key = max(parts, key=lambda u: parts[u][0])
                j, a, z = key
                _, k = parts.pop(key)
                assert a < k < z
                parts[j, a, k] = best(j, a, k)
                parts[j, k, z] = best(j, k, z)
            pieces = [(j, a / GRID, z / GRID) for j, a, z in sorted(parts)]
        for h, (j, a, z) in enumerate(pieces):
            b[i, h] = j
            lo[i, h] = a
            span[i, h] = z - a
    wt = span * mass[np.arange(len(tab))[:, None], b]
    np.testing.assert_allclose(wt.sum(1), 1, atol=1e-10)
    return b, lo, span, wt


def sample(n, info, seed):
    if len(info) == 2:
        mass, count = info
        m = np.repeat(count, 16)[: len(mass), None]
        u = np.random.default_rng([2427300, n, seed]).random((len(mass), count.max()))
        h = np.arange(count.max())
        value = np.where(h < m, (h + u) / m, 0.5)
        b = (value[..., None] >= mass.cumsum(1)[:, None, :2]).sum(-1)
        r = np.arange(len(mass))[:, None]
        rank = (value - (mass.cumsum(1) - mass)[r, b]) / mass[r, b]
        return b, rank, (h < m) / m
    b, lo, span, wt = info
    u = np.random.default_rng([2427300, n, seed]).random(lo.shape)
    return b, lo + u * span, wt


def train(n, w, quick=False):
    tab, p, count, paid = structure(n)
    start = process_time()
    print(
        "partition",
        n,
        "columns",
        np.unique(count, return_counts=True),
        "paid",
        paid,
        flush=True,
    )
    grid = grids(w, tab, p)
    wide, det, _ = center.compute(w, tab, 100000000, True)
    assert wide[..., 2].min() == len(tab)
    target = det[..., :3].sum(-1).reshape(-1, len(tab)).T
    ret = {}
    for key, cuts in [("switch", grid), ("mass", None), ("uniform", None)]:
        info = (
            (geometry(tab)[2] / tab[:, 16, None], count)
            if key == "uniform"
            else boundaries(tab, count, cuts)
        )
        g = []
        choices = 4 if quick else 32
        samples = [sample(n, info, j) for j in range(choices)]
        for b, r, wt in samples:
            table = pack(tab, p, count, b, r, wt)
            y, codes, _ = evaluate(w, table, count, True)
            raw = signals(codes, count, len(tab))
            mean = np.einsum("ijk,ij->ik", raw, wt)
            np.testing.assert_allclose(
                (tab[:, -1] @ mean) / tab[:, -1].sum(), y.ravel(), atol=1e-6
            )
            g.append((mean - target) * tab[:, -1, None])
        matrix = np.ascontiguousarray(np.stack(g, axis=1), np.float32)
        best = None
        for init in range(1 if quick else 8):
            ix, error = optimize(matrix, [2427400, n, init])
            q = np.sum(error**2)
            if best is None or q < best[0]:
                best = q, ix.ravel()
        for title, index in [(key, best[1]), ("first_" + key, np.zeros(len(tab), int))]:
            band, r, wt = [
                np.stack(a)[index, np.arange(len(tab))] for a in zip(*samples)
            ]
            table = pack(tab, p, count, band, r, wt)
            ret[title + str(n)] = table
            y, _, ns = evaluate(w, table, count, False)
            print(
                title,
                n,
                "CPU",
                round(process_time() - start, 2),
                "delta rms",
                np.sqrt(np.mean((y - wide[..., 0]) ** 2, axis=(0, 2))),
                "us",
                round(ns / y.size / 1000, 2),
                digest(table)[:16],
                flush=True,
            )
    return ret


def build(quick=False, path="partition"):
    w = np.ascontiguousarray(dev(2 if quick else 48, 2427200))
    items = {}
    for n in (1, 2) if quick else LEVELS:
        items.update(train(n, w, quick))
    if not quick:
        np.savez_compressed(TMP / (path + ".npz"), **items)


@cache
def layout(n, key="switch"):
    with np.load(HERE / "partition.npz") as z:
        table = z[key + str(n)]
    _, _, counts, paid = structure(n)
    return table, counts, paid


def estimate(weights, budget):
    if budget not in center.CAPS or tuple(map(np.shape, weights)) != (
        (16,),
        (16, 16),
        (10, 16),
    ):
        raise ValueError("expected M16,10 and one registered budget")
    table, count, paid = layout(budget // 900000)
    w = np.concatenate([np.ravel(v) for v in weights]).astype(float)
    return float(evaluate(w, table, count)[0]), int(paid)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        build(arg == "quick", arg)
