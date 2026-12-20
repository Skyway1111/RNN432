"""Single-layout test of the early point and late interval estimator.
Finding: research/angles/hybrid.md
"""

import sys
from pathlib import Path

import numpy as np

from az import panel
from az.estimators import hybrid as h
from experiments import gap_lines as gl

FILE = Path(__file__).resolve().parents[1] / "results/experiments/hybrid.npz"
CAPS = 2160000 * np.array([1, 4, 16, 64])
PARTS = (
    "early-P",
    "late-G",
    "early-G",
    "all-P",
    "all-G",
    "early-P-dense",
    "late-G-dense",
    "P-flat",
    "P-on-G",
    "late-P",
    "early-P-flat",
)
METHODS = ("hybrid", "P", "Gsplit", "G", "H-dense", "P-flat", "P-on-G", "Psplit", "H-flat")


def layout(seed, cap):
    ce, cl, ge, _, _ = h.split(cap)

    def rng(part):
        return np.random.default_rng([seed, int(cap), part])

    pe, late = h.layout(cap, seed)
    eg = h.Query(h.lines(ge, rng(3)), ce)
    counts = h.schedule(cap, h.POINT_COST)
    if cap == 2160000:
        counts[-2:] = 2
    p = h.point_query(h.lines(counts, rng(4)), cap, rng(5))
    g = h.Query(h.lines(h.schedule(cap, h.GC), rng(4)), cap)
    return (
        pe,
        late,
        eg,
        p,
        g,
        pe,
        late,
        h.point_query(p.grid, cap, rng(5), plain=True),
        h.point_query(g.grid, cap, rng(6)),
        h.point_query(late.grid, cl, rng(7)),
        h.point_query(pe.grid, ce, rng(1), plain=True),
    )


def forward(pair, queries):
    return np.array([[q.run(w, charge_all=i in (5, 6)) for i, q in enumerate(queries)] for w in pair])


def predictions(data):
    parts = np.moveaxis(data, -2, 0)

    def mix(i, j):
        a = parts[i] + parts[j]
        a[..., 0] = h.EARLY * parts[i, ..., 0] + (1 - h.EARLY) * parts[j, ..., 0]
        return a

    both = np.stack(
        [
            mix(0, 1),
            parts[3],
            mix(2, 1),
            parts[4],
            mix(5, 6),
            parts[7],
            parts[8],
            mix(0, 9),
            mix(10, 1),
        ],
        -2,
    )
    assert np.all(both[..., 1] <= CAPS[:, None, None])
    return both


def run(indices):
    W = panel.terminals()
    w = np.stack([gl.perturbed(W, 2, j) for j in (0, 1)], 1)
    fixed = [layout(5219000, cap) for cap in CAPS]
    results = []
    for i in indices:
        table = []
        for plan in (fixed, [layout(5219100 + i, cap) for cap in CAPS]):
            table.append([forward(w[i], q) for q in plan])
        results.append(table)
    data = np.array(results)
    predictions(data)
    return data


def scores(data):
    y = predictions(data)
    with np.load(gl.FILE) as z:
        p = z["hits"][2, :, 32:].sum(-1).T / gl.N
        a, b = z["hits"][2, :, 32:].transpose(2, 1, 0) / (gl.N // 2)
    p = p[:, None, None, :, None]
    v = p * (1 - p) * gl.N / (gl.N - 1)
    err = y[..., 0] - p
    risk = err**2 - v / gl.N
    cross = (y[..., 0] - a[:, None, None, :, None]) * (y[..., 0] - b[:, None, None, :, None])
    paid = v / (y[..., 1] // 2880)
    nominal = v / (CAPS[:, None, None] // 2880)
    assert len(data) == 160
    print("methods", METHODS)
    print("cells .002,.004 within cap, full-cap dense iid units")
    mean = risk.mean(0) / nominal.mean(0)
    for j, policy in enumerate(("fixed", "fresh")):
        print(policy, mean[j].reshape(-1, len(METHODS)).round(4))
        print("average ratios", mean[j].mean((0, 1)).round(6))
        print("paid work", (risk.mean(0)[j] / paid.mean(0)[j]).mean((0, 1)).round(6))
        print("mean bias x1000", (1000 * err[:, j].mean((0, 1, 2))).round(4))
        print("fraction stopped", np.mean(y[:, j, ..., 2] < y[:, j, ..., 3], axis=(0, 1, 2)).round(5))
        print("mean paid", (y[:, j, ..., 1] / CAPS[:, None, None]).mean((0, 1, 2)).round(4))
        print("H beats P and split G per start", (risk[:, j, ..., :1] < risk[:, j, ..., 1:3]).sum(0))
    print(
        "max cellwise reference correction sensitivity",
        np.max(abs((risk - cross).mean(0) / nominal.mean(0))),
    )
    keys = np.concatenate(
        [
            risk[..., :1],
            risk[..., :1] - risk[..., 1:3],
            np.broadcast_to(nominal, (*risk.shape[:-1], 1)),
        ],
        -1,
    )

    def project(mu):
        return (mu[..., :3] / mu[..., 3:]).mean((-2, -3))

    center = project(keys.mean(0))
    weights = np.random.default_rng(5219401).multinomial(
        len(data), np.full(len(data), 1 / len(data)), size=20000
    )
    draws = project(
        (weights @ keys.reshape(len(data), -1) / len(data)).reshape(len(weights), *keys.shape[1:])
    )
    sd = draws.std(0, ddof=1)
    z = np.quantile(np.max(abs((draws - center) / sd), axis=(1, 2)), 0.95)
    print("critical", z, "rows fixed then fresh, H, H-P, H-Gsplit")
    print(np.stack([center, center - z * sd, center + z * sd], -1).round(6))


def independent():
    """Check all point contributions, truncated masses and the exact cap stop independently."""
    from scipy.special import ndtr

    from az import field
    from az.estimators import rank, refine

    for k in (0, 1):
        w = gl.perturbed(panel.terminals(), 2, k)[0]
        for q in layout(5219000, CAPS[0])[:5]:
            grid = q.grid
            if q.trial is None:
                z = refine.sweep(field.unpack(w, 16, 10), grid.x, grid.idx, h.HIGH)
                alt = rank.integrate(field.unpack(w, 16, 10), grid.x, grid.idx, high=8.0)
                full = refine.sweep(field.unpack(w, 16, 10), grid.x, grid.idx, 8.0)
                np.testing.assert_allclose(alt[:, :3], full[:, :3], atol=1e-10, rtol=0)
                # Only the third band can contain mass beyond 5.5.
                lo = grid.x[np.arange(len(grid.x)), grid.idx[:, 2]]
                tail = ndtr(-h.HIGH) / ndtr(-lo)
                diff = alt[:, :3] - z[:, :3] * (1 - tail[:, None])
                np.testing.assert_allclose(diff[:, :2], 0, atol=1e-10, rtol=0)
                assert np.all((diff[:, 2] >= -1e-10) & (diff[:, 2] <= tail + 1e-10))
                hit, charge = z[:, :3].sum(1), z[:, 3]
            else:
                rows = np.repeat(np.arange(len(grid.x)), q.spec[:, 0])
                x = grid.x[rows].copy()
                x[np.arange(len(x)), grid.idx[rows, 2]] = q.trial[:, 0]
                y, t = panel.choices(w, np.pad(x, ((0, -len(x) % 32), (0, 0))))
                np.testing.assert_array_equal(t[: len(x)], q.trial[:, 1])
                hit = np.bincount(rows, (t == y)[: len(x)] * q.trial[:, 2])
                control, charge = h.points(w, grid.x, q.spec, q.trial).T
                np.testing.assert_allclose(hit, control, atol=1e-14, rtol=0)
            n = np.searchsorted(charge.cumsum(), q.cap - q.setup, side="right")
            est, paid, done, *_ = q.run(w)
            np.testing.assert_equal(n, done)
            np.testing.assert_equal(paid, q.cap if n < len(charge) else q.setup + sum(charge))
            expected = np.average(1 - (1 - hit[:n]) * grid.tilt[:n], weights=grid.weight[:n])
            np.testing.assert_allclose(expected, est, atol=2e-14, rtol=0)


if __name__ == "__main__":
    if "--generate" in sys.argv:
        np.savez_compressed(FILE, data=run(range(32, 192)))
    with np.load(FILE) as z:
        if "--verify" in sys.argv or "--verify-all" in sys.argv:
            independent()
            ix = np.arange(160) if "--verify-all" in sys.argv else np.array([0, 159])
            np.testing.assert_allclose(run(ix + 32), z["data"][ix], rtol=0, atol=2e-11)
            print("verified", len(ix), "starts and independent computation")
        else:
            scores(z["data"])
