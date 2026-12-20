"""Separate marginal spread, cross-slot dependence and decision bias below fourth place.
Finding: research/findings/variance.md
"""

import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre

from az import field, panel
from az.estimators import refine
from az.model import SAMPLE_OPS
from experiments import conditional_integral as ci
from experiments import gap_lines

FILE = Path(__file__).resolve().parents[1] / "results/experiments/lower_bins.npz"
FIRST, LARGE, SMALL, DIRECT = 12, 64, 32, 65536
CAP = LARGE * ci.BUDGET
RULES = ["full", "distinct", "iid6", "iid24", "midpoint", "order", "moments"]
EDITS = ["iid", "mean", "lowest", "middle", "highest", "distinct", "fixed", "midpoint", "repair", "adjacent"]


def geometry(base, rep, key, n):
    rng = np.random.default_rng([key, base, rep])
    u = ci.design(n, "joint", rng)
    f = refine.fourth(u[0])
    d = 1 - np.sqrt(1 - u[1])
    idx = np.repeat(ci.ROLES, n, axis=0)
    x = refine.fill_ranks(idx, u.T, f, d, (1 - d) * u[2])
    row = np.arange(len(x))[:, None]
    active = np.ones_like(x, bool)
    active[row, idx] = False
    free = np.where(active)[1].reshape(-1, 7)
    return rng, u, f, idx, x, row, free


def quantiles(f, count):
    edge = ndtri(f[:, None] * np.arange(count + 1) / count)
    density = np.exp(-(edge**2) / 2) / np.sqrt(2 * np.pi)
    return -np.diff(density, axis=1) * count / f[:, None], edge, density


def expected_order(f, n=20):
    """Integrate six order statistics against their beta densities, refining both tails."""
    x, w = roots_legendre(n)
    s = (1 + x) / 2
    t = s**4 / 2
    t, p = np.r_[t, 1 - t], np.tile(w * s**3, 2)
    weights = np.array([p * 6 * comb(5, i) * t**i * (1 - t) ** (5 - i) for i in range(6)])
    return ndtri(f[:, None] * t) @ weights.T


def moments(f, u):
    """Cyclic shifts and reflections of one seven-coordinate moment rule."""
    q = np.array([0.0, 1, 1, -1, 1, -1, -1])
    unit = (np.sqrt(5) * q + (q != 0)) / np.sqrt(72)
    h = (14 * u).astype(int)
    loc = (np.arange(7) - h[:, None]) % 7
    out = 0.5 + unit[loc] * np.where(h < 7, 1.0, -1.0)[:, None]
    return ndtri(f[:, None] * np.where(loc == 0, 1.0, out))


def comparison(pair, base, rep):
    rng, u, f, idx, x, row, free = geometry(base, rep, 5212100, LARGE)
    cols = np.take_along_axis(free, np.argsort(x[row, free], axis=1), axis=1)
    np.testing.assert_array_equal(x[row[:, 0], cols[:, 6]], f)
    lo = cols[:, :6]
    order = x[row, lo] / f[:, None]
    perm = rng.permutation(len(x))
    y = ndtri(x)
    mean = quantiles(f, 6)[0]
    variants = (
        y[row, lo],
        mean,
        mean[row, (order * 6).astype(int)],
        quantiles(f, 24)[0][row, (order * 24).astype(int)],
        ndtri(f[:, None] * (np.arange(6) + 0.5) / 6),
        expected_order(f),
        moments(f, u[9]),
    )
    out = np.empty((2, len(RULES), 4))
    for j, values in enumerate(variants):
        y[row, free if values.shape[1] == 7 else lo] = values
        for s, w in enumerate(pair):
            z = refine.sweep(field.unpack(w, 16, 10), y[perm], idx[perm], 8.0)
            price = refine.SETUP + 1024 * len(z) + np.cumsum(z[:, 3])
            done = np.searchsorted(price, CAP, side="right")
            assert done > 0 and (z[:, 3] > 0).all()
            hit = z[:, :3].sum(1)
            out[s, j] = hit[:done].mean(), hit.mean(), price[-1], done
    return out


def factorial(pair, base, rep):
    rng, _, f, idx, x, row, free = geometry(base, rep, 5212200, SMALL)
    y = ndtri(x)
    fourth = y[row, free].argmax(1)
    col = free[np.arange(7) != fourth[:, None]].reshape(-1, 6)
    r = rng.random(col.shape)
    iid = (r * 6).astype(int)
    distinct = r.argsort(1).argsort(1)
    jitter = rng.random(col.shape)
    mean, edge, density = quantiles(f, 6)
    median = ndtri((np.arange(6) + 0.5) * (f[:, None] / 6))
    with np.errstate(invalid="ignore"):
        z = edge * density
    z[:, 0] = 0
    var = 1 - np.diff(z, axis=1) / (f[:, None] / 6) - mean**2
    assert (var > 0).all()
    raw = ndtri((iid + jitter) * (f[:, None] / 6))
    mu, mid = mean[row, iid], median[row, distinct]
    shift = (mean[:, 0] - median[:, 0])[:, None]
    variants = [
        raw,
        mu,
        *(np.where(mask, mu, raw) for mask in (iid == 0, (iid > 0) & (iid < 5), iid == 5)),
        ndtri((distinct + jitter) * (f[:, None] / 6)),
        mean[row, distinct],
        mid,
        mid + shift * (distinct == 0),
        mid + shift * (distinct == 1),
    ]
    np.testing.assert_allclose(variants[-1].sum(1), variants[-2].sum(1), rtol=0, atol=1e-13)
    out = np.empty((2, len(EDITS), 5))
    for j, values in enumerate(variants):
        y[row, col] = values
        for s, w in enumerate(pair):
            z = refine.sweep(field.unpack(w, 16, 10), y, idx, 8.0)
            out[s, j, :3] = z[:, :3].mean(0)
            out[s, j, 3:] = z[:, 3].sum(), z[:, 4].mean()
    spread = np.column_stack([var.mean(0), np.full(6, mean.var(1).mean()), ((mean - median) ** 2).mean(0)])
    return out, spread


def direct(pair, b):
    """Reconstruct all edits directly on Gaussian rows, with no conditional sweep."""
    n = DIRECT
    rng = np.random.default_rng([5212300, b])
    x = rng.standard_normal((n, 10))
    order = x.argsort(axis=1)
    below = order[:, :6]
    row = np.arange(n)
    r = row[:, None]
    old = x[r, below].copy()
    f = ndtr(x[row, order[:, 6]])[:, None]
    real = 6 * ndtr(old) / f
    cat = real.astype(int)
    new = np.argsort(np.argsort(cat + rng.random(cat.shape), axis=1), axis=1)

    def center(k):
        a = ndtri(f * (k / 6))
        b = ndtri(f * ((k + 1) / 6))
        return (np.exp(-a * a / 2) - np.exp(-b * b / 2)) / (f * np.sqrt(2 * np.pi) / 6)

    mean = center(cat)
    exact = ndtri((new + (real - cat)) * f / 6)
    fixed = center(new)
    mid = ndtri((new + 0.5) * f / 6)
    error = ((fixed - mid) * (new == 0)).sum(1)[:, None]
    versions = [
        old,
        mean,
        np.where(cat == 0, mean, old),
        np.where((cat >= 1) & (cat < 5), mean, old),
        np.where(cat == 5, mean, old),
        exact,
        fixed,
        mid,
        mid + error * (new == 0),
        mid + error * (new == 1),
    ]
    pred = []
    for arr in versions:
        x[r, below] = arr
        y, t = panel.choices(pair, x)
        assert np.all(t == order[:, 8])
        pred.append(y)
    pred = np.stack(pred)
    good = pred == t
    z = good.sum(-1).T
    # Signed fix, signed fix activated slot, signed fix fifth, fix, break, edit changes to wrong.
    corr = good[4].astype(int) - good[0]
    mistake = np.where(good[0], pred[4], pred[0])
    act = (mistake[:, :, None] == below[None, :, :]) & (cat[None, :, :] == 5)
    which = act.any(-1)
    fifth = act[:, :, -1]

    def count(m):
        return m.sum(1)

    a = np.stack(
        [
            count(corr),
            count(corr * which),
            count(corr * fifth),
            count(corr == 1),
            count(corr == -1),
            count((corr == 0) & (pred[4] != pred[0])),
            count((corr == 1) & which),
            count((corr == -1) & which),
        ],
        1,
    )
    assert (z[:, 4] - z[:, 0] == a[:, 0]).all()
    return z, a


def verify(a, full):
    f = np.linspace(0.04, 0.999, 512)
    r = expected_order(f)
    np.testing.assert_allclose(r, expected_order(f, 48), rtol=0, atol=5e-9)
    np.testing.assert_allclose(r.mean(1), quantiles(f, 6)[0].mean(1), atol=1e-10)
    for fk in (0.2, 0.9):
        x = ndtr(moments(np.full(14, fk), (np.arange(14) + 0.5) / 14)) / fk
        np.testing.assert_allclose(x.mean(0), 4 / 7)
        np.testing.assert_allclose(x.T @ x / 14, (2 * 0.5 + 5 * 0.25) / 7 + np.eye(7) * 0.75 / 7)
        np.testing.assert_allclose((x**3).mean(0), (1 + 6 / 4) / 7)
    w = panel.terminals()
    bins, edits = [np.stack([gap_lines.perturbed(w, d, s) for s in range(2)], 1) for d in (0, 2)]
    for b in range(len(w)) if full else [0, FIRST, len(w) - 1]:
        hits, events = direct(edits[b], b)
        np.testing.assert_array_equal(hits, a["hits"][b])
        np.testing.assert_array_equal(events, a["events"][b])
        for rep in range(2):
            if b >= FIRST:
                np.testing.assert_allclose(
                    comparison(bins[b], b, rep), a["rules"][b - FIRST, rep], rtol=0, atol=1e-10
                )
            values, spread = factorial(edits[b], b, rep)
            np.testing.assert_allclose(values, a["edits"][b, rep], rtol=0, atol=1e-10)
            np.testing.assert_allclose(spread, a["spread"][b, rep], rtol=0, atol=1e-10)
        print("verified", 2160000 + b, flush=True)


def bootstrap(z, seed, fn):
    """Paired whole-start intervals across both noise levels and every registered contrast."""
    n = len(z)
    k = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 20000)
    point = fn(z.mean(0))
    samples = fn((k @ z.reshape(n, -1) / n).reshape((-1, *z.shape[1:])))
    sd = samples.std(0, ddof=1)
    q = np.quantile(np.max(abs((samples - point) / sd), axis=1), 0.95)
    print(f"Joint 95% bands, critical {q:.4f}")
    return np.stack([point, point - q * sd, point + q * sd], -1)


def risks(m):
    r = m[..., 1:8] / m[..., :1]
    d = m[..., 8:]
    cells = [
        r[..., 1],
        *(r[..., 1] - r[..., j] for j in (4, 6, 5)),
        d[..., 2] - d[..., 1],
        d[..., 2] + d[..., 1],
    ]
    pooled = (m[..., 1] - m[..., 2]).sum(-1) / m[..., 0].sum(-1)
    return np.concatenate([*cells, pooled[..., None]], -1)


def report_rules(raw):
    with np.load(gap_lines.FILE) as z:
        p = z["hits"][0, :, FIRST:].sum(-1).T / gap_lines.N
    v = p * (1 - p) * gap_lines.N / (gap_lines.N - 1)
    iid = v / (CAP // SAMPLE_OPS)
    loss = ((raw[..., 0] - p[:, None, :, None]) ** 2 - v[:, None, :, None] / gap_lines.N).mean(1)
    shift = raw[..., 1].mean(1)
    s = np.concatenate([iid[..., None], loss, shift - shift[:, :, :1]], -1)
    avg = s.mean(0)
    print(f"Development, direction 0, starts 2160012–2160191. Two layouts, 15360 histories, cap {CAP}.")
    print(
        "Provisional cost per history 1024 plus sweep. Capped MSE/iid, uncapped shift vs full, mean M, stops/720."
    )
    for j, name in enumerate(RULES):
        print(
            f"{name:10} {(avg[:, 1 + j] / avg[:, 0]).round(6)} {avg[:, 8 + j].round(7)}",
            round(raw[..., j, 2].mean() / 1e6, 4),
            (raw[..., j, 3] < LARGE * ci.R).sum(),
        )
    names = [
        "distinct",
        "distinct minus midpoint",
        "distinct minus moments",
        "distinct minus order",
        "iid6 minus distinct",
        "iid6 + distinct - 2 full",
    ]
    labels = [f"{k} {s}" for k in names for s in gap_lines.SCALES] + ["full minus distinct, pooled"]
    for label, row in zip(labels, bootstrap(s, 5212101, risks), strict=True):
        print(f"{label:31} {row.round(7)}")


def treatment(x):
    f, g, low, _, high, distinct, fixed, mid, repair, _ = np.moveaxis(x, -1, 0)
    return np.concatenate(
        [g - f, distinct - f, fixed - distinct - g + f, low - high, (mid + fixed) / 2 - repair], -1
    )


def report_edits(p, seed):
    print("Uncapped accuracy change ×1000, magnitude and sign, scales .002 .004")
    print("Mean accuracy", p[:, :, 0].mean(0).round(7))
    for name, row in zip(EDITS, (1000 * (p - p[:, :, :1])).mean(0).T, strict=True):
        print(f"{name:10} {row.round(6)}")
    names = ["mean", "distinct", "interaction", "lowest minus highest", "repair beyond half"]
    labels = [f"{k} {s}" for k in names for s in gap_lines.SCALES]
    for label, row in zip(labels, bootstrap(1000 * p, seed, treatment), strict=True):
        print(f"{label:29} {row.round(6)}")
    effects = p[:, :, 7:8] - p[:, :, [8, 9, 6]]
    print("Fractions of midpoint excess removed by lowest and adjacent shifts")
    print((effects.mean(0)[:, :2] / effects.mean(0)[:, 2:]).round(6))


def report(a):
    report_rules(a["rules"])
    print("\nFactorial, all 192 starts, direction 2. Two layouts of 7680 histories each.")
    v = a["spread"].mean((0, 1))
    print("Within-bin variance, variance of the means, squared midpoint error")
    print(v.round(7))
    print("Each bin's fraction of removed variance", (v[:, 0] / v[:, 0].sum()).round(5))
    raw = a["edits"][..., :3]
    print("Shifts ×1000 in the three label bands under highest collapse")
    print((1000 * (raw[:, :, :, 4] - raw[:, :, :, 0])).mean((0, 1)).round(6))
    report_edits(raw.sum(-1).mean(1), 5212201)
    print(f"\nDirect check with {DIRECT} fresh Gaussian rows per start.")
    report_edits(a["hits"] / DIRECT, 5212301)
    count = a["events"]
    print(
        "Net fixes, choosing edited, choosing fifth, gross fixes, breaks, wrong→wrong, edited fixes and breaks"
    )
    g = count.sum(0)
    print(g)
    print("Edited fraction of gross fixes and breaks")
    print((g[:, 6:] / g[:, 3:5]).round(6))
    print("Edited fraction of net fixes, exploratory")
    for s, row in zip(
        gap_lines.SCALES, bootstrap(count, 5212302, lambda x: x[..., 1] / x[..., 0]), strict=True
    ):
        print(s, row.round(6))


if __name__ == "__main__":
    with np.load(FILE) as z:
        data = dict(z)
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        verify(data, "--verify-all" in sys.argv)
    report(data)
