"""Integrated conditional class disagreements and finite-code tests."""

import numpy as np

from curves import Curve, KERNEL, NAMES, load, redraw, task


def mean_ci(values, scale=100, digits=3):
    x = np.asarray(values, float) * scale
    return f"{x.mean():.{digits}f}±{1.96 * x.std(ddof=1) / np.sqrt(len(x)):.{digits}f}"


def ratio(x, y):
    r = x.mean() / y.mean()
    d = (x - r * y) / y.mean()
    return f"{100 * r:.2f}±{196 * d.std(ddof=1) / np.sqrt(len(d)):.2f}"


def wilson(test):
    n, k = len(test), test.sum()
    p, z = k / n, 1.96
    c, h = p + z * z / (2 * n), z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    q = 100 / (1 + z * z / n)
    return f"{k}/{n}={100 * p:.2f}[{q * (c - h):.2f},{q * (c + h):.2f}]"


def attribution(a, b, target, d):
    def cap(c, p):
        return Curve(
            np.column_stack([np.minimum(c.p, p[:, None]), np.ones(len(p))]),
            np.column_stack([c.y, np.full(len(p), -1, dtype=np.int32)]),
        )

    def low(c):
        return ~((c.y == target.y[:, [0]]) | (c.y == target.y[:, [2]]) | (c.y == 9))

    below, through = (cap(a, p).distance(cap(b, p)) for p in target.p[:, :2].T)
    # Collapsing all lower labels removes exactly those flips between two lower labels.
    x, y = low(a), low(b)
    collapsed = Curve(a.p, np.where(x, 10, a.y)).distance(Curve(b.p, np.where(y, 10, b.y)))
    xor = Curve(a.p, x.astype(np.int32)).distance(Curve(b.p, y.astype(np.int32)))
    intrusion = xor + d - collapsed
    assert (intrusion >= -1e-12).all() and (intrusion <= d + 1e-12).all()
    return below, through - below, d - through, intrusion


def pair_inputs(seed, t, k, n):
    skip = 1024 if seed == 732000 else 0  # remove example smoke rows
    x = np.random.default_rng(seed + 10 + t).normal(size=(n + skip, 9))[skip:]
    u = np.random.default_rng(seed + 20 + 10 * t + k).random((n + skip, t - k))[skip:]
    return x, u


def controls(w, x, y, a, b, d, seed, cal):
    # Original prefix masks, original last masks (both), then refresh only one set.
    old = w.offset(x)
    lin = w.offset(y, freeze=x)
    both = a.distance(w.curves(lin, old))
    newpre = a.distance(w.curves(w.offset(y), old))
    newlast = a.distance(w.curves(lin))
    rng = np.random.default_rng(seed + 120)
    if seed == 732000:
        rng.normal(size=(256, 9))
        rng.random((256, 7))
    u = rng.normal(size=(cal, 9))
    v = redraw(u, rng.random((cal, 7)), 9, 2)
    reference = w.responses(u).distance(w.responses(v))
    const = reference.mean()
    mae = abs(both - d)
    print(
        f"  Dhat frozen={mean_ci(both)} frozen/D={ratio(both, d)}%",
        f"newPrefix={mean_ci(newpre)} newLast={mean_ci(newlast)} calibration={100 * const:.3f}",
    )
    print(
        "  MAE zero,cal,frozen,newPrefix,newLast",
        *(mean_ci(abs(e - d)) for e in (0, const, both, newpre, newlast)),
        "frozen-zero",
        mean_ci(mae - d),
        "newPrefix/frozen",
        ratio(abs(newpre - d), mae) + "%",
    )
    # One direct probe at the conditional median of each task branch.
    ends = task(x).p
    widths = np.diff(ends, axis=1, prepend=0.0)

    def probe(curve):
        mids = ends - widths / 2
        idx = (mids[:, :, None] > curve.p[:, None, :]).sum(axis=2)
        return np.take_along_axis(curve.y, idx, axis=1)

    three = (widths * (probe(a) != probe(b))).sum(axis=1)
    print(
        "  Explore MAE calibration median,three branch probes,three−newPrefix",
        mean_ci(abs(np.median(reference) - d)),
        mean_ci(abs(three - d)),
        mean_ci(abs(three - d) - abs(newpre - d)),
    )
    # How much integrated disagreement remains with the original nine masks?
    mask_equal = np.ones(len(x), bool)
    h = g = np.zeros((len(x), 16))
    for v, u in zip(x.T, y.T):
        h = np.maximum(h @ w.wh.T + v[:, None] * w.wi, 0)
        g = np.maximum(g @ w.wh.T + u[:, None] * w.wi, 0)
        mask_equal &= ((h > 0) == (g > 0)).all(axis=1)
    print(
        "  Explore equal-prefix-masks",
        wilson(mask_equal),
        "their D",
        mean_ci(d[mask_equal]) if mask_equal.sum() > 1 else "-",
        "share",
        ratio(d * mask_equal, d) + "%",
    )
    assert np.allclose(lin[mask_equal], w.offset(y)[mask_equal], atol=1e-10)


def pairs(seed, n, cal, names=NAMES, cuts=(9, 6, 3), full=True):
    for t in cuts:
        print(
            f"PAIRS t={t} N={n} PCG64 x={seed + 10 + t} redraw={seed + 20 + 10 * t}+k",
            *([f"cal={seed + 120} Ncal={cal}"] if t == 9 and full else []),
            flush=True,
        )
        x, u = pair_inputs(seed, t, 2, n)
        y = redraw(x, u, t, 2)
        target = task(x)
        assert target.distance(task(y)).max() == 0
        ordered = redraw(x, u, t, 2, True)
        alt = {}
        for k in [3, 8] if t == 9 else [3]:
            _, q = pair_inputs(seed, t, k, n)
            alt[k] = redraw(x, q, t, k)
        for name in names:
            w = load(name)
            a, b = w.responses(x), w.responses(y)
            d = a.distance(b)
            assert a.distance(a).max() == 0
            if t == 9:
                err = (a.distance(target) + b.distance(target)) / 2
                large = d > 0.1
                s = a.distance(w.responses(ordered))
                print(
                    name,
                    "D2",
                    mean_ci(d),
                    "order",
                    mean_ci(s),
                    "order/D2",
                    ratio(s, d) + "%",
                    "task error",
                    mean_ci(err),
                    "D2/(2err)",
                    ratio(d, 2 * err) + "%",
                )
                print(
                    "  >.10",
                    wilson(large),
                    "share",
                    ratio(d * large, d) + "%",
                    "<=.001",
                    wilson(d <= 0.001),
                    "p50/p90/p99",
                    np.round(100 * np.quantile(d, [0.5, 0.9, 0.99]), 4),
                )
                print(
                    "  Explore shares low/middle/high and either lower",
                    *(ratio(r, d) for r in attribution(a, b, target, d)),
                )
                if full:
                    controls(w, x, y, a, b, d, seed, cal)
            else:
                print(name, "D2", mean_ci(d), "order", mean_ci(a.distance(w.responses(ordered))))
            print(
                "  ", *(f"D{k} {mean_ci(a.distance(w.responses(v)))}" for k, v in alt.items()), flush=True
            )


def groups(seed, n, names=NAMES):
    print(f"CODES t=9 PCG64={seed + 130} independent groups={n}, each 8 train + 8 test.")
    print(
        "K=1,2,4 cells. Lower via optimal empirical partition. Upper via test nearest plurality.",
        "Known task decoder also feasible for every K.",
    )
    rng = np.random.default_rng(seed + 130)
    if seed == 732000:
        rng.normal(size=(64, 9))
        rng.random((64 * 16, 7))
    u = rng.normal(size=(n, 9))
    x = np.repeat(u, 16, axis=0)
    q = rng.random((len(x), 7))
    for ordered in [False, True]:
        print("  top2 and full order" if ordered else "  top2")
        y = redraw(x, q, 9, 2, ordered)
        for name in names:
            w = load(name)
            curves = w.responses(y)
            results = curves.partitions()
            assert (np.diff(results[:, :3]) <= 1e-12).all()
            task_err = curves.distance(task(y)).reshape(n, 16).mean(axis=1)
            print(
                name,
                "lower",
                *(mean_ci(v) for v in results.T[:3]),
                "upper",
                *(mean_ci(v) for v in results.T[3:]),
                "task",
                mean_ci(task_err),
                flush=True,
            )


def histories(seed, n):
    print(f"HISTORIES t=9 PCG64={seed + 160} N={n} all zoo checkpoints shared inputs.")
    print(
        "model log2seq (init=0), task error E, D2, variance V=D2/2, bias^2 B=E-V, V/E %,",
        "explore D2 ordered, non-top2 intrusion D, D on L/M/H (unconditional contributions)",
    )
    rng = np.random.default_rng(seed + 160)
    x = rng.normal(size=(n, 9))
    q = rng.random((n, 7))
    y, yord = (redraw(x, q, 9, 2, ordered) for ordered in (False, True))
    target = task(x)
    for name in NAMES[1:]:
        history = {}
        for exp in [0, *range(20, 31)]:
            w = load(name, 2**exp if exp else 0)
            if exp == 30:
                assert all(np.array_equal(a, b) for a, b in zip(w, load(name)))
            a, b = w.responses(x), w.responses(y)
            e = (a.distance(target) + b.distance(target)) / 2
            d = a.distance(b)
            B = e - d / 2
            assert B.min() > -1e-12
            below, mid, above, lower = attribution(a, b, target, d)
            order = a.distance(w.responses(yord))
            history[exp] = (e, d, B, lower)
            print(
                name,
                exp,
                *(mean_ci(v, digits=2) for v in (e, d, d / 2, B)),
                ratio(d, 2 * e),
                *(mean_ci(v, digits=2) for v in (order, lower, below, mid, above)),
            )
        for f, g in [(24, 30), (26, 27)] if name == "s2" else [(24, 30)]:
            e0, d0, b0, i0 = history[f]
            e1, d1, b1, i1 = history[g]
            gain = e0 - e1
            r0, r1 = d0.mean() / (2 * e0.mean()), d1.mean() / (2 * e1.mean())
            influence = (d1 / 2 - r1 * e1) / e1.mean() - (d0 / 2 - r0 * e0) / e0.mean()
            print(
                f"  {name} {f}->{g} gain",
                mean_ci(gain),
                "D2 decrease",
                mean_ci(d0 - d1),
                "V/E increase",
                mean_ci(r1 - r0 + influence),
                "bias^2 decrease",
                mean_ci(b0 - b1),
                "share of gain",
                ratio(b0 - b1, gain) + "%",
                "intrusion decrease",
                mean_ci(i0 - i1),
                flush=True,
            )


def coverage(seed, n, names=NAMES):
    print(
        f"EXPLORATORY finite code K=1,2,4,8 PCG64={seed} N={n} independent groups",
        "of 128. Oracle lower sees z before choosing. Upper 64 train medoids, 64 test.",
    )
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 9))
    q = rng.random((n, 128, 7))
    for ordered in (False, True):
        print("  top2 and order" if ordered else "  top2")
        for name in names:
            res = np.empty((n, 8))
            w = load(name)
            for j in range(0, n, 256):
                r = slice(j, j + 256)
                y = redraw(x[r].repeat(128, axis=0), q[r].reshape(-1, 7), 9, 2, ordered)
                c = w.responses(y)
                KERNEL.coverage(len(x[r]), c.p.shape[1], c.p, c.y, res[r])
            assert (np.diff(res[:, :4]) < 1e-12).all() and (np.diff(res[:, 4:]) < 1e-12).all()
            print(
                name,
                "lower",
                *(mean_ci(v) for v in res.T[:4]),
                "upper",
                *(mean_ci(v) for v in res.T[4:]),
                flush=True,
            )
