"""Approximate a learned cut-nine state by a bounded number of thresholds and labels."""

from math import comb

import numpy as np

from curves import Curve, KERNEL, load, NAMES, task
from measure import mean_ci, wilson


def rounded(target, grid, warp):
    a = 1 - np.sqrt(1 - target.p) if warp else target.p
    u = np.rint(a * grid) / grid
    return Curve(u * (2 - u) if warp else u, target.y)


def optimal(c, target, q, warp=False, mode=2):
    n, k = c.p.shape
    assert 2 * k + 2 <= 64
    grid = 2**q if q else 0
    loss = np.empty((n, 8))
    assert mode in (0, 2, 3)
    size = 4 if mode == 3 else 3
    y = np.empty((n, size), np.int32)
    p = np.empty((n, size))
    # Only the fixed-label control reads these tags. An encoder can omit them.
    tags = np.zeros((n, 3), np.int32) if target is None else target.y
    KERNEL.fit_steps(n, k, -grid if warp else grid, mode, c.p, c.y, tags, loss, p, y)
    assert (np.diff(loss[:, :6]) <= 1e-12).all()
    assert (loss[:, 7] + 1e-12 >= loss[:, 2]).all()
    assert (loss[:, 6] + 1e-12 >= loss[:, 7]).all()
    if q:
        levels = 1 - np.sqrt(1 - p) if warp else p
        assert (levels * grid == np.rint(levels * grid)).all()
    baseline = None
    if target is not None:
        baseline = c.distance(rounded(target, grid, warp) if q else target)
        assert (loss[:, 6] <= baseline + 1e-12).all()
    code = Curve(p, y)
    np.testing.assert_allclose(c.distance(code), loss[:, mode or 7], atol=1e-12)
    return loss, baseline, code


def brute(c, target, warp=False):
    # All 153 ordered threshold pairs on a 16-bin probability grid.
    wanted, _, _ = optimal(c, target, 4, warp)
    grid = np.arange(17) / 16
    if warp:
        grid = grid * (2 - grid)
    for r, (p, y) in enumerate(zip(c.p, c.y)):
        edges = np.unique(np.r_[0, p, grid])
        freq = np.eye(10)[y[p.searchsorted(edges[:-1], side="right")]] * np.diff(edges)[:, None]
        sums = np.vstack([np.zeros(10), freq.cumsum(axis=0)])[edges.searchsorted(grid)]
        i, j = np.triu_indices(17)
        a, b, d = sums[i], sums[j] - sums[i], sums[-1] - sums[j]

        def peak(arr):
            return arr.max(axis=1)

        flexible = peak(a) + peak(b) + peak(d)
        fixed = a[:, target.y[r, 0]] + b[:, 9] + d[:, target.y[r, 2]]
        old = peak(a[:, :9]) + b[:, 9] + peak(d[:, :9])
        np.testing.assert_allclose(
            1 - np.max([flexible, fixed, old], axis=1), wanted[r, [2, 6, 7]], atol=1e-12
        )


def compact(seed, n, names=NAMES):
    x = np.random.default_rng(seed).normal(size=(n, 9))
    target = task(x)
    print(f"EXPLORATORY cut-nine encoders PCG64={seed} n={n}. q bits for CDF grid resolution.")
    print(
        "k=0..5 interior cuts, free class tags. Also k=2 fitted task labels, old/9/old,",
        "actual sorted task at grid precision, k2 task error.",
    )
    for q in (4, 6, 8, 10, 12):
        print(
            "  q",
            q,
            "packed bits k=0..5",
            *[(comb(2**q + k, k) * 10 ** (k + 1) - 1).bit_length() for k in range(6)],
            "old/9/old",
            (comb(2**q + 2, 2) * 81 - 1).bit_length(),
        )
    for name in names:
        w = load(name)
        c = w.responses(x)
        for q in (0, 4, 6, 8, 10, 12):
            loss, baseline, code = optimal(c, target, q)
            if q == 0:
                exact = loss
            else:
                assert (
                    (loss[:, 2] >= exact[:, 2] - 1e-12) & (loss[:, 2] <= exact[:, 2] + 2**-q + 1e-12)
                ).all()
            print(
                name,
                q or "real",
                *(mean_ci(v, digits=4) for v in loss.T),
                mean_ci(baseline),
                mean_ci(code.distance(target)),
            )
            if q in (0, 8):
                print(
                    "  P(k2 D>.001)",
                    wilson(loss[:, 2] > 0.001),
                    "D(task labels)−D(free)",
                    mean_ci(loss[:, 6] - loss[:, 2]),
                    flush=True,
                )


def pack(code):
    a, b = (code.p[:, :2] * 256).astype(np.int64).T
    index = (b * (b + 1) // 2 + a) * 1000 + code.y @ [100, 10, 1]
    assert (index < 2**25).all() and (index >= 0).all()
    return index.astype(np.uint32)


def unpack(index):
    j, labels = np.divmod(index.astype(np.int64), 1000)
    b = ((np.sqrt(1 + 8 * j) - 1) / 2).astype(np.int64)
    a = j - b * (b + 1) // 2
    return Curve(
        np.column_stack([a / 256, b / 256, np.ones(len(j))]),
        (labels[:, None] // [100, 10, 1] % 10).astype(np.int32),
    )


def separation(seed, n, names=NAMES, mixed=False):
    from curves import redraw

    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, 9))
    draws = rng.random(size=(n, 8, 7))
    bits = 22 if mixed else 25
    print(f"FRESH comparison PCG64={seed} groups={n} x 8. K=2 with exact top two and order vs {bits} bits.")
    print(
        "Normal 95% paired estimates. Simultaneous one-sided 95% empirical Bernstein for",
        "six code losses and six gaps (MC only).",
    )
    log = np.log(2 * 12 / 0.05)

    def penalty(v, width):
        return np.sqrt(2 * v.var(ddof=1) * log / n) + width * 7 * log / (3 * (n - 1))

    for name in names:
        w = load(name)
        results = np.empty((n, 6 if mixed else 3))
        for start in range(0, n, 2048):
            r = slice(start, start + 2048)
            x = redraw(base[r].repeat(8, axis=0), draws[r].reshape(-1, 7), 9, 2, True)
            c = w.responses(x)
            lower = c.partitions(test=False)
            _, _, code = optimal(c, None, 8)
            actual = unpack(pack(code))
            assert np.array_equal(code.p, actual.p) and np.array_equal(code.y, actual.y)
            results[r, :2] = lower
            losses = [c.distance(actual)]
            if mixed:
                from codec import encode, decode

                word, best, old = encode(c)
                risk = c.distance(decode(word))
                np.testing.assert_allclose(risk, best, atol=1e-12, rtol=0)
                losses = [risk, c.distance(rounded(task(x), 256, True)), old, *losses]
            results[r, 2:] = np.stack(losses, axis=1).reshape(-1, 8, len(losses)).mean(axis=1)
        zero, one, risk = results.T[:3]
        gap = one - risk
        print(
            name,
            "K1 LB",
            mean_ci(zero, digits=4),
            "K2 LB",
            mean_ci(one, digits=4),
            f"{bits}-bit",
            mean_ci(risk, digits=4),
            "gap",
            mean_ci(gap, digits=4),
            f"risk UB={100 * (risk.mean() + penalty(risk, 1)):.4f}",
            f"gap LB={100 * (gap.mean() - penalty(gap, 2)):.4f}",
            flush=True,
        )
        if mixed:
            print(
                "  D(sorted22,old22,free25), then paired excess vs mixed22",
                *(mean_ci(v, digits=4) for v in results.T[3:]),
                *(mean_ci(v - risk, digits=4) for v in results.T[3:]),
                flush=True,
            )


def dictionary(bits):
    # The finest grid has earlier-position labels on both sides of class 9.
    q = (bits - 6) // 2
    count = 81 * comb(2**q + 2, 2)
    # Free tags on coarser grids. Merge empty and repeated segments first.
    count += sum(10 * 9**k * comb(2 ** (q - 3) - 1, k) for k in range(3))
    for h in range(q - 3, 1, -1):
        total = count + 10 * 9**3 * comb(2**h - 1, 3)
        if total <= 2**bits:
            return total, (q, q - 3, h)
    raise ValueError(bits)


def adaptive(seed, n, names=NAMES):
    x = np.random.default_rng(seed).normal(size=(n, 9))
    target = task(x)
    print(f"EXPLORATORY adaptive vocabulary PCG64={seed} n={n}. Loss % on uniform vs upper-refined grids.")
    vocabs = {b: dictionary(b) for b in (20, 22, 24, 32)}
    for b, (total, grids) in vocabs.items():
        print(f"  b={b} states<={total} bins(old,free2,free3)", *(2**q for q in grids))
    for name in names:
        c = load(name).responses(x)
        results = {}
        for warp in (False, True):
            unique = {q for total, grids in vocabs.values() for q in grids}
            fit = {q: optimal(c, target, q, warp)[0] for q in sorted(unique)}
            for b, (_, (a, d, e)) in vocabs.items():
                loss = np.stack([fit[a][:, 7], fit[d][:, 2], fit[e][:, 3]])
                results[b, warp] = loss.min(axis=0)
        for b in vocabs:
            u, w = (results[b, flag] for flag in (False, True))
            print(name, b, *(mean_ci(v, digits=4) for v in (u, w, u - w)), flush=True)
