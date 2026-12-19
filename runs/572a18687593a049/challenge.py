"""Can interactions improve the accuracy-optimal shared score at its decision boundary?"""

import numpy as np
from scipy.special import ndtri

from scores import STEPS, asym, center, forward, metrics, nets, scale, stat, tent
from study import fmt

GRID = np.r_[0.0, np.exp2(np.arange(-12, 3))]


def inputs(u):
    return np.clip(ndtri(u), -6, 6)


def shifts(x, rng):
    """Place each item in the same slot. Balance every other slot by cycling."""
    N, n = x.shape
    slot = rng.integers(n, size=N)
    order = rng.random((N, n - 1)).argsort(1)
    cycles = (np.arange(n - 1)[:, None] + np.arange(n - 1)) % (n - 1)
    rest = np.array([np.delete(np.arange(n), i) for i in range(n)])
    for c in range(n):
        members = np.flatnonzero(slot == c)
        for start in range(0, len(members), 512):
            idx = members[start : start + 512]
            data = x[idx]
            sorted_except = np.sort(data[:, rest], axis=2)
            cols = order[idx][:, None, cycles]
            tokens = np.take_along_axis(sorted_except[:, :, None, :], cols, axis=3)
            seq = np.empty((len(idx), n, n - 1, n))
            seq[:, :, :, c] = data[:, :, None]
            seq[:, :, :, :c] = tokens[:, :, :, :c]
            seq[:, :, :, c + 1 :] = tokens[:, :, :, c:]
            yield idx, c, seq.reshape(-1, n)


def focal(x, rng, ws):
    """All centered focal scores, one row per independent input."""
    n = x.shape[1]
    out = np.empty((len(ws), *x.shape))
    for idx, c, seq in shifts(x, rng):
        for k, w in enumerate(ws):
            z = forward(seq, w)
            v = z[:, c] - z.mean(1)
            out[k, idx] = v.reshape(-1, n, n - 1).mean(2)
    return out


def ties(n, count, rng):
    """Columns 0,1 are high,low at equal S. Column 2 changes branch."""
    p, r = 1 / (n - 1), (n - 2) / (n - 1)
    s = rng.random((count, 1)) ** (1 / (n - 1))
    other = s * rng.random((count, n - 2))
    low = np.c_[1 - p * s, r * s, r * other]
    high = low.copy()
    high[:, 2] = 1 - p * other[:, 0]
    return low, high


def quartet(n, count, seed):
    rng = np.random.default_rng(seed)
    pair = ties(n, count, rng)
    pi = rng.random((count, n)).argsort(1)
    rows = np.arange(count)
    a, b = pi[:, :2].T
    design = []
    for u in pair:
        x = np.empty_like(u)
        x[rows[:, None], pi] = inputs(u)
        design.append(x)
        y = x.copy()
        y[rows, a], y[rows, b] = x[rows, b], x[rows, a]
        design.append(y)
    return design, (rows, a, b, pi[:, 2])


def boundary(n, est, logits):
    x, (i, a, b, c) = est
    z = [logits(v) for v in x]
    low, high = ((y[i, a] - y[i, b] - w[i, a] + w[i, b]) / 2 for y, w in zip(z[::2], z[1::2]))
    return (high - low) * factor(n), low, high


def factor(n):
    r = (n - 2) / (n - 1)
    return n / (n - 1) * r ** (n - 1)


def derivative(n, ws, count=65536):
    tests = [quartet(n, count, root + n) for root in (873300, 873400)]
    print("boundary n N seeds", n, count, 873300 + n, 873400 + n)
    print("s updates derivative SE E_low E_high repeat")
    rows = []
    for (s, t), w in ws.items():
        result = []
        for test in tests:
            d, l, h = boundary(n, test, lambda x: forward(x, w))
            result += [*stat(d), l.mean(), h.mean()]
        print(s, t, fmt(result))
        rows.append(result)
    return np.array(rows)


def choose(S, m, y):
    rms = np.sqrt(np.mean(center(m) ** 2))
    accs = [((S + v * m / rms).argmax(1) == y).mean() for v in GRID]
    return rms, GRID[np.argmax(accs)], scale(m, y)


def steady(S, m, y, fit):
    rms, w, temp = fit
    base = (S.argmax(1) == y).astype(float)
    gain = ((S + w * m / rms).argmax(1) == y).astype(float) - base
    logloss, _ = metrics(m * temp, y)
    pure = m.argmax(1) == y
    return [*stat(gain + base), *stat(gain), *stat(pure), *stat(logloss)]


def calibrate(n, ws, count=32768):
    print("focal n N seeds", n, count, 873500 + n, 873600 + n, 873700 + n)
    scores = []
    for tag in (873500, 873600, 873700):
        rng = np.random.default_rng(tag + n)
        u = rng.random((count, n))
        S = tent(u)
        y = np.argpartition(u, -2, axis=1)[:, -2]
        M = focal(inputs(u), rng, ws.values())
        print("focal seed, S acc SE", tag + n, *stat(S.argmax(1) == y), flush=True)
        if tag == 873500:
            fit = np.array([choose(S, m, y) for m in M])
        else:
            scores.append(np.array([steady(S, m, y, f) for m, f in zip(M, fit)]))
        del M
    print("s updates rms w invT acc SE paired_gain SE Macc SE MtunedCE SE then repeat")
    for (s, t), row in zip(ws, np.column_stack((fit, *scores))):
        print(s, t, fmt(row))
    return fit, np.array(scores)


def run(n):
    steps = STEPS[:5]
    ws = nets(n, steps)
    der = derivative(n, ws)
    fit, checks = calibrate(n, ws)
    ceil = ((n - 2) / (n - 1)) ** (n - 2)
    for t in steps:
        q = np.array([j == t for s, j in ws])
        d = der[q]
        m = checks[:, q, :]
        a = d[:, ::4] - 4 * d[:, 1::4]
        b = m[:, :, 0] - ceil
        paired = m[:, :, 2] - 4 * m[:, :, 3]
        print(
            "summary n,t both derivative-4SE>0, min derivative, acc point>.01, acc-4SE>.01, paired-4SE>0",
            n,
            t,
            (a.min(1) > 0).sum(),
            d[:, ::4].min(),
            (b.min(0) > 0.01).sum(),
            ((b - 4 * m[:, :, 1]).min(0) > 0.01).sum(),
            (paired.min(0) > 0).sum(),
        )
    return der, fit, checks


def preflight(n):
    from scipy.special import ndtr

    rng = np.random.default_rng(872999)
    count = 256
    x = rng.normal(size=(count, n))
    w = nets(n, (0,))[0, 0]
    m = focal(x, np.random.default_rng(872999), [w])[0]
    perm = rng.permutation(n)
    v = focal(x[:, perm], np.random.default_rng(872999), [w])[0]
    np.testing.assert_allclose(v, m[:, perm], atol=3e-14)
    test = quartet(n, count, 872999)
    A = rng.standard_normal((n, n))
    null = lambda x: np.sin(x) @ A + asym(ndtr(x))
    d, _, _ = boundary(n, test, null)
    assert abs(d).max() < 1e-13
    # Collapse of general additive logits even for a fixed asymmetric matrix.
    E = A - A.mean(1, keepdims=True)
    err = 0.0
    for ix, c, xx in shifts(x, rng):
        z = center(np.sin(xx) @ A)[:, c].reshape(-1, n, n - 1).mean(2)
        pred = np.sin(x[ix]) * (E[c, c] - (E[:, c].sum() - E[c, c]) / (n - 1))
        err = max(err, abs(center(z) - center(pred)).max())
    print(
        "preflight",
        n,
        "max permutation, null derivative, additive collapse residual",
        abs(v - m[:, perm]).max(),
        abs(d).max(),
        err,
    )
    assert err < 1e-13
