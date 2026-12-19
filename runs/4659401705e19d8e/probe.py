"""Conditional variance of a fixed network's errors under latest-leader motion."""
from hashlib import sha256
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri

HERE = Path(__file__).resolve().parent
WEIGHTS = Path("data/checkpoints.npz")
END = 2**30
BLOCK = 512
PANELS = {
    "smoke": (5140000, 2**10, [0, END]),
    "main": (5140100, 2**17, [0, END]),
    "replay": (5140200, 2**16, [0, END]),
    "ages": (5140300, 2**14, [2**i for i in range(20, 30)]),
}
METHODS = ["add", "gate", "reverse", "local", "donor"]
BASE = ["p", "p2", "D", "W", "Ipre", "Ilow", "Iall", "Bpre", "Blow", "Ball",
        "Opre", "Olow", "Oall", "J", "frozen", "aligned", "balanced", "Jpre", "Jlow", "Jall",
        "Wlo", "Wmid", "Whi", "Jlo", "Jmid", "Jhi", "truth"]
COLUMNS = BASE + [c+s for c in METHODS for s in ("_pred", "_tp")]


def positions(order):
    """Slots in order X,A,B,U,... (X must be latest among top three)."""
    a, b, c = order[:, :3].T
    k = np.maximum.reduce([a, b, c])
    return np.column_stack((k, np.where(k == a, b, a), np.where(k == c, b, c), order[:, 3:]))


def sample(rng, n):
    g = rng.standard_normal((n, 10))
    first = positions((-g).argsort(axis=1))
    vals = np.take_along_axis(g, first, 1)
    tails = np.column_stack((ndtr(-vals[:, 3:0:-1]), np.zeros(n)))
    widths = -np.diff(tails, axis=1)
    q = widths/tails[:, :1]
    x = -ndtri(tails[:, 1:, None] + widths[:, :, None]*rng.random((n, 3, 2)))

    second = positions(rng.permuted(np.broadcast_to(np.arange(10), (n, 10)), axis=1))
    slots = np.stack((first, second), axis=1).reshape(2*n, 10)
    k = slots[:, :1]
    low = slots[:, 3:]
    low = np.stack((low, rng.permuted(low, axis=1)), axis=1)
    movable = low < k[:, None]
    idx = np.where(movable, rng.random(low.shape), 2).argsort(axis=2)
    pre = low.copy()
    pre[movable] = np.take_along_axis(low, idx, 2)[np.arange(7) < movable.sum(axis=2, keepdims=True)]
    dest = np.empty((2*n, 2, 2, 10), dtype=int)
    dest[..., :3] = slots[:, None, None, :3]
    dest[..., 3:] = np.stack((low, pre), axis=2)
    hist = np.empty_like(dest, dtype=float)
    np.put_along_axis(hist, dest, vals.repeat(2, axis=0)[:, None, None], axis=3)
    return hist, slots[:, [2, 0, 1]], x, q


def linear(h, w):
    return (h.reshape(-1, 16) @ w.T).reshape(*h.shape[:-1], len(w))


def forward(w, hist, x, k, forecast, stress=False):
    """Group by zero-based k. Two lower assignments, two prefix placements each."""
    a, r, o = w
    h = np.zeros((*hist.shape[:-1], 16))
    for t in range(k):
        h = np.maximum(linear(h, r) + hist[..., t, None]*a, 0)
    h = np.maximum(linear(h, r)[..., None, None, :] + x[:, None, None, :, :, None]*a, 0)
    if forecast:
        local = h[..., 1, :] - h[..., 0, :]
        mixed = local - local[:, :, ::-1]
        mean = local
    for t in range(k+1, 10):
        u = linear(h, r) + hist[..., t, None, None, None]*a
        h = np.maximum(u, 0)
        if forecast:
            du = u[..., 1, :] - u[..., 0, :]
            sec = np.divide(h[..., 1, :]-h[..., 0, :], du, where=du != 0,
                            out=(u[..., 0, :] > 0).astype(float))
            mixed = linear(mixed, r)*sec[:, :, ::-1]
            local = linear(local, r)*(u[..., 0, :] > 0)
            if stress:
                mean = linear(mean, r)*(u > 0).mean(-2)[:, :, ::-1]
    z = linear(h, o)
    if not forecast:
        return z, None
    anchor = z[..., 0, :]
    donor = z[:, :, ::-1, :, 1, :]
    add = anchor + (donor - anchor[:, :, ::-1])
    edit = linear(mixed, o)
    preds = (add, add+edit, add-edit, anchor+linear(local, o), donor)
    if stress:
        preds += (anchor+linear(mean, o),)
    return z, preds


def switches(z, guesses, y, q):
    f = z.argmax(-1) != y[:, None, None, :, None]
    truth = f[..., 1] != f[..., 0]
    def mass(event):
        return (event.mean(axis=(1, 2))*q).sum(axis=1)
    out = [mass(truth)]
    for guess in guesses:
        pred = (guess.argmax(-1) != y[:, None, None]) != f[..., 0]
        out.extend([mass(pred), mass(pred & truth)])
    return np.column_stack(out)


def parts(f, q):
    """Per-context raw moments. Axes are context, leaders, lows, prefix, band, replica."""
    def dot(v):
        return (v*q).sum(1)
    def avg(v):
        return v.mean((1, 2, 3))
    f = f.astype(float)
    d = f[..., 1]-f[..., 0]
    m = (f*q[:, None, None, None, :, None]).sum(-2)
    p = avg(m).mean(1)
    m2 = avg(m[..., 0]*m[..., 1])
    D = p-m2
    wband = avg(d*d)*q/2
    jband = wband*q
    W, J = wband.sum(1), jband.sum(1)
    a = np.abs(d)*q[:, None, None, None]
    center = avg(m.mean(-1)*(1-m.mean(-1)))
    frozen = center-J/2
    aligned = center-avg(a.sum(-1)**2)/4
    balanced = center-avg((a.sum(-1)-2*a.max(-1))**2)/4
    i, b, outer, j = [], [], [], []
    for axis in (3, 2, 1):
        # Pair siblings after averaging their independent descendants.
        def cross(a, v):
            return (np.take(a, 0, axis)*np.take(v, 1, axis)).mean(tuple(range(1, axis)))
        wc = cross(d, d)*q/2
        j.append(J-dot(wc))
        wc = wc.sum(1)
        fc = (cross(f[..., 0], f[..., 1])+cross(f[..., 1], f[..., 0]))/2
        mc = (cross(m[..., 0], m[..., 1])+cross(m[..., 1], m[..., 0]))/2
        i.append(W-wc)
        b.append(D-W-(dot(fc)-mc))
        outer.append(m2-mc)
        if axis > 1:
            f, m, d = (v.mean(axis) for v in (f, m, d))
    return np.column_stack((p, p*p, D, W, *i, *b, *outer, J, frozen, aligned,
                            balanced, *j, wband, jband))


def score(w, case, forecast, audit=False):
    hist, y, x, q = case
    n = len(x)
    f = np.empty((2*n, 2, 2, 3, 2), dtype=bool)
    s = np.zeros((2*n, 1+2*len(METHODS)))
    for k in np.unique(y[:, 1]):
        at, = np.where(y[:, 1] == k)
        task = y[at]
        z, guesses = forward(w, hist[at], x[at//2], k, forecast and k >= 4)
        f[at] = z.argmax(-1) != task[:, None, None, :, None]
        if guesses is not None:
            if k == 9:
                np.testing.assert_allclose(guesses[1], z[..., 1, :], atol=1e-10, rtol=1e-12)
                np.testing.assert_array_equal(guesses[1].argmax(-1), z[..., 1, :].argmax(-1))
            else:
                s[at] = switches(z, guesses, task, q[at//2])
    f = f.reshape(n, 2, 2, 2, 3, 2)
    out = np.column_stack((parts(f, q), s.reshape(n, 2, -1).mean(1)))
    if audit:
        from replay import independent
        ref = independent(w, case, forecast)
        np.testing.assert_allclose(out, ref, atol=2e-13, rtol=1e-12)
    return out


def checks(case):
    hist, y, x, q = case
    n = len(x)
    assert np.all(q > 0)
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-13)
    assert np.all((y[:, 0] < y[:, 1]) & (y[:, 2] < y[:, 1]))
    a = np.broadcast_to(hist[..., None, None, :], (2*n, 2, 2, 3, 2, 10)).copy()
    a[np.arange(2*n), :, :, :, :, y[:, 1]] = np.repeat(x, 2, axis=0)[:, None, None]
    order = a.argsort(axis=-1)
    np.testing.assert_array_equal(order[..., -2], np.broadcast_to(y[:, None, None, :, None], a.shape[:-1]))
    np.testing.assert_array_equal(order[..., 0, :], order[..., 1, :])
    sort = np.sort(a, axis=-1).reshape(n, 8, 3, 2, 10)
    assert (sort == sort[:, :1]).all()
    assert ((hist[:, :, 0] == hist[:, :, 1]) | (np.arange(10) < y[:, None, 1:2])).all()
    assert np.all(np.diff(np.sort(a, axis=-1), axis=-1) > 0)


def run(panel):
    seed, n, ages = PANELS[panel]
    print(f"{panel=} {seed=} {n=} {ages=} {BLOCK=} weights={sha256(WEIGHTS.read_bytes()).hexdigest()}", flush=True)
    rng = np.random.default_rng(seed)
    with np.load(WEIGHTS) as db:
        models = [[tuple(db[f"s{s}.{age}.{m}"] for m in ("Wi", "Wh", "Wo")) for s in range(5)]
                  for age in ages]
    if panel == "replay":
        from replay import draw, independent
    else:
        draw, independent = sample, score
    stats = np.empty((n//BLOCK, len(ages), 5, len(COLUMNS)))
    moment = np.zeros(6)
    freq = np.zeros(10)
    start = time.monotonic()
    for i in range(n//BLOCK):
        case = draw(rng, BLOCK)
        if i == 0 or panel == "smoke":
            checks(case)
        _, y, _, q = case
        moment += np.r_[q.sum(0), (q*q).sum(0)]
        freq += np.bincount(y[:, 1], minlength=10)
        for t, (age, row) in enumerate(zip(ages, models)):
            for s, w in enumerate(row):
                kwargs = {"audit": True} if panel == "smoke" else {}
                raw = independent(w, case, age == END, **kwargs)
                stats[i, t, s] = raw.mean(0)
        if (i+1) % 32 == 0 or i+1 == n//BLOCK:
            r = getrusage(RUSAGE_SELF)
            print(f"{panel} blocks={i+1}/{n//BLOCK} cpu={r.ru_utime+r.ru_stime:.2f} wall={time.monotonic()-start:.2f} rssKiB={r.ru_maxrss}", flush=True)
    assert np.isfinite(stats).all()
    print("q means, second moments", moment/n, "k counts", freq.astype(int))
    print("block stats digest", sha256(stats.tobytes()).hexdigest(), flush=True)
    if panel != "smoke":
        np.savez_compressed(HERE/f"{panel}.npz", stats=stats, counts=freq, q=moment, names=COLUMNS, ages=ages)


if __name__ == "__main__":
    run(sys.argv[1])
