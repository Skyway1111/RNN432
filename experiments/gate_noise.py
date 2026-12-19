"""Does noise that moves two decision boundaries determine how the connections grow?
Finding: research/findings/overlap.md
"""

import sys
from hashlib import sha256
from types import SimpleNamespace

import numpy as np

from az import centers as c
from az import overlap as o
from az import response
from experiments.gate_overlap import TAPS, Paired

AGES = (2048, 4096, 8192)
SEEDS = range(3310000, 3310384)
SCHEMES = ("full", "nobend", "linear", "frozen")
SHARES = (0.5, 0.1, 0.9, 0.25, 0.75)


def policy(m=1, v=1, batch=1024, fixed=0, rate=1):
    return [m, m, v, v, batch, fixed, rate]


def interventions(late):
    options = dict(N=policy())
    if late:
        options.update(
            small=policy(batch=256),
            large=policy(batch=4096),
            suppress=policy(0, 0),
            half=policy(0.5, 0.5),
            twice=policy(2, 2),
            reverse=policy(-1, -1),
            dm=policy(m=0),
            dv=policy(v=0),
            am=policy(m=2),
            av=policy(v=2),
            p=[0, 1, 0, 1, 1024, 0, 1],
            n=[1, 0, 1, 0, 1024, 0, 1],
            fp=policy(fixed=1),
            fm=policy(0, 0, fixed=1),
            fa=policy(2, 2, fixed=1),
            lrhalf=policy(rate=0.5),
            lrhigh=policy(rate=1.5),
        )
        for f in SHARES:
            options[f"slope-{f}"] = policy()
    for k in (0, 2):
        options[f"width-{k}"] = policy()
    return list(options), np.array(list(options.values()), float)


def arms(state, age, names):
    """Retain all optimizer state. Only the last few arms change any starting weights."""
    z = np.repeat(state[None], len(names), 0)
    t = c.pack(state[None], age)[0]
    a, b, lam, x = c.coord(t)
    for k, name in enumerate(names):
        change, sep, num = name.partition("-")
        if not sep:
            continue
        v = float(num)
        if change == "slope":
            new = c.rebuild(t, v * (a + b), (1 - v) * (a + b), lam, x)
        else:
            new = c.rebuild(t, a, b, lam * v, x)
        z[k, 0] = c.expand(state[0], new[0])
    q = o.mass(z[:, 0], np.broadcast_to(state[0], z[:, 0].shape))
    assert np.max(q[:, 3:5]) < 1.0e-12
    return z


def prepare(states, age):
    names, opt = interventions(age == AGES[-1])
    seed = np.array([s for s, z in states])
    init = np.stack([arms(z, age, names) for s, z in states])
    s = SimpleNamespace(seed=seed, age=age, names=names, opt=opt, init=init, idx=names.index)
    s.scalar = np.stack([o.scalar(z, age, TAPS) for _, z in states])
    if age == AGES[-1]:
        j = names.index("slope-0.5")
        s.force = np.array([[o.pressure(w) for w in z[j : j + len(SHARES), 0]] for z in init])
    n, d = len(seed), len(names)
    src = init.reshape(-1, 3, 10)
    opts = np.tile(opt, (n, 1))

    # Chunking only changes the working set. No future observations are used.
    def part(start):
        q = src[start : start + 96]
        u = opts[start : start + 96]
        estim = [c.forecast(q, age, u, TAPS, scheme) for scheme in SCHEMES]
        f = estim[0]
        return (
            np.stack([v.weights(q[:, 0], age, TAPS, u[:, 6]) for v in estim], 1),
            f.v,
            f.error(1 - o.solve(q[:, 0])["first"]),
            f.covariance.diagonal(axis1=2, axis2=3),
            np.stack([v.valid for v in estim], 1),
            f.stiffness,
        )

    def stack(blocks):
        return np.concatenate(blocks).reshape(n, d, *blocks[0].shape[1:])

    s.guess, s.v, s.error, s.var, s.valid, s.stiff = map(stack, zip(*(part(t) for t in range(0, n * d, 96))))
    print("age", age, "eligible", n, "prediction digest", sha256(s.guess.tobytes()).hexdigest(), flush=True)
    return s


def observe(s):
    results = []
    fingerprint = sha256()
    for seed, z in zip(s.seed, s.init):
        row = []
        for w, state, bad in c.train(z, s.opt, s.age, [seed, 1 + AGES.index(s.age)], TAPS):
            fingerprint.update(state.tobytes())
            flat = w.reshape(-1, 10)
            ok = o.oriented(flat)
            stats = o.solve(flat)
            # Exact per-update Gaussian errors. Count any loss of orientation.
            errors = 1 - stats["first"]
            if not ok.all():
                errors[~ok] = o.mass(flat[~ok], flat[~ok])[:, 2]
            centers = stats["cut"].reshape(*w.shape[:2], 2)
            row.append((state, errors.reshape(w.shape[:2]).mean(0), centers.var(0), bad, (~ok).sum()))
        results.append(row)
    s.path, s.actual, s.observed_var, s.bad, s.lost = [
        np.asarray([[r[i] for r in a] for a in results]).swapaxes(1, 2)
        if i < 4
        else sum(r[i] for a in results for r in a)
        for i in range(5)
    ]
    print(
        "outcome digest",
        fingerprint.hexdigest(),
        "orientation losses",
        s.lost,
        "disabled",
        s.bad[:, :, -1].sum(),
        flush=True,
    )
    s.start = s.init[:, :, 0]
    s.weights = s.path[:, :, :, 0]
    s.move = s.weights - s.start[:, :, None]
    s.forecast = s.guess - s.start[:, :, None, None]
    base = o.widths(s.start, 32)
    s.delta = o.widths(s.weights, 32) - base[:, :, None]
    s.pred = o.widths(s.guess, 32) - base[:, :, None, None]


def mse(y, p):
    return np.sum((y - p) ** 2) / np.sum(y * y)


def ridge(seed, x, y):
    """Standardize and fit on the other parity, independently per output."""
    z = np.empty_like(y)
    for q in (seed % 2 == 0, seed % 2 == 1):
        a = x[~q]
        X = ((x - a.mean(0)) / a.std(0).clip(1.0e-9)).clip(-12, 12)
        b = y[~q].reshape(sum(~q), -1)
        mu = b.mean(0)
        a = X[~q]
        h = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (b - mu))
        z[q] = (X[q] @ h + mu).reshape(z[q].shape)
    return z


def features(s):
    w = s.init[:, 0]
    z, m, v = c.pack(w, s.age)
    a, b, lam, x = c.coord(z)
    logs = np.log(np.column_stack([a, b, a + b, lam.clip(1.0e-8), v]))
    return np.c_[z, x, logs, m / (np.sqrt(v) + 1.0e-8), np.log1p(c.width(z).clip(0)), np.sqrt(np.mean(m**2, 1))]


def leave(y):
    return (y.sum(0) - y) / (len(y) - 1)


def align(w, y):
    p = (w[:, 0] < 0).astype(int)
    order = np.c_[p, 1 - p]
    r = (order[:, :, None] * 2 + order[:, None]).reshape(-1, 4)
    return y[np.arange(len(w))[:, None], np.column_stack([order, 2 + r, 6 + order, 8 + order])]


def controls(s):
    X = features(s)
    w = s.start[:, 0]
    y, d = s.move[:, 0, -1], s.delta[:, 0, -1]
    canonical = align(w, y)
    result = {key: (s.forecast[:, 0, k, -1], s.pred[:, 0, k, -1]) for k, key in enumerate(SCHEMES)}
    result["mean"] = leave(y), leave(d)
    result["sorted mean"] = align(w, leave(canonical)), leave(d)
    result["ridge"] = align(w, ridge(s.seed, X, canonical)), ridge(s.seed, X, d)
    theta, m, v = c.pack(s.init[:, 0], s.age)
    lr = response.rates(2, s.age, TAPS[-1])
    u = m * c.FREQUENCY / (np.sqrt(v) + 1.0e-8)
    speed = c.field(theta, v, np.full(len(y), lr[0]), np.tile(s.opt[0], (len(y), 1)), "nobend")[0]
    J = c.jac(theta)
    a, b, lam, _ = c.coord(theta)
    slope = (
        J[:, 2:4] * (1 / a + 1 / b)[:, None, None]
        - lam[:, :, None] * (J[:, 0] / a[:, None] ** 2 + J[:, 1] / b[:, None] ** 2)[:, None]
    )
    decay = np.prod(1 - 0.001 * lr)
    start = o.widths(w, 32)
    for name, dx in [
        ("velocity", speed * lr.sum()),
        ("momentum", (decay - 1) * theta - u * sum(lr * 0.9 ** np.arange(1, len(lr) + 1))),
        ("decay", (decay - 1) * theta),
    ]:
        shift = (slope @ dx[:, :, None])[:, :, 0]
        result[name] = c.expand(w, theta + dx, decay) - w, (start + shift).clip(-32, 32) - start
    print("ordinary controls, normalized MSE for weights and width")
    for name, (p, q) in result.items():
        print(name, mse(y, p), mse(d, q))
    return result


def diagnostics(s):
    print(
        "name, mean Δ and prediction, relative MSE for width and W, error and prediction, variance and prediction, endpoint tie and wrong, fallback count"
    )
    for k, name in enumerate(s.names):
        y = s.delta[:, k, -1]
        p = s.pred[:, k, 0, -1]
        end = s.weights[:, k, -1]
        print(
            name,
            *[
                f"{v:.8g}"
                for v in (
                    y.mean(),
                    p.mean(),
                    mse(y, p),
                    mse(s.move[:, k, -1], s.forecast[:, k, 0, -1]),
                    s.actual[:, k, -1].mean(),
                    s.error[:, k, -1].mean(),
                    s.observed_var[:, k, -1].mean(),
                    s.var[:, k, -1].mean(),
                    *o.mass(end, end).mean(0)[:2],
                    sum(~s.valid[:, k, 0]),
                )
            ],
        )
    print(
        "ordinary update, width change, forecast, relative MSE input, recurrent, readout, total, within-sign, log v error, error and forecast"
    )
    for h, tap in enumerate(TAPS):
        y = s.move[:, 0, h]
        p = s.forecast[:, 0, 0, h]
        g = s.delta[:, 0, h]
        f = s.pred[:, 0, 0, h]
        _, _, v = c.pack(s.path[:, 0, h], s.age + tap)
        print(
            tap,
            g.mean(),
            f.mean(),
            *[mse(y[:, sl], p[:, sl]) for sl in (slice(0, 2), slice(2, 6), slice(6, 10), slice(None))],
            mse(np.diff(g), np.diff(f)),
            np.mean(abs(np.log(s.v[:, 0, h] / v))),
            s.actual[:, 0, h].mean(),
            s.error[:, 0, h].mean(),
        )


def ordinary(t, s):
    methods = controls(s)
    w = s.delta[:, 0, -1]
    y = s.move[:, 0, -1]
    h, u = methods["full"]
    late = s.age == 8192
    t.show("P1 ten W relative MSE", t.ratio((y - h) ** 2, y * y), hi=0.02)
    t.show("P1 width relative MSE", t.ratio((w - u) ** 2, w * w), hi=0.14 if s.age == 4096 else 0.05)
    t.show("P1 width r", t.corr(w, u), 0.87 if late else None)
    t.show("P1 intact Δ", t.mean(w), 0.20 if s.age == 2048 else None, -0.08 if late else None)
    for name in ("width-0", "width-2"):
        k = s.idx(name)
        a = s.delta[:, k, -1]
        b = s.pred[:, k, 0, -1]
        t.show(
            "P1 " + name + " width relative MSE", t.ratio((a - b) ** 2, a * a), hi=0.045 if s.age != 4096 else None
        )
        if name == "width-0":
            p = s.scalar[:, -1] - o.widths(s.start[:, k], 32)
            t.show("P1 vs saturated cube", t.ratio((a - b) ** 2, (a - p) ** 2), hi=0.10 if s.age != 4096 else None)
    for name in ("nobend", "linear", "frozen", "mean", "sorted mean", "ridge"):
        z, v = methods[name]
        bound = 0.5 if late and name in ("nobend", "linear") else 1 if name == "mean" else None
        t.show("P1 width vs " + name, t.ratio((w - u) ** 2, (w - v) ** 2), hi=bound)
        t.show("P1 W vs " + name, t.ratio((y - h) ** 2, (y - z) ** 2), hi=1 if name == "mean" else None)
    t.show("recurrent direction", t.mean(np.sign(y[:, 2:6]) == np.sign(h[:, 2:6])))
    t.show("within-start width r", t.corr(np.diff(w), np.diff(u)))
    print("index, initial, observed, forecast, relative MSE and sign agreement")
    for k in range(10):
        print(
            k,
            *[
                f"{v:.8g}"
                for v in (
                    s.start[:, 0, k].mean(),
                    s.weights[:, 0, -1, k].mean(),
                    s.guess[:, 0, 0, -1, k].mean(),
                    mse(y[:, k], h[:, k]),
                    np.mean(np.sign(y[:, k]) == np.sign(h[:, k])),
                )
            ],
        )


def accuracy(t, s):
    loss = s.actual[:, :, -1]
    k = s.idx
    t.show("P2 mean error forecast/actual", t.ratio(s.error[:, 0, -1], loss[:, 0]), 0.80, 1.25)
    t.show("P2 variance forecast/actual", t.ratio(s.var[:, 0, -1], s.observed_var[:, 0, -1]), 0.70, 1.35)
    t.show("P2 error N", t.mean(loss[:, 0]))
    t.show("P2 error before cut", t.mean(1 - o.solve(s.start[:, 0])["first"]))
    t.show("P2 error early in fork", t.mean(s.actual[:, 0, 0]))
    if s.age != 8192:
        return
    for a, b, lo, hi in [
        ("dm", "N", None, 0.05),
        ("dv", "N", 1.05, None),
        ("reverse", "N", 0.85, 1.15),
        ("fm", "fp", None, 0.08),
        ("dm", "lrhalf", None, None),
        ("dm", "large", None, None),
        ("N", "dm", None, None),
    ]:
        t.show("P2 " + a + " / " + b + " error", t.ratio(loss[:, k(a)], loss[:, k(b)]), lo, hi)
    for name in ("dm", "dv"):
        t.show("P2 error " + name, t.mean(loss[:, k(name)]))
        t.show("P2 N beats " + name, t.mean(loss[:, 0] < loss[:, k(name)]))


def contrasts(t, s):
    w = s.delta[:, :, -1]
    k = s.idx
    for a, b, lo, hi in [
        ("dm", "N", 0.05, None),
        ("dv", "N", None, -0.012),
        ("am", "N", None, -0.075),
        ("av", "N", 0.008, None),
        ("fm", "fp", 0.08, None),
        ("fa", "fp", None, -0.30),
        ("reverse", "N", -0.02, 0.02),
        ("half", "large", -0.02, 0.02),
        ("twice", "small", -0.035, 0.035),
        ("half", "twice", 0.07, None),
    ]:
        t.show("P3 Δ " + a + "−" + b, t.mean(w[:, k(a)] - w[:, k(b)]), lo, hi)
        if b in ("large", "small"):
            t.show("P3 error " + a + " / " + b, t.ratio(s.actual[:, k(a), -1], s.actual[:, k(b), -1]), 0.85, 1.15)
    names = ("dm", "dv", "am", "av", "half", "twice", "small", "large", "p", "n")
    ids = [k(a) for a in names]

    def diff(y):
        return y[:, ids] - y[:, [0]]

    def test(name, x, y):
        z, b = diff(x), diff(y)
        t.show("P3 " + name + " contrasts NMSE", t.ratio((z - b) ** 2, z * z), hi=0.32 if name == "width" else None)
        t.show("P3 " + name + " contrasts r", t.corr(z, b), lo=0.77 if name == "width" else None)
        u, v = z - z.mean(0), b - b.mean(0)
        t.show("P3 centered " + name + " MSE", t.ratio((u - v) ** 2, u * u))
        t.show("P3 centered " + name + " r", t.corr(u, v))
        t.show("P3 " + name + " sign", t.mean(np.sign(z) == np.sign(b)))
        print(name, "measured and forecast change, relative MSE and sign agreement")
        for i, key in enumerate(names):
            a, p = z[:, i], b[:, i]
            print(key, a.mean(0).round(6), p.mean(0).round(6), mse(a, p), np.mean(np.sign(a) == np.sign(p)))

    test("width", w, s.pred[:, :, 0, -1])
    test("W", s.move[:, :, -1], s.forecast[:, :, 0, -1])
    z = diff(w)
    theta, m, v = c.pack(s.init[:, 0], s.age)
    lr = response.rates(2, s.age, TAPS[-1])
    speed = c.field(theta, v, np.full(len(z), lr[0]), np.tile(s.opt[0], (len(z), 1)), "nobend")[0]
    X = np.c_[np.linalg.norm(speed, axis=1) * lr.sum(), np.linalg.norm(m, axis=1)]
    simpler = {"mean": leave(z), "ridge": ridge(s.seed, features(s), z), "rate+gradient": ridge(s.seed, X, z)}
    for i, name in enumerate(SCHEMES):
        simpler[name] = diff(s.pred[:, :, i, -1])
    for name, h in [("speed", X[:, :1]), ("m", X[:, 1:]), ("intact", s.pred[:, 0, 0, -1])]:
        x = np.broadcast_to(h[:, None], z.shape)
        r = np.zeros_like(z)
        for q in (s.seed % 2 == 0, s.seed % 2 == 1):
            beta = (x[~q] * z[~q]).sum((0, 2)) / np.maximum(1.0e-24, (x[~q] ** 2).sum((0, 2)))
            r[q] = x[q] * beta[:, None]
        simpler[name] = r
    for name, p in simpler.items():
        t.show("P3 NMSE " + name, t.ratio((z - p) ** 2, z * z))


def slopes(t, s):
    formula, force, small = s.force.transpose(3, 0, 1, 2)
    share = small / force
    print("slope shares", SHARES, "mean pressure", force.mean((0, 2)), "bottom 1%", share.mean((0, 2)))
    print("asymptotic multiplier", np.mean(formula / formula[:, [0]], (0, 2)))
    for i in (1, 2):
        t.show("P4 paired multiplier " + str(i), t.mean(force[:, i] / force[:, 0]), 7.3, 8.5)
    t.show("P4 orientation ratio", t.ratio(force[:, 1], force[:, 2]), 0.9, 1.1)
    t.show("P4 paired low-radius loss", t.mean(share[:, 0] - share[:, 1:3].mean(1)), 0.22)
    ids = [s.idx("slope-" + str(x)) for x in SHARES]
    y = s.delta[:, ids, -1]
    w = s.pred[:, ids, 0, -1]
    r = y[:, 1:3] - y[:, [0]]
    p = w[:, 1:3] - w[:, [0]]
    t.show("P4 mean contrasts", t.mean(r), 0.08)
    t.show("P4 contrast MSE", t.ratio((r - p) ** 2, r * r), hi=0.45)
    t.show("P4 .10 − .90", t.mean(r[:, 0] - r[:, 1]))
    t.show("P4 imbalance r", t.corr(np.diff(r, axis=1), np.diff(p, axis=1)))
    t.show("P4 intermediate contrasts", t.mean(y[:, 3:5] - y[:, [0]]))
    good = s.valid[:, ids, 0].all(1)
    for i in np.flatnonzero(~good):
        print(
            "fallback",
            s.seed[i],
            "stiffness",
            s.stiff[i, ids],
            "observed",
            y[i].mean(-1),
            "predicted",
            w[i].mean(-1),
        )
    print("stable sensitivity", good.sum(), mse(r[good], p[good]))


def run(seeds):
    rows = [[] for _ in AGES]
    for seed in seeds:
        for cases, state in zip(rows, o.checkpoints(seed, AGES)):
            if o.eligible(state[0]):
                cases.append((seed, state))
    print("starts", seeds[0], seeds[-1], len(seeds))
    forecasts = [prepare(cases, age) for cases, age in zip(rows, AGES)]
    rng = np.random.default_rng(3310401)
    passed = tests = 0
    for s in forecasts:
        print("age", s.age)
        observe(s)
        diagnostics(s)
        t = Paired(len(s.seed), rng)
        ordinary(t, s)
        accuracy(t, s)
        if s.age == 8192:
            contrasts(t, s)
            slopes(t, s)
        print(t.passed, "of", t.tests, "pointwise criteria at age", s.age, flush=True)
        passed += t.passed
        tests += t.tests
    print(passed, "of", tests, "pointwise criteria")


if __name__ == "__main__":
    run(SEEDS[:10] if "--quick" in sys.argv else SEEDS)
