"""Change the active ranges of the two ReLUs without changing the model's decisions.
Finding: research/findings/overlap.md
"""

import sys
from hashlib import sha256

import numpy as np
from scipy.special import expit

from az import overlap as o

AGES = (2048, 8192)
TAPS = (64, 256, 1024, 2048, 4096)
SEEDS = range(3300000, 3300256)


class Paired:
    """Keep every sign, treatment, and measurement from a start together."""

    def __init__(self, n, rng):
        self.ix = rng.integers(n, size=(20000, n))
        self.k = np.vstack([np.ones(n), [np.bincount(row, minlength=n) for row in self.ix]]) / n
        self.passed = self.tests = 0

    def mean(self, z):
        return self.k @ z.reshape(len(z), -1).mean(1)

    def median(self, z):
        return np.r_[
            np.median(z),
            np.concatenate([np.median(z[r].reshape(len(r), -1), 1) for r in np.array_split(self.ix, 10)]),
        ]

    def ratio(self, x, y):
        return self.mean(x) / self.mean(y)

    def corr(self, x, y):
        a, b = self.mean(x), self.mean(y)
        return (self.mean(x * y) - a * b) / np.sqrt((self.mean(x * x) - a * a) * (self.mean(y * y) - b * b))

    def show(self, label, b, lo=None, hi=None):
        lower, upper = np.quantile(b[1:], [0.025, 0.975])
        tag = ""
        if lo is not None or hi is not None:
            ok = (lo is None or lower > lo) and (hi is None or upper < hi)
            tag = "PASS" if ok else "MISS"
            self.tests += 1
            self.passed += int(ok)
        print(f"{tag:4} {label:34} {b[0]: .8g} [{lower: .8g},{upper: .8g}]")


def prepare(s, age):
    w = s[0]
    pred = np.array([o.scalar(s, age, TAPS, scheme) for scheme in ("sat", "cube", "linear")])
    weights = np.stack([o.reset(w, r) for r in (1.0, 0.0, 2.0)])
    mass = o.mass(weights, np.broadcast_to(w, weights.shape))
    assert np.max(mass[:, 3:5]) < 1.0e-12
    return s, weights, pred, o.pressure(w, second=True)


def forks(seed, j, state, weights):
    rng = np.random.default_rng([seed, 1 + j])
    sample = np.random.default_rng([seed, 4 + j])
    modes = np.tile(np.arange(len(o.MODES)), len(weights))
    z = np.repeat(state[None], len(modes), 0)
    z[:, 0] = np.repeat(weights, len(o.MODES), 0)
    path = []
    for t in range(0, max(TAPS), 512):
        x = rng.normal(size=(512, 2, 1024))
        y = o.advance(AGES[j] + t, z, modes, x, sample.binomial(1024, 0.01, 512))
        path.extend(y[k - t - 1].copy() for k in TAPS if t < k <= t + 512)
    return np.stack(path).reshape(len(TAPS), len(weights), len(o.MODES), 10)


def samples(w, x, y):
    """Compute the signed pressure and energy of the full gradient on the same draws."""
    a = w[:2]
    R = w[2:6].reshape(2, 2)
    d = w[8:] - w[6:8]
    h = np.maximum(0.0, x[:, None] * a)
    z = np.maximum(0.0, y[:, None] * a + h @ R.T)
    t = np.where(y < x, -1.0, 1.0)
    dl = t * expit((z @ d) * t)
    out = z * dl[:, None]
    q = (z > 0) * dl[:, None] * d
    g = np.column_stack(
        [y[:, None] * q + x[:, None] * (h > 0) * (q @ R), (q[:, :, None] * h[:, None, :]).reshape(-1, 4), -out, out]
    )
    T, order = o.directions(w)
    v = -(g[:, 2:6].reshape(-1, 2, 2) * T).sum(1)[:, order]
    p, n = order
    f = abs(x) * dl * ((z[:, p] > 0).astype(float) - (z[:, n] > 0))
    np.testing.assert_allclose(v.sum(1), f, rtol=3e-14, atol=5e-15)
    ans = []
    for mask in (np.ones(len(x), bool), x * x + y * y <= o.CUTS[0], abs(y - x) <= o.CUTS[1]):
        grad = (mask[:, None] * g).reshape(-1, 1024, 10).mean(1)
        u = f * mask
        ans.append([mask.mean(), u.mean(), abs(u).mean(), np.mean((grad * grad).sum(1))])
    return np.array(ans)


def pressure(t, late, probe, measure):
    pred, bound, force, sq, small = probe.transpose(2, 0, 1)
    assert np.all((1 - force / pred >= -1.0e-8) & (1 - force / pred <= bound + 1.0e-8))
    t.show("relative overestimate", t.median(pred / force - 1), hi=0.015 if late else None)
    t.show("columns within .025", t.mean(pred / force - 1 < 0.025), lo=0.85 if late else None)
    t.show("effective examples", t.median(1024 * force**2 / sq), hi=1.2 if late else None)
    f = measure[..., 1]
    t.show("expected / measured", t.ratio(force.sum(1), f[:, 0, 0]), 0.86 if late else None, 1.14 if late else None)
    q = [t.ratio(f[:, k, i], f[:, k, 0]) for k in (0, 1) for i in (1, 2)]
    for label, row, lo, hi in zip(
        ("small intact", "close intact", "small reset", "close reset", "interaction"),
        [*q, q[0] - q[1] - q[2] + q[3]],
        [0.8, None, None, 0.22, 0.8],
        [None, 0.25, 0.1, None, None],
    ):
        t.show(label, row, lo if late else None, hi if late else None)
    print(
        "analytic bottom 1% shares, pooled and median",
        small.sum() / force.sum(),
        np.median(small.sum(1) / force.sum(1)),
    )
    for k in (0, 1):
        u = measure[:, k].mean(0)
        print("intact" if k == 0 else "reset", "mass and fractions of signed, absolute and gradient energy")
        print(np.c_[u[:, 0], u[:, 1:] / u[0, 1:]])


def recovery(t, late, seed, states, pred, w):
    print("reset width. Mean, scalar, cube, linear, leave-one-out, fitted and sign difference correlation")
    z = o.solve(states[:, 0])
    features = []
    for a, v in zip(states[:, 0], states[:, 2]):
        u, p = o.directions(a)
        r = u[:, p] ** 2
        norm = r.sum(0)
        den = (np.sqrt(v[2:6].reshape(2, 2)[:, p]) * r).sum(0) / norm
        features.append(np.stack([1 / norm, 1 / den], axis=-1))
    slope = (1 / z["margin"]).sum(1)[:, None]
    X = np.concatenate(
        [
            np.ones_like(z["lo"])[..., None],
            np.log(features),
            np.log(slope + 0 * z["lo"])[..., None],
            np.log(z["hi"] - z["lo"])[..., None],
        ],
        -1,
    )
    for k, tap in enumerate(TAPS):
        y = w[:, k, 1, 0]
        a, b, c = pred[:, :, k].transpose(1, 0, 2)
        mean = ((y.sum() - y.sum(1)) / (y.size - 2))[:, None]
        fit = np.zeros_like(y)
        for p in (0, 1):
            sel = seed % 2 == p
            fit[sel] = X[sel] @ np.linalg.lstsq(X[~sel].reshape(-1, X.shape[-1]), y[~sel].ravel(), rcond=1.0e-12)[0]
        print(
            tap,
            y.mean(),
            "relative MSE",
            *[round(np.sum((f - y) ** 2) / np.sum(y * y), 7) for f in (a, b, c, mean, fit)],
            "within r",
            np.corrcoef(np.diff(a).ravel(), np.diff(y).ravel())[0, 1],
        )
        if tap == 256:
            t.show("scalar MSE / zero +256", t.ratio((a - y) ** 2, y * y), hi=0.05 if late else 0.22)
            t.show("scalar r +256", t.corr(a, y), lo=0.80 if late else 0.60)
            t.show("scalar MAE / mean +256", t.ratio(abs(a - y), abs(mean - y)), hi=0.65 if late else None)
        if tap == 1024:
            t.show("scalar MSE / zero +1024", t.ratio((a - y) ** 2, y * y), hi=0.12 if late else None)
        if tap == 4096:
            t.show("relative overprediction +4096", t.ratio(a, y) - 1, 0.10 if late else 0.25)


def treatment(t, late, states, w, m):
    avg = w.mean(-1)
    print("initial width, intervention, mean widths, then tie, wrong, default error and disagreement at +1024")
    for j, arm in enumerate(("intact", "reset", "double")):
        for k, name in enumerate(o.MODES):
            print(arm, name, *avg[:, :, j, k].mean(0).round(7), "|", *m[:, 2, j, k, :4].mean(0).round(7))
    base, delete, invert, double, first, second, _, _, sham, *_ = avg[:, 2, 1].T
    t.show("reset normal +1024", t.mean(base), 0.28 if late else None)
    t.show("reset delete +1024", t.mean(delete), -0.15 if late else None, 0.15 if late else None)
    t.show("normal − delete", t.mean(base - delete), 0.28 if late else 0.65)
    t.show("normal − first", t.mean(base - first), 0.25 if late else None)
    t.show("normal − second", t.mean(base - second), -0.08 if late else None, 0.08 if late else None)
    t.show("double − normal", t.mean(double - base), 0.035 if late else None)
    t.show("sham − invert", t.mean(sham - invert), 0.5 if late else None)
    d = o.solve(states[:, 0])
    cut = (d["hi"] - d["lo"]).mean(1).clip(-4, 4)
    t.show("change in intact median +4096", t.median(avg[:, -1, 0, 0]) - t.median(cut), hi=0.0 if late else None)
    t.show("intact normal − delete +4096", t.mean(avg[:, -1, 0, 0] - avg[:, -1, 0, 1]), lo=None if late else 0.15)
    for j, arm in enumerate(("intact", "reset", "double")):
        for k, tap in enumerate(TAPS):
            v = avg[:, k, j]
            print(
                "cost",
                arm,
                tap,
                "full small close random",
                *np.mean(v[:, 0, None] - v[:, [1, 9, 10, 11]], 0).round(7),
            )
            if j == 0 and tap == 1024:
                t.show("close − small", t.mean(v[:, 10] - v[:, 9]), lo=0 if late else None)
                t.show(
                    "small cost / full cost",
                    t.ratio(v[:, 0] - v[:, 9], v[:, 0] - v[:, 1]),
                    lo=0.50 if late else None,
                )
                t.show(
                    "close cost / full cost",
                    t.ratio(v[:, 0] - v[:, 10], v[:, 0] - v[:, 1]),
                    hi=0.25 if late else None,
                )


def run(seeds):
    rows = [[], []]
    for seed in seeds:
        for j, s in enumerate(o.checkpoints(seed, AGES)):
            if o.eligible(s[0]):
                rows[j].append((seed, *prepare(s, AGES[j])))
    rng = np.random.default_rng(3300300)
    for j, cases in enumerate(rows):
        seed, states, weights, pred, probe = map(np.array, zip(*cases))
        print(
            "age",
            AGES[j],
            len(seed),
            "eligible of",
            len(seeds),
            "seed range",
            seeds[0],
            seeds[-1],
            "scalar SHA256",
            sha256(pred.tobytes()).hexdigest(),
            flush=True,
        )
        measurements = []
        paths = []
        for i, s, ws in zip(seed, states, weights):
            x, y = np.random.default_rng([i, 3]).normal(size=(2, 2**18))
            measurements.append([samples(w, x, y) for w in ws[:2]])
            paths.append(forks(i, j, s, ws))
        paths = np.stack(paths)
        w = o.widths(paths, 4)
        ref = np.broadcast_to(paths[:, :, :1, :1], paths.shape)
        m = o.mass(paths.reshape(-1, 10), ref.reshape(-1, 10)).reshape(*paths.shape[:-1], 6)
        print("lost orientations", (~o.oriented(paths)).sum(), "path SHA256", sha256(paths.tobytes()).hexdigest())
        t = Paired(len(seed), rng)
        pressure(t, j, probe, np.array(measurements))
        recovery(t, j, seed, states, pred, w)
        treatment(t, j, states, w, m)
        print(t.passed, "of", t.tests, "pointwise criteria", flush=True)


if __name__ == "__main__":
    run(SEEDS[:6] if "--quick" in sys.argv else SEEDS)
