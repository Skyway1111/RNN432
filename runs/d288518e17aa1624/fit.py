"""Strong fixed-map rivals via convex distillation of native winners on disjoint prefixes."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri

from decoder import GROUPS, Batch, counts, pulse, regression, rng
from report import metrics, simultaneous, table

SEEDS = (5510400, 5511400)
NAMES = ("pooled", "binary", "two OLS", "gate CE", "free CE", "median", "native")
N = 8192
LAM = 1.e-5


def optimize(x, b, y, o=None):
    n, d = x.shape
    labels = np.eye(10)[y]
    def objective(beta):
        if o is None:
            z = x @ beta.reshape(d, 10)
        else:
            z = (x * beta) @ o.T
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        sums = p.sum(1, keepdims=True)
        ce = (np.log(sums).sum() - (z * labels).sum()) / n
        diff = p / sums - labels
        grad = x.T @ diff if o is None else ((diff @ o) * x).sum(0)
        return ce + LAM * (beta @ beta) / 2, grad.ravel() / n + LAM * beta
    bounds = None if o is None else [(0., None)] * d
    res = minimize(objective, b.ravel(), jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=900, gtol=2.e-6, ftol=2.e-9))
    if res.status not in (0, 1):
        raise RuntimeError(res.message)
    return res.x.reshape(b.shape), (res.status, res.nit, res.fun)


def fit(w, train, test):
    a, _, o = w
    center = o - o.mean(0)
    pooled = test.f @ regression(train.f, train.z)
    results = [pooled] + [np.empty_like(test.z) for _ in range(4)]
    logs = []
    for k in range(2):
        tr, te = train.mode == k, test.mode == k
        y = train.win[tr]
        d = train.d[tr]
        binary = (d > 0).mean(0) > .5
        results[1][te] = (test.d[te] * binary) @ o.T
        # SVD whitening in the calibration geometry. No intercept.
        f = train.f[tr]
        std = np.sqrt((f ** 2).mean(0)).clip(min=1.e-15)
        _, s, vt = np.linalg.svd(f / std, full_matrices=False)
        ok = s > s.max() * 1.e-10
        transform = vt[ok].T / s[ok] * len(f) ** .5
        x, z = (f / std) @ transform, (test.f[te] / std) @ transform
        coef = (x.T @ (train.u[tr] @ center.T)) / len(f)
        results[2][te] = z @ coef
        # A nonnegative diagonal map is equivalent to a gate in [0,1] up to global temperature.
        scale = np.sqrt(np.mean(d ** 2, 0)).clip(min=1.e-15)
        norm = np.linalg.norm(center, axis=0).clip(min=1.e-15)
        beta = binary * norm * scale
        beta *= min(1., 20 / np.sqrt(np.mean(beta ** 2)).clip(min=1.e-15))
        fitq, note1 = optimize(d / scale, beta, y, center / norm)
        q = fitq / (norm * scale)
        results[3][te] = (test.d[te] * q) @ o.T
        coef *= min(1., 20 / np.sqrt(np.mean(coef ** 2)).clip(min=1.e-15))
        fitb, note2 = optimize(x, coef, y)
        results[4][te] = z @ fitb
        logs.append((note1, note2))
    detector = pulse(w)
    cut = -test.r[:, detector] / a[detector]
    level = np.where(test.mode == 0, -ndtri(ndtr(-cut) / 2), ndtri(ndtr(cut) / 2))
    results.extend(((test.d * (test.r + level[:, None] * a > 0)) @ o.T, test.z))
    return np.stack([counts(test, z) for z in results]), np.array(logs)


def estimate(w, seed):
    train, test = [Batch(w, rng(seed, k).normal(size=(n, 10)), pulse(w)) for k, n in enumerate((N, 4096))]
    return fit(w, train, test)


def report(scores, logs):
    ci = []
    for panel in range(len(scores)):
        print("Panel", panel, "solver stops at iteration cap H gates/free L gates/free",
              logs[panel, :, :, :, 0].sum(0).astype(int).ravel())
        print("Iteration means", logs[panel, :, :, :, 1].mean(0).ravel().round(2))
        for tag, g in zip("AB", GROUPS):
            rows = scores[panel, g]
            vals = rows.sum(0)
            print(tag, "overall H/M/L task agreement sameWrong/errors")
            table(NAMES, np.column_stack([metrics(vals[:, i])[:, :3] for i in range(4)]))
            if panel == 0:
                acc = rows[:, :, 0, 2] / 4096
                diff = np.column_stack([acc[:, 3] - acc[:, 1], acc[:, 3], acc[:, 4] - acc[:, 2],
                                        1 - acc[:, 4], acc[:, 5] - acc[:, 4]])
                ci.append((diff, np.ones_like(diff)))
    interval, z = simultaneous(ci, 5513005)
    labels = ("gates-binary", "gates", "free-OLS", "free mismatch", "median-free")
    print("Exploratory 20k simultaneous 95%, PCG64 5513005. z", round(z, 6))
    table([f"{g} {name}" for g in "AB" for name in labels], interval)
