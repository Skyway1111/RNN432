"""Mass Jacobian spectra and direct held-out finite movements along orthogonal directions."""

import numpy as np

from curves import NAMES, load
from measure import mean_ci, wilson


def gradients(w, u, tails):
    n, m, _ = tails.shape
    t = u.shape[1]
    x = np.column_stack([np.repeat(u, m, axis=0), tails.reshape(n * m, 9 - t)])
    b, jac = w.offset(x, jac=True)
    c = w.curves(b, roots=True)
    r, k = np.nonzero(np.isfinite(c.z))
    z = c.z[r, k]
    i, j = c.y[r, k], c.y[r, k + 1]
    pre = b[r] + z[:, None] * w.wi
    y = np.maximum(pre, 0) @ w.wo.T
    # Check every switch, including tail roots with negligible Gaussian density.
    row = np.arange(len(i))
    first, second = y[row, i], y[row, j]
    scale = 1 + (np.maximum(pre, 0) * (abs(w.wo[i]) + abs(w.wo[j]))).sum(axis=1)
    assert (abs(first - second) <= 1e-11 * scale).all()
    y[row, i] = y[row, j] = -np.inf
    assert (pre != 0).all() and (np.minimum(first, second) > y.max(axis=1)).all()
    diff = (w.wo[i] - w.wo[j]) * (pre > 0)
    slope = diff @ w.wi
    assert (slope < 0).all()
    dz = np.einsum("ij,ijk->ik", diff, jac[r, :, :t]) / -slope[:, None]
    density = np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    G = np.zeros((n * m, max(c.z.shape[1] - 1, t), t))
    G[r, k] = dz
    count = np.isfinite(c.z).sum(axis=1)
    raw = np.linalg.svdvals(G.reshape(n, -1, t))
    G[r, k] *= density[:, None] / np.sqrt(m)
    return G.reshape(n, -1, t), raw, count.reshape(n, m)


def basis(w, u, fit, check, sham):
    n, t = u.shape
    m = fit.shape[1]
    G, raw, count = gradients(w, u, fit)
    s = np.linalg.svdvals(G)
    perm = u.argsort(axis=1)[:, ::-1]
    ordered = np.take_along_axis(u, perm, axis=1)
    H = np.take_along_axis(G, perm[:, None, 2:], axis=2)
    _, low, V = np.linalg.svd(H, full_matrices=False)
    radius = np.minimum(0.05, (ordered[:, 1] - ordered[:, 2]) / 2)
    linear = np.abs(H @ V.transpose(0, 2, 1)).sum(axis=1) * (2 * radius[:, None] / np.sqrt(m))

    def edit(v):
        dx = np.zeros_like(u)
        np.put_along_axis(dx, perm[:, 2:], radius[:, None] * v, axis=1)

        def evaluate(x):
            assert (x.argsort(axis=1)[:, -2:] == perm[:, 1::-1]).all()
            return w.responses(np.column_stack([x.repeat(m, axis=0), check.reshape(n * m, 9 - t)]))

        return evaluate(u + dx).distance(evaluate(u - dx)).reshape(n, m).mean(axis=1)

    moved = np.stack([edit(v) for v in V.transpose(1, 0, 2)], axis=1)
    random = np.stack([edit(v) for v in sham.transpose(1, 0, 2)], axis=1)
    third = edit(np.eye(t - 2)[[0]])
    return s, raw, low, count, linear, moved, random, third, radius


def spectra(seed, n, names=NAMES, cuts=(9, 6)):
    for t in cuts:
        m = 1 if t == 9 else 24
        print(f"SPECTRA t={t} n={n} PCG64={seed + 140 + t}, fit/test anchors={m}/{m}")
        rng = np.random.default_rng(seed + 140 + t)
        u = rng.normal(size=(n, t))
        fit, check = rng.normal(size=(2, n, m, 9 - t))
        sham = np.linalg.qr(rng.normal(size=(n, t - 2, t - 2))).Q
        for name in names:
            w = load(name)
            batches = [
                basis(w, u[r], fit[r], check[r], sham[r])
                for r in (slice(a, a + 256) for a in range(0, n, 256))
            ]
            s, raw, low, count, lin, d, random, third, radius = [np.concatenate(a) for a in zip(*batches)]
            k = (s >= 0.01).sum(axis=1)
            h = (d >= 0.001).sum(axis=1)
            print(
                name,
                "median #sigma>=.01",
                np.median(k),
                "hist",
                np.bincount(k, minlength=t + 1),
                "full",
                wilson(k == t),
                "raw full rel1e-10",
                wilson(raw[:, -1] > 1e-10 * raw[:, 0]),
            )
            print(
                "  median sigma",
                " ".join(f"{v:.3g}" for v in np.median(s, axis=0)),
                "switch count p50,p99,max",
                np.quantile(count, [0.5, 0.99, 1]),
            )
            print(
                "  lower median sigma",
                " ".join(f"{v:.3g}" for v in np.median(low, axis=0)),
                "median #finite>=.001",
                np.median(h),
                "hist",
                np.bincount(h, minlength=t - 1),
            )
            print("  lower mean D % linear", *(mean_ci(v) for v in lin.T))
            print("  lower mean D % actual", *(mean_ci(v) for v in d.T))
            print(
                "  lower median D % actual",
                np.round(100 * np.median(d, axis=0), 4),
                "fractions clipped",
                wilson(radius < 0.05),
            )
            print(
                "  random median #finite>=.001",
                np.median((random >= 0.001).sum(axis=1)),
                "mean D random,third,first-random,first-third",
                *(
                    mean_ci(v)
                    for v in (random.mean(axis=1), third, d[:, 0] - random.mean(axis=1), d[:, 0] - third)
                ),
            )
            print(
                "  Explore #finite median thresholds .0001/.001/.01",
                *(np.median((d >= q).sum(axis=1)) for q in (0.0001, 0.001, 0.01)),
                "P(>=3 at .001)",
                wilson(h >= 3),
                flush=True,
            )
