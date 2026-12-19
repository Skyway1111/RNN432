"""Test the projected gap response, accuracy transfer, and individual weight interventions.

Finding: research/angles/race.md
"""
from time import perf_counter

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import spearmanr

from az import bench
from az.estimators import lattice, race, sampling
from az.model import DATA, NAMES, W, accuracy, load, noisy
from az.zoo import checkpoint
from experiments.tie_check import reference


def fresh(sigma):
    if sigma == "early":
        ws = [w for k in (25, 27, 29) for j in range(5)
              for w in noisy(checkpoint(j, 2**k), 0.002, 8, 49000 + 5 * k + j)]
    else:
        ws = [w for i, name in enumerate(NAMES) for w in noisy(load(name), sigma, 16, 42000 + i)]
    return ws, cached_truth(ws, sigma, 2**22, 60000)


def cached_truth(ws, key, count, seed):
    path = DATA / "cache" / f"race_{key}.npy"
    if not path.exists():
        p = np.concatenate([accuracy(ws[i:i+8], count, seed + i, chunk=2**18) for i in range(0, len(ws), 8)])
        path.parent.mkdir(exist_ok=True)
        np.save(path, p)
    return np.load(path)


def checks():
    z, g = np.meshgrid([-2., -0.1, 0., 1.], [-3., 0., 0.1, 2.])
    expected = [quad(lambda u, a=a, b=b: np.exp(-u) * (max(a + b*u, 0) - max(a, 0)), 0, np.inf)[0]
                for a, b in zip(z.flat, g.flat)]
    np.testing.assert_allclose(race.rectify(z, g, "mean")[0].ravel(), expected, atol=1e-8)
    f = race.faces(8)
    np.testing.assert_allclose(f.mass[f.upper].sum(), 1/3)
    lower = np.sort(f.x, axis=1)[:, :8]
    spacing = np.diff(ndtr(lower) / ndtr(lower[:, -1:]), axis=1, prepend=0)
    np.testing.assert_allclose(spacing.mean(0), 1/8)
    np.testing.assert_allclose(spacing.T @ spacing / len(spacing), (np.eye(8) + 1) / 72)
    w = load("example")
    order = np.arange(15, -1, -1)
    d = np.geomspace(0.1, 10, 16)
    other = W(d*w.Wi[order], d[:, None]*w.Wh[order][:, order]/d, w.Wo[:, order]/d + 3)
    np.testing.assert_allclose(race.predict(w, f)[0], race.predict(other, f)[0], atol=1e-10)
    np.testing.assert_allclose(race.solve(W(*(0*a for a in w)), 8)[0], 0.1)
    print("Gate expectation, face masses, simplex moments, change of basis and constant logits passed")


def run(ws, n, mode="mean", method=race):
    return np.array([method.solve(w, n, mode) for w in ws])


def report(ws, p, bases, controls=False, method=race):
    print(f"models {len(ws)}  mean {p.mean():.6f}  range {p.min():.5f}-{p.max():.5f}")
    print(" n   mean ops    rmse     bias   ratio   first base   centered R2" +
          ("   frozen   secant   lattice   lattice ops" if controls else ""))
    for n in range(1, 9):
        out = run(ws, n, method=method)
        s = bench.score(p, out)
        d = len(p)//bases
        first = bench.score(p[:d], out[:d])["mse_ratio"]
        e = out[:, 0] - p
        r2 = 1 - e.reshape(bases, d).var(1).mean()/p.reshape(bases, d).var(1).mean() if d > 1 else np.nan
        row = f"{n:2d} {s['ops']:10.0f} {s['rmse']:.6f} {s['bias']:+.6f} {s['mse_ratio']:6.3f} {first:10.3f} {r2:13.3f}"
        if controls:
            for mode in ("frozen", "secant"):
                row += f" {bench.score(p, run(ws, n, mode, method))['mse_ratio']:8.3f}"
            lat = bench.score(p, np.array([lattice.estimate(w, s["ops"]) for w in ws]))
            row += f" {lat['mse_ratio']:8.3f} {lat['ops']:12.0f}"
        print(row, flush=True)


def allocation(ws, p, method=race):
    print("Reassign positions in the design only. 12 permutations, MSE ratios, mean and range")
    for n in (1, 2, 4, 8):
        f = method.faces(n)
        scores = []
        for seed in range(12):
            order = np.random.default_rng(seed).permutation(10)
            alt = f._replace(x=f.x[:, np.argsort(order)], pair=order[f.pair], other=order[f.other])
            out = [(a.mean(0) @ alt.mass, ops) for w in ws for a, ops in [method.predict(w, alt)]]
            scores.append(bench.score(p, np.array(out))["mse_ratio"])
        print(n, np.round([np.mean(scores), min(scores), max(scores)], 3), flush=True)


def interventions(method=race):
    table = np.load(DATA.parent / "results/experiments/weight_whatif.npy")
    w = load("example")
    ws = []
    for i in range(432):
        for delta in (-0.02, 0.02):
            v = np.concatenate([a.ravel() for a in w])
            v[i] += delta
            ws.append(W(v[:16], v[16:272].reshape(16, 16), v[272:].reshape(10, 16)))
    print("Every weight ±0.02, accuracy RMSE, MSE ratio, Wh change RMSE, Wh damage rank correlation, top 30 hits")
    target = table[:, 2:4]
    drop = 0.9533 - target[16:272]
    for n in (1, 2, 4, 8):
        out = run(ws, n, method=method)
        s = bench.score(target.ravel(), out)
        pred = method.solve(w, n)[0] - out[:, 0].reshape(432, 2)[16:272]
        rank = spearmanr(drop.mean(1), pred.mean(1)).statistic
        top = [set(a.mean(1).argsort()[-30:]) for a in (pred, drop)]
        print(n, f"{s['rmse']:.5f} {s['mse_ratio']:.3f} {np.mean((drop-pred)**2)**.5:.5f} {rank:.3f}", len(top[0] & top[1]))


def timing(ws, estimator=race):
    print("Median wall time across three warm CPU runs, one model per call, ms per model")
    for n in (1, 8):
        budget = run(ws, n, method=estimator)[:, 1].mean()
        for method, cost in ((estimator, estimator.LEVEL_OPS * n), (sampling, budget)):
            method.estimate(ws[0], cost)
            times = []
            for _ in range(3):
                start = perf_counter()
                for w in ws:
                    method.estimate(w, cost)
                times.append((perf_counter() - start)*1000/len(ws))
            print(n, method.__name__, round(np.median(times), 3))


if __name__ == "__main__":
    checks()
    _, ws = bench.suite(0.002, 32)
    p = bench.truth(0.002, 32)
    print("Benchmark")
    report(ws, p, 6, controls=True)
    for sigma in (0, 0.001, 0.002, 0.003, 0.004, "early"):
        print(f"Transfer {sigma}")
        models, truth = fresh(sigma) if sigma in (0.002, 0.004, "early") else reference(sigma)
        report(models, truth, 15 if sigma == "early" else 6)
        if not sigma:
            print("Clean truth", truth)
            for n in (1, 8):
                print(n, run(models, n)[:, 0])
    interventions()
    allocation(ws, p)
    timing(ws)
