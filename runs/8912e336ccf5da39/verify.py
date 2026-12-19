"""Replay forecasts and independent draws. Compare warm wall time per model."""

import sys
import time

cold = time.perf_counter()
import gap
import numpy as np

print("Cold import gap wall ms", round(1000 * (time.perf_counter() - cold), 3))
cold = time.perf_counter()
gap.lib()
print("Load compiled estimator ms", round(1000 * (time.perf_counter() - cold), 3))
for B in gap.BUDGETS:
    cold = time.perf_counter()
    f, spec = gap.geometry(gap.multiplicity(B))
    print(
        "Build geometry",
        B,
        "wall ms",
        round(1000 * (time.perf_counter() - cold), 3),
        "bytes",
        f.nbytes + spec.nbytes,
    )

from audit import direct, replay
from experiment import OUT, SAMPLE, STRATA
from reference import NAMES, REF, classify, weights


def check_geometry():
    for m in range(1, 264):
        p = gap.roles(m, np.random.default_rng(gap.SEED))
        q = p[:, :2].ravel()
        a = np.where(np.arange(len(q)) < 60 * m, np.repeat(p[:, 2], 2), p[:, [1, 0]].ravel())
        z = np.bincount(10 * a + q, minlength=100).reshape(10, 10)
        np.testing.assert_array_equal(z, m * (1 - np.eye(10)))
    for B in gap.BUDGETS:
        m = gap.multiplicity(B)
        pos, u, upper = gap.nodes(m, gap.SEED)
        f, r = gap.geometry(m)
        assert np.all(np.sort(pos) == np.arange(10))
        assert np.all(f[:, 21:] > 0)
        for side in (0, 1):
            for k in (1, 2, 3):
                np.testing.assert_allclose((u[upper == side] ** k).mean(0), 1 / (1 + k), rtol=1.0e-14)
        for k in range(3):
            p = np.where(upper, pos[:, 1], pos[:, 2])
            x = f[:, :10].copy()
            x[np.arange(len(x)), p] = f[:, 15 + k]
            x[np.arange(len(x)), pos[:, 0]] = f[:, 18 + k]
            np.testing.assert_array_equal(x.argsort(1)[:, -2], pos[:, 0])
        zero = (np.zeros(16), np.zeros((16, 16)), np.zeros((10, 16)))
        for w in (zero, (np.ones(16), np.eye(16), np.ones((10, 16)))):
            est, c = gap.estimate(w, B)
            assert abs(est - 0.1) < 1.0e-12 and 0 < c <= B
    print(
        "All multiplicities 1..263 pair counts, four rules' positions, innovation moments, label order and degenerate ties passed"
    )


def gauges(w, seed):
    rng = np.random.default_rng(seed)
    pi = rng.permutation(16)
    d = np.exp(rng.uniform(-2, 2, size=16))
    a, r, o = w
    yield a[pi], r[np.ix_(pi, pi)], o[:, pi]
    yield d * a, d[:, None] * r / d[None, :], o / d
    yield a, r, 2.5 * o + rng.normal(size=(1, 16))


def replay_all(dev):
    file = gap.ROOT / ".cache/smoke" if dev else OUT
    with np.load(file / "forecast.npz") as data:
        y = data["y"][..., 0]
        counters = data["counters"]
    maxima = np.zeros(6)
    calls = 0
    root = 2070000 if dev else 2060000
    for b, s, j in np.ndindex(6, 2, 2 if dev else 8):
        w = weights(b, j, s, dev)
        for k, B in enumerate(gap.BUDGETS):
            f, r = gap.geometry(gap.multiplicity(B))
            est, c, p = gap.predict(gap.pack(w), f, r, B, probs=True)
            np.testing.assert_array_equal(c, counters[b, s, j, k])
            assert gap.estimate(w, B) == (y[b, s, j, k], c[0])
            v, d = replay(w, f, r, B)
            np.testing.assert_array_equal(d, c)
            maxima[0] = max(maxima[0], np.max(abs(v - p)))
            maxima[1] = max(maxima[1], abs(v.mean() - est))
            for i, g in enumerate(gauges(w, [root + 1100, b, j, s]), 2):
                a, work = gap.estimate(g, B)
                maxima[i] = max(maxima[i], abs(a - est))
                assert work == c[0]
            plain = gap.predict(gap.pack(w), f, r, 100_000_000, gap.NO_SPLIT, True)
            dense = gap.predict(gap.pack(w), f, r, 100_000_000, gap.DENSE, True)
            maxima[5] = max(maxima[5], np.max(abs(plain[2] - dense[2])))
            calls += 1
    print("Independent dense replay", calls, "predictions and exact counters. Max absolute errors")
    print(
        dict(
            zip(
                (
                    "probability",
                    "accuracy",
                    "permutation",
                    "positive diagonal",
                    "shared logit and scale",
                    "sparse vs dense",
                ),
                map(float, maxima),
            )
        )
    )
    assert maxima.max() < 1.0e-9


def reference_audit(dev):
    from scipy.special import log_ndtr, ndtri_exp

    root = 2070000 if dev else 2060000
    file = gap.ROOT / ".cache/smoke" if dev else OUT
    f, r = gap.geometry(gap.multiplicity(gap.BUDGETS[-1]))
    q = f[:, 10:12].astype(int).flatten()
    p = q[np.arange(len(q)) ^ 1]
    p[np.repeat(f[:, 13] == 0, 2)] = np.repeat(f[f[:, 13] == 0, 12].astype(int), 2)
    rows = np.arange(len(q))
    x = np.repeat(f[:, :10], 2, axis=0)
    for b in range(6):
        with np.load(file / f"truth{b}.npz") as z:
            hits = z["truth"]
            cond = z["cond"]
        for s in (0, 1):
            w = weights(b, 0, s, dev)
            rng = np.random.default_rng([root + 100, b, 0, s])
            checks = []
            for i in range(REF // 4096):
                X = rng.standard_normal((10, 4096))
                arg = direct(w, X.T)[0].argmax(1)
                if i == 0:
                    np.testing.assert_array_equal(arg, classify(w, X, True)[1])
                checks.append((arg == X.argsort(0)[-2]).sum())
            np.testing.assert_array_equal(np.array(checks).reshape(2, -1).sum(1), hits[s, 0])
            rng = np.random.default_rng([root + 300, b, 0, s])
            for i in (0, 1):
                d = -np.log((rng.random((len(q), STRATA)) + np.arange(STRATA)) / STRATA) / 3.0
                xs = np.repeat(x[:, None, :], STRATA, axis=1)
                for idx, rate in ((p, 2.0), (q, 1.0)):
                    xs[rows, :, idx] = -ndtri_exp(log_ndtr(-x[rows, idx])[:, None] - rate * d)
                vals = np.concatenate(
                    [direct(w, block)[0] for block in np.array_split(xs.reshape(-1, 10), 32)]
                )
                labels = vals.argmax(1).reshape(d.shape)
                np.testing.assert_array_equal((labels == q[:, None]).sum(1), cond[s, 0, i])
            print("NumPy full reference and conditional half-panels exact", NAMES[b], s, flush=True)


def timings(dev):
    import torch

    from az.estimators import lattice, race_local
    from az.model import W

    torch.set_num_threads(1)
    count = 2 if dev else 16
    ws = [W(*weights(b, j, s, dev)) for j, b, s in np.ndindex(count, 6, 2)]
    rng = np.random.default_rng(2071150 if dev else 2061150)
    print("Timing batch", len(ws), "models, three repeats, 1 thread, microseconds/model")
    rows = []
    for B in gap.BUDGETS:
        f, r = gap.geometry(gap.multiplicity(B))
        k = B // SAMPLE
        padded = (k + 7) // 8 * 8
        funcs = {
            "gap": lambda w: gap.estimate(w, B),
            "secant": lambda w: race_local.solve(w, B // 900000, "secant"),
            "lattice": lambda w: lattice.estimate(w, B),
            "plain": lambda w: gap.predict(gap.pack(w), f, r, B, gap.NO_SPLIT),
            "dense": lambda w: gap.predict(gap.pack(w), f, r, B, gap.DENSE),
            "iid": lambda w: classify(w, rng.standard_normal((10, padded))) / padded,
        }
        for fn in funcs.values():
            fn(ws[0])
        times = {k: [] for k in funcs}
        for _ in range(3):
            for key in rng.permutation(list(funcs)):
                fn = funcs[key]
                tic = time.perf_counter()
                cpu = time.process_time()
                for w in ws:
                    fn(w)
                times[key].append(
                    [
                        (time.perf_counter() - tic) * 1.0e6 / len(ws),
                        (time.process_time() - cpu) * 1.0e6 / len(ws),
                    ]
                )
        print("warm", B, "iid padded", padded)
        for name, runs in times.items():
            print(
                name,
                "wall",
                np.round(np.array(runs)[:, 0], 2),
                "median wall,CPU",
                np.round(np.median(runs, axis=0), 2),
            )
        wall = np.median(times["gap"], axis=0)[0]
        ratio = wall / np.median(times["iid"], axis=0)[0]
        calibrated = int(round(ratio * padded / 8)) * 8
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            for w in ws:
                classify(w, rng.standard_normal((10, calibrated))) / calibrated
            samples.append((time.perf_counter() - start) * 1.0e6 / len(ws))
        print(
            "warm wall gap/secant",
            round(wall / np.median(times["secant"], axis=0)[0], 3),
            "gap/iid",
            round(ratio, 3),
            "calibrated iid",
            calibrated,
            "wall",
            np.round(samples, 2),
            flush=True,
        )
        rows.append((B, wall, calibrated, np.median(samples)))
    file = gap.ROOT / ".cache/smoke" if dev else OUT
    np.savetxt(
        file / "wall.tsv",
        rows,
        delimiter="\t",
        fmt=["%d", "%.6f", "%d", "%.6f"],
        header="B gap_us iid_n iid_us",
    )


if __name__ == "__main__":
    dev = "smoke" in sys.argv
    check_geometry()
    replay_all(dev)
    reference_audit(dev)
    timings(dev)
