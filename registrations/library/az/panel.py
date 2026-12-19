"""Gaussian reference counts and paired comparisons for the 432-weight estimators."""
from functools import cache
from platform import machine
from time import perf_counter

import numpy as np

from az.field import pack
from az.model import DATA, NAMES, SAMPLE_OPS
from az.native import F64, I32, INT, kernel


def terminals():
    """All 192 ordinary 432-weight learners after 2^20 updates, in initialization order."""
    with np.load(DATA / "terminals.npz") as z:
        np.testing.assert_array_equal(z["init"], 2160000 + np.arange(192))
        return z["W"].astype(float)


def choices(weights, x):
    """Classify shared inputs, retaining first-index ties. The input batch is a multiple of 32."""
    if len(x) % 32 or x.shape != (len(x), 10) or weights.shape[-1] != 432:
        raise ValueError("expected M16,10 weights and a whole number of 32-row input blocks")
    flags = ["-march=native", "-fopenmp-simd"]
    if machine() == "x86_64":
        flags.append("-mprefer-vector-width=512")
    fn = kernel(__file__, "choices", (INT, INT, F64, F64, I32, I32), *flags)
    out = np.empty((*weights.shape[:-1], len(x)), np.int32)
    second = np.empty(len(x), np.int32)
    fn(weights.size//432, len(x), np.ascontiguousarray(weights, float),
       np.ascontiguousarray(x.T, float), out, second)
    return out, second


def reference(w, n, seed, *, time_major=False):
    """Independent hit counts on each half. Layout is part of the repeatable PCG64 stream."""
    rng = np.random.default_rng(seed)
    block = min(n//2, 4096 if time_major else 65536)
    if n % (2*block):
        raise ValueError("expected two full half-panels")
    counts = np.zeros(2, np.int64)
    weights = pack(w)
    for half in range(2):
        for _ in range(n//(2*block)):
            x = rng.standard_normal((10, block)).T if time_major else rng.standard_normal((block, 10))
            y, q = choices(weights, x)
            counts[half] += np.sum(y == q)
    return counts


@cache
def bootstrap(n, seed, repeats=10000):
    """Resample perturbations independently within each of the six fixed networks."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1/n), size=(len(NAMES), repeats)).astype(float)/n


def interval(x):
    return np.quantile(x, [.025, .975], axis=0)


def score(p, n, results, budgets, seed):
    """Results are rows of (estimate, spend) for each model at each full cap."""
    pred, cost = np.moveaxis(results, -1, 0)
    d = len(p)//len(NAMES)
    v = p[:, None]*(1-p[:, None])*n/(n-1)
    loss = (pred-p[:, None])**2-v/n
    full = v/(budgets//SAMPLE_OPS)
    spent = v/(cost//SAMPLE_OPS)
    stats = np.stack([loss, full, spent], axis=2)
    block = stats.reshape(len(NAMES), d, -1)
    data = bootstrap(d, seed) @ block
    draws = data.reshape(len(NAMES), -1, len(budgets), 3)
    base = stats.reshape(len(NAMES), d, -1, 3).mean(1)
    for name, values, samples in [("pool", base.mean(0), draws.mean(0)), *zip(NAMES, base, draws)]:
        ratios = values[:, :1]/values[:, 1:]
        bands = interval(samples[:, :, :1]/samples[:, :, 1:])
        print(name, "cap and spent MSE/iid, pointwise 95% within fixed bases")
        for b, row, (l0, l1), (h0, h1) in zip(budgets, ratios, *bands):
            print(f"{b/1e6:6.1f} {row[0]:.4f} [{l0:.4f},{h0:.4f}] {row[1]:.4f} [{l1:.4f},{h1:.4f}]")
    print("Mean operations", cost.mean(0).round().astype(int), "overruns", (cost > budgets).sum(0))
    print("Bias", np.round((pred-p[:, None]).mean(0), 6), "reference RMS SE", round(np.sqrt(v.mean()/n), 7))
    return loss, full, spent


def timing(ws, budgets, methods, seed):
    """Median of five warm CPU sweeps with PCG64 generation and ranking included for iid."""
    rng = np.random.default_rng(seed)

    def iid(w, cap):
        n = int(cap//SAMPLE_OPS)
        x = rng.standard_normal((((n+31)//32)*32, 10))
        y, q = choices(pack(w), x)
        return np.mean(y[:n] == q[:n])

    print("Warm ms per network incl. Gaussian generation for iid, median of five sweeps")
    for b in budgets:
        for name, f in {**methods, "iid": iid}.items():
            f(ws[0], b)
            wall = []
            for _ in range(5):
                start = perf_counter()
                for w in ws:
                    f(w, b)
                wall.append(1000*(perf_counter()-start)/len(ws))
            print(f"{b/1e6:.1f} {name} {np.median(wall):.4f}")
