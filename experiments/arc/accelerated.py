"""Warm native schedules priced on the two development clocks."""

from functools import cache, lru_cache

import numpy as np

from az import evidence
from az.estimators import lattice
from az.estimators.prepared import Prepared
from experiments.hybrid import CAPS

from .clocked import solver

ARMS = ("H32", "P32", "Pwide", "Q32")
ALL = ARMS + tuple(m + "-new" for m in ARMS)


@cache
def expanded():
    with evidence.arrays("arc-fast", "calibration") as f:
        return f["matched"]


@lru_cache(4)
def layout(j, seed):
    cap = CAPS[j]
    k = 1 << j
    u = tuple(np.random.default_rng([seed, int(cap), 8]).random(10))
    a, y = lattice.inputs(k, k, u)
    lattice.inputs.cache_clear()
    grid = np.ascontiguousarray(np.vstack([a.numpy().T, y.numpy()]), dtype=np.float32)
    return (
        Prepared(cap, seed=seed, integrate=True),
        Prepared(cap, seed=seed),
        Prepared(expanded()[j], seed=seed),
        grid,
    )


def predict(ws, j, seed, shared):
    # Keep only the four shared layouts in the cache.
    hybrid, points, more, grid = (layout if shared else layout.__wrapped__)(j, seed)
    n = grid.shape[1]
    assert n % 16 == 0
    for q in (hybrid, points, more):
        yield np.array([q.measure(w) for w in ws])
    yield np.array([[solver()(0, w, grid, n, None) / n, 272 + n * 2488, n, n] for w in ws])


@cache
def clocks():
    quotes = {}
    for phase in (0, 1):
        for j, cap in enumerate(CAPS):
            with evidence.arrays("arc-fast", f"clock{phase}_{j}") as z:
                t = np.median(np.median(z["t"][..., 0], axis=1), axis=0)
                sizes = z["sizes"]
                curves = t[len(z["methods"]) :].reshape(-1, 3)
                gen, sort = np.median(z["setup"], axis=1).T
                inputs = np.column_stack([np.zeros(len(gen)), gen, gen + sort])
                build = z["build"]
                setup = np.r_[
                    [np.median(build[:, k : k + 2].sum(1)) for k in (0, 4, 8)], np.median(build[:, 12])
                ]
                load = np.median(build[:, 13:17], axis=0)
                runs = [("resident", np.zeros_like(setup), np.zeros_like(inputs))]
                for count in (1, 8, 32, 192):
                    for method, extra in (("build", setup), ("load", load)):
                        runs.append((method + str(count), extra / count, inputs / count))
                for regime, extra, cost in runs:
                    times = t[:4] + extra
                    prices = np.maximum.accumulate(curves + cost, axis=0)
                    n = np.array(
                        [
                            16 * np.ceil(np.interp(times, ns, sizes, left=np.nan, right=np.nan) / 16)
                            for ns in prices.T
                        ]
                    ).T
                    if regime == "resident":
                        np.testing.assert_array_equal(z["grant"], n)
                    for key, time, (fresh, plain, sorted_bank) in zip(ARMS, times, n):
                        quotes[phase, int(cap), key, regime] = (time / 1000, fresh, plain, sorted_bank)
    return quotes


if __name__ == "__main__":
    print("price rows", len(clocks()))
    print("outside measured range", np.isnan(list(clocks().values())).sum(axis=0))
