"""Measure the public wrappers on development weights, independent of forecasting."""

import argparse
import os
from time import perf_counter_ns, thread_time_ns

import numpy as np

from az import field, model, panel
from az.estimators import hybrid as h
from az.estimators import rivals, strata
from experiments.hybrid import CAPS, layout

from .clocked import solver

SIZES = 2 ** np.arange(7, 23)
BASELINES = ("fresh", "bank", "fresh64")
CONTENDERS = ("H", "H-build", "P", "P-build", "G", "G-build", "live", "switch")
SEED = 5232100


def jobs(cap, w, cache):
    if cap in rivals.CAPS:
        yield 6, lambda: rivals.estimate(w, cap)
    if cap in strata.CAPS:
        yield 7, lambda: strata.estimate(w, cap)
    if cap not in CAPS:
        return

    def get(i):
        return np.random.default_rng([SEED, int(cap), i])

    def g():
        return h.Query(h.lines(h.schedule(cap, h.GC), get(4)), cap)

    def both(a, b):
        return h.combine(a.run(w), b.run(w))

    a, b, _, points, integral = cache[cap][:5]
    yield 0, lambda: both(a, b)
    yield 1, lambda: both(*h.layout(cap, SEED))
    yield 2, lambda: points.run(w)
    yield 3, lambda: h.all_points(cap, SEED).run(w)
    yield 4, lambda: integral.run(w)
    yield 5, lambda: g().run(w)


def timed(f, n):
    cpu = thread_time_ns()
    start = perf_counter_ns()
    for _ in range(n):
        f()
    wall = perf_counter_ns() - start
    return wall / n, (thread_time_ns() - cpu) / n


def development():
    base = np.array([field.pack(model.load(k)) for k in model.NAMES])
    base = np.concatenate([base, panel.terminals()[[0, 19, 45, 91, 125, 191]]])
    z = np.random.default_rng(5232000).standard_normal(base.shape)
    return np.stack([base, base + 0.002 * z, base + 0.004 * z], 1).reshape(-1, 432)


def measure(core, rounds, quick):
    os.sched_setaffinity(0, {core})
    rng = np.random.default_rng(5232200 + core)
    weights = development()
    cache = {int(c): layout(SEED, int(c)) for c in CAPS}
    levels = np.sort(np.r_[CAPS, rivals.CAPS])
    sizes = SIZES if not quick else SIZES[:10]
    bank = np.empty((11, int(sizes[-1])), np.float32)
    state = rng.bit_generator.random_raw(32)
    f = solver()
    values = np.full((rounds, len(weights), len(levels), len(CONTENDERS), 2), np.nan)
    curves = np.zeros((rounds, len(sizes), 3, 2))
    for i, n in enumerate(sizes):
        f(3, weights[0], bank, n, state.ctypes.data)
    for cap in levels:
        q = [method() for _, method in jobs(int(cap), weights[0], cache)]
        if cap in CAPS:
            for a, b in zip(q[::2], q[1::2]):
                np.testing.assert_array_equal(a, b)
    for r in range(rounds):
        indices = rng.permutation(len(weights))[: 1 if quick else len(weights)]
        order = [
            (i, j, k, g)
            for i in indices
            for j, c in enumerate(levels)
            for k, g in jobs(int(c), weights[i], cache)
        ]
        order += [(-1, j, k, None) for j in range(len(sizes)) for k in range(3)]
        rng.shuffle(order)
        for i, j, k, method in order:
            if i < 0:
                w = weights[int(rng.integers(len(weights)))]
                n = int(sizes[j])
                mode = (5, 0, 64)[k]
                # Provide valid packed labels at each tested stride, outside the resident timing.
                if mode == 0:
                    f(3, w, bank, n, state.ctypes.data)

                def baseline(w=w, n=n, mode=mode):
                    return f(mode, w, bank, n, state.ctypes.data)

                curves[r, j, k] = timed(baseline, max(1, 16384 // n))
            else:
                values[r, i, j, k] = timed(method, 5 if levels[j] < 3e6 else 1)
        print(
            core,
            r,
            "wall ms",
            np.nansum(values[r, ..., 0]) / 1e6,
            "ns/row",
            curves[r, -1, :, 0] / sizes[-1],
            flush=True,
        )
    return {
        "levels": levels,
        "sizes": sizes,
        "values": values,
        "curves": curves,
        "core": core,
        "baseline": BASELINES,
        "contenders": CONTENDERS,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("core", type=int)
    p.add_argument("path", nargs="?")
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    result = measure(args.core, args.rounds if args.path else 1, not args.path)
    if args.path:
        with open(args.path, "xb") as f:
            np.savez_compressed(f, **result)
