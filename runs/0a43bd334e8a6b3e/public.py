"""Diagnostic warm calls from Python including wrapper cost, plus first grid reads."""

import os
from time import perf_counter_ns
import numpy as np

import area, center, data, flow, line, partition, refine, rivals, wall
from cohorts import save, read, LEVELS
from follow import models


def run():
    data.setup_rank()
    w = models(0)[:, :, 3]
    values = (partition, center, area, flow, refine, line)
    clocks = np.empty((2, 4, 5, len(w), 10), "i8")
    cold = np.empty((4, 48, 2), "i8")
    counts = np.empty((2, 4), "i")
    result = np.empty(1, "i")
    out = result.ctypes.data
    lib = wall.setup(1)[0]
    for k, n in enumerate(LEVELS):
        ref = read(f"new0_{n}")
        rng = np.random.default_rng([2431870, n])
        for j in range(48):
            for h in (j % 2, 1 - j % 2):
                partition.layout.cache_clear()
                start = perf_counter_ns()
                y, c = partition.estimate(
                    data.as_tuple(w[j, 0]), n * 900000, packed=bool(h)
                )
                cold[k, j, h] = perf_counter_ns() - start
                assert y == ref["y"][j, 0, 3, 0] and c == ref["spent"]
        sizes = [read(f"clock0_{n}_{core}") for core in range(2)]
        for s in (0, 1):
            count = int(max(a[f"paid{s}0"][1] for a in sizes))
            counts[s, k] = count
            for alg in values:
                alg.estimate(data.as_tuple(w[0, s]), n * 900000)
            for j in range(5):
                for b in rng.permutation(len(w)):
                    args = data.as_tuple(w[b, s])
                    for h in rng.permutation(10):
                        state = rng.bit_generator.random_raw(32)
                        start = perf_counter_ns()
                        if h < 6:
                            y, charge = values[h].estimate(args, n * 900000)
                        else:
                            v = np.concatenate([a.ravel() for a in args], dtype=float)
                            if h < 9:
                                wall.tspeed(
                                    rivals.speed,
                                    v.ctypes.data,
                                    None,
                                    count,
                                    state.ctypes.data,
                                    1,
                                    1 << (int(h) - 4),
                                    out,
                                )
                            else:
                                lib(7, v.ctypes.data, [0, count], state)
                        clocks[s, k, j, b, h] = perf_counter_ns() - start
                        if h < 6 and j == 0:
                            assert (
                                abs(y - ref["y"][b, s, 3, 0 if h == 0 else 5 + h])
                                < 1e-12
                            )
                            assert charge == (
                                ref["spent"]
                                if h == 0
                                else ref["previous"][b, s, 3, h - 1, 0]
                            )
        print(
            "public",
            n,
            "cold us",
            np.round(np.median(cold[k], axis=0) / 1e3, 2),
            "warm us",
            np.median(clocks[:, k], axis=(1, 2)) / 1e3,
            flush=True,
        )
    save("public", ns=clocks, cold=cold, count=counts)


if __name__ == "__main__":
    ids = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {ids[min(6, len(ids) - 1)]})
    run()
