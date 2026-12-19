"""One model per call, after warming compiled code and cached rules."""
from statistics import median
from time import perf_counter

import numpy as np
import torch
from az.estimators import lattice, race_local, sampling
from az.model import load, noisy, NAMES, SAMPLE_OPS
from eliminate import LEVEL, MODES, solve, rule
from iid import labels


def main():
    ws = [w for i, name in enumerate(NAMES) for w in noisy(load(name), .002, 8, 2080000+i)]
    rng = np.random.default_rng(2087100)
    sampling._rng = np.random.default_rng(2087101)
    ws = [ws[i] for i in rng.permutation(len(ws))]
    print("One-model CPU wall ms, median of five warm sweeps of 48 low models. torch threads", torch.get_num_threads())
    t = perf_counter()
    solve(ws[0], LEVEL)
    print("First solve including native build %.3f ms" % (1000*(perf_counter()-t)))
    print("opsM rule_cold", *MODES, "secant lattice torch_iid native_iid")
    for n in (1, 2, 4, 8):
        b = n*LEVEL
        k = b//SAMPLE_OPS

        def native_iid(w):
            x = rng.standard_normal(((k+15)//16*16, 10))
            p, q, _ = labels(w, x)
            return np.mean(p[:k] == q[:k])

        def blocks():
            for mode in MODES:
                yield lambda w, mode=mode: solve(w, b, mode=mode)
            yield lambda w: race_local.solve(w, n, "secant")
            yield lambda w: lattice.estimate(w, b)
            yield lambda w: sampling.estimate(w, b)
            yield native_iid

        cold = []
        for _ in range(10):
            rule.cache_clear()
            t = perf_counter()
            rule(n)
            cold.append((perf_counter()-t)*1000)
        times = [median(cold)]
        for f in blocks():
            f(ws[0])
            ms = []
            for _ in range(5):
                t = perf_counter()
                for w in ws:
                    f(w)
                ms.append(1000*(perf_counter()-t)/len(ws))
            times.append(median(ms))
        print(f"{b/1e6:.1f}", *(f"{m:.4f}" for m in times))
    print("Native iid rounds the batch up to a multiple of 16, includes Gaussian generation and role tagging.")


if __name__ == "__main__":
    main()
