"""Supplementary warm timings on unscored development weights, all faces completed."""
import os
import sys
from time import perf_counter_ns

import numpy as np

from common import CAPS, OUT, STREAM, panel, save
from forecast import BIG, config
from line import geometry, solve
from timing import CORE

NAMES = ('open', 'brute', 'no_split', 'no_check', 'all_checks')


def collect(size):
    os.sched_setaffinity(0, {CORE})
    rng = STREAM(2340950)
    weights = panel(2340000)[:, :size].reshape(-1, 432)
    result = {}
    for k in (3, 8):
        grid = geometry(k)
        rules = [config(k, name) for name in NAMES]
        for p in rules:
            solve(weights[0], grid, p, BIG)
        times = np.empty((len(weights), 3, len(rules)), dtype=np.int64)
        costs = np.empty((len(weights), len(rules)), dtype=np.int64)
        values = np.empty_like(costs, dtype=float)
        for i in rng.permutation(len(weights)):
            w = weights[i]
            for r in range(3):
                for j in rng.permutation(len(rules)):
                    p = rules[j]
                    start = perf_counter_ns()
                    y, c, _ = solve(w, grid, p, BIG)
                    times[i, r, j] = perf_counter_ns() - start
                    assert c[1] == len(grid)
                    if r:
                        assert y == values[i, j] and c[0] == costs[i, j]
                    values[i, j] = y
                    costs[i, j] = c[0]
        result.update({f'ns{k}': times, f'cost{k}': costs, f'y{k}': values})
        med = np.median(times, axis=1)
        print('Dev uncapped, paired warm, nominal', CAPS[k], *NAMES)
        print('Median us', np.round(np.median(med, axis=0) / 1000, 2))
        print('Median paired elapsed relative to open', np.round(np.median(med / med[:, :1], 0), 4))
        print('Mean charge relative to open', np.round(costs.mean(0) / costs[:, 0].mean(), 4))
        print('Max absolute same-ray score difference open vs brute',
              abs(values[:, 0] - values[:, 1]).max(), flush=True)
    return result


if __name__ == '__main__':
    save(OUT / 'cost_dev.npz', **collect(int(sys.argv[1])))
