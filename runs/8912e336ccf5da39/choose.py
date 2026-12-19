"""Offline global five-bit quadrature choice. Does not generate or read accuracies."""

import time

import numpy as np
from gap import BUDGETS, LEGACY, geometry, multiplicity, pack, predict
from reference import weights


def choose():
    tic = time.process_time()
    ws = [pack(weights(b, j, s, True)) for s, b, j in np.ndindex(2, 6, 12)]
    estimates = []
    seeds = range(2071000, 2071032)
    for seed in seeds:
        out = []
        for cap in BUDGETS:
            f, r = geometry(multiplicity(cap), seed)
            out.append([predict(w, f, r, cap, LEGACY)[0] for w in ws])
        estimates.append(out)
    y = np.array(estimates).reshape(len(seeds), 4, 2, 6, 12)
    mu = y.mean(0)
    scale = np.array(BUDGETS)[:, None, None, None] // 2880
    d = ((y - mu) ** 2 * scale / (mu * (1 - mu))).mean(-1)
    score = d.mean((1, 2, 3)) + 0.25 * d.max((1, 2, 3))
    for i, loss in zip(seeds, score):
        print(i, format(loss, ".6f"))
    print("Selected", seeds[score.argmin()], "CPU", time.process_time() - tic)
    return seeds[score.argmin()]


if __name__ == "__main__":
    choose()
