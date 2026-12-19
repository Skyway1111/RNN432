"""Exploratory error decomposition for the locked equal-price recheck policies."""

import numpy as np
from panels import CAPS, NAMES, NC, SCALE, STRATA
from score import archive, band, fmt, noise, pool, resample, table, truth


def correction():
    raw, hits, targets = truth(["truth", "cond", "targets"])
    p, v = noise(raw[:, :, :NC])
    u = hits.mean((-1, -2)) / STRATA
    mass = targets[..., 1:, 1] / hits.shape[-1]
    estimates = archive("conditional")["detail"]
    before, after = estimates[..., :1], estimates[..., 1:4]
    d = after - before
    within = d * (before + after - 2 * u[..., None])
    cross = 2 * d * (u - p)[..., None]
    total = (after - p[..., None]) ** 2 - (before - p[..., None]) ** 2
    np.testing.assert_allclose(within + cross, total, rtol=0, atol=1e-15)
    scale = np.broadcast_to(v[..., None] / (CAPS[-1] // 2880), d.shape)
    values = pool(resample(np.stack((mass, -d, within, cross, total, scale), axis=-1)))
    changes = band(values[..., 2:5] / values[..., 5:])
    rows = []
    print("Exploratory targeted recheck effect, same 1440 uncapped contexts.")
    print(
        "True missed, predicted downward correction, changes in gap, cross and total model MSE / full-cap iid."
    )
    for b, name in enumerate((*NAMES, "all")):
        for s, sigma in enumerate(SCALE):
            for i, policy in enumerate(("last", "lead", "scaled")):
                x = values[0, b, s, i, :2]
                change = changes[:, b, s, i].T
                rows.append([name, sigma, policy, *x, *change.ravel()])
                if b == 6 or i == 0:
                    print(name, sigma, policy, x.round(7), *map(fmt, change))
    table(
        "correction.tsv",
        "base sigma policy missed estimated gap lo_gap hi_gap cross lo_cross hi_cross total lo_total hi_total",
        rows,
    )


if __name__ == "__main__":
    correction()
