"""Transport the boundary correction, then compute actual variances by rebinning the exact hits."""
import io
import subprocess
import sys

import numpy as np

from bridge import SOURCE, grid
from geometry import cells, models, small_grid, winners
from phase import series
from study import FINAL, HERE, large

COUNTS = [20, 48, 192]


def trials(w, g, c):
    full = winners(w, g, False)[0]
    forecast = series(g, full, False, COUNTS)
    answer = []
    for count, design in zip(COUNTS, c):
        f = design.intersect(full)
        answer.append(np.sum((count*design.weight)**2*f.p*(1-f.p)))
    np.testing.assert_allclose(answer, forecast[:, 1], atol=2e-12, rtol=1e-9)
    return np.stack((forecast[:, 0], forecast[:, 8], answer), 1)


def acquire(pilot):
    output = {}
    for small in (False, True):
        for age in (FINAL, 2**24):
            weights = models(age, small)
            a = np.zeros((1 if pilot else 64, 5, len(COUNTS), 3))
            for i in range(len(a)):
                for side in range(1 if small else 2):
                    seed = [5487899 if pilot else 5487800, i, side]
                    g = small_grid(seed) if small else large(seed, side)
                    c = [cells(g, count) for count in COUNTS]
                    factor = 1. if small else (1/6, 5/6)[side]
                    for s, w in enumerate(weights):
                        a[i, s] += factor**2*trials(w, g, c)
            output[f"zoo_{int(small)}_{age}"] = a.mean(1)
            print("zoo", small, age, a.shape, "matches rebinning", flush=True)
    with np.load(io.BytesIO(subprocess.check_output(["git", "show", SOURCE]))) as z:
        for n in (3, 4, 10):
            weights = [
                z[f"{d}_{n}_N"][:, 4].astype(float) for d in (4, 16)]
            x = np.empty((2, 2 if pilot else 44, len(COUNTS), 3))
            for i in range(x.shape[1]):
                g = grid([5487899 if pilot else 5487810, i], n)
                c = [cells(g, count) for count in COUNTS]
                for d in range(2):
                    x[d, i] = trials(weights[d][i], g, c)
            output[f"4_{n}"], output[f"16_{n}"] = x
            print("width-bridge t4096", n, x.shape, "matches rebinning", flush=True)
    if not pilot:
        np.savez_compressed(HERE/"transfer.npz", **output)


def score():
    from score import bounds
    with np.load(HERE/"transfer.npz") as z:
        print("Transport. C=20/48/192. Pooled uncensored / exact, boundary correction / exact.")
        for key in z.files:
            x = z[key].mean(0)
            print(key, (x[:, 0]/x[:, 2]).round(5), (x[:, 1]/x[:, 2]).round(5))
        x = np.concatenate((z[f"zoo_0_{FINAL}"], z[f"zoo_1_{FINAL}"]), axis=1)
        ci, z = bounds(x, lambda a: a[..., 1]/a[..., 2], 5489011)
        print("Joint 95%, 6 corrected ratios M16,10 then M4,3, fixed models. critical", z)
        print(ci.round(6))


if __name__ == "__main__":
    if sys.argv[1] == "transfer-score":
        score()
    else:
        acquire(sys.argv[1] == "transfer-pilot")
