"""Diagnostic only. Estimate the mass omitted above H without changing any forecast."""

import sys

import grid
import numpy as np
from audit import dense
from resample import Table, interval, resample, stack
from scipy.special import ndtr, ndtri
from study import DEV, HIGH, NH, OFFSET, REF, save, weights

import data

G = ndtr(grid.HIGH)
LOST = 1 - G**10
ROWS = 512 if DEV else 8192


def tail_rows(seed):
    # Condition by the first coordinate above H. Earlier rows are truncated, later ones are free.
    rng = np.random.default_rng(seed)
    p = np.cumsum((G ** np.arange(10)) * (1 - G) / LOST)
    k = np.searchsorted(p, rng.random(ROWS))
    z = np.arange(10)[:, None]
    u = rng.random((10, ROWS))
    x = ndtri(np.where(z < k, G * u, np.where(z == k, G + (1 - G) * u, u)))
    assert np.isfinite(x).all() and np.array_equal(np.argmax(x > grid.HIGH, axis=0), k)
    return x


def observe(b):
    ws = weights(b)[:, :NH]
    hits = np.zeros((2, NH), np.int32)
    for s, models in enumerate(ws):
        for j, w in enumerate(models):
            x = tail_rows([OFFSET + 7000, b, s, j])
            hits[s, j] = data.draws(w, ROWS, 0, x=x)
            if j == 0:
                y = dense(w, x.T).argmax(1)
                assert hits[s, j] == np.sum(y == np.argsort(x, axis=0)[-2])
    save(f"tail{b}", hits=hits)


def score():
    ref = stack("ref", "main")[:, :, :NH] + stack("ref", "extra")
    p = ref.sum(-1) / (4 * REF)
    q = stack("tail", "hits") / ROWS
    y = stack("high", "y")[..., 0]
    inside = (p - LOST * q) / (1 - LOST)
    variance = p * (1 - p) / (4 * REF - 1)
    core_var = (variance + LOST**2 * q * (1 - q) / (ROWS - 1)) / (1 - LOST) ** 2
    core = (y - inside[..., None]) ** 2 - core_var[..., None]
    full = (y - p[..., None]) ** 2 - variance[..., None]
    f = variance[..., None] * (4 * REF) / (np.array(HIGH) * 900000 // 2880)
    tab = Table(
        "tail",
        "base sigma cap tail_acc shift lo hi full_mse_ratio truncated_mse_ratio diff lo_d hi_d",
    )
    for b, m in resample({"full": full, "core": core, "shift": p - inside, "q": q, "f": f}):
        d = interval((m["full"] - m["core"]) / m["f"])
        delta = interval(m["shift"])
        for s, sigma in enumerate(data.SIGMAS):
            for g, n in enumerate(HIGH):
                tab.add(
                    b,
                    sigma,
                    n * 900000,
                    m["q"][0, s],
                    *delta[s],
                    m["full"][0, s, g] / m["f"][0, s, g],
                    m["core"][0, s, g] / m["f"][0, s, g],
                    *d[s, g],
                )
        if b == "pool":
            print("mass omitted", LOST, "estimated shift and CI", delta)
            print("full minus truncated target in iid units", d)
    tab.write()


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k == "score":
            score()
        else:
            observe(int(k))
