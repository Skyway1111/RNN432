"""Independent incoming-rank sweeps and split products for the joint conditional law."""

import sys
from time import process_time

import area
import grid
import numpy as np
import sweep
from predict import conditional
from scipy.special import ndtri
from study import CASES, NC, OFFSET, STRATA, coords, read, save, weights

import data

GROUPS = ("all", "joint", "line", "near1", "near2", "near3", "near4")
LABELS = CASES[:6]


def integrate(w, x, idx):
    result = sweep.sweep(data.as_tuple(w), x, idx, high=grid.HIGH)
    assert (result[:, 3] > 0).all()
    q = result[:, :3]
    assert q.min() > -1e-9 and q.sum(1).max() < 1 + 1e-8
    return q


def panels(w, tab, seed):
    idx = tab[:, 10:13].astype(np.int32)
    joint = tab[:, 15] > 0
    q = np.empty((2, len(tab), 3))
    q[:, ~joint] = integrate(w, tab[~joint, :10], idx[~joint])
    x = tab[joint]
    u, d, z, h = [a[:, None] for a in coords(x)]
    lo = 1 - (1 - d + h) ** 2
    hi = 1 - (1 - d - h) ** 2
    step = np.arange(STRATA)
    rng = np.random.default_rng(seed)
    linear = np.empty_like(q)
    linear[:, ~joint] = q[:, ~joint]
    values = np.repeat(x[:, :10], STRATA, axis=0)
    place = np.repeat(idx[joint], STRATA, axis=0)
    i, j, k = place.T
    ix = np.arange(len(i))
    base = values[ix, i].copy()
    runner = values[ix, j].copy()
    for a in range(2):
        uniform = (step + rng.random((len(x), STRATA))) / STRATA
        spread = 1 - np.sqrt(1 - (lo + (hi - lo) * uniform))
        low = z * (1 - spread)
        values[ix, i] = ndtri(u + x[:, 16, None] * (low + spread)).ravel()
        values[ix, j] = ndtri(u + x[:, 16, None] * low).ravel()
        assert (values[ix, i] > values[ix, j]).all() and (values[ix, j] > values[ix, k]).all()
        q[a, joint] = integrate(w, values, place).reshape(len(x), STRATA, 3).mean(1)
        t = (spread - d) / h
        values[ix, i] = base + (t * x[:, 13, None]).ravel()
        values[ix, j] = runner + (t * x[:, 14, None]).ravel()
        assert (values[ix, i] > values[ix, j]).all() and (values[ix, j] > values[ix, k]).all()
        linear[a, joint] = integrate(w, values, place).reshape(len(x), STRATA, 3).mean(1)
    return q, linear


def evaluate(pred, q, linear, tab):
    joint = tab[:, 15] > 0
    groups = [np.ones(len(tab), bool), joint, ~joint] + [
        tab[:, 15] == v for v in np.unique(tab[joint, 15])
    ]
    assert len(groups) == len(GROUPS)
    error = pred.sum(-1)[None] - q.sum(-1)[:, None]
    local = error[0] * error[1]
    gate = pred[0].sum(-1) - linear.sum(-1)
    curve = (linear - q).sum(-1)
    components = np.stack(
        [gate[0] * gate[1], curve[0] * curve[1], gate[0] * curve[1] + gate[1] * curve[0]]
    )
    np.testing.assert_allclose(components.sum(0), local[0], atol=1e-14)
    # Variance for one independent conditional draw per panel, estimated by split products.
    weights = tab[:, 18:21] / tab[:, 21].sum()
    win = (q * weights).sum(-1)
    shot = (q.mean(0) * weights**2).sum() - win[0] @ win[1]
    drift = error[:, 0].mean(0)
    return (
        np.stack([local[:, g].mean(1) for g in groups]),
        components[:, joint].mean(1),
        win.sum(-1),
        shot,
        drift[joint].mean(),
        np.stack([((pred - q.mean(0)) * weights)[:, g].sum((1, 2)) for g in groups]),
    )


def diagnostics(b):
    start = process_time()
    data.setup_rank()
    tab = area.geometry(8)
    ws = weights(b)[:, :NC].copy()
    p = conditional(ws)
    locked = read(f"pred{b}")
    assert data.digest(p) == locked["cond"][0]
    expected = locked["y"][:, :NC, -1, : len(LABELS)]
    mean = (p * tab[:, 18:21]).sum((-1, -2)) / tab[:, 21].sum()
    np.testing.assert_allclose(mean, expected, rtol=0, atol=5e-14)
    rows = []
    for s, models in enumerate(ws):
        for j, w in enumerate(models):
            q, linear = panels(w, tab, [OFFSET + 4000, b, s, j])
            rows.append(evaluate(p[s, j], q, linear, tab))
        print("conditional", b, s, "cpu", round(process_time() - start, 2), flush=True)
    keys = ["local", "parts", "target", "shot", "drift", "bias"]
    values = {k: np.array(z).reshape(2, NC, *np.shape(z[0])) for k, z in zip(keys, zip(*rows))}
    save(f"cond{b}", **values)


if __name__ == "__main__":
    for b in map(int, sys.argv[1:]):
        diagnostics(b)
