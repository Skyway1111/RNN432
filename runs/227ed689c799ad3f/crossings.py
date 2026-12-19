"""Post hoc error localization by the first possible prefix gate crossing in the strip."""

import sys

import area
import numpy as np
from conditional import panels
from predict import conditional
from resample import Table, interval, resample, stack
from study import NC, OFFSET, read, save, weights

import data


def states(w, x, dx, flip=None):
    a, r, o = data.as_tuple(w)
    h = np.zeros((*x.shape[:-1], 16), w.dtype)
    dh = np.zeros_like(h)
    log = []
    for t in range(x.shape[-1]):
        z = h @ r.T + x[..., t, None] * a
        dz = dh @ r.T + dx[..., t, None] * a
        log.append((z, dz))
        m = z > 0
        if flip is not None and t == flip[0]:
            m[..., flip[1]] ^= True  # intervene only on the derivative, preserving forward scores
        dh = m * dz
        h = np.maximum(0, z)
    return np.stack(log), dh @ o.T


def motion(tab):
    dx = np.zeros_like(tab[:, :10])
    dx[np.arange(len(tab))[:, None], tab[:, 10:12].astype(int)] = tab[:, 13:15]
    return dx


def distance(w, tab):
    history, _ = states(w, tab[:, :9], motion(tab)[:, :9])
    z, v = history[:, 0], history[:, 1]
    prefix = np.arange(9)[:, None, None] < tab[None, :, 12, None]
    step = np.divide(abs(z), abs(v), out=np.full_like(z, np.inf), where=prefix & (v != 0))
    return step.min((0, 2))


def diagnostics(b):
    data.setup_rank()
    ws = weights(b)[:, :NC].copy()
    tab = area.geometry(8)
    active = tab[:, 15] > 0
    p = conditional(ws)
    assert read(f"pred{b}")["cond"][0] == data.digest(p)
    scores = np.empty((2, NC, 3, 4))
    for s, models in enumerate(ws):
        for j, w in enumerate(models):
            d = distance(w, tab[active])
            q, l = panels(w, tab, [OFFSET + 4000, b, s, j])
            a, c = p[s, j, :2].sum(-1)
            u = q.sum(-1)
            r = l.sum(-1)
            each = np.stack(
                [
                    np.ones_like(a),
                    (a - u[0]) * (a - u[1]),
                    (c - u[0]) * (c - u[1]),
                    (a - r[0]) * (a - r[1]),
                ],
                1,
            )[active]
            for h, group in enumerate((d <= 0.25, (d > 0.25) & (d <= 1), d > 1)):
                scores[s, j, h] = each[group].sum(0)
    ref = read(f"cond{b}")["local"][:, :, 1, :2]
    np.testing.assert_allclose(scores[..., 1:3].sum(2) / active.sum(), ref, atol=1e-15)
    save(f"events{b}", scores=scores)


def report():
    T = Table(
        "crossings",
        "base sigma group frequency area_mse lo hi center_mse share_error share_gate_error",
    )
    data_by_cell = stack("events", "scores")
    for b, u in resample(dict(data=data_by_cell)):
        total = u["data"].sum(2)
        for j, name in enumerate(("near", "edge", "none", "any")):
            x = u["data"][:, :, j] if j < 3 else u["data"][:, :, :2].sum(2)
            with np.errstate(invalid="ignore", divide="ignore"):
                risk = interval(x[..., 1] / x[..., 0])
                share = x[0] / total[0]
            for s, sigma in enumerate(data.SIGMAS):
                T.add(
                    b,
                    sigma,
                    name,
                    share[s, 0],
                    *risk[s],
                    x[0, s, 2] / x[0, s, 0],
                    share[s, 1],
                    share[s, 3],
                )
            if b == "pool":
                print(
                    "prefix",
                    name,
                    "frequency,error share",
                    share[:, :2].round(4).tolist(),
                    "conditional MSE",
                    risk[:, 0].round(7),
                )
    T.write()


if __name__ == "__main__":
    for z in sys.argv[1:]:
        if z == "score":
            report()
        else:
            diagnostics(int(z))
