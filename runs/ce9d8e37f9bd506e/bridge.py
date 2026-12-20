"""Cross width, length and rate on reviewed width-bridge trajectories."""
import hashlib
import io
import subprocess
import sys
from itertools import combinations

import numpy as np
from scipy.special import ndtri

from az.estimators import hybrid as h
from check import direct, forward
from geometry import cells, latin, masses, small_grid, winners
from study import HERE

SOURCE = "f18519929f14b97d5c6b76412a3cc3392f7885ba:runs/08262e753f7c6983/states.npz"
STEPS = (0, 512, 1024, 2048, 4096, 8192)
LAYOUTS = 8


def grid(seed, n):
    rng = np.random.default_rng(seed)
    if n == 10:
        return h.lines(np.full(8, 2), rng)
    if n == 3:
        return small_grid(seed, 240)
    idx = np.array([(a, b, k) for i, j, k in combinations(range(4), 3)
                    for a, b in ((i, j), (j, i))], np.int32)
    u, v, z = h.stratified(rng, len(idx), 60, 3).reshape(3, -1)
    idx = np.repeat(idx, 60, axis=0)
    gap = 1-np.sqrt(1-u**h.POWER)
    b = (1-gap)*v
    f = 1-(1-z)**.25
    y = np.broadcast_to(f[:, None], (len(f), 4)).copy()
    y[np.arange(len(f))[:, None], idx[:, :2]] += (1-f[:, None])*np.column_stack((b+gap, b))
    return h.Grid(ndtri(h.TOP*y), idx, np.column_stack((b, gap, 1-b-gap)),
                  np.ones(len(y))/60, h.POWER*u**(h.POWER-1))


def summary(g, c, w, audit):
    full, leader, chord, hinge, _ = winners(w, g)
    if audit:
        u = (c.a+c.b)*.5
        np.testing.assert_array_equal(direct(full, c.row, u), forward(w, g, c.row, u))
    m = masses(full, len(g.x)).sum(1)
    G = 1-(1-m)*g.tilt
    hits = c.intersect(full)
    i = c.weight**2*hits.p*(1-hits.p)
    v = latin(hits, c.weight, c.group)[0]
    last = g.idx[:, 2] == g.x.shape[1]-1
    sub = latin(hits, c.weight, c.group*2+last[c.row])[0]
    n = len(g.x)
    return np.array([G.mean(), n*i.sum(), n*v.sum(), G[last].mean(),
                     n*sub[last[c.row]].sum()/last.mean(), n*i[last[c.row]].sum()/last.mean(),
                     *(n*(c.weight**2*hits.residual(c.intersect(a))).sum() for a in (leader, chord, hinge))])


def acquire(pilot=False):
    raw = subprocess.check_output(["git", "show", SOURCE])
    print(SOURCE, hashlib.sha256(raw).hexdigest(), flush=True)
    output = {}
    with np.load(io.BytesIO(raw)) as z:
        for n in (3, 4, 10):
            for d in (4, 16):
                native = z[f"{d}_{n}_N"].astype(float)
                other = z[f"{d}_{n}_L"][:, -1:].astype(float)
                assert native.shape == (44, 6, d*(d+1+n))
                weights = np.concatenate((native, other), axis=1)
                if pilot:
                    weights = weights[:2]
                results = np.zeros((*weights.shape[:2], 9))
                for s, path in enumerate(weights):
                    for l in range(1 if pilot else LAYOUTS):
                        g = grid([5487019 if pilot else 5487000, s, l], n)
                        c = cells(g, 5)
                        for t, w in enumerate(path):
                            results[s, t] += summary(g, c, w, pilot or l == 0)
                output[f"{d}_{n}"] = results/(1 if pilot else LAYOUTS)
                print("verify", d, n, results.shape, "first-grid midpoints matched", flush=True)
    if not pilot:
        np.savez_compressed(HERE/"bridge.npz", **output)


def fractions(x):
    g, _, _, gl = x[:, :4].T
    t, tl = (g*(1-g)).mean(), (gl*(1-gl)).mean()
    _, i, v, _, vl, _, leader, chord, hinge = x.mean(0)
    return np.array([t, v, v/t, vl/tl, v/i, leader/i, chord/i, hinge/i])


def score():
    from score import bounds
    print("Exploratory matched rates. 44 archived starts x 8 grids x 480 histories x 5 cells.")
    x = {}
    print("D N step peak G T N*V N*V/T last N*V/T V/I Rleaders/I Rchord/I Rhinge/I")
    with np.load(HERE/"bridge.npz") as z:
        for d in (4, 16):
            for n in (3, 4, 10):
                a = z[f"{d}_{n}"]
                for t, step in enumerate((*STEPS, 4096)):
                    peak = (.02 if d == 4 else .01) if t != 6 else (.01 if d == 4 else .02)
                    print(d, n, step, peak, round(a[:, t, 0].mean(), 5), fractions(a[:, t]).round(6))
                    if t in (0, 4, 6):
                        x[d, n, 0. if not t else peak] = a[:, t]
    # Pool T across starts after computing it within each start.
    panel = []
    for d in (4, 16):
        for peak in (0., .01, .02):
            for n in (3, 10):
                g, _, v, gl, vl = x[d, n, peak][:, :5].T
                panel.append(np.stack([v, g*(1-g), vl, gl*(1-gl)], -1))

    def test(mu):
        a = mu.reshape(*mu.shape[:-2], 2, 3, 2, 4)
        ratio = a[..., 0::2]/a[..., 1::2]
        diff = ratio[..., 0, :]-ratio[..., 1, :]
        init = diff[..., :1, :]
        return np.concatenate((init, init-diff[..., 1:, :]), -2).reshape(*mu.shape[:-2], -1)

    ci, z = bounds(np.stack(panel, 1), test, 5489004)
    print("joint 95% over 12 paired contrasts, within-start T, resample starts. critical", z)
    print("d=4 then 16; rows n3-n10 init, growth advantage n10 at .01 and .02; columns all and last")
    print(ci.reshape(2, 3, 2, 3).round(6))


if __name__ == "__main__":
    if sys.argv[1] == "bridge-score":
        score()
    else:
        acquire(sys.argv[1] == "bridge-pilot")
