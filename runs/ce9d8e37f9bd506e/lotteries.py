"""Independent point validation of endpoint grouping and altered cells."""
import sys

import numpy as np

from az import field
from az.estimators import hybrid as h
from check import direct
from cuts import bank, jitter
from geometry import latin, masses, models, winners
from local import anchors, proxy
from study import FINAL, HERE, large

NAMES = ("stock", "joint05", "joint10", "ties")


def probe_check(g, w, c, probes):
    """Propagate one trial through the frozen gates directly, without a reverse product."""
    a, r, o = field.unpack(w, 16, 10)
    row = c.row
    u = .27*c.a+.73*c.b
    from scipy.special import ndtr, ndtri
    i, j, k = g.idx[row].T
    norm = ndtr(g.x[row, k])
    t = ndtri(norm+(h.TOP-norm)*u)
    for mode in (False, True):
        passed = np.ones(len(t), bool)
        for anchor, old in enumerate((j, i)):
            p = np.zeros((len(row), 16))
            q = p.copy()
            for step in range(10):
                x = g.x[row, step]
                z = p@r.T+np.where(k == step, g.x[row, old], x)[:, None]*a
                y = q@r.T+np.where(k == step, t, x)[:, None]*a
                p = np.maximum(z, 0.)
                q = np.where((k == step)[:, None] & mode, np.maximum(y, 0.), y*(z > 0))
            diff = ((o[old]-o[k])*q).sum(1)
            active = (c.band == 1) | (c.band == 2*anchor)
            passed &= ~active | ((diff < 0) == (c.band == 1))
        np.testing.assert_array_equal(direct(proxy(g, probes, mode), row, u), passed)


def draw(pilot=False):
    weights = models(FINAL)
    n, repeats = (2, 3) if pilot else (128, 32)
    output = np.empty((n, 5, 4, repeats+4))
    for j in range(n):
        seed = 5488399 if pilot else 5488200
        g = large([seed, j], 0)
        designs = list(bank(g))
        stock = designs[0]
        r, b = stock.row, stock.band
        label = g.idx[r, (b+1) % 3]
        for s, w in enumerate(weights):
            full = winners(w, g, False)[0]
            m = masses(full, len(g.x)).sum(-1)
            G = 1-np.average(g.tilt*(1-m), weights=g.weight)
            probes = anchors(w, g, j == 0)
            if j == 0:
                probe_check(g, w, stock, probes)
            correct = probes[1][r] == label[:, None]
            code = stock.group*4+(b < 2)*correct[:, 0]+2*(b > 0)*correct[:, 1]
            tied = stock._replace(group=code)
            for z, c in enumerate((stock, designs[3], designs[5], tied)):
                f = c.intersect(full)
                V = latin(f, c.weight, c.group)[0].sum()
                I = np.sum(c.weight**2*f.p*(1-f.p))
                rng = np.random.default_rng([seed+1, j, s, z])
                for t in range(repeats):
                    spec, trials = jitter(g, c, rng)
                    hit, price = h.points(w, g.x, spec, trials).T
                    output[j, s, z, 4+t] = 1-np.average(g.tilt*(1-hit), weights=g.weight)-G
                    if t == 0:
                        cost = h.SETUP+h.LINE*len(g.x)+h.NODE*len(trials)+price.sum()
                        if z == 3:
                            # Price B,A and ordinary calls together, so the prefix is paid only once.
                            spec[:, 0] += 2
                            block = np.empty((len(trials)+2*len(g.x), 3))
                            probe = np.repeat(spec[:, 0].cumsum()-spec[:, 0], 2)+np.tile([0, 1], len(g.x))
                            block[probe] = np.column_stack((probes[0].ravel(), np.zeros((len(probe), 2))))
                            block[np.arange(len(trials))+2*(r+1)] = trials
                            hit2, price2 = h.points(w, g.x, spec, block).T
                            np.testing.assert_allclose(hit, hit2, atol=0., rtol=0.)
                            cost += 2*len(g.x)*h.NODE+(price2-price).sum()
                        output[j, s, z, :4] = G, V, I, cost
        if (j+1) % 32 == 0:
            print("fresh intervention", j+1, flush=True)
    if not pilot:
        np.save(HERE/"lotteries.npy", output)


def score():
    from score import bounds
    a = np.load(HERE/"lotteries.npy")
    m = a[..., :4].mean((0, 1))
    err = (a[..., 4:]**2).mean(-1)
    ci, z = bounds(np.stack([err, a[..., 1]], -1).mean(1), lambda v: v[..., 0]/v[..., 1], 5489013)
    jittercost = (a[..., 1].mean(0)*a[..., 3].mean(0)).sum(0)
    print("jitter component at expected work vs stock", (jittercost/jittercost[0]).round(6))
    print("128 paired m4 early grids x 5 models x 32 lotteries, empirical/predicted joint 95%, critical", z)
    print("method V/stock I/stock cost/stock empirical/predicted [95%] mean error")
    for i, key in enumerate(NAMES):
        print(key, (m[i, 1:]/m[0, 1:]).round(6), ci[i].round(6), a[:, :, i, 4:].mean())


if __name__ == "__main__":
    if sys.argv[1] == "lotteries-score":
        score()
    else:
        draw(sys.argv[1] == "lotteries-pilot")
