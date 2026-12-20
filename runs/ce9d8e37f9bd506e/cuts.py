"""Counterfactual edge placement for four or five early points."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az.estimators import hybrid as h
from geometry import cells, latin, models, winners
from study import FINAL, HERE, large

RULES = ("stock", "counts", "cuts", "joint", "narrow", "broad", "physical", "middle")
BRANCH = 0


def design(g, count, scale, physical=False):
    """Minimize expected isolated crossing loss for exponential distance to each incident tie."""
    s = scale
    if physical:
        x = g.x[np.arange(len(g.x))[:, None], g.idx]
        beta = np.exp(-.5*x[:, :2]**2)/np.sqrt(2*np.pi)/(h.TOP-ndtr(x[:, 2:]))
        s = np.maximum(.005, scale*np.column_stack((beta[:, 1], np.sqrt(beta.prod(1)), beta[:, 0])))
    q = g.widths/s
    mid = np.arange(3) == 1

    def edge(z):
        return np.log(z/(-np.expm1(-z)))

    u = np.where(mid, q/2, edge(q))
    l, r = q/3, 2*q/3
    for _ in range(20):
        # Coordinate minimizers. Middle has symmetric sources and a symmetric candidate.
        d = q-l
        B = (-np.expm1(-d)/d)*(-np.expm1(-l))
        m = -np.log((B+np.sqrt(B*B+4*np.exp(-q)))*.5)
        l = np.where(mid, (m+l)/2, edge(r))
        r = np.where(mid, q-l, l+edge(q-l))
    cuts = np.ones((*q.shape, 3, 4))
    cuts[..., 0] = 0.
    cuts[..., 1, 1] = u/q
    cuts[..., 2, 1] = l/q
    cuts[..., 2, 2] = r/q
    lengths = np.diff(cuts, axis=-1)*q[..., None, None]
    start = cuts[..., :-1]*q[..., None, None]
    base = lengths-2+(lengths+2)*np.exp(-lengths)
    price = (np.exp(-start)*base).sum(-1)*np.asarray(s)[..., None]**2
    price[:, 1] *= 2
    for k in (1, 2):
        cuts[:, 0, k, 1:k+1] = 1-cuts[:, 0, k, k:0:-1]
    allocations = np.array([(i, j, k) for i in range(3) for j in range(3) for k in range(3)
                            if i+j+k in (1, 2)])
    risk = price[:, 0, allocations[:, 0]]+price[:, 1, allocations[:, 1]]+price[:, 2, allocations[:, 2]]
    risk[count[:, None] != (allocations.sum(1)+3)] = np.inf
    sizes = 1+allocations[risk.argmin(1)]
    return sizes, cuts


def bank(g):
    n = h.POINTS[g.idx[:, 2]-2]
    yield cells(g, n)
    sizes, cuts = design(g, n, .05)
    yield cells(g, n, sizes=sizes)
    yield cells(g, n, cuts=cuts)
    yield cells(g, n, sizes=sizes, cuts=cuts)
    for scale, physical in ((.025, False), (.10, False), (.05, True)):
        sizes, cuts = design(g, n, scale, physical)
        yield cells(g, n, sizes=sizes, cuts=cuts)
    yield cells(g, n, sizes=h.divide(g.widths*[1., 1.4, 1.], n))


def jitter(g, c, rng):
    group = c.group
    L = np.bincount(group)
    # Draw a fresh uniform permutation in each edge class, with independent bin jitters.
    order = rng.permutation(len(group))
    order = order[np.argsort(group[order], kind="stable")]
    perm = np.empty_like(order)
    perm[order] = np.arange(len(order))
    phase = (perm-(L.cumsum()-L)[group]+rng.random(len(group)))/L[group]
    r = c.row
    y = c.a+phase*(c.b-c.a)
    f = ndtr(g.x[r, g.idx[r, 2]])
    x = ndtri(f+(h.TOP-f)*y)
    target = g.idx[r, (c.band+1) % 3]
    return (np.column_stack((np.bincount(r), g.idx[:, 2])).astype(np.int32),
            np.column_stack((x, target, c.b-c.a)))


def acquire(pilot):
    weights = models(FINAL)
    n = 3 if pilot else 512
    data = np.empty((n, 5, len(RULES), 4))
    for i in range(n):
        g = large([5488199 if pilot else 5487900, i], BRANCH)
        full = [winners(w, g, False)[0] for w in weights]
        for j, c in enumerate(bank(g)):
            assert np.all(c.b > c.a)
            assert np.all(c.a[1:][np.diff(c.row) == 0] == c.b[:-1][np.diff(c.row) == 0])
            spec, trials = jitter(g, c, np.random.default_rng([5487901, i, j]))
            for s, w in enumerate(weights):
                f = c.intersect(full[s])
                I = np.sum(c.weight**2*f.p*(1-f.p))
                V = latin(f, c.weight, c.group)[0].sum()
                charge = h.SETUP+h.LINE*len(g.x)+h.NODE*len(trials)+h.points(w, g.x, spec, trials)[:, 1].sum()
                data[i, s, j] = I, V, charge, len(g.x)
        if (i+1) % 128 == 0:
            print("cuts", i+1, flush=True)
    if not pilot:
        np.save(HERE/"cuts.npy", data)


def score():
    from score import bounds
    x = np.load(HERE/"cuts.npy")
    with np.load(HERE/"frontier.npz") as z:
        frontier = z["v0"]
    g = frontier[..., 0].sum(-1).var(0, ddof=1)
    gc = frontier[..., 1].sum(-1).mean(0)
    print("Exploratory conditional priors. Shared primary counts; development m4 early. Work sensitivity only.")
    print("name I/stock V/stock Pwork/stock A+0 A+128 additional break-even overhead per row vs stock")
    for name, a in zip(RULES, x.mean(0).transpose(1, 2, 0)):
        i, v, pc, n = a
        stock = x[:, :, 0].mean(0).T
        work = lambda cost: ((pc+cost*n)*(g+v)).sum()/(gc*g).sum()
        overhead = ((stock[2]*(g+stock[1])).sum()-(pc*(g+v)).sum())/(n*(g+v)).sum()
        print(name, *(round(b, 6) for b in (i.sum()/stock[0].sum(), v.sum()/stock[1].sum(),
                                            pc.sum()/stock[2].sum(), work(0), work(128), overhead)))
    def contrasts(y):
        return (y[..., 1:, :2]/y[..., :1, :2]).reshape(*y.shape[:-2], -1)
    ci, z = bounds(x.mean(1), contrasts, 5489012)
    print("Per alternative, I and V vs stock, joint 95%", z)
    print(ci.reshape(len(RULES)-1, 2, 3).round(6))


if __name__ == "__main__":
    if sys.argv[1] == "cuts-score":
        score()
    else:
        acquire(sys.argv[1] == "cuts-pilot")
