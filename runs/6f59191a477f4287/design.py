"""Independent layouts. Every role gets equal total weight, including cheaper late forks."""
from functools import cache
import numpy as np
from scipy.special import betaincinv, ndtri

from az.estimators import refine
from experiments import conditional_integral as ci
from rules import FAMS, FREE


# Development 0..31 mean active arithmetic per history, including geometry.
GC = np.array([24901, 20486, 16431, 12809, 9673, 6966, 4806, 3446])
AC = np.array([28227, 23351, 18748, 14491, 10784, 7631, 5137, 3603])
PC = np.array([16728, 14953, 13174, 11385, 9596, 7811, 6048, 4323])
K = np.arange(2, 10)
MULT = K*(K-1)
PREFIX = 720+17+222*(K-1)
BASE_K = ci.ROLES[:, 2]-2


def schedule(n, costs, load=.94):
    price = np.sqrt(costs)
    scale = 2160000*n*load / (price @ MULT)
    return np.maximum(1, np.rint(scale/price)).astype(int)


def stratified(gen, rows, count, dim):
    """Each axis fills all bins within each role and all sub-bins across the group."""
    shape = (dim, rows, count)
    latin = gen.permuted(np.broadcast_to(np.arange(count), shape), axis=2)
    subs = gen.permuted(np.broadcast_to(np.arange(rows)[None, :, None], shape), axis=1)
    return (latin + (np.take_along_axis(subs, latin, axis=2)+gen.random(shape))/rows)/count


@cache
def groups(repeats):
    return [np.flatnonzero(np.asarray(repeats)[BASE_K] == m) for m in np.unique(repeats)]


def lines(repeats, gen, power=1., match=False):
    """Sample identically within every ordered triple. Optionally align families at small gaps."""
    parts, coords, seq, weights, role = [], [], [], [], []
    for where in groups(tuple(repeats)):
        m = repeats[BASE_K[where[0]]]
        if not m:
            continue
        u = stratified(gen, len(where), m, 10)
        if match:
            # Same unordered pair gets identical ranks when its orientation is reversed.
            u[:, 1::2] = u[:, ::2]
        coords.append(u.reshape(10, -1))
        role.append(np.repeat(where, m))
        parts.append(np.repeat(ci.ROLES[where], m, axis=0))
        seq.append(((np.arange(m)+gen.random((len(where), m)))/m).ravel())
        weights.append(np.full(m*len(where), 1/m))
    order = np.argsort(np.concatenate(seq))
    v = np.concatenate(coords, axis=1)[:, order]
    idx = np.ascontiguousarray(np.concatenate(parts)[order])
    coef = np.concatenate(weights)[order]
    d = 1-np.sqrt(1-v[1]**power)
    b = (1-d)*v[2]
    f = refine.fourth(v[0])
    x = refine.fill_ranks(idx, v.T, f, d, b)
    q = np.column_stack([b, d, 1-b-d])
    return x, idx, q, coef, np.concatenate(role)[order], power*v[1]**(power-1)


def family(n, gen, mode, power=1., per=9):
    """Within each ordered slot pair, visit each third slot uniformly and balance all axes."""
    m = int(round(n*per))
    # Randomly assign extra visits, then check all lower slots are distinct.
    a = gen.permuted(np.broadcast_to(np.arange(8), (90, 8)), axis=1)
    count = np.full((90, 8), m//8) + (a < m % 8)
    fam = np.repeat(np.arange(720), count.ravel())
    # Latinize within each family and each pair using random order inside every fine bin.
    u = np.empty((10, len(fam)))
    for h in np.unique(count):
        if h:
            w = np.flatnonzero(count.ravel() == h)
            u[:, np.isin(fam, w)] = stratified(gen, len(w), h, 10).reshape(10, -1)
    if mode != "plain":
        # Preserve family order and balance over the 8 possible extra positions.
        ranks = u.reshape(10, 90, m).argsort(2).argsort(2)
        u = ((ranks + gen.random(ranks.shape))/m).reshape(10, -1)
    # Remove serial order, to avoid starving the last roles at the cap.
    order = gen.permutation(len(fam))
    fam = fam[order]
    u = u[:, order]
    t = betaincinv(8, 3, u[0])
    a, b, c = FAMS[fam].T.copy()
    weight = np.ones(len(fam))
    if mode in ("plain", "pair"):
        top = np.sqrt(u[1])
        second = top*u[2]
    else:
        # Joint density 2 on {s>0, d>0, s+d<1}. z = min(s,d), P(z>u)=(1-2u)^2.
        rem = np.sqrt(1-u[1]**power)
        minimum = .5*(1-rem)
        lower = u[2] < .5
        extra = rem * np.abs(2*u[2]-1)
        second = minimum + np.where(lower, 0, extra)
        top = 2*minimum + extra
        if mode == "near":
            a[lower], c[lower] = c[lower], a[lower].copy()
        weight = power*u[1]**(power-1)
    x = np.empty((len(fam), 10))
    rows = np.arange(len(x))
    x[rows, a] = t + (1-t)*top
    x[rows, b] = t + (1-t)*second
    x[rows, c] = t
    x[rows[:, None], FREE[fam]] = t[:, None]*u[3:].T
    x = ndtri(x)
    spec = np.tile(np.array([1, 9], np.int32), (len(x), 1))
    trial = np.column_stack([x[:, 9], b, np.ones(len(x))])
    return x, spec, trial, weight
