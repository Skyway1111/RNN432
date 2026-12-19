"""Eliminate the last-arriving member of the three highest ranks in the 16×10 RNN."""
from ctypes import c_double, c_long
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import betaincinv, ndtri, roots_jacobi

from az.native import F64, I32, INT, kernel

LAYOUT = 2098213
LEVEL = 900_000
SETUP, PER_LINE = 24_000, 360
MODES = ("exact", "three", "frozen", "chord", "short", "terminal")


def integrate(w, x, idx, *, mode="exact", sparse=True, high=4., limit=2**45):
    """Rank interval win masses, charged/dense ops, gate roots, and intervals for each line."""
    fn = kernel(__file__, "integrate", (INT, INT, INT, c_double, F64, F64, F64, F64, I32, F64, c_long),
                "-march=native", "-fno-math-errno")
    a, r, o = [np.ascontiguousarray(v.T, np.float64) for v in w]
    if (a.shape, r.shape, o.shape) != ((16,), (16, 16), (16, 10)):
        raise ValueError("expected M16,10 input, recurrent and readout weights")
    if (x.shape != (len(x), 10) or idx.shape != (len(x), 3)
            or not np.issubdtype(idx.dtype, np.integer) or np.any((idx < 0) | (idx >= 10))):
        raise ValueError("invalid line array or slot indices")
    out = np.zeros((len(x), 7))
    fn(len(x), MODES.index(mode), sparse, high, a, r, o, np.ascontiguousarray(x, np.float64),
       np.ascontiguousarray(idx, np.int32), out, int(limit))
    return out


def atoms(rng, m, k, power=1., tilt=0., transform=None):
    """Gauss-Jacobi on u=v**power. Allocate integer copies, retaining each marginal's total mass."""
    v, w = roots_jacobi(k, 0, power-1)
    u = ((1+v)*.5)**power
    w /= w.sum()
    freq = w*u**(-tilt)
    freq *= m/freq.sum()
    r = freq.astype(int)
    r[np.argsort(r-freq)[:m-r.sum()]] += 1
    perm = rng.permutation(np.repeat(np.arange(k), r))
    if transform:
        u = transform(u)
    return u[perm], w[perm]*m/r[perm]


def locations(n):
    """All 100 later triples plus half the 20 earlier ones per level."""
    triples = np.array(list(combinations(range(10), 3)))
    # Each pair occurs twice in this half of the 20 early triples, twice in its complement.
    half = np.array([sum((i+1) % 5 in t for i in t) == 1 if t[2] < 5 else t[1]-t[0] in (1, 4)
                     for t in triples])
    blocks = [triples[(triples[:, 2] > 5) | (half == j)] for j in range(2)]
    return np.concatenate([blocks[h % 2] for h in range(n)])


def oriented(n):
    """Orient the earlier two slots by a cyclic tournament, alternating on repeat visits."""
    a, b, k = locations(n).T
    turn = np.arange(len(k))//110
    sign = ((b-a)*2 < k) | (((b-a)*2 == k) & (a % 2 == 0))
    sign ^= (turn//np.where(k > 5, 1, 2)) % 2 == 1
    return np.stack([np.where(sign, a, b), np.where(sign, b, a), k], 1).astype(np.int32)


def calibrate(idx, w, size, n):
    """Balance each answer exactly and shrink ordered-pair masses toward 1/90."""
    pair = 10*idx[:, [0, 0, 2]] + idx[:, [1, 2, 0]]
    q = pair % 10
    mass = np.bincount(pair.ravel(), weights=(w[:, None]*size).ravel(), minlength=100)
    v = w[:, None]/(mass[pair] + 2/(90*n))
    total = np.bincount(q.ravel(), weights=(v*size).ravel(), minlength=10)
    return v/(10*total[q])


@lru_cache(maxsize=48)
def rule(n, seed=LAYOUT):
    """Contexts, rank locations, raw mass, arrival probabilities and calibrated weights."""
    # The only permutations are assignments of finite quadrature atoms and discrete rank slots.
    rng = np.random.default_rng(seed)
    idx = oriented(n)
    k = idx[:, 2]
    m = len(k)
    h = np.arange(m)

    f, wf = atoms(rng, m, 6, 1.5, transform=lambda u: betaincinv(7, 4, u))
    d, wd = atoms(rng, m, 7, 1.3, .30, transform=lambda u: 1-np.sqrt(1-u))
    z, wz = atoms(rng, m, 6, 1.3)
    y, wy = atoms(rng, m, 6, transform=lambda u: u**(1/6))
    w = wd*np.where(k > 5, 1., 2.)*(wf*wz*wy)
    w /= w.sum()
    v = z*(1-d)
    size = np.stack([v, d, (1-d)*(1-z)], 1)

    # A degree-two rule on the ordered spacings of five uniforms below the fifth rank.
    alpha = 1/np.sqrt(7)
    ll = np.arange(1, 6)
    corner = rng.permutation(h % 6)
    lower = (1-alpha)*ll/6 + alpha*(ll > corner[:, None])
    free = np.ones((m, 10), bool)
    free[h[:, None], idx] = False
    free = np.nonzero(free)[1].reshape(m, 7)
    # All 42 affine permutations of seven slots are pairwise uniform.
    slot = rng.permutation(h % 42)
    order = (slot[:, None] % 7 + (1+slot[:, None]//7)*np.arange(7)) % 7
    free = np.take_along_axis(free, order, 1)
    x = np.empty((m, 10))
    x[h[:, None], idx] = np.column_stack([f+(1-f)*(v+d), f+(1-f)*v, f])
    x[h, free[:, 0]] = f
    x[h, free[:, 1]] = f*y
    x[h[:, None], free[:, 2:]] = (f*y)[:, None]*lower
    return ndtri(x), np.ascontiguousarray(idx, np.int32), w, size, calibrate(idx, w, size, n)


def solve(w, budget, *, mode="exact", seed=LAYOUT, high=4., sparse=True):
    """Estimate, ops, and audit counters. A hard stop charges the whole cap."""
    n = max(1, int(budget//LEVEL))
    setup = SETUP + PER_LINE*110*n
    if budget < setup:
        return .1, 0, (0, 0, 0, 0, 0, .1)
    x, idx, weight, size, factor = rule(n, seed)
    a = integrate(w, x, idx, mode=mode, sparse=sparse, high=high, limit=budget-setup)
    done = np.count_nonzero(a[:, 3] > 0)
    if done == len(x):
        value = float((factor*a[:, :3]).sum())
        cost = setup + int(a[:, 3].sum())
    else:
        # For off-distribution weights the exact sweep can exhaust its cap mid-line.
        part = factor[:done]
        value = float((part*a[:done, :3]).sum()/(part*size[:done]).sum()) if done else .1
        cost = int(budget)
    plain = float(weight[:done] @ a[:done, :3].sum(1)/weight[:done].sum()) if done else .1
    dense, roots, segments = map(int, a[:done, 4:].sum(0))
    return value, cost, (done, len(x), setup+dense, roots, segments, plain)


def estimate(w, budget):
    """Return (predicted accuracy, charged multiply-adds) given only weights and an arithmetic cap."""
    return solve(w, budget)[:2]
