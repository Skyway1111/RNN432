"""Rank-preserving contractions, physical competitor removals and margin swaps."""
import sys
from functools import cache
from math import comb
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre

from az.native import F64, INT, I32, kernel
from common import FLAGS, ROOT, archive, copies, persist

METRICS = """raw center delta fix loss wrongwrong post5 postE v5 v6 v4 time score best vetoE
    shap5 abs5 shap4 shap6 shapE absE tied tiedChoice order orderV iso5 isoV5 iso6 isoV6
    grossV5 grossPost5 grossVE unique5raw unique5center unchangedVflip createdVflip
    beats5raw beats5center isoFlip5 isoFlip6 shapTime shapScore shapBest
    post5fix post5loss postEfix postEloss canceled5 v13""".split()
FIELDS = ["n", *METRICS]
COUNT = len(METRICS)
BLOCK = 16384
I64 = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")


def forward(w, x):
    """Return logits; rows may be any positive multiple of 32."""
    m, n = len(w), len(x)
    assert x.shape == (n, 10) and not n % 32 and w.shape == (m, 432)
    z = np.empty((m, n, 10))
    fn = kernel(__file__, "forward", (INT, INT, F64, F64, F64), *FLAGS)
    fn(m, n, w, np.ascontiguousarray(x.T), z)
    assert np.isfinite(z).all()
    return z


def outcomes(rank, k, z):
    fn = kernel(__file__, "outcomes", (INT, INT, I32, I32, *(6*[F64]), I32), *FLAGS, result=INT)
    out = np.empty((len(k), COUNT), np.int32)
    assert fn(COUNT, len(k), rank, k, *z, out) == 0
    return out


def aggregate(code, n, events):
    fn = kernel(__file__, "totals", (INT, INT, INT, I32, I32, I64), *FLAGS)
    out = np.zeros((n, len(FIELDS)), np.int64)
    fn(len(events), COUNT, code.shape[1], code, events, out)
    return out


@cache
def order_rule(n=32):
    x, w = roots_legendre(n)
    s = (x+1)/2
    t, w = 1-s**4, 4*w*s**3
    order = {}
    for k in range(2, 7):
        order[k] = np.stack([w/2*k*comb(k-1,r)*t**(k-r-1)*(1-t)**r for r in range(k)], 1)
    return t, order


def order_means(f, k, n=32):
    """Integrate each conditional rank in the top bin against its beta density."""
    t, weights = order_rule(n)
    return ndtri(f[:, None] * ((5 + t)/6)) @ weights[k]


def density(x):
    return np.exp(-.5*x*x) / np.sqrt(2*np.pi)


def geometry(x):
    rank = np.ascontiguousarray(np.argsort(-x, axis=1), np.int32)
    rows = np.arange(len(x))
    v = x[rows[:, None], rank]
    f = ndtr(v[:, 3])
    lower = ndtri(5*f/6)
    k = (v[:, 4:] > lower[:, None]).sum(1).astype(np.int32)
    mu = (density(lower)-density(v[:, 3])) * (6/f)
    return rank, v, f, lower, k, mu


def variants(x, geom):
    rank, v, f, lower, k, mu = geom
    rows = np.arange(len(x))
    width = v[:, 3]-lower
    i, j = np.where(np.arange(6) < k[:, None])
    dest = i, rank[i, j+4]
    center, tie = x.copy(), x.copy()
    tie[dest] = mu[i]
    center[dest] = mu[i] + 1e-8 * width[i] * ((k[i]-1)*.5-j)
    ordered = center.copy()
    for c in range(2, 7):
        h = np.flatnonzero(k == c)
        if len(h):
            ordered[h[:, None], rank[h, 4:4+c]] = order_means(f[h], c)
    # Only one rank moves, conditional on the nine other original values.
    lone = []
    for p in (4, 5):
        y = x.copy()
        a = np.flatnonzero(k >= p-3)
        hi = v[a, p-1]
        lo = np.maximum(v[a, p+1], lower[a])
        y[a, rank[a,p]] = (density(lo)-density(hi))/(ndtr(hi)-ndtr(lo))
        lone.append(y)
    for y in (center, ordered, *lone):
        assert np.all(np.diff(y[rows[:, None], rank], axis=1) < 0)
    return (x, center, tie, ordered, *lone)


def strata(geom):
    rank, v, f, lower, k, mu = geom
    q5 = np.maximum(0, 6*ndtr(v[:, 4])/f - 5)
    # All cells are formed without either outcome. K=0 cells remain in denominators.
    fields = {}
    def add(prefix, codes, n):
        fields[prefix] = (codes, n)
    add("all", np.zeros_like(k), 1)
    add("k", k, 7)
    add("slot", rank[:, 4], 10)
    add("sign", (v[:, 4] > 0).astype(int), 2)
    add("lag", (rank[:, 4] > rank[:, 1]).astype(int), 2)
    add("f", np.searchsorted([.45,.60,.75,.90],f), 5)
    add("width", np.searchsorted([.2,.3,.4,.6],v[:, 3]-lower), 5)
    add("gap25", np.searchsorted([.25,.5,.75,1,1.5],v[:, 1]-v[:, 4]), 6)
    add("gap45", np.searchsorted([.03,.09,.16,.25],v[:, 3]-v[:, 4]), 5)
    add("q5", np.minimum(4,(q5*5).astype(int)), 5)
    add("group", np.minimum(2,k)*2 + (rank[:, 4] >= 5), 6)
    add("leader", (rank[:, :4] < rank[:, [4]]).sum(1), 5)
    names, codes = [], []
    for name, (ind, n) in fields.items():
        codes.append(ind + len(names))
        names.extend(name+str(j) for j in range(n))
    return names, np.ascontiguousarray(np.stack(codes,1), np.int32)


def batch(w, seed, audit=False):
    x = np.random.default_rng(seed).standard_normal((BLOCK, 10))
    geom = geometry(x)
    rank, v, f, low, k, mu = geom
    names, code = strata(geom)
    inputs = variants(x, geom)
    logits = [forward(w, a) for a in inputs]
    values = []
    for j, *z in zip(range(len(w)), *logits):
        ev = outcomes(rank, k, z)
        if audit:
            import audit as other
            other.recount(w[j], x, inputs, z, ev)
        values.append(aggregate(code, len(names), ev))
    return np.stack(values), names


def learners(kind):
    if kind == "open":
        return archive()
    chunks = []
    for i in range(0, 192, 32):
        with np.load(ROOT / f"fresh{i}.npz") as d:
            np.testing.assert_array_equal(d["seeds"], 5430000+i+np.arange(32))
            chunks.append(d["state"][:, 0])
    w = np.concatenate(chunks).astype(float)
    assert w.shape == (192,432) and np.isfinite(w).all()
    return w


def acquire(kind, lo, hi, blocks=8, repeat=False):
    models = learners(kind)
    t = process_time()
    key = 5431100 if kind == "open" else 5431300
    noise = 5431000 if kind == "open" else 5431200
    if repeat:
        key = 5434000 if kind == "open" else 5434100
    result = []
    for i in range(lo, hi):
        w = copies(models[i], i, noise)
        halves = []
        for b in range(blocks):
            counts, names = batch(w, [key, i, b])
            if b % (blocks//2) == 0:
                halves.append(counts)
            else:
                halves[-1] += counts
        result.append(halves)
        if (i+1)%8 == 0:
            print(kind, i+1, "assay CPU s", round(process_time()-t, 2))
    persist(("repeat" if repeat else "") + f"{kind}{lo}", names=np.array(names), fields=np.array(FIELDS),
            starts=np.arange(lo,hi), counts=np.array(result), blocks=blocks)


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "pilot":
        from audit import pilot
        pilot()
    else:
        acquire(kind, *map(int, sys.argv[2:]))
