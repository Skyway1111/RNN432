"""Exact conditional jitter on weighted winner cells."""
from ctypes import c_double
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import ndtr, ndtri

from az import field, zoo
from az.estimators import hybrid as h
from az.native import F64, I32, INT, kernel


@cache
def solver():
    path = Path(__file__).with_name("affine.cpp")
    return kernel(path, "winners",
                  (INT, INT, F64, F64, I32, F64, c_double, INT, INT, I32, F64),
                  "-march=native", "-ffp-contract=off", "-fno-math-errno", result=INT)


def winners(w, g, controls=True):
    n = g.x.shape[1]
    d = 4 if len(w) == 4*(5+n) else 16
    assert n in (3, 4, 10) and len(w) == d*(1+d+n)
    offset = np.zeros(6, np.int32)
    capacity = (14 if controls else 3)*len(g.x)
    while True:
        out = np.empty((capacity, 4))
        if solver()(100*d+n, len(g.x), w, g.x, g.idx, g.widths, h.HIGH, controls, capacity, offset, out):
            return [out[l:r] for l, r in zip(offset, offset[1:])]
        capacity *= 2


def models(age, small=False):
    size = (4, 3) if small else (16, 10)
    return np.stack([field.pack(zoo.checkpoint(s, age, size)) for s in range(5)])


def small_grid(seed, m=64):
    # All three inputs are leaders. The third is unrestricted up to numerical tails.
    u, v = h.stratified(np.random.default_rng(seed), 2, m, 2).reshape(2, -1)
    gap = 1-np.sqrt(1-u**h.POWER)
    b = (1-gap)*v
    ids = np.repeat(np.array([[0, 1, 2], [1, 0, 2]], np.int32), m, axis=0)
    y = np.empty((2*m, 3))
    cuts = np.column_stack((b+gap, b, np.zeros_like(b)))
    y[np.arange(2*m)[:, None], ids] = ndtri(ndtr(-9.)+(h.TOP-ndtr(-9.))*cuts)
    return h.Grid(y, ids, np.column_stack((b, gap, 1-b-gap)), np.ones(2*m)/m,
                  h.POWER*u**(h.POWER-1))


def masses(runs, n):
    key = 3*runs[:, 0].astype(int)+runs[:, 1].astype(int)
    return np.bincount(key, runs[:, 3]-runs[:, 2], minlength=n*3).reshape(n, 3)


def sums(index, values, n):
    return np.bincount(index, values, minlength=n).astype(float, copy=False)


class Hits(NamedTuple):
    cell: np.ndarray
    left: np.ndarray
    right: np.ndarray
    p: np.ndarray

    def residual(self, other):
        """Variance of the paired difference. Constants may be omitted on either side."""
        if not len(self.cell) or not len(other.cell):
            return self.p*(1-self.p) + other.p*(1-other.p)
        total = np.cumsum(self.right-self.left)
        end = 2*self.cell+self.right

        def integral(t):
            pos = np.searchsorted(end, 2*other.cell+t)
            j = np.minimum(pos, len(end)-1)
            part = np.where(other.cell == self.cell[j], np.clip(t-self.left[j], 0, self.right[j]-self.left[j]), 0.)
            return np.where(pos == 0, 0., total[pos-1])+np.where(pos == len(end), 0., part)

        overlap = sums(other.cell, integral(other.right)-integral(other.left), len(self.p))
        return self.p+other.p-2*overlap-(self.p-other.p)**2


class Cells(NamedTuple):
    row: np.ndarray
    band: np.ndarray
    group: np.ndarray
    a: np.ndarray
    b: np.ndarray
    weight: np.ndarray

    def intersect(self, runs):
        """Only partial cells affect centered moments. Runs are sorted and disjoint."""
        end = self.row+self.b
        l = np.searchsorted(end, runs[:, 0]+runs[:, 2], side="right")
        r = np.searchsorted(end, runs[:, 0]+runs[:, 3], side="left")
        # Every intervening cell is constant. The two boundary cells suffice.
        i = np.column_stack((l, r)).ravel()
        j = np.repeat(np.arange(len(r)), 2)
        ok = (i < len(end)) & (l[j] <= r[j]) & ((np.arange(len(i)) % 2 == 0) | (l[j] != r[j]))
        i, j = i[ok], j[ok]
        scale = self.b[i]-self.a[i]
        a = np.maximum((runs[j, 2]-self.a[i])/scale, 0.)
        b = np.minimum((runs[j, 3]-self.a[i])/scale, 1.)
        keep = (a < b) & ((a > 0) | (b < 1))
        i, a, b = i[keep], a[keep], b[keep]
        p = np.clip(sums(i, b-a, len(end)), 0., 1.)
        return Hits(i, a, b, p)


def cells(g, count, bend=.65, aligned=True, sizes=None, cuts=None):
    n = len(g.x)
    count = np.broadcast_to(count, (n,))
    if aligned:
        if sizes is None:
            sizes = h.divide(g.widths, count)
        row, band = np.divmod(np.repeat(np.arange(3*n), sizes.ravel()), 3)
        m = sizes[row, band]
        j = np.arange(len(row))-np.repeat(sizes.cumsum()-sizes.ravel(), sizes.ravel())
        group = 4*band+2*((j == 0) & (band != 0))+((j == m-1) & (band != 2))
        start = np.column_stack((np.zeros(n), g.widths[:, 0], 1-g.widths[:, 2], np.ones(n)))

        def cut(s):
            t = s/m
            y = t+bend*t*(1-t)*np.where(band == 0, 1, np.where(band == 1, 2*t-1, -1))
            if cuts is not None:
                y = cuts[row, band, m-1, s]
            return np.where(s == m, start[row, band+1], start[row, band]+g.widths[row, band]*y)

        a, b = cut(j), cut(j+1)
    else:
        row = np.repeat(np.arange(n), count)
        j = np.arange(len(row))-np.repeat(count.cumsum()-count, count)
        a, b = j/count[row], (j+1)/count[row]
        band = group = np.zeros(len(row), int)
    weight = (b-a)*g.tilt[row]*g.weight[row]/g.weight.sum()
    return Cells(row, band, group, a, b, weight)


def latin(f, w, group):
    """Per-cell covariance with the complete estimate, and loss inside projected bins.

    A run [a,b] contributes two difference events to an L-bin piecewise constant sum,
    plus corrections for fractional endpoints. The number of bins across groups is n.
    """
    i, a, b, p = f
    n = len(group)
    diag = w*w*p*(1-p)
    if not len(i):
        return diag, diag.copy()
    size = np.bincount(group)
    L = size[group]
    offset = (size.cumsum()-size)[group]
    length = L[i]
    x, y = a*length, b*length
    j, k = x.astype(int), y.astype(int)
    rx, ry = x-j, y-k
    # Stack groups contiguously. At each boundary the preceding group returns to zero.
    slots = np.concatenate((offset[i]+j, offset[i]+k))
    frac = np.concatenate((rx, ry))
    sign = np.concatenate((w[i], -w[i]))
    diff = sums(slots, sign*(1-frac), n+2)+sums(slots+1, sign*frac, n+2)
    z = diff[:n].cumsum()
    prefix = np.r_[0., z.cumsum()]
    z = np.r_[z, 0.]

    def integral(bin_id, part):
        pos = offset[i]+bin_id
        return prefix[pos]+z[pos]*part

    moment = sums(i, (integral(k, ry)-integral(j, rx))/length, n)
    mean = sums(group, w*p, len(size))[group]
    raw = w*(moment-p*mean)
    # At most two fractional bins per segment. Merge overlapping pieces before squaring.
    left = np.where(j == k, ry-rx, 1-rx)
    right = np.where(j == k, 0., ry)
    key = np.column_stack((i*(n+1)+j, i*(n+1)+k)).ravel()
    v = np.column_stack((left, right)).ravel()
    first = np.r_[0, 1+np.flatnonzero(np.diff(key))]
    prob = np.add.reduceat(v, first)
    loss = w*w*sums(key[first]//(n+1), prob*(1-prob), n)/L
    own = diag-loss
    return diag-np.where(L > 1, (raw-own)/np.maximum(1, L-1), 0.), loss


def nested(f):
    i = np.flatnonzero(f.p)
    return Hits(i, np.zeros_like(f.p[i]), f.p[i], f.p)


def limits(f, w, group):
    """Bounds from nonconstant occupancy and Cauchy, also valid before bin projection."""
    d = w*w*f.p*(1-f.p)
    size = np.bincount(group)
    L = size[group]
    s = np.bincount(group, d > 0, minlength=len(size))[group]
    density = (s-1)/np.maximum(1, L-1)
    t = np.sqrt(d)
    aligned = t*(sums(group, t, len(size))[group]-t)/np.maximum(1, L-1)
    return d*(1-density), d-aligned
