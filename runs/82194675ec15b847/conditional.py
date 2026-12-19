"""Stratified single-arrival test of jointly correct switches and simple marginal controls."""
from fractions import Fraction
from math import comb
import sys

import numpy as np
from scipy.special import ndtr, ndtri

import audit

COLS = "mass H L C H2 L2 C4 reverse"
N = 16384


def expected_rank():
    """Expected V_k for picking each global rank, by exact order statistics."""
    def moment(rank, power):
        return Fraction(comb(10-rank+power, power), comb(10+power, power))

    out = []
    for k in audit.RANGE:
        u = 10-k
        row = [Fraction(0)]*10
        for j in range(2, 13-k):
            p = Fraction(comb(10-j, k-2), comb(10, k))
            runner = Fraction(u+2-j, u)*moment(j, u-1)-moment(j, u)
            for i in range(1, j):
                above = Fraction(i-1, u)
                old = u*(moment(i, u-1)-moment(i, u))
                new = above*moment(i, u-1)
                if u > 1:
                    new += (1-above)*(u-1)*(moment(i, u-2)-moment(i, u-1))
                amount = p*(new-old-runner)/2
                row[i-1] += amount
                row[j-1] -= amount
        assert sum(row) == 0
        out.append(row)
    return np.array(out, float)


def fixed_order():
    """Two policies with a single old candidate. Verify exact moments by branch quadrature."""
    k = 9
    z = Fraction(k, k+1)
    z2 = Fraction(k, k+2)
    v = 1-2*(1-Fraction(1, 2**(k-1)))/k
    v2 = 1-Fraction(4*(k-1), k*(k+1))
    hit = 1-z*(1-v)/2
    both = (z-z2)*v/2
    selective = (z+(z-z2)*v-z2*v2)/4
    nodes, weights = np.polynomial.legendre.leggauss(12)

    def quadrature(low, high):
        return zip(low+(high-low)*(nodes+1)/2, weights*(high-low)/2)

    sums = np.zeros(6)
    for left, right in [(0., .5), (.5, 1.)]:
        for h, wh in quadrature(left, right):
            split = min(h, 1-h)
            for lo, hi in [(0., split), (split, 1-h)]:
                for l, wl in quadrature(lo, hi):
                    p = np.array([h, 1-h-l, l])
                    y = np.array([1, 0, -1])
                    d = y-(h-l)
                    pref = 1 if h >= l else -1
                    q = pref*abs(y)
                    a = pref*(y == pref)
                    sums += wh*wl*k*(k-1)*l**(k-2)*np.array(
                        [1, p @ (q == y), p @ (a == y), p @ (q*d)/2, p @ (a*d)/2, p @ abs(d)/4])
    exact = np.array([1, hit, hit, both, selective, selective], float)
    np.testing.assert_allclose(sums, exact, rtol=0, atol=5e-14)
    return hit, both, selective, np.max(abs(sums-exact))


def perfect():
    return np.array([k*(k-1)*(k+9)/(9*(18-k)*(19-k)*(20-k)) for k in audit.RANGE])


def draw(ws, idx, n=N):
    seed = (5128100+idx) if idx < 1000 else (5128500+idx-1000)
    by_cut, ties = [], 0
    for k in audit.RANGE:
        u = 10-k
        rng = np.random.default_rng([seed, k])
        x = rng.normal(size=(n, 10))
        rows = np.arange(n)
        b, a = x[:, :k].argsort(1)[:, -2:].T
        m = ndtr(x[rows, a])
        s = ndtr(x[rows, b])
        x[:, k+1:] = ndtri(rng.random((n, u-1))*s[:, None])
        hi, lo = x.copy(), x.copy()
        hi[:, k] = -ndtri((1-m)*rng.random(n))
        lo[:, k] = ndtri(s*rng.random(n))
        panels = np.stack([hi, lo, audit.swap(hi, a, b), audit.swap(lo, a, b)])
        answers = np.argpartition(-panels, 1, axis=2)[:, :, 1]
        np.testing.assert_array_equal(answers, np.stack([a, b, b, a]))
        c, tied = audit.predict(ws, panels)
        ties += tied.sum()
        h, l, h_swap, l_swap = np.moveaxis(c == answers, 1, 0)
        pair_h, pair_l = h & h_swap, l & l_swap
        masks = np.stack([np.ones_like(h), h, l, h & l, pair_h, pair_l,
                          pair_h & pair_l & ~tied.any(1), (c[:, 0] == b) & (c[:, 1] == a)], 1)
        jump = m**(u-1) - (u-1)*(1-m)*m**(u-2) + s**(u-1)
        w = (1-m)*s**u*jump
        buckets = np.stack([np.maximum(w, 0), np.maximum(-w, 0)])
        by_cut.append((masks @ buckets.T).transpose(0, 2, 1)/n)
    return dict(strata=np.stack(by_cut, 1), ties=ties)


def controls(t):
    """Strata contain unsigned mass and weighted event means, last axis COLS."""
    m, h, l, c, h2, l2, c4, rev = np.moveaxis(t, -1, 0)
    def signed(x):
        return x[..., 0]-x[..., 1]

    def normalize(x):
        return np.divide(x, m, out=np.zeros_like(m), where=m > 0)

    def bounds(left, right, joint, key):
        lo, hi = np.maximum(left+right-m, 0.), np.minimum(left, right)
        assert (lo <= joint+1e-12).all() and (joint <= hi+1e-12).all()
        return {key: signed(joint), key+"_product": signed(left*normalize(right)),
                key+"_min": lo[..., 0]-hi[..., 1], key+"_max": hi[..., 0]-lo[..., 1]}

    result = dict(mass=signed(m), neg=m[..., 1], H=signed(h), L=signed(l), reverse=signed(rev))
    result.update(bounds(h, l, c, "C"))
    result.update(bounds(h2, l2, c4, "C4"))
    result["high_part"] = signed(h*np.broadcast_to(normalize(l).mean(axis=1, keepdims=True), l.shape))
    result["low_part"] = signed(l*np.broadcast_to(normalize(h).mean(axis=1, keepdims=True), h.shape))
    return result


if __name__ == "__main__":
    audit.execute(sys.argv[1], draw, "strata")
