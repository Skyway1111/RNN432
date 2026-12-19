"""Minimum widths for two sign comparisons in a three-input ReLU RNN.

Finding: research/findings/sign_memory.md
"""
from itertools import product

import numpy as np
from numpy.polynomial.legendre import leggauss

from az.model import W
from experiments.choice_order import certify

SIGNS = np.array(list(product((-1, 1), repeat=3)))
WRITE = np.array([-1., 2., 0., .5])


def networks():
    c = np.array([-4., 2., -1.])
    three = W(np.array([1., 1., -1.]), np.array([[3, -2, 2], [4, -2, 3], [1, 0, -1]])/2,
              np.stack([0*c, c, -c]))
    c = np.array([2., -3., 3., -2.])
    four = W(np.array([1., 1., -1., -1.]), np.outer([1., .25, .25, 1.], WRITE),
             np.stack([c, 0*c, -c]))
    return three, four


def bounds(v):
    """Intervals for low and high last magnitudes, with the largest prefix magnitude set to one."""
    same = np.stack([1-v/2, .5+v/4])
    opposite = np.stack([.5+v/2, 1-v/4])
    low = .75*same.max(0), np.minimum(v, np.minimum(1.25*same.min(0), .75*opposite.min(0)))
    high = np.maximum(v, np.maximum(.75*opposite.max(0), 1.25*same.max(0))), np.minimum(1, 1.25*opposite.min(0))
    return low, high


def integral(order):
    """Density of the three smaller order statistics divided by the largest, for four half-normals."""
    z, weight = leggauss(order)

    def grid(left, right):
        return left+(right-left)*(z+1)/2, (right-left)*weight/2

    # Split where a limiting bound changes or the two scalars exchange order.
    cuts = [6/11, 3/5, 2/3, 4/5, 10/11, 20/21]
    total = 0.
    for a, b in zip(cuts, cuts[1:]):
        v, w = grid(a, b)
        low, high = bounds(v[:, None])
        l, wl = grid(*low)
        h, wh = grid(*high)
        r2 = 1+v[:, None, None]**2+l[:, :, None]**2+h[:, None, :]**2
        total += np.einsum('i,ij,ik,ijk->', w, wl, wh, r2**-2)
    return total*192/np.pi**2


def all_correct(net, rows):
    """Direct forward pass for each choice of the signs and each final magnitude."""
    l, v, h, u = rows.T
    ok = np.ones(len(l), bool)
    a, r, o = net
    for s, t in product((-1, 1), repeat=2):
        first = np.maximum(v[:, None]*s*a, 0)
        second = np.maximum(u[:, None]*t*a+first@r.T, 0)
        drive = second@r.T
        for x, parity in ((l, 1), (h, -1)):
            for j in (-1, 1):
                logits = np.maximum(drive+x[:, None]*j*a, 0)@o.T
                winner = 0 if s*t*j == parity else 2
                ok &= logits[:, winner] > np.maximum(logits[:, 1], logits[:, 2-winner])
    return ok


def run():
    three, four = networks()
    for net, magnitudes in ((three, [5, 3, 2]), (four, [6, 9, 5]), (four, [6, 9, 8])):
        x = SIGNS*magnitudes
        y, margin = certify(net, x)
        ranks = np.argsort(np.abs(x), axis=1)
        np.testing.assert_array_equal(y, ranks[np.arange(8), (x.prod(1) > 0).astype(int)])
        print('width', len(net.Wi), 'magnitudes', magnitudes, 'winners', y, 'minimum margin', margin)

    assert np.linalg.matrix_rank(four.Wh) == 1
    states = np.zeros((8, 4))
    for col in (6*SIGNS[:, 0], 9*SIGNS[:, 1]):
        states = np.maximum(col[:, None]*four.Wi+states@four.Wh.T, 0)
        print('memory', states@WRITE)
    np.testing.assert_array_equal(states@WRITE, np.where(SIGNS[:, 0] == SIGNS[:, 1], 6., 7.5))

    p = integral(32)
    print('predicted probability at orders 16 and 32', integral(16), p)
    np.testing.assert_allclose(integral(16), p, rtol=1e-12)
    rng = np.random.default_rng(874720)
    n = 2**20
    count = 0
    for _ in range(n//8192):
        rows = np.sort(abs(rng.standard_normal((8192, 4))), axis=1)
        l, v, h, _ = (rows/rows[:, -1:]).T
        (a, b), (c, d) = bounds(v)
        np.testing.assert_array_equal((a < b) & (c < d), (6/11 < v) & (v < 20/21))
        prediction = (a < l) & (l < b) & (c < h) & (h < d)
        actual = all_correct(four, rows)
        np.testing.assert_array_equal(actual, prediction)
        count += int(actual.sum())
    error = (count-n*p)/np.sqrt(n*p*(1-p))
    print('observed', count, 'of', n, 'fraction', count/n, 'standard deviations', error)
    assert abs(error) < 5


if __name__ == '__main__':
    run()
