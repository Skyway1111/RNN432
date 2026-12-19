"""What do exact ties hide about the smallest ARC models?
Finding: research/findings/sizes.md
"""
from fractions import Fraction
from itertools import pairwise
from math import atan, inf, pi

import numpy as np

from az.model import W
from az.zoo import SEEDS, SEQS, checkpoint


def sectors(w):
    """Yield angular mass, logit margin sign and target for each open sector."""
    wi, wh, wo = [np.vectorize(Fraction, otypes=[object])(a) for a in w]
    read = wo[1] - wo[0]
    for x in (-1, 1):
        # Fix x0/|x0|. The remaining coordinate y = x1/|x0| is Cauchy.
        a = wh @ np.maximum(wi * x, 0)
        knots = sorted({-inf, inf, x, *(-b / v for b, v in zip(a, wi) if v)})
        for left, right in pairwise(knots):
            y = inside(left, right)
            coeff = read * (a + wi * y > 0)
            slope, bias = coeff @ wi, coeff @ a
            split = [left, right]
            if slope and left < -bias / slope < right:
                split.insert(1, -bias / slope)
            for lo, hi in pairwise(split):
                y = inside(lo, hi)
                margin = bias + slope * y
                sign = (margin > 0) - (margin < 0)
                yield (atan(hi) - atan(lo)) / (2 * pi), sign, int(y < x)


def inside(lo, hi):
    if lo == -inf:
        return hi - 1
    if hi == inf:
        return lo + 1
    return (Fraction(lo) + hi) / 2


def measure(w):
    mass = np.zeros((3, 2))
    for p, sign, target in sectors(w):
        mass[sign + 1, target] += p
    np.testing.assert_allclose(mass.sum(0), 0.5, atol=1e-14, rtol=0)
    strict = mass[0, 0] + mass[2, 1]
    return mass.sum(1), strict + mass[1, 0], strict + mass[1, 1]


if __name__ == "__main__":
    print("seed sequences strict0 tie strict1 accuracy mirror (Gaussian sector masses)")
    for seed in SEEDS:
        for n in SEQS:
            w = checkpoint(seed, n, (2, 2))
            masses, acc, mirror = measure(w)
            dual = W(-w.Wi, w.Wh, w.Wo[::-1])
            rev, mirrored_acc, original = measure(dual)
            np.testing.assert_allclose([*masses, acc, mirror], [*rev[::-1], original, mirrored_acc], atol=1e-14, rtol=0)
            print(seed, n, " ".join(f"{v:.9f}" for v in (*masses, acc, mirror)))
