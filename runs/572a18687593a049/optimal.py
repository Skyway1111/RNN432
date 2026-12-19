"""Accuracy forced by population CE minimization. See proof.txt, section 4."""

from fractions import Fraction as F
from math import comb, lcm

import numpy as np
from scipy.integrate import quad


def accuracy(n, top=48, cells=32):
    d, m = n - 2, n + 1
    # a=X/B, 1-b=t^d/B, v=V/B. All polynomial coefficients are integers.
    B = np.ones(d + 1, object)
    X = B.copy()
    X[0] = 0
    V = X.copy()
    V[-1] += 1
    i = np.arange(1, d + 1, dtype=object)
    P = np.convolve(i * V[1:], B) - np.convolve(V, i * B[1:])
    P = np.r_[np.zeros(d, object), P] * (n * (n - 1))
    for _ in range(d):
        P = np.convolve(P, X)
    assert all(type(x) is int for x in P) and min(P) >= 0
    # Expand (B/B_right)^-m around 1, integrate P times each power of B.
    K = len(P) + top * d
    common = lcm(*range(1, K + 1))
    units = [common // j * cells ** (K - j) for j in range(1, K + 1)]
    right = [sum(k**j * cells ** (d - j) for j in range(d + 1)) for k in range(1, cells + 1)]
    sums = [F()] * cells
    for k in range(top + 1):
        c = (-1) ** k * comb(m + k - 1, k) * comb(m + top, top - k)
        primitive = [a * b for a, b in zip(units, P)]
        old = 0
        for j, b in enumerate(right, 1):
            value = 0
            for a in reversed(primitive):
                value = (value + a) * j
            sums[j - 1] += F(c * (value - old) * cells ** (d * (m + k)), b ** (m + k))
            old = value
        P = np.convolve(P, B)
    low = sum(sums) / (common * cells**K)
    e = F(d, cells)
    remainder = comb(m + top, top + 1) * e ** (top + 1) / (1 - e * F(m + top + 1, top + 2))
    assert 0 < remainder < F(1, 10**16)
    return low, low + remainder


def check():
    for n in (3, 10):
        lo, hi = accuracy(n)
        d = n - 2

        def density(t):
            a = sum(t**k for k in range(d))
            da = sum(k * t ** (k - 1) for k in range(1, d))
            b = a / (a + t**d)
            db = (da * t**d - a * d * t ** (d - 1)) / (a + t**d) ** 2
            return n * (n - 1) * (t * b) ** d * (1 - b) * (b - (1 - t) * db)

        est = quad(density, 0, 1, epsabs=1e-13, epsrel=1e-13)[0]
        assert abs(est - float(lo)) < 1e-13
        if n == 3:
            assert lo <= F(1, 2) <= hi
        print(
            "CE minimizer accuracy n floor15 ceiling15 numerical",
            n,
            (lo * 10**15 // 1) / 1e15,
            -(-hi * 10**15 // 1) / 1e15,
            est,
        )


if __name__ == "__main__":
    check()
