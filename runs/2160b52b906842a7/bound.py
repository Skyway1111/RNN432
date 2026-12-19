"""Exact and interval checks for one cut. See proof.txt for the derivation."""
from fractions import Fraction as F
from itertools import product


def power(a, p):
    """Enclose rational a**p, 0<a<1, by adjacent dyadics."""
    if p.denominator == 1:
        return (a ** int(p),) * 2
    scale = 2**100
    x = a**p.numerator * scale**p.denominator
    target = x.numerator // x.denominator
    lo, hi = 0, scale
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if mid**p.denominator <= target:
            lo = mid
        else:
            hi = mid
    return F(lo, scale), F(hi, scale)


def integral(n, k):
    """Enclose integral of H^p from a to 1 using the generalized binomial series."""
    u = n - k
    p, a = F(n - 1, u), F(u, u + 1)
    y = (u - 1) * p
    fac_lo, fac_hi = power(a, p)
    c, value, j = F(1), F(0), 0
    while c:
        term = c / (p + j + 1)
        if j > y and abs(term) < F(1, 10**29):
            break
        value += term
        c *= (j - y) / ((j + 1) * (u + 1))
        j += 1
    # All remaining terms have magnitude ratios below 1/(u+1).
    tail = abs(c) / (p + j + 1) / a
    assert value > tail
    return fac_lo * (value - tail) / (u + 1), fac_hi * (value + tail) / (u + 1)


def bounds(n, k):
    assert 2 <= k < n
    u = n - k
    a = F(u, u + 1)
    base = F(k, n * (n - 1)) * (u - (2 * u + 1) * a**n)
    return tuple(base - F(k * u, n - 1) * z for z in reversed(integral(n, k)))


def exact():
    # Test both fixed priorities on all 2x2 arrays from these integer addends.
    cells = list(product(range(-3, 4), repeat=4))
    for tie in (False, True):
        def win(d):
            return d > 0 or (d == 0 and tie)
        counts = [sum([win(x + h), not win(x + l), not win(y + h), win(y + l)])
                  for x, y, h, l in cells]
        assert max(counts) == 3
        print(f"fixed tie to a={tie} counts 0..4", [counts.count(i) for i in range(5)])
    # With a rule on the entire maximizing *set*, ties can leak the answer.
    def contextual(s):
        winners = [i for i, v in enumerate(s) if v == max(s)]
        return winners[-2] if 2 in winners and len(winners) > 1 else winners[0]
    assert [contextual([0, 0, z]) for z in (-1, 0, 1)] == [0, 1, 2]
    print("variable priority witness: tied old scores (0,0), last scores (-1,0,1) recover labels (0,1,2)")
    for n in range(3, 101):
        expected = (1 - F(1, 2**(n - 2))) / n
        assert bounds(n, n - 1) == (expected, expected)
    print("exact u=1 formula n=3..100 OK")
    for n in (3, 4, 5, 10, 17, 33):
        intervals = [bounds(n, k) for k in range(2, n)]
        best = max(range(n - 2), key=lambda j: intervals[j][0])
        assert all(i == best or hi < intervals[best][0] for i, (_, hi) in enumerate(intervals))
        for k, (lo, hi) in enumerate(intervals, 2):
            assert 0 < lo <= hi <= 1 and hi - lo < F(1, 10**25)
            if n in (3, 10) or k == best + 2:
                print(f"n={n:2d} k={k:2d} D={float(lo):.15f} width={float(hi-lo):.2g}"
                      f" fixed={float(1-lo):.12f} add={float(1-lo/2):.12f}",
                      f"D_exact={lo}" if lo == hi else "", "*" if k == best + 2 else "")
        if n == 10:
            assert best + 2 == 7
            lo, hi = intervals[best]
            print("exact n10 k7 fixed/additive", 1 - lo, 1 - lo / 2)
            print("D within registered tolerance", abs(lo - F("0.185864385")) <= F("0.0000000005"))


if __name__ == "__main__":
    exact()
