"""A finite-pool lower certificate on population cross-entropy for additive logits."""
from fractions import Fraction
from math import comb, log

import numpy as np


def counts(n, m):
    """How many n-subsets have rank j as runner-up? Ranks ascend from 1 to m."""
    return [(m-j)*comb(j-1, n-2) for j in range(1, m+1)]


def _excluding(z, n):
    """Degree n−1 elementary symmetric polynomial excluding each column."""
    left = np.ones_like(z)
    right = [np.ones_like(z)]
    for _ in range(1, n):
        w = np.zeros_like(z)
        w[:, :-1] = np.cumsum((z*right[-1])[:, ::-1], axis=1)[:, -2::-1]
        right.append(w)
    out = right[-1].copy()
    for k in range(1, n):
        left[:, 1:] = np.cumsum(z*left, axis=1)[:, :-1]
        left[:, 0] = 0
        out += left*right[n-1-k]
    return out


def candidate(n, m):
    """Approximate moment matching. Only the resulting integer weights enter the certificate."""
    b = np.array(counts(n, m), float)/comb(m, n)
    ok = b > 0
    g = b.copy()
    for _ in range(160):
        t = np.exp(np.arange(-40, log(100/g[ok].min()), .22))
        u = t[:, None]*g
        z = np.exp(-u)
        q = _excluding(z, n)*z/float(comb(m, n))
        v = (u*q).sum(0)*.22
        if abs(v-b).sum() < 2e-12:
            break
        g[ok] *= b[ok]/v[ok]
        g /= g.max()
    return [round(float(x)) for x in g/g[ok].min()*2**42]


_BITS = 160
_UNIT = 1 << _BITS


def _exp(x):
    """Integer enclosure of 2^160 exp(−v), given x = floor(2^160 v)."""
    if x >= 128*_UNIT:
        return 0, 1
    h = _UNIT
    for k in range(40, 0, -1):
        h = _UNIT - (x*h)//(k << (_BITS+8))
    for _ in range(8):
        h = h*h >> _BITS
    return max(0, h-1024), min(_UNIT, h+1024)


def _log_ratio(x, y):
    """Enclose ln(x/y) using twice the atanh series."""
    assert y <= x <= 2*y
    a = Fraction(x-y, x+y)
    value = 2*sum(a**k/k for k in range(1, 43, 2))
    return value, value + 2*a**43/(43*(1-a*a))


def _log_upper(x):
    j = x.bit_length()-1
    v = j*_log_ratio(2, 1)[1] + _log_ratio(x, 1 << j)[1]
    return (v.numerator*_UNIT + v.denominator-1)//v.denominator


def _elementary(w, n):
    a = [1]+[0]*n
    for i, x in enumerate(w):
        for k in range(min(n, i+1), 0, -1):
            a[k] += x*a[k-1]
    return a


def certify(n, g):
    """Return rational lower bounds on optimal and candidate loss, then an upper bound on half the gradient L1."""
    m = len(g)
    if not 2 <= n <= m:
        raise ValueError("need 2 <= sequence length <= pool size")
    c = comb(m, n)
    target = counts(n, m)
    if any(type(x) is not int or x < 0 or (x > 0) != (b > 0) for x, b in zip(g, target)):
        raise ValueError("expected integer weights positive exactly on possible runner-up ranks")

    # Any finite subset of the log-spaced nodes gives a valid lower sum after the correction h.
    sums = [0]*m
    logs = 0
    power = c << (_BITS*(n-1))
    for j in range(-6*max(g).bit_length()-300, 42):
        r, s = (9**j, 8**j) if j >= 0 else (8**(-j), 9**(-j))
        lo, hi = zip(*(_exp((r*x << _BITS)//s) if x else (_UNIT, _UNIT) for x in g))
        bound = _elementary(hi, n)[-1]
        logs += max(0, _exp((r << _BITS)//s)[0] - (bound+power-1)//power)
        z = _elementary(lo, n)
        for i, (w, weight) in enumerate(zip(lo, g)):
            if not w or not weight:
                continue
            v = 1
            for k in range(1, n):
                v = z[k]-w*v  # Exact exclusion, evaluated at the vector of lower bounds.
            sums[i] += (r*weight*w*v)//(power*s)

    h = _log_ratio(9, 8)[0]/(1+Fraction(1, 10**18))
    deficit = sum(max(Fraction(), Fraction(b, c)-h*v/_UNIT) for b, v in zip(target, sums))
    penalty = Fraction(sum(b*_log_upper(x) for b, x in zip(target, g) if x), c*_UNIT)
    risk = h*logs/_UNIT - penalty
    clipping = Fraction((m-1)*n, 2**64)
    spread = (m-1)*48 + max(g).bit_length()
    return risk - clipping - deficit*spread, risk, deficit
