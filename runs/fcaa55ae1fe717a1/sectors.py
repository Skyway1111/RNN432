"""Sector and CE integration from tiny-basins 1c25ac7, plus an independent integer check."""
from itertools import pairwise
from math import atan, atan2, copysign, cos, erf, exp, hypot, inf, log, log1p, pi, remainder, sin, sqrt, tan

import numpy as np
from scipy.integrate import quad

from az.model import W
from az.zoo import checkpoint
from experiments.tiny_sectors import sectors
import gauge as r


def wedges(w):
    """On x0=±cos(t), x1=sin(t), the signed correct margin is A cos(t)+B sin(t)."""
    a, recurrent, out = w
    for x in (-1, 1):
        b = recurrent @ np.maximum(x*a, 0)
        knots = {-pi/2, pi/2, atan(x), *(atan(-u/v) for u, v in zip(b, a) if v)}
        for lo, hi in pairwise(sorted(knots)):
            y = tan((lo+hi)/2)
            coeff = (1 if y < x else -1)*(out[1]-out[0])*(b+a*y > 0)
            A, B = coeff @ b, coeff @ a
            root = atan(-A/B) if B else inf
            parts = [lo, root, hi] if lo < root < hi else [lo, hi]
            for left, right in pairwise(parts):
                yield x, left, right, A, B


def wedge_loss(lo, hi, A, B):
    k = hypot(A, B)
    if k == 0:
        return (hi-lo)*log(2)/(2*pi)
    half = (hi-lo)/2
    mid = remainder((lo+hi)/2-atan2(B, A), 2*pi)
    # Split log(1+exp(-z)) into (-z)+ and a bounded even term.
    wrong = 0.
    if abs(mid) > pi/2:
        mid = remainder(mid+pi, 2*pi)
        wrong = k*2*cos(mid)*sin(half)/sqrt(8*pi)

    # Rotate onto the absolute margin direction p >= 0. The other Gaussian
    # coordinate lies between p*tan(lo') and p*tan(hi').
    def slope(theta):
        return copysign(inf, theta) if abs(theta) >= pi/2-1e-13 else tan(theta)/sqrt(2)

    low, high = slope(mid-half), slope(mid+half)

    def residual(p):
        return exp(-p*p/2)*log1p(exp(-k*p))*(erf(high*p)-erf(low*p))/sqrt(8*pi)

    end = min(10., 40./k)
    points = [6/abs(s) for s in (low, high) if 6/end < abs(s) < inf]
    value, err = quad(residual, 0, end, points=points, epsrel=1e-11, epsabs=1e-13)
    assert err < 1e-10
    return wrong+value


def loss(w):
    return sum(wedge_loss(lo, hi, A, B) for _, lo, hi, A, B in wedges(w))


def polar_check(w):
    """Independent direct forward in polar coordinates, Rayleigh radius quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def angular(t):
        x0, x1 = x*cos(t), sin(t)
        z = np.maximum(0, w.Wh @ np.maximum(0, w.Wi*x0) + w.Wi*x1)
        m = (w.Wo[1]-w.Wo[0]) @ z * (1 if x1 < x0 else -1)
        scale = min(5., 20/abs(m)) if m else 5.
        radius = (nodes+1)*scale
        even = weights @ (np.log1p(np.exp(-abs(m)*radius))*radius*np.exp(-radius**2/2))*scale
        return (even + max(-m, 0.)*sqrt(pi/2))/(2*pi)

    total = 0.
    for x, lo, hi, A, B in wedges(w):
        width = 16/max(1., hypot(A,B))
        points = [lo+width, hi-width] if width < (hi-lo)/2 else []
        total += quad(angular, lo, hi, epsabs=1e-12, epsrel=1e-11, points=points)[0]
    return total


def check_loss():
    errs = []
    for s in range(5):
        for n in (0, 2**24, 2**30):
            w = checkpoint(s, n, (2, 2))
            value = loss(w)
            mirror = W(-w.Wi, w.Wh, w.Wo[::-1])
            errs.append([abs(value-polar_check(w)), abs(value-loss(mirror))])
    worst = np.max(errs, axis=0)
    assert max(worst) < 1e-9, worst
    return f'15 archived models max abs CE error vs polar={worst[0]:.3g}, vs mirror={worst[1]:.3g}'


def classify(weights):
    side = np.empty(len(weights), dtype=int)
    outcomes = np.empty((len(weights), 5))
    for i, flat in enumerate(weights):
        mass = np.zeros((3, 2))
        signs = set()
        for p, sign, target in sectors(r.unpack(flat)):
            mass[sign+1, target] += p
            signs.add(sign)
        assert abs(mass.sum(0)-.5).max() < 1e-14
        # Determine support before any rounding of angular probabilities.
        side[i] = 2 if signs == {0} else (-1 in signs) - (1 in signs)
        strict = mass[0, 0] + mass[2, 1]
        outcomes[i] = [*mass.sum(1), strict+mass[1, 0], strict+mass[1, 1]]
    return side, outcomes


def evaluate(weights):
    side, outcomes = classify(weights)
    return side, np.c_[outcomes, [loss(r.unpack(w)) for w in weights]]


def integers(w):
    pairs = [float(v).as_integer_ratio() for v in w]
    den = max(d for _, d in pairs)
    z = [n*(den//d) for n, d in pairs]
    a = [den*z[j] for j in (0, 1)]
    d = [z[8+j]-z[6+j] for j in (0, 1)]
    return z, a, d


def closure(w):
    z, a, _ = integers(w)
    if a[0]*a[1] <= 0 or any(z[k]*abs(a[0])+z[k+1]*abs(a[1]) > 0 for k in (2, 4)):
        return 0
    return 1 if a[0] > 0 else -1


def off_mass(w):
    """If every active subset has nonzero slope, ties of positive mass require both gates off."""
    z, a, d = integers(w)
    slopes = [u*v for u, v in zip(a, d)]
    if not all(slopes) or sum(slopes) == 0:
        return np.nan
    mass = 0.
    for s in (-1, 1):
        h = [max(0, s*z[i]) for i in (0, 1)]
        lo, hi = -pi/2, pi/2
        for k, v in zip((2, 4), a):
            root = atan(-(z[k]*h[0]+z[k+1]*h[1])/v)
            if v > 0:
                hi = min(hi, root)
            else:
                lo = max(lo, root)
        mass += max(0., hi-lo)/(2*pi)
    return mass


def support(w):
    """Check the margin on all bounding rays with scaled integers."""
    z, a, d = integers(w)
    def output(h):
        return sum(c*max(0, v) for c, v in zip(d, h))
    margins = []
    for s in (-1, 1):
        margins.append(output([s*v for v in a]))
        h = [max(0, s*z[i]) for i in (0, 1)]
        b = [z[k]*h[0] + z[k+1]*h[1] for k in (2, 4)]
        margins.append(output(b))
        for u, v in zip(b, a):
            if v:
                margins.append(output([abs(v)*c - (u if v>0 else -u)*l for c, l in zip(b, a)]))
    negative, positive = min(margins) < 0, max(margins) > 0
    return negative-positive if negative or positive else 2
