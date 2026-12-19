"""CE gradient on a crossing face and a separate polar check at finite input weight."""
from functools import cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, ndtr

PHI0 = 1/np.sqrt(2*np.pi)
KAPPA = (np.sqrt(2)-1)*PHI0/4
R = np.array([.25, 1.75])


@cache
def nodes(n):
    return np.polynomial.legendre.leggauss(n)


@cache
def radial(n):
    g, h = nodes(n)
    r = (g+1)*6
    return r, h*6*r*r*np.exp(-r*r/2)/(2*np.pi)


def angles(knots, n):
    pts = np.unique(np.sort(knots))
    g, h = nodes(n)
    half = np.diff(pts)[:, None]/2
    t = pts[:-1, None]+(1+g)*half
    return t.ravel(), (h*half).ravel()


def canon(w, j, p):
    k = 1-j
    a, b = p*w[[j, k]]
    d, e = p*(w[8:]-w[6:8])[[j, k]]
    r, u, v, z = w[[2+3*j, 3+j, 4-j, 5-3*j]]
    return a, b, d, e, r, u, v, z


def polar(w, j, p, n=24, m=48, split=None):
    """Direct differentiation at finite A. Return the X,Y<0 part and the whole integral."""
    a, b, d, e, r, u, v, z = canon(w, j, p)
    rho, rw = radial(m)
    total, quadrant = 0., 0.
    for s in (-1, 1):
        h, k = max(0, a*s), max(0, b*s)
        c, f = r*h+u*k, v*h+z*k
        knots = [-np.pi/2, 0, s*np.pi/4, np.pi/2, np.arctan(-c/a), np.arctan(-f/b)]
        if split:
            knots = split(knots, a, b, c, f, d, e)
        t, weights = angles(knots, n)
        x, y = s*np.cos(t), np.sin(t)
        pre, other = a*y+c*abs(x), b*y+f*abs(x)
        logit = d*np.maximum(pre, 0)+e*np.maximum(other, 0)
        deriv = d*(pre > 0)*y+x*(a*x > 0)*(d*r*(pre > 0)+e*v*(other > 0))
        dz = (expit(logit[:, None]*rho)-(y < x)[:, None])@rw
        integrand = weights*dz*deriv
        if s < 0:
            quadrant = integrand[y < 0].sum()
        total += integrand.sum()
    return quadrant, total


def direct(b, d, e, u, z):
    """X>0 direct route into j in the A→0− limit."""
    if u < 0:
        return 0.
    t, weights = angles([-np.pi/2, 0, np.pi/4, np.pi/2, np.arctan(-z)], 40)
    x, y = np.cos(t), np.sin(t)
    logit = b*(d*u*x+e*np.maximum(y+z*x, 0))
    rho, rw = radial(72)
    dz = (expit(logit[:, None]*rho)-(y < x)[:, None])@rw
    return d*np.sum(weights*y*((u > 0) | (y < 0))*dz)


def limit(w, j, p, radii=R):
    """G(r), weak version, Q, neighbor-independent intercept and nonnegative root."""
    _, b, d, e, _, u, v, z = canon(w, j, p)
    g, h = nodes(112)
    y = 6*(g+1)
    density = 6*h*PHI0*np.exp(-y*y/2)*expit(e*b*y)
    intercept = direct(b, d, e, u, z)-v*e*PHI0*density.sum()
    direct_weak = np.sqrt(2) if u > 0 else float(u == 0)
    weak = PHI0/4*(d*(direct_weak+np.sqrt(2)-(np.sqrt(2)-1)*radii-np.hypot(1, radii))-e*v)

    def overlap(r):
        if r == 0:
            return 0.
        ratio = y/r
        return density@(r*PHI0*np.exp(-ratio*ratio/2)-y*ndtr(-ratio))

    def full(r):
        return intercept+d*(KAPPA*(1-r)-overlap(r))

    root = -1.
    if d and full(0)/d >= 0:
        upper = 1+max(0., intercept/d/KAPPA)
        root = brentq(full, 0., upper+1.e-9)
    q = d*KAPPA*(1-radii)
    return q, np.array([full(r) for r in radii]), weak, [b, d, e, u, v, z, intercept, root, full(1.)]


def probes(meta, weights):
    _, _, j, p, _ = meta
    q, g, weak, constants = limit(weights[8], j, p)
    reflected = weights[[0, 3]].copy()
    reflected[:, j] *= -1
    truth = np.asarray([polar(w, j, p) for w in reflected])
    return np.column_stack([q, g, weak, truth]), constants
