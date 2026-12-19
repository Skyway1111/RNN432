"""A soft runner-up target calibrated to the true class probabilities given any one input."""
from functools import cache, lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtr, roots_legendre

from az.field import grid


def posterior(u, n):
    return (n-1)*(1-u)*u**(n-2)


def marginal(g, weights, n, spacing):
    """Own expected probability for each utility g, with n-1 iid competitors."""
    t = np.exp(np.arange(-40, 100, spacing))
    z = t[:, None]*g
    e = np.exp(-z)
    return ((e @ weights)**(n-1) @ (z*e))*spacing


@cache
def calibrate(n):
    """Solve at Gaussian quadrature nodes, then invert expected probability as a function of utility."""
    if n < 3:
        raise ValueError("the two-input optimum is a hard rule")
    x, w = roots_legendre(384)
    x, w = (x+1)/2, w/2
    p = posterior(x, n)
    g = p.copy()
    step = .16
    for _ in range(1000):
        prob = marginal(g, w, n, step)
        if abs(prob-p).max() < 1e-12:
            break
        g *= p/np.maximum(prob, 1e-300)
        g /= g @ w
    else:
        raise ArithmeticError("utility calibration did not converge")

    t = np.exp(np.arange(-40, 100, step))
    law = t*(np.exp(-t[:, None]*g) @ w)**(n-1)
    h = np.linspace(-75, 4, 7901)
    v = np.concatenate([law @ np.exp(-t[:, None]*np.exp(b))*step for b in np.array_split(h, 12)])
    logp = h + np.log(v)
    log_ratio = CubicSpline(logp, -np.log(v))

    def utility(u):
        p = posterior(u, n)
        return p*np.exp(log_ratio(np.log(np.maximum(p, 1e-300)).clip(logp[0], logp[-1])))

    return utility


def target(x):
    g = calibrate(x.shape[1])(ndtr(x))
    return g/g.sum(1, keepdims=True)


@lru_cache(maxsize=512)
def design(n, seed):
    """Mean of the sham given x holds Q on the correct class and spreads the rest uniformly."""
    x, signals, uniform = grid(n, seed)
    q = target(x)
    strength = (n*q[np.arange(len(q)), x.argsort(1)[:, -2]]-1)/(n-1)
    return x, dict(signals, utility=q-1/n, sham=strength[:, None]*signals["label"]), uniform
