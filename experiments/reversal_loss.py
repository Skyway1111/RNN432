"""How early does revising two prefix scores reduce cross-entropy below the additive limit?

Finding: research/findings/dependence.md
"""
from math import gamma, pi, sqrt

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.special import expit, logsumexp, ndtr, roots_legendre, xlogy

from az.model import load
from az.zoo import SEEDS, SEQS, checkpoint
from experiments.reversal import advance, cases

K, U = 7, 3


def entropy(h, l):
    return xlogy(h+l, h+l) - xlogy(h, h) - xlogy(l, l)


def density(d):
    return gamma(d/2) / (sqrt(pi)*gamma((d-1)/2))


def angle(t):
    return np.arcsin(np.clip(t, -1, 1))


def maximum(d):
    """CDF of the largest coordinate on a uniform unit sphere, at sin(z)."""
    z = np.linspace(-pi/2, pi/2, 65537)
    cdf = np.where(z <= pi/4, np.maximum(0, .25 + z/pi), 2*z/pi)
    for i in range(3, d+1):
        pdf = i*density(i)*np.cos(z)**(i-2)*np.interp(angle(np.tan(z)), z, cdf)
        cdf = cumulative_simpson(pdf, x=z, initial=0.)
        assert abs(cdf[-1] - 1) < 1e-6
        cdf /= cdf[-1]
    return z, cdf


def gauss(lo, hi, nodes):
    x, w = roots_legendre(nodes)
    r = .5*(hi-lo)
    return lo + (1+x)*r, w*r


def directions(nodes):
    """Largest coordinate sin(t), next largest cos(t) sin(p), and their joint mass."""
    t, wt = gauss(-angle(1/sqrt(K)), pi/2, nodes)
    wt *= K*density(K)*np.cos(t)**(K-2)
    p, wp = gauss(-angle(1/sqrt(K-1)), angle(np.tan(t))[:, None], nodes)
    wp *= (K-1)*density(K-1)*np.cos(p)**(K-3)*np.interp(angle(np.tan(p)), *maximum(K-2))
    return np.sin(t), np.cos(t)[:, None]*np.sin(p), wt[:, None]*wp


def limits(nodes, radial):
    r, w = gauss(0, 14, radial)
    w *= 2**(1-K/2)/gamma(K/2)*r**(K-1)*np.exp(-r*r/2)
    assert abs(w.sum()-1) < 1e-9
    stats = np.zeros(4)
    for m, s, weight in zip(*directions(nodes)):
        h = U*ndtr(-m*r)*ndtr(m*r)**(U-1)
        l = ndtr(s[:, None]*r)**U
        high, low = h @ w, l @ w
        slope = np.log(high/low)/sqrt(K)
        for _ in range(10):
            p = expit(slope[:, None]*r)
            grad = ((h+l)*p - h) @ (r*w)
            slope -= grad / (((h+l)*p*(1-p)) @ (r*r*w))
        assert abs(grad).max() < 1e-10
        z = slope[:, None]*r
        ce = (h*np.logaddexp(-z, 0) + l*np.logaddexp(z, 0)) @ w
        stats += [weight.sum(), weight @ np.minimum(high, low), weight @ (entropy(h, l) @ w), weight @ ce]
    print(nodes, radial, *(f"{v:.10f}" for v in stats), f"{1-stats[1]/2:.10f}")
    return stats


def score(w, q, other):
    h = advance(w, np.zeros((*q.prefix.shape[:2], len(w.Wi))), q.prefix)
    logits = advance(w, h[:, None], q.suffix[None]) @ w.Wo.T
    target = np.take_along_axis(logits, q.target[..., None], axis=-1)[..., 0]
    alternative = np.take_along_axis(logits, q.target[::-1, ..., None], axis=-1)[..., 0]
    margin = target - alternative
    high, low = q.mass
    binary = (np.logaddexp(0, -margin).mean(0) * q.mass).sum(0)
    gain = entropy(high, low) - binary
    forcing = high*low/(2*(high+low))*margin.sum((0, 1))
    outside = ((logsumexp(logits, axis=-1) - target).mean(0) * q.mass).sum(0) - binary
    assert (outside >= -1e-11).all() and (gain <= forcing + 1e-11).all()
    x, y = other
    z = advance(w, np.zeros((len(y), len(w.Wi))), x) @ w.Wo.T
    suffix = (logsumexp(z, axis=-1) - z[np.arange(len(y)), y]) * (y >= K)
    loss = binary + outside + suffix
    n = sqrt(len(loss))
    return loss.mean(), loss.std()/n, gain.mean(), gain.std()/n, outside.mean(), suffix.mean(), forcing.mean()


def study(count, seed):
    q = cases(K, U, seed, count)
    x = np.random.default_rng(seed+1).normal(size=(count, K+U))
    other = x, x.argsort(1)[:, -2]
    print(f"cut {K} prefixes {count} seed {seed}, independent suffix-label inputs {count} seed {seed+1}")
    print("sample floor", entropy(*q.mass).mean())
    print("model log2seq CE SE binary_gain SE old_label_outside suffix_loss linear_gain")
    for j in SEEDS:
        for t in SEQS:
            vals = score(checkpoint(j, t), q, other)
            print(f"s{j}", t.bit_length()-1 if t else 0, *(f"{a:.6f}" for a in vals))
    print("example -", *(f"{a:.6f}" for a in score(load("example"), q, other)))


if __name__ == "__main__":
    print("angular radial mass D_ray CE_free CE_homogeneous invariant_accuracy_ceiling")
    for order in (128, 256, 512):
        result = limits(order, 64)
    np.testing.assert_allclose(result[2], 93551*np.log(3)/30720 - 38173/12800, atol=1e-7, rtol=0)
    study(32768, 754703)
