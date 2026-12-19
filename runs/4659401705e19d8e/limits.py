"""Exploratory sharp bounds for rules constant on each label band."""
import numpy as np
from report import BOOT, load


def mass(t):
    return t*t*(1-2*t/3)


def ratio(t):
    return (1-4*t/3+t*t/2)/(1-2*t/3)


def gaps(p, d, endpoint):
    # D minus the three rank-only lines, then widest-aware lines minus D.
    terms = [d-p/2, d-(1-p)/2, d-1/6]
    for r in (p, 1-p):
        terms.extend((61*r/84-d, 7/108+11*r/28-d))
    terms.append(47/216-d)
    if endpoint:
        t = np.array([.5, 5/12])[:, None]
        s = np.stack((1-p[:, 0], p[:, 1]), axis=1)
        terms.extend((d-s/2, mass(t)-s, s*ratio(t)-d))
    return np.stack(terms, axis=-1)


def one_bit(p, d):
    s = np.stack((1-p[0], p[1]))
    r = d/s
    t = (8-4*r-np.sqrt((8-4*r)**2-72*(1-r)))/6
    rate = s/mass(t)
    assert np.all((t > 0) & (t < 1) & (rate <= 1))
    # Independent integration of the two truncated Beta moments.
    x, w = np.polynomial.legendre.leggauss(4)
    q = t[..., None]*(1+x)/2
    pdf = 2*(1-q)
    np.testing.assert_allclose(rate*t/2*((pdf*q) @ w), s, atol=1e-13)
    np.testing.assert_allclose(rate*t/2*((pdf*q*(1-q)) @ w), d, atol=1e-13)
    print("age seed rare-rate D/rare-rate threshold selection-probability")
    for a in (0, 1):
        for j in range(5):
            print(["init ", "final"][a], j, *(f"{v[a,j]:.6f}" for v in (s, r, t, rate)))


def run():
    seed = 5148002
    rng = np.random.default_rng(seed)
    maxima = np.zeros(BOOT)
    saved = {}
    for panel in ("main", "ages", "replay"):
        block, _ = load(panel)
        n = len(block)
        data = block[..., [0, 2]]
        mult = rng.multinomial(n, np.full(n, 1/n), BOOT)
        dist = (np.vstack((np.ones(n), mult)) @ data.reshape(n, -1)/n).reshape(-1, *data.shape[1:])
        p, d = np.moveaxis(dist, -1, 0)
        x = gaps(p, d, panel != "ages")
        sd = x[1:].std(axis=0, ddof=1)
        maxima = np.maximum(maxima, np.max(np.abs(x[1:]-x[0])/sd, axis=(1, 2, 3)))
        saved[panel] = (x[0], sd)
        if panel != "ages":
            one_bit(p[0], d[0])
    cut = np.quantile(maxima, .95)
    print(f"Exploratory max-|t| 95%, all affine constraints and panels jointly, root {seed}, {BOOT} draws. Critical {cut:.4f}")
    for panel, (x, sd) in saved.items():
        lo, hi = x-cut*sd, x+cut*sd
        print(panel, "cells", x.shape[0]*5)
        for label, sl, f in [("D - rank cap", slice(3), np.max),
                             ("widest cap - D", slice(3, 8), np.min)]:
            v, l, h = (f(z[..., sl], -1) for z in [x, lo, hi])
            print(label, "positive", (v > 0).sum(), "resolved positive", (l > 0).sum(),
                  "resolved negative", (h < 0).sum(), f"min={v.min():.7f} min-lower={l.min():.7f}")
        if panel != "ages":
            print("one-bit min joint lower bounds on D-s/2, m(t0)-s, s*ratio(t0)-D",
                  *[f"{v:.7f}" for v in lo[..., 8:].min((0, 1))])
        else:
            print("D - rank cap at 2^21, seeds 0..4", np.round(x[1, :, :3].max(1), 6))


if __name__ == "__main__":
    run()
