"""Forecast the signed response using release states alone."""

import numpy as np
from az import field, response
from base import CUT, POST, T, panel, sobol
from flow import Point, crossed, design, inverse, population, step

GRID = np.round(np.arange(.4, 1.301, .01), 2)


def metric(i, w, p):
    x = sobol(panel(i, 3), 13)
    h, _ = response.curvature(field.unpack(w, 16, 10), x)
    s = np.sqrt(p)
    eig, v = response.modes(h, s)
    cap = 36/max(POST[:T])
    if eig[0] > cap:
        h = (v*np.minimum(eig, cap)) @ v.T / s / s[:, None]
    return h, eig, v


def gradients(i, cut):
    x, y = design(panel(i, 4), 14)
    a, b = (Point(cut[k][0], x) for k in ("A", "B"))
    g = np.array([a.back(a.p-z) for z in y])
    f = np.array([b.back(b.p-z) for z in y])-g
    gate = np.array([b.back(b.p-z, a.open) for z in y])-g
    prob = a.back(b.p-a.p)
    copy = b.back(b.p-a.p)
    j = y[0]-y[1]
    k = b.back(j)-a.back(j)
    np.testing.assert_allclose(f[1]-f[0], k, atol=2e-13)
    return g, f, gate, prob, copy


def linear(h, p, y, scales, secants):
    """BFGS or scaled H response. Apply both rank-one terms directly."""
    hy = h @ y
    den = y @ hy
    assert den > 0
    valid = secants @ y > 0
    f = np.where(valid[:, None], secants, hy)
    m = np.zeros((len(scales)+len(f), len(y)))
    d = m+y
    out = [d]
    for t, eta in enumerate(POST[:T]):
        g = d @ h
        g[:len(scales)] *= scales[:, None]
        tail = d[len(scales):]
        g[len(scales):] += ((tail*f).sum(1)/(f @ y))[:, None]*f - np.outer(tail @ hy/den, hy)
        m = .9*m+.1*g
        d = (1-.001*eta)*d-eta*p*m/(1-.9**(CUT+t+1))
        out.append(d)
    return np.stack(out, axis=1), valid


def first(cut, g, f):
    out = []
    for gu in g:
        a = step(cut["A"], gu, 0)[0]
        out.append([step(cut["B"], gu+fv, 0)[0]-a for fv in f])
    return np.array(out)


METHODS = ("H", "seven", "fitZ", "fitN", "projZ", "projN", "prob", "copy",
           "secZ", "secN", "noGateZ", "noGateN", "onlyGateZ", "onlyGateN", "secProb", "secCopy")


def local(i, cut, fitted):
    w, _, v = cut["A"]
    y = cut["B"][0]-w
    p = inverse(v, CUT)
    h, eig, basis = metric(i, w, p)
    g, f, no_gate, prob, copy = gradients(i, cut)
    hy = h @ y
    projection = hy/(hy @ y)
    scalars = np.vstack([f, prob, copy, no_gate, f-no_gate]) @ (p*hy)/(hy @ (p*hy))
    scales = np.r_[1., .7, fitted, np.clip(scalars[:4], 0., 1.5)]
    secants = np.vstack([f, no_gate, prob+f-no_gate, prob, copy])
    d, valid = linear(h, p, y, scales, secants)
    assert len(d) == len(METHODS)
    fit = {}
    if i < 0:
        grid, _ = linear(h, p, y, GRID, np.empty((0, len(y))))
        fit["grid"] = grid @ projection
    return dict(h=h, g=g, f=f, mask=no_gate, prob=prob, copy=copy, hyp=projection, s=scalars,
                valid=valid, scales=scales, d=d, L=d @ projection, first=first(cut, g, f) @ projection,
                top=eig[:16], fast=basis[:, :16], **fit)


def predict(i, cut, fitted):
    return dict(**local(i, cut, fitted), **crossed(cut, population(i), save_force=True))
