"""Exploratory confidence correction. Only gate angles need splitting for this term."""
from functools import cache

import numpy as np

from az import tiny
from predict import CUT, side


@cache
def quadrature(n):
    return np.polynomial.legendre.leggauss(n)


def radial(b):
    v, w = quadrature(32)
    r = 5*(1+v)
    return np.tanh(b[..., None]*(r/2)) @ (2.5*w*r*r*np.exp(-.5*r*r))


def residual(x, feedback, mode, order=4):
    a, R = x[:, :2], x[:, 2:6].reshape(-1, 2, 2)
    d = x[:, 8:]-x[:, 6:8]
    ga, gR, gd = np.zeros_like(a), np.zeros_like(R), np.zeros_like(d)
    nodes, weights = quadrature(order)
    for s in (-1, 1):
        h = np.maximum(a*s, 0)
        c = (R @ h[..., None])[..., 0]
        knots = np.empty((len(x), 4))
        knots[:, 0], knots[:, -1] = -np.pi/2, np.pi/2
        knots[:, 1:3] = np.sort(np.arctan2(-c*np.sign(a), np.abs(a)))
        half = np.diff(knots)[..., None]/2
        t = knots[:, :-1, None]+(nodes+1)*half
        y, u = np.sin(t)[..., None], np.cos(t)[..., None]
        z = np.maximum(a[:, None, None]*y+c[:, None, None]*u, 0)
        b = np.sum(d[:, None, None]*z, axis=-1)
        # Radial mean E[r*tanh(rb/2)]/2 has slope 1/2 and limits +/-sqrt(pi/8).
        if mode == 'radial':
            slope = radial(b)
        elif mode == 'quadratic':
            slope = .5*b
        else:
            slope = .5*b/np.sqrt(1+(2/np.pi)*b*b)
        scale = (slope*half*weights/(2*np.pi))[..., None]
        back = (z > 0) * scale * d[:, None, None]
        ga += (back*y).sum(axis=(1, 2))
        gc = (back*u).sum(axis=(1, 2))
        gR += gc[:, :, None]*h[:, None]
        if feedback:
            ga += (gc[:, None] @ R)[:, 0] * (h > 0)*s
        gd += (z*scale).sum(axis=(1, 2))
    return np.column_stack([ga, gR.reshape(-1, 4), -gd, gd])


def forecast(w, feedback, mode):
    t = np.arange(CUT)
    rates = (.04/np.sqrt(2)*(t/tiny.WARMUP)*.01**(2*t/2**20)).reshape(-1, 64).sum(1)
    m, v = 0, 0
    for j, rate in enumerate(rates, 1):
        weak = tiny.teacher(w, feedback)
        g = weak + residual(w, feedback, mode)
        if mode == 'scalar':
            scalar = np.linalg.norm(g, axis=1) / np.maximum(np.linalg.norm(weak, axis=1), 1e-30)
            g = weak*scalar[:, None]
        m = .9**64*m+(1-.9**64)*g
        v = .999**64*v+(1-.999**64)*g*g
        step = (m/(1-.9**(64*j))) / (np.sqrt(v/(1-.999**(64*j)))+1e-8)
        w = w*(1-.001*rate)-rate*step
    return w


def alternatives(x):
    return {mode: np.column_stack([side(forecast(x, f, mode)) for f in (True, False)])
            for mode in ('saturating', 'scalar', 'quadratic', 'radial')}
