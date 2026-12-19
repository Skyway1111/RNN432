"""Release-state forecasts. No use of post-release examples or observations."""
from functools import lru_cache
import sys

import numpy as np

from az import teachers
from base import AT, POST, R, RELEASE, STOPS, read, write
from geometry import gradient, largest, metric, sobol
from train import gifts


def predict_delta(h, p, starts, rates):
    d, m = starts[:, :2].transpose(1, 0, 2).copy()
    steps = [d]
    for t, eta in enumerate(rates, 1):
        feedback = d @ h if h.ndim == 2 else d*h
        m = .9*m + .1*feedback
        d = (1-.001*eta)*d - eta*p*m
        if t in AT:
            steps.append(d)
    return np.stack(steps, axis=1)


@lru_cache(maxsize=256)
def panel(t):
    x = sobol(1845000+t, 13 if t < 16 else 12)
    return x, teachers.labels(x)["Z"]


def evolve(initial, steps, include_last=False):
    w, m, v = initial.astype(float)
    path = [w]
    for t, eta in enumerate(POST[:steps]):
        g = gradient(w, *panel(t))
        m = .9*m+.1*g
        v = .999*v+.001*g*g
        age = RELEASE+t+1
        w = (1-.001*eta)*w - eta*(m/(1-.9**age))/(np.sqrt(v/(1-.999**age))+1e-8)
        if t+1 in AT or (include_last and t+1 == steps):
            path.append(w)
    return np.stack(path)


def orient(rng, h, y):
    """Find an independent sign pattern with the same local quadratic energy."""
    b = h @ y
    target = b @ y
    signs = rng.choice([-1., 1.], size=(256, 432))
    a = signs*y
    costs = np.abs((a*(a @ h)).sum(1)/target-1)
    costs += .02*np.abs(a @ b/target)
    out = []
    for s in signs[costs.argsort()[:12]]:
        v = s*y
        q = h @ v
        for _ in range(40):
            trial = v @ q + 4*v*(v*h.diagonal()-q)
            j = np.argmin(abs(trial-target))
            if abs(trial[j]-target) >= abs(v @ q-target):
                break
            q -= 2*v[j]*h[:, j]
            v[j] *= -1
            s[j] *= -1
        out.append((abs(v @ q/target-1)+.002*abs(v @ b/target), s))
    return min(out, key=lambda a: a[0])[1].astype(np.int8)


def concentration(h, p, y, x, ids):
    energy = x @ h @ x
    load = -y*(h @ x)/energy
    top = largest(ids, load, 4)
    maximum = 1-max(0., 1-np.maximum(load[top], 0).sum())**2
    return top, maximum, load


def design(seed, cut, masks):
    z, full = (st.astype(float) for st in gifts(cut, masks))
    d = full-z
    y, m, v = d
    p, h, k, stats = metric(z, RELEASE, POST, 1844003)
    starts = np.array([d*[np.ones(432), np.zeros(432), np.zeros(432)],
                       d*[np.zeros(432), np.ones(432), np.zeros(432)]])
    o = masks["O"]
    x = np.zeros(432)
    x[o] = cut["N"][0, o]-z[0, o]
    pool = np.setdiff1d(R, o)
    top, bound, load = concentration(h, p, y, x, pool)
    both, all_bound, _ = concentration(h, p, y, x, np.setdiff1d(np.arange(432), o))
    signs = np.random.default_rng(1846500+seed%1000)
    flip = np.array([orient(signs, h, a) for a in (y, p*m)])
    fit = []
    for u, s in zip((y, p*m), flip):
        alt = s*u
        fit.append([alt @ h @ alt/(u @ h @ u), alt @ h @ u/(u @ h @ u),
                    alt @ u/(u @ u), (u != 0).sum(), ((s < 0) & (u != 0)).sum()])
    out = dict(T=top, B=both, L=largest(pool, abs(y), 4), bounds=[bound, all_bound],
               load=load, energies=[x @ h @ x, y @ h @ y, x @ h @ y],
               flip=flip, fit=np.array(fit), stats=stats, p=p)
    q = np.array([y, p*m])
    ray = np.sum((q @ h)*q, axis=1, keepdims=True)/np.sum(q*q/p, axis=1, keepdims=True)
    den = y @ h @ y
    for name, matrix in (("H", h), ("K", k), ("diagonal", h.diagonal()), ("none", np.array(0.))):
        delta = predict_delta(matrix, p, starts, POST)
        out["motion_"+name] = delta
        out["L_"+name] = delta[0] @ (h @ y)/den
    ray_w = predict_delta(ray[0]/p, p, starts[:1], POST)[0]
    ray_m = predict_delta(ray[1]/p, p, starts[1:], POST)[0]
    out["motion_ray"] = np.stack([ray_w, ray_m])
    out["L_ray"] = ray_w @ (h @ y)/den
    out["L_half"] = predict_delta(h, p, starts[:1], .5*POST[:64])[0] @ (h @ y)/den
    out["L_exp"] = .9**STOPS
    for a in ("Z", "W", "M", "V", "F"):
        state = np.stack([full[i] if key in a or a == "F" else z[i] for i, key in enumerate("WMV")])
        out["pop_"+a] = evolve(state, 256 if a in ("Z", "W") else 16)
    return out


if __name__ == "__main__":
    for seed in range(*map(int, sys.argv[1:])):
        write("pred", seed, **design(seed, read("cut", seed), read("mask", seed)))
