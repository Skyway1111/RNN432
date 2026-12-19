"""Conditional winning intervals and arrival-threshold derivatives."""
import ctypes as ct
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from az.impulse import pulse

D = 16
E = np.eye(D)
COLUMNS = np.arange(10)
META = Path(__file__).resolve().parents[2]/"data/terminals.npz"

F = np.ctypeslib.ndpointer(dtype=float, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
kernel = ct.CDLL(str(Path(os.environ["TMPDIR"])/"intervals.so")).intervals
kernel.argtypes = [ct.c_int, ct.c_int, F, F, I, F, F, ct.c_int, F, F, F]
kernel.restype = ct.c_int


def models():
    with np.load(META) as z:
        np.testing.assert_array_equal(z["init"], 2160000+np.arange(192))
        assert z["W"].shape == (192, 432)
        return z["W"].astype(float)


def split(w):
    return w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)


def histories(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(2*n+64, 10))
    order = np.argsort(x, axis=1)
    t = order[:, -3:].max(axis=1)
    keep = np.flatnonzero(t < 9)[:n]
    assert len(keep) == n
    x, t = x[keep], t[keep].astype(np.int32)
    x[np.arange(n), t] = -np.inf
    r = np.argsort(x, axis=1)
    a, b, u = (x[np.arange(n), j] for j in r[:, -1:-4:-1].T)
    x[np.arange(n), t] = 0.  # X is never observed by the predictor.
    return x, t, u, a, b, r


def redraw(x, u, r, seed):
    # Preserve both leaders and the fourth-largest input in their original slots.
    v = np.random.default_rng(seed).random((len(x), 6))
    y = x.copy()
    y[np.arange(len(x))[:, None], r[:, 1:7]] = ndtri(v*ndtr(u)[:, None])
    return y


def drive(w, x, t):
    a, r, _ = split(w)
    h = np.zeros((len(x), D))
    for k in range(8):
        h = np.where((k < t[:, None]), np.maximum(h @ r.T + a*x[:, k:k+1], 0), h)
    return h @ r.T


def sweep(w, x, t, u, z, other=None, signs=None):
    extra = (0, z, z) if other is None else (1, other, signs)
    cap = 4
    while True:
        out = np.full((len(t), cap, 2), np.inf)
        n = kernel(len(t), cap, w, x, t, u, z, *extra, out)
        if n <= cap:
            return out[:, :max(n, 1)]
        cap *= 2


def mass(ints, u, cut=None):
    if cut is not None:
        ints = np.minimum(ints, cut[:, None, None])
    s = ndtr(-ints)
    return (s[..., 0]-s[..., 1]).sum(axis=1)/ndtr(-u)


def density(x, u):
    return np.exp(-.5*x*x)/(np.sqrt(2*np.pi)*ndtr(-u))


def borders(ints, u):
    idx, k, side = np.nonzero(np.isfinite(ints) & (ints > u[:, None, None]))
    return idx, side, ints[idx, k, side]


def trace(w, x, t, z, value):
    a, r, o = split(w)
    arrival = z + value[:, None]*a
    h = np.maximum(arrival, 0)
    gates = [arrival]
    for k in range(1, 8):
        p = t+k
        b = h @ r.T + x[np.arange(len(x)), p.clip(max=9), None]*a
        gates.append(b)
        h = np.where(p[:, None] < 10, np.maximum(b, 0), h)
    return h @ o.T, gates


def velocity(w, t, rival, masks):
    a, r, o = split(w)
    g = o[t]-o[rival]
    for k in reversed(range(2, 8)):
        g = np.where(t[:, None]+k < 10, (g*masks[k]) @ r, g)
    receiver = g*masks[1]
    g = (receiver @ r)*(a*masks[0])
    s = g.sum(axis=1)
    v = np.divide(g, s[:, None], out=np.zeros_like(g), where=s[:, None] != 0)
    return v, s, receiver, masks[0]


def chord(w, x, t, z, b, rival, h):
    lo = trace(w, x, t, z, b-h)[1]
    hi = trace(w, x, t, z, b+h)[1]
    masks = []
    for l, r in zip(lo, hi):
        m = np.divide(np.maximum(l, 0)-np.maximum(r, 0), l-r,
                      out=(l > 0).astype(float), where=l != r)
        masks.append(m)
    return velocity(w, t, rival, masks)


def flux(w, x, t, u, z, ints, full=False):
    i, side, b = borders(ints, u)
    inputs = w, x[i], t[i], z[i], b
    logits, gates = trace(*inputs)
    y = logits[np.arange(len(i)), t[i]]
    logits[np.arange(len(i)), t[i]] = -np.inf
    rival = np.argmax(logits, axis=1)
    err = abs(y - logits.max(axis=1))
    masks = [p > 0 for p in gates]
    v, slope, receiver, opened = velocity(w, t[i], rival, masks)
    f = (2*side-1)*density(b, u[i])

    def integrate(values):
        q = np.zeros((2, len(t), D))
        np.add.at(q, (side, i), f[:, None]*values)
        return q

    pieces = integrate(v)
    q = pieces.sum(axis=0)
    if not full:
        return q
    d = direction(extremes(q))[i]
    wi, r, o = split(w)

    def messages(back, gate, s):
        msg = (d*wi*gate) @ r.T
        scale = np.divide(f, s, out=np.zeros_like(s), where=s != 0)
        scores = np.zeros_like(q)
        np.add.at(scores, i, msg*back*scale[:, None])
        return scores

    rows = {"align": messages(receiver, opened, slope),
            "direct": messages((o[t[i]]-o[rival])*masks[1], opened, slope)}
    if full == "dispatch":
        return q, rows["align"]
    sec = {}
    stats = dict(roots=len(i), wrong_slope=np.sum(slope*(2*side-1) >= 0),
                 tie_error=err.max(initial=0.), sum_error=abs(v.sum(1)-1).max(initial=0.))
    for tag, h in (("sec04", .04), ("sec01", .01)):
        vc, sc, back, gate = chord(*inputs, rival, h)
        rows[tag] = messages(back, gate, sc)
        sec[tag] = integrate(vc).sum(axis=0)
        stats["zero_"+tag] = np.count_nonzero(sc == 0.)
    stats["factor_error"] = abs(rows["align"].sum(1)-np.ptp(q, axis=1)).max(initial=0.)
    return q, pieces, sec, rows, stats


def extremes(q):
    i = q.argmax(axis=1)
    j = np.where(E[i] == 0, q, np.inf).argmin(axis=1)
    return np.stack([i, j], axis=1)


def closest(w, z, a, b):
    wi = w[:D]
    th = np.divide(-z, wi, out=np.full_like(z, np.inf), where=wi != 0)
    gamma, _ = pulse(split(w))
    c = int(np.argmin(np.where(wi > 0, np.mean((gamma-1)**2, axis=1), np.inf)))
    assert wi[c] > 0
    first = abs(th-a[:, None]).argmin(axis=1)

    def match(i):
        second = np.where(E[i] == 0, abs(th-b[:, None]), np.inf).argmin(axis=1)
        return np.stack([i, second], axis=1)

    return match(first), match(np.full(len(z), c))


def pairs(n, seed):
    rng = np.random.default_rng(seed)
    i = rng.integers(D, size=n)
    j = rng.integers(D-1, size=n)
    return np.stack((i, j+(i <= j)), axis=1)


def direction(pair, same=False):
    i, j = pair.T
    return E[i] + (1 if same else -1)*E[j]
