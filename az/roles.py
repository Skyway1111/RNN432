"""Identify a positive record detector and edit the feedback it receives."""
import numpy as np
from scipy.special import ndtr

from az import field, impulse


def detector(w, x):
    """Smallest activation error against the increase of the nonnegative running maximum."""
    a = w[0]
    units = np.flatnonzero(a > 0)
    if not len(units):
        return -1
    h = field.states(w, x)[0]
    inc = np.diff(np.maximum.accumulate(np.maximum(x, 0), axis=1), axis=1, prepend=0).T
    error = h[1:, :, units]/a[units] - inc[..., None]
    return int(units[np.mean(error**2, axis=(0, 1)).argmin()])


def candidates(w, x):
    """Rank the positive units by opening probability per unit of normalized activity power."""
    a, r, _ = w
    h = field.states(w, x)[0][:-1]
    threshold = -(h @ r.T)/np.where(a > 0, a, 1.)
    p = ndtr(-threshold)
    first = np.exp(-.5*threshold**2)/np.sqrt(2*np.pi) - threshold*p
    second = (p - threshold*first).clip(0)
    score = p.mean((0, 1))/second.mean((0, 1)).clip(1.e-14)
    units = np.flatnonzero(a > 0)
    return units[np.argsort(-score[units], kind="stable")]


def pulse_pair(w, receiver=None):
    """Predict the receiving unit and the strongest incoming contribution from one isolated pulse."""
    a, r, _ = w
    threshold, states = impulse.pulse(w)
    if receiver is None:
        receiver = np.argmin(np.where(a > 0, ((threshold-1)**2).mean(1), np.inf))
        if a[receiver] <= 0:
            return -1, -1
    power = r[receiver]**2 * (states**2).mean(0)
    return int(receiver), int(power.argmax())


def exchange(state, pair):
    """Swap two readout columns in input-normalized units, including the Adam moments."""
    d = 16
    a = state[0, pair]
    if len(pair) != 2 or np.any(a <= 0):
        raise ValueError("expected two positive input weights")
    new = state.copy()
    g = a[::-1]/a
    out = new[:, d*(1+d):].reshape(3, -1, d)
    out[:, :, pair] = out[:, :, pair[::-1]] * np.stack([g, 1/g, 1/g**2])[:, None]
    return new


def last_cut(w, x, c):
    """Remove only R[c,c] at the last input. Compare against the same increment at other diagonals."""
    a, r, o = w
    h = field.states(w, x)[0]
    pre = h[-2] @ r.T + x[:, -1:]*a
    change = np.maximum(0, pre-r[c, c]*h[-2]) - h[-1]
    y = x.argsort(1)[:, -2]
    z = h[-1] @ o.T
    hit = (z.argmax(1) == y).mean()
    edited = np.array([((z + change[:, k, None]*o[:, k]).argmax(1) == y).mean() for k in range(len(a))])
    return np.array([hit, edited[c], np.delete(edited, c).mean()])
