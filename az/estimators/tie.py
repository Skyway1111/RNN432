"""Project the seven lower inputs along the tie margin, then integrate the runner-up exactly."""

from functools import lru_cache

import numpy as np
import torch as th
from scipy.special import betaincinv, ndtr, ndtri

from az.estimators.gauss_margin import DEV, FAMS, FREE, Q
from az.estimators.sline import ndtr_diff

P, _, R = np.array(FAMS).T
F = np.arange(len(FAMS))


def sensitivities(w):
    """Derivative of logit[q] - logit[r] at a typical S = T tie, restricted to the seven lower positions."""
    wi, wh, wo = w
    t = 0.65
    x = np.full((720, 10), -np.exp(-t * t / 2) / (np.sqrt(2 * np.pi) * ndtr(t)))
    x[F, P], x[F, Q], x[F, R] = 1.55, t, t
    h = np.zeros((720, 16))
    masks = []
    for u in x.T:
        h = np.maximum(h @ wh.T + u[:, None] * wi, 0)
        masks.append(h > 0)
    d = wo[Q] - wo[R]
    for j in reversed(range(10)):
        d *= masks[j]
        x[:, j] = d @ wi
        d = d @ wh
    return x[F[:, None], FREE].reshape(90, 8, 7)


@lru_cache(maxsize=1)
def rule(n):
    """Cubic rule per panel pooled over the eight choices of r. Build seven orthogonal contrasts per (p,q)."""
    if n < 2:
        raise ValueError("Tie projection needs at least two panels per axis for nonzero variance")
    f, i, j = np.indices((720, n, n)).reshape(3, -1)
    k = (f + P[f] + Q[f] + i + j) % 8
    nodes = 0.5 + np.arange(-7, 8, 2) / (2 * np.sqrt(63))
    u, v = nodes[k], nodes[[5, 0, 6, 3, 4, 1, 7, 2]][k]
    u = (i + np.where((P[f] + i + j) % 2, u, 1 - u)) / n
    v = (j + np.where((Q[f] + i) % 2, v, 1 - v)) / n
    a = betaincinv(8, 3, u**1.25)
    t, m = ndtri(a), ndtri(a + (1 - a) * v**0.75)
    mass = (u**0.25 * np.sqrt(v)).reshape(720, -1)
    mass /= mass.sum(1, keepdims=True)

    size = 8 * n * n
    freq = 1 + (np.arange(90)[:, None, None] + np.arange(1, 8) ** 2) * n % (size - 1)
    basis = np.cos(np.pi * ((np.arange(size) + 0.5) / size)[:, None] * freq)
    s = np.sqrt(mass.reshape(90, size, 1) / 8)
    c = np.stack([np.ones_like(t), t, m], -1).reshape(90, size, 3)
    b = np.linalg.qr(s * c)[0]
    z = s * basis
    frame = np.linalg.qr(z - b @ (b.transpose(0, 2, 1) @ z))[0] / s
    return f, a, t, m, mass, frame


def project(g, mass, frame):
    """Orient the contrasts by tie sensitivity. Match the linearized margin's mean and variance within each family."""
    z = frame
    if g is not None:
        _, axes = np.linalg.eigh(g.transpose(0, 2, 1) @ g)
        axes = axes.transpose(0, 2, 1)[:, ::-1]
        pivot = np.take_along_axis(axes, abs(axes).argmax(-1, keepdims=True), -1)
        z = frame @ np.where(pivot < 0, -axes, axes)
    # Monotone transport to normal marginals, then recenter within r.
    order = z.argsort(1)
    w = np.take_along_axis(mass.reshape(90, -1, 1) / 8, order, 1)
    y = ndtri(w.cumsum(1) - 0.5 * w)
    z = np.empty_like(y)
    np.put_along_axis(z, order, y, 1)
    z = z.reshape(720, -1, 7)
    w = mass[..., None]
    z -= (w * z).sum(1, keepdims=True)
    z /= np.sqrt((w * z * z).sum(1, keepdims=True))
    if g is None:
        return z
    d = g.reshape(720, 1, 7)
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-14)
    dot = (z * d).sum(-1, keepdims=True)
    scale = np.sqrt((w * dot * dot).sum(1, keepdims=True))
    return z + (dot / np.maximum(scale, 1e-14) - dot) * d


def lines(w, n, *, orient=True):
    f, a, t, m, mass, frame = rule(n)
    g = sensitivities(w) if orient else None
    z = project(g, mass, frame).reshape(-1, 7)
    x = np.zeros((len(f), 10))
    row = np.arange(len(f))
    x[row[:, None], FREE[f]] = ndtri(ndtr(z) * a[:, None])
    x[row, P[f]], x[row, R[f]] = m, t
    return x, Q[f], t, m, mass.ravel() / 720


def integrate(w, x, q, t, m):
    """Carry each knot once. Between consecutive knots on a line the hidden state is affine in S."""
    wi, wh, wo, x, q, t, m = (th.as_tensor(a, device=DEV) for a in (*w, x, q, t, m))
    line = th.arange(len(x), device=DEV)
    h = x.new_zeros((len(x), 16))
    s = t
    ops = 0
    for j in range(10):
        # Each line starts as a point and acquires its second endpoint when S arrives.
        a = h @ wh.T
        ops += len(h) * 256
        idx, right = th.stack([th.ones_like(line, dtype=th.bool), q[line] == j], 1).nonzero(as_tuple=True)
        line = line[idx]
        s = th.where(right.bool(), m[line], s[idx])
        y = th.where(q[line] == j, s, x[line, j])
        a = a[idx] + y[:, None] * wi
        ops += len(a) * 16

        left = (line[1:] == line[:-1]).nonzero().flatten()
        lo, hi = a[left], a[left + 1]
        r = lo / (lo - hi)
        cuts = th.where((r > 0) & (r < 1), r, th.inf).sort(1).values
        seg, k = (cuts < th.inf).nonzero(as_tuple=True)
        pos, frac = left[seg], cuts[seg, k]
        ops += len(left) * (2 * 16 + 64) + len(pos) * (2 * 17 + 1)
        # Insert sorted crossings after their left endpoints.
        new = pos + 1 + th.arange(len(pos), device=DEV)
        old = th.ones(len(line) + len(pos), dtype=th.bool, device=DEV)
        old[new] = False
        parent = old.long().cumsum(0) - 1
        h, u = a[parent], s[parent]
        h[new] = th.lerp(a[pos], a[pos + 1], frac[:, None])
        u[new] = th.lerp(s[pos], s[pos + 1], frac)
        h, s, line = h.relu_(), u, line[parent]

    logits = h @ wo.T
    margin = logits - logits.gather(1, q[line, None])
    left = (line[1:] == line[:-1]).nonzero().flatten()
    a, b = margin[left], margin[left + 1]
    r = a / (a - b)
    lo = th.where(a > 0, r, 0.0).amax(1)
    hi = th.where(b > 0, r, 1.0).amin(1)
    tied = (a == 0) & (b == 0) & (th.arange(10, device=DEV) < q[line[left], None])
    good = ~(((a > 0) & (b > 0)) | tied).any(1) & (lo < hi)
    low, high = s[left], s[left + 1]
    mass = ndtr_diff(th.lerp(low, high, lo.clamp(0, 1)), th.lerp(low, high, hi.clamp(0, 1)))
    out = th.zeros_like(t).index_add_(0, line[left], th.where(good, mass, 0.0))
    ops += len(h) * 170 + len(left) * 70 + len(t) * 22
    return (out / ndtr_diff(t, m)).cpu().numpy(), ops


# Charge even the cached rule. Cost breakdown in research/angles/tie.md.
SETUP = 720 * 9000
RULE = 1100
PROJECT = 350


def solve(w, n, *, orient=True, reference=None):
    *data, weight = lines(w if reference is None else reference, n, orient=orient)
    ops = len(weight) * (RULE + (PROJECT if orient else PROJECT - 100)) + (SETUP if orient else 0)
    result = 0.0
    for start in range(0, len(weight), 32768):
        part = slice(start, start + 32768)
        p, cost = integrate(w, *(x[part] for x in data))
        result += weight[part] @ p
        ops += cost
    return float(result), ops


def estimate(w, budget):
    """Select by typical cost. Return actual work, which depends on the number of gate switches."""
    n = max(3, int(np.sqrt(max(0, budget - SETUP) / (720 * 15500))))
    return solve(w, n)
