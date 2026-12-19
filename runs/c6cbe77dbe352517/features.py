"""Lag and rank frames estimated without observing the outcome of any edit."""
import numpy as np

from az.gauss import relu_moments
from phase import K, F, Geometry, forward, length, matched, polar

CYCLE = np.array([1, 3, 5, 2, 0, 6, 4])


def joint(B, A):
    return polar(np.hstack([m / np.linalg.norm(m) for m in (B, A)]))


def gaussian_basis(w):
    a, R, _ = w
    mu, cov = np.zeros(16), np.zeros_like(R)
    B = np.zeros((16, K))
    for j in range(K):
        mu, cov, p = relu_moments(R @ mu, R @ cov @ R.T + np.outer(a, a))
        B = R @ B
        B[:, j] = a
        B *= p[:, None]
    return B


def spectral(R):
    """Right and biorthogonal left eigenvectors. Positive-imaginary modes by modulus."""
    lam, V = np.linalg.eig(R)
    inv = np.linalg.inv(V)
    return [(lam[j], V[:, j], inv[j]) for j in np.argsort(-abs(lam)) if lam[j].imag > 1e-8]


def raw_step(h, frame, d, mode):
    ev, r, l = mode
    coeff = (h - frame.mu) @ l
    dx = 2 * np.real(coeff[:, None] * ((np.exp(-1j * d * np.angle(ev)) - 1) * r))
    return dx @ frame.white.T


class Frame(Geometry):
    def __init__(self, w, x, seed):
        super().__init__(w, x)
        a, R, O = w
        z = x[:, :K]
        h = forward(w, z)
        q = self.read(h)
        i, j = np.argsort(-z, axis=1).T[:2]
        self.V = joint(q.T @ F[i], q.T @ F[j])
        self.two_moments = joint(q.T @ z @ F, q.T @ (z*z) @ F)
        rng = np.random.default_rng(seed)
        Q, T = np.linalg.qr(rng.normal(size=(12, 12)))
        self.haar = self.V @ (Q * np.sign(np.diag(T)))
        self.gaussian = self.use(gaussian_basis(w))
        B = np.zeros_like(self.B)
        for t in range(K):
            B = R @ B
            B[:, t] = a
            B *= .5
        self.half = self.use(B)
        self.raw = spectral(R)
        self.head = polar(self.unwhite.T @ O[:K].T @ F)
        # Linear regression of natural prefix logits on the actual whitened state.
        Z = forward(w, x[:, K:], h) @ O[:K].T @ F
        self.readback = polar(q.T @ Z)
        self.condV = np.linalg.cond(q.T @ np.hstack([F[i], F[j]]))


def swaps(q, donor, U):
    """Retain each radius, each angle, neither, or turn the opposite way."""
    a = (q @ U).reshape(len(q), -1, 2)
    b = (donor @ U).reshape(a.shape)
    la = np.linalg.norm(a, axis=2, keepdims=True)
    lb = np.linalg.norm(b, axis=2, keepdims=True)
    valid = (la > 1e-14) & (lb > 1e-14)
    phase = np.where(valid, b * (la / lb.clip(min=1e-14)), a)
    amplitude = np.where(valid, a * (lb / la.clip(min=1e-14)), a)
    reverse = 2 * ((a * phase).sum(2, keepdims=True) / (la*la).clip(min=1e-28)) * a - phase
    reverse = np.where(valid, reverse, a)
    return [(z-a).reshape(len(q), -1) @ U.T for z in (phase, amplitude, b, reverse)]


def same_arc(q, U, dx, target):
    """Match chord length and total radius in U, retaining the comparator's tangent."""
    u = (q @ U) @ U.T
    rad = length(u).clip(min=1e-15)
    axis = u / rad
    tangent = dx - (dx * axis).sum(1, keepdims=True) * axis
    c = 1 - .5 * (length(target) / rad)**2
    s = np.sqrt(np.maximum(1 - c*c, 0))
    return (c-1)*u + rad*s*tangent/length(tangent).clip(min=1e-15)
