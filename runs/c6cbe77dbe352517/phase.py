"""Prefix transport. Columns are features, rows are trials unless transposed."""
import numpy as np

K = 7
I = np.eye(16)
WAVE = np.arange(1, 4)
ANGLE = 2 * np.pi * WAVE / K
GRID = np.arange(K)[:, None] * ANGLE
F = np.stack([np.cos(GRID), np.sin(GRID)], 2).reshape(K, 6) * np.sqrt(2 / K)


def forward(w, x, h=None):
    a, R, O = w
    if h is None:
        h = np.zeros((len(x), len(a)))
    for t in range(x.shape[1]):
        h = np.maximum(h @ R.T + x[:, t, None] * a, 0)
    return h


def polar(B):
    U, s, V = np.linalg.svd(B, full_matrices=False)
    assert s[-1] > 1e-13 * s[0], s
    return U @ V


def angle_matrix(phi):
    phi = np.broadcast_to(phi, WAVE.shape)
    c, s = np.cos(phi), np.sin(phi)
    r = np.zeros((6, 6))
    k = np.arange(0, 6, 2)
    r[k, k] = r[k+1, k+1] = c
    r[k, k+1], r[k+1, k] = -s, s
    return r


class Geometry:
    def __init__(self, w, x, ridge=1e-6):
        h = forward(w, x[:, :K])
        self.mu = h.mean(axis=0)
        h = h - self.mu
        rms = np.sqrt((h*h).mean(axis=0))
        scales = np.where(rms > 0, rms, np.where(w[0] != 0, abs(w[0]), 1.0))
        z = h / scales
        v, U = np.linalg.eigh(z.T @ z / len(z))
        sd = np.sqrt(v.clip(min=0) + ridge)
        W = (U / sd) @ U.T
        self.white = W / scales
        self.unwhite = scales[:, None] * (U * sd) @ U.T
        self.B = h.T @ x[:, :K] / len(x)
        self.power = np.linalg.norm((self.B @ F / scales[:, None]).reshape(16, 3, 2), axis=(0,2))**2
        self.U = self.use(self.B)
        self.cond = sd[-1] / sd[0]

    def use(self, B):
        return polar(self.white @ B @ F)

    def read(self, h):
        return (h - self.mu) @ self.white.T

    def write(self, q):
        return q @ self.unwhite.T + self.mu


def delta(q, U, mat):
    return ((q @ U) @ (mat - np.eye(len(mat))).T) @ U.T


def length(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))[:, None]


def matched(dx, target):
    mag = length(dx)
    return dx * (length(target) / np.where(mag > 0, mag, 1.0))


def paired(q, U, mat, rng):
    """Plus, minus and two shams. Keep the even part and randomize the odd part."""
    even = delta(q, U, (mat + mat.T) * .5)
    odd = (q @ U) @ ((mat - mat.T) * .5).T @ U.T
    v = rng.normal(size=q.shape)
    v -= (v @ U) @ U.T
    r = q - (q @ U) @ U.T
    r /= np.maximum(length(r), 1e-25)
    v -= np.einsum("ij,ij->i", v, r)[:, None] * r
    sham = matched(v, odd)
    return even + odd, even - odd, even + sham, even - sham


def shift(x, perm):
    y = x.copy()
    y[:, perm] = x[:, :K]
    return y


def target_shift(d):
    return (np.arange(K) + d) % K


def permute_matrix(perm):
    return F[perm].T @ F


def idx(z):
    return z.argmax(axis=1)


def unpack(arr):
    return arr[:16], arr[16:272].reshape(16,16), arr[272:].reshape(10,16)


def run_net(w, x):
    return idx(forward(w, x) @ w[2].T)


def score_changes(c, star, pred, y):
    changed = star != c
    hit = star == pred
    return [hit.mean(), hit[changed].mean(), hit[changed & (star != y)].mean()]


def signed(c, plus, minus):
    return (
        np.sin((plus-c)[:,None]*ANGLE)*(plus<K)[:,None]
        - np.sin((minus-c)[:,None]*ANGLE)*(minus<K)[:,None])*.5
