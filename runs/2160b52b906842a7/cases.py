"""Independent CPU implementation. Axes after the sample index are (H,L), (original,swapped)."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.special import ndtri, xlogy

from bound import bounds

NATURAL, TEST, REPEAT, CAL = 131072, 32768, 16384, 8192
CUTS = [(3, 2), (10, 9), (10, 7)]
DATA = Path("data")
O = np.array([1., -1.])[None, None, :, None]
T = np.array([1., -1.])[None, :, None]


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def base(n, k):
    return 471000 + 100 * n + k


def estimate(x, w=1):
    """Paired ratio SE over independent prefix clusters."""
    w = np.asarray(w)
    mu = np.mean(w * x) / np.mean(w)
    return mu, np.std(w * (x - mu), ddof=1) / (np.mean(w) * np.sqrt(len(x)))


def ci(x, w=1):
    mu, se = estimate(x, w)
    return f"{mu:.5f}[{mu-1.96*se:.5f},{mu+1.96*se:.5f}]"


def portion(a, b, w):
    den = np.mean(w * b)
    mu = np.mean(w * a) / den
    se = np.std(w * (a - mu * b), ddof=1) / (abs(den) * np.sqrt(len(a)))
    return f"{mu:.4f}[{mu-1.96*se:.4f},{mu+1.96*se:.4f}]"


def vector(x):
    return "(" + ",".join(f"{a:.5f}" for a in x) + ")"


class Model(NamedTuple):
    wi: np.ndarray
    wh: np.ndarray
    wo: np.ndarray

    def forward(self, x):
        h = np.zeros((x.size // x.shape[-1], self.wi.size))
        for v in x.reshape(len(h), -1).T:
            h = np.maximum(h @ self.wh.T + np.outer(v, self.wi), 0)
        return h.reshape(*x.shape[:-1], self.wi.size)

    def scores(self, k):
        sd = self.wo[:k].std(0)
        return dict(prod=np.abs(self.wi) * sd, out=sd, inp=np.abs(self.wi),
                    path=sd * np.linalg.norm(self.wh * self.wi, axis=1))


def models(n, steps=30):
    if n == 10 and steps == 30:
        with np.load(DATA / "models.npz") as z:
            yield "example", Model(*(z[f"example.{m}"] for m in ("Wi", "Wh", "Wo")))
    with np.load(DATA / ("small.npz" if n == 3 else "checkpoints.npz")) as z:
        for j in range(5):
            name = f"s{j}.{2**steps}"
            yield f"s{j}", Model(*(z[f"{name}.{m}"] for m in ("Wi", "Wh", "Wo")))


def hashes():
    for name in ("small", "checkpoints", "models"):
        file = DATA / f"{name}.npz"
        print(file, sha256(file.read_bytes()).hexdigest())


def split(q, k):
    """Top positions and conditional old-label branch masses in quantile coordinates."""
    r = np.arange(len(q))
    a, b = q[:, :k].argsort()[:, -2:][:, ::-1].T
    m, s = q[r, a], q[r, b]
    u = q.shape[1] - k
    return r, a, b, m, s, u * (1 - m) * m**(u - 1), s**u


def ordinary(n, k, size, seed):
    q = rng(seed).random((size, n))
    r, a, b, m, s, H, L = split(q, k)
    y = q.argsort()[:, -2]
    suffix = y >= k
    h = ((q[:, k:] > m[:, None]).sum(axis=1) == 1)
    l = q[:, k:].max(1) < s
    assert np.array_equal(np.where(h, a, np.where(l, b, -1)), np.where(suffix, -1, y))
    # Earlier intercepts use no suffix information. Only the later rows get a veto.
    fixed = np.full_like(q, -5.)
    fixed[r, np.where(H >= L, a, b)] = 2.
    slopes = (np.arange(k) + 1) / (k + 1)
    f = fixed.copy()
    good = a > b
    f[r[good], a[good]] = ((slopes[b] - slopes[a]) * (m + s) / 2)[good]
    f[r[good], b[good]] = 0.
    additive = f.copy()
    additive[:, :k] += q[:, k:].max(1, keepdims=True) * slopes
    for score in (fixed, additive):
        score[r[suffix], y[suffix]] = 4.
        assert np.all((score == score.max(1)[:, None]).sum(1) == 1)
    miss = (h & (H < L)) | (l & (H >= L))
    assert np.array_equal(fixed.argmax(1) != y, miss)
    assert np.array_equal(additive.argmax(1) != y, miss & ~good)
    # Contextual priority selects the smaller old index unless a suffix joins the tie.
    # The first suffix score is 1 when it wins, 0 to choose the larger old, -1 otherwise.
    leak = np.full_like(q, -1.)
    leak[r, a] = leak[r, b] = 0.
    leak[r[~suffix], k] = np.where(y == np.maximum(a, b), 0., -1.)[~suffix]
    leak[r[suffix], y[suffix]] = 1.
    tied = leak == leak.max(axis=1, keepdims=True)
    chosen = np.where(tied.sum(1) == 3, k - 1 - tied[:, :k][:, ::-1].argmax(1), leak.argmax(1))
    assert np.array_equal(chosen, y)
    D = float(bounds(n, k)[0])
    entropy = xlogy(H, (H + L) / H) + xlogy(L, (H + L) / L)
    print(f"ordinary n={n} k={k} N={size} seed={seed} D={D:.12f}",
          "fixed/add errors", ci(miss), ci(miss & ~good), "variable-tie errors=0",
          "add CE inf", ci(entropy), "E H,L", ci(H), ci(L))
    return ndtri(q), y, h, l


@dataclass
class Cases:
    x: np.ndarray
    y: np.ndarray
    a: np.ndarray
    b: np.ndarray
    mass: np.ndarray
    k: int

    @property
    def w(self):
        return self.mass.min(1)

    def take(self, key):
        return Cases(self.x[key], self.y[key], self.a[key], self.b[key], self.mass[key], self.k)

    def pair(self, z):
        r = np.arange(len(z))
        return z[r, ..., self.a] - z[r, ..., self.b]

    def swap(self, delta):
        r = np.arange(len(delta))
        s = delta.copy()
        s[r, :, self.a], s[r, :, self.b] = delta[r, :, self.b], delta[r, :, self.a]
        return s


def quartets(n, k, size, seed, repeats=1):
    random = rng(seed)
    q = np.empty((size, n))
    q[:, :k] = random.random((size, k))
    _, a, b, m, s, H, L = split(q, k)
    r = np.arange(size * repeats)
    prefix, a, b, m, s, H, L = (np.repeat(v, repeats, axis=0) for v in (q[:, :k], a, b, m, s, H, L))
    high = m[:, None] * random.random((len(r), n - k))
    high[r, random.integers(0, n - k, len(r))] = m + (1 - m) * random.random(len(r))
    low = s[:, None] * random.random((len(r), n - k))
    x = np.empty((len(r), 2, 2, n))
    x[:, :, :, :k] = prefix[:, None, None, :]
    x[r, :, 1, a], x[r, :, 1, b] = s[:, None], m[:, None]
    x[:, :, :, k:] = np.stack((high, low), axis=1)[:, :, None, :]
    y = np.stack((a, b, b, a), 1).reshape(-1, 2, 2)
    x = ndtri(x)
    assert np.isfinite(x).all() and np.array_equal(x.argsort()[..., -2], y)
    return Cases(x, y, a, b, np.column_stack((H, L)), k)
