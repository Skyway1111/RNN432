"""Find units that settle into one of two states among the twins of one start."""
from common import *


def split(x):
    """Best two-group cut of x (n,) and its pooled separation d'."""
    s = np.sort(np.asarray(x, float))
    n, c = len(s), np.cumsum(s)
    k = np.arange(1, n)
    b = (k * (n - k) / n**2) * (c[k - 1] / k - (c[-1] - c[k - 1]) / (n - k)) ** 2
    i = int(b.argmax())
    cut, inside = (s[i] + s[i + 1]) / 2, max(s.var() - b[i], 1e-12)
    return cut, float(np.sqrt(b[i] / (k[i] * (n - k[i]) / n**2) / inside)), i + 1


def null(n, q=99.9, draws=4000):
    g = np.random.default_rng(5805000 + n)
    return float(np.percentile([split(g.standard_normal(n))[1] for _ in range(draws)], q))


def forks(W, least=4, gap=0.2, bar=None):
    """Units whose input weight falls in two groups at this age: {unit: side of every network}, True for the larger weight."""
    bar = bar or null(len(W))
    out = {}
    for i in range(16):
        x = W[:, i].astype(float)
        cut, d, low = split(x)
        hi = x > cut
        if d > bar and min(low, len(x) - low) >= least and x[hi].mean() - x[~hi].mean() > gap:
            out[i] = hi
    return out
