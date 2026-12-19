"""Repeat the main endpoint via raw ARC logits and cross-check both exact solvers."""
from fractions import Fraction

import numpy as np
from scipy.stats import truncnorm
import torch

from az.model import NAMES, W, load, trace
from certify import PREFIXES, crossings, evaluate, gradient, independent, rational
from frequency import C, D, candidates, exact_rank, integers
from measure import TEST, N, rate
from state import small


def direct(x, w):
    """Advance with the original weights, raw gates and raw logits."""
    n = len(x)
    wi, wh = map(torch.from_numpy, (w.Wi, w.Wh))
    keep = torch.arange(2).expand(n, 2)
    for t in range(2, x.shape[1]):
        idx = torch.cat((keep.sort(1).values, torch.full((n, 1), t)), dim=1)
        q = idx.gather(1, trace(w, x.gather(1, idx))[0].argmax(1, keepdim=True))
        others = idx[idx != q].reshape(n, 2)
        a, b = x.gather(1, others).T
        h = torch.relu(torch.relu(a[:, None] * wi) @ wh.T + b[:, None] * wi)
        token = (-(h @ wh.T) / wi).amax(1)
        scores = trace(w, torch.stack([a, b, token], 1))[0]
        p = others.gather(1, scores[:, :2].argmax(1, keepdim=True))
        keep = torch.cat((p, q), dim=1)
    return torch.cat((keep, x.gather(1, keep)), dim=1)


def recheck():
    w, tiny = load("example"), small()
    x = np.random.default_rng(TEST).standard_normal((N, 10))
    y = x.copy()
    ranks = np.argsort(x[:, :6], axis=1)[:, ::-1]
    upper = x[np.arange(N), ranks[:, 1], None]
    u = np.random.default_rng(610384).uniform(size=(N, 4))
    y[np.arange(N)[:, None], ranks[:, 2:]] = truncnorm.ppf(u, -np.inf, upper)
    x, y = map(torch.from_numpy, (x, y))
    match = (direct(x[:, :6], tiny) == direct(y[:, :6], tiny)).all(1)
    a, ga, _ = trace(w, x)
    b, gb, _ = trace(w, y)
    flips = a.argmax(1) != b.argmax(1)
    order = (x.argsort(1) == y.argsort(1)).all(1)
    gates = ((ga > 0) == (gb > 0)).all((1, 2))
    assert torch.equal(x.argsort(1)[:, -2], y.argsort(1)[:, -2])
    print("RECHECK t=6 original weights via Torch trace, scipy.stats.truncnorm.ppf, same PCG64 seeds")
    for key, subset in (("match", match), ("and fixed order", match & order),
                        ("and fixed gates", match & gates), ("and both", match & order & gates)):
        print(key, rate(flips[subset].numpy()))
    roll = direct(x, tiny)[:, 1] == a.argmax(1)
    print("roll", rate(roll.numpy()))
    assert (match.sum(), flips[match].sum(), roll.sum()) == (62344, 1608, 60067)


def rational_six(w, x):
    rows = []
    for r, i, j, on in candidates(w, x):
        u = np.array(list(map(Fraction, x[r])), dtype=object)
        _, mask = evaluate(w, u)
        d = gradient(w, np.vstack((mask, on)), i, j)
        if d[-1] >= 0:
            continue
        z = -(d[:-1] @ u) / d[-1]
        y, g = evaluate(w, [*u, z])
        if abs(z) < 2 and np.array_equal(g[-1], on) and y[i] == y[j] > max(np.delete(y, [i,j])):
            rows.append(d[:6])
            if len(list(independent(rows))) == 6:
                return 6
    return len(list(independent(rows)))


def check_exact():
    rng = np.random.default_rng(610511)
    x = np.empty((1024, 24, 9))
    x[:, :, :6] = rng.normal(size=(len(x), 1, 6))
    x[:, :, 6:] = rng.normal(size=(len(x), 24, 3))
    for name in NAMES:
        w = load(name)
        a = rational(w)
        prefix = np.array(PREFIXES[name], dtype=object)
        for z, i, j, root, _ in crossings(a, prefix, max(abs(prefix))):
            y, gates = evaluate(a, [*prefix, z])
            assert y[i] == y[j] > max(np.delete(y, [i, j]))
            d = gradient(a, gates, i, j)
            assert d[-1] < 0 and np.array_equal(-d[:-1]/d[-1], root)
        scaled = W(*(integers(v, D) for v in w))
        sample = x[0]
        rank, _ = exact_rank(scaled, integers(sample, C), candidates(w, sample))
        assert rank == rational_six(a, sample)
        print(name, "t=9 all switches direct fractions + reverse gradients OK, t=6 prefix 0 alternate rank", rank)


if __name__ == "__main__":
    recheck()
    check_exact()
