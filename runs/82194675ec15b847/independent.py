"""Separate forward, rank and posterior calculations on new draws."""
import sys

import numpy as np
from scipy.special import ndtr
from az.panel import choices

import audit


def delta(x, k):
    left = 10-k
    b, a = x[:, :k].argsort(1)[:, -2:].T
    i = np.arange(len(x))
    m, s = ndtr(x[i, a]), ndtr(x[i, b])
    jump = m**(left-2)*(1-left*(1-m))
    v = ((x[:, k] > x[i, a])-(1-m))*jump - ((x[:, k] < x[i, b])-s)*s**(left-1)
    return a, b, v


def direct(ws, n, seed):
    x = np.random.default_rng(seed).standard_normal((n, 10))
    chosen, target = choices(ws, x)
    np.testing.assert_array_equal(target, x.argsort(1)[:, -2])
    terms = []
    for k in range(2, 10):
        a, b, v = delta(x, k)
        terms.append(((chosen == a)*v-(chosen == b)*v).mean(1)/2)
    return dict(hit=(target == chosen).mean(1), steps=np.stack(terms, 1))


def switches(ws, n, seed):
    x, donor = np.random.default_rng(seed).standard_normal((2, n, 10))
    c, label = choices(ws, x)
    rows = np.arange(n)
    out = []
    for k in range(2, 10):
        redrawn = x.copy()
        redrawn[:, k] = donor[:, k]
        a, b, first = delta(x, k)
        diff = first-delta(redrawn, k)[2]
        transpose = np.stack([x, redrawn])
        transpose[:, rows, a], transpose[:, rows, b] = transpose[:, rows, b], transpose[:, rows, a]
        q, other = choices(ws, redrawn)
        swapped, targets = choices(ws, transpose.reshape(-1, 10))
        all_swapped = (swapped == targets).reshape(len(ws), 2, n).all(1)
        ab = (c == a) & (q == b)
        ba = (c == b) & (q == a)
        switched = diff*(ab*1.-ba)/2
        correct = switched*((c == label) & (q == other))
        out.append(np.array([switched.mean(1), correct.mean(1), (correct*all_swapped).mean(1)]).T)
    return np.stack(out, 1)


def check():
    rng = np.random.default_rng(5120005)
    x = rng.normal(size=(4096, 10))
    u = ndtr(x)
    residual = []
    for k in audit.RANGE:
        before, after = audit.leaders(u, k), audit.leaders(u, k+1)
        a, b, v = delta(x, k)
        np.testing.assert_array_equal(before[:2], np.stack((a, b)))
        residual.append(np.max(abs(audit.innovation(before, after)-v)))
    assert max(residual) < 3e-15
    print("Posterior vs jump max abs", max(residual))
    w = rng.normal(size=(2, 432))*.25
    for g in ("synthetic", "A", "B"):
        if g != "synthetic":
            w = audit.cohort(g)[1][0]
        c, tie = audit.predict(w, x)
        np.testing.assert_array_equal(c, choices(w, x)[0])
        first = audit.ordinary(w, len(x), 5120006)
        second = direct(w, len(x), 5120006)
        np.testing.assert_array_equal(first["direct"][:, 0], second["hit"])
        np.testing.assert_allclose(first["steps"], second["steps"], atol=2e-14)
        a = audit.twins(w, len(x), 5120007)[:, 0][:, :, [1, 3, 6]]
        b = switches(w, len(x), 5120007)
        np.testing.assert_allclose(a, b, atol=2e-14)
        print(g, "NumPy vs SIMD 2x4096 choices exact, ties", tie.sum(),
              "max |V| difference", abs(first["steps"]-second["steps"]).max(),
              "max |X,C,C4| difference", abs(a-b).max())


def repeat(ws, idx):
    seed = 5126100+idx
    return dict(**direct(ws, 65536, seed), twin=switches(ws, 16384, seed))


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        audit.execute(sys.argv[1], repeat, "repeat")
