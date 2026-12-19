"""How often can a finite suffix search certify six independent prefix directions?"""
import argparse
from math import gcd

import numpy as np

from az.model import NAMES, W, load
from measure import rate
from state import run

D, C = 2**64, 2**96  # common dyadic denominators for archived weights, sampled inputs


def integers(a, unit):
    out = np.frompyfunc(int, 1, 1)(a * float(unit))
    assert np.array_equal(out.astype(float) / float(unit), a)
    return out


def candidates(w, x):
    """One candidate per gate interval with different winning endpoints."""
    b = run(w, x) @ w.Wh.T
    knots = np.sort(-b / w.Wi, axis=1).clip(-2, 2)
    z = np.pad(knots, ((0, 0), (1, 1)), constant_values=(-2., 2.))
    winners = (np.maximum(b[:, None, :] + z[:, :, None] * w.Wi, 0) @ w.Wo.T).argmax(2)
    r, t = np.nonzero(np.diff(winners))
    mid = (z[r, t] + z[r, t+1]) / 2
    on = b[r] + mid[:, None]*w.Wi > 0
    return zip(r, winners[r, t], winners[r, t+1], on)


def propagate(w, forms, u, tail=()):
    # forms @ [C*prefix,1] = C*D^t * hidden. Column 6 absorbs suffix constants.
    for t in (range(6, 9) if len(tail) else range(6)):
        forms = w.Wh @ forms
        if t < 6:
            forms[:, t] = w.Wi * D**t
        else:
            forms[:, -1] += w.Wi * (tail[t-6] * D**t)
        z = forms @ u
        assert all(z != 0)
        forms[z < 0] = 0
    return forms


def exact_rank(w, x, choices):
    """Verify gates, slope, input ranks and strict leadership using integers."""
    u = np.append(x[0, :6], 1)
    head = propagate(w, np.zeros((16, 7), dtype=object), u)
    v = w.Wi * D**9
    last_row, basis, skipped = -1, {}, 0
    for r, i, j, on in choices:
        if r != last_row:
            last = w.Wh @ propagate(w, head, u, x[r, 6:])
            offset = last @ u
            last_row = r
        coef = (w.Wo[i] - w.Wo[j]) * on
        num, den = coef @ offset, -(coef @ v)  # root z = num / (C*den)
        if den <= 0 or abs(num) >= 2*C*den:
            skipped += 1
            continue
        pre = offset * den + v * num
        if not np.array_equal(pre > 0, on) or not all(pre != 0):
            skipped += 1
            continue
        logits = w.Wo @ np.maximum(pre, 0)
        assert logits[i] == logits[j]
        if not all(logits[i] > np.delete(logits, [i, j])):
            skipped += 1  # endpoint winners can hide another intervening class
            continue
        assert len(set(x[r])) == 9 and num not in x[r] * den
        row = coef @ last[:, :6]  # dividing by nonzero den leaves rank unchanged
        for col, vec in basis.items():
            row = row * vec[col] - vec * row[col]
            common = gcd(*row)
            if common:
                row //= common
        if any(row):
            basis[np.flatnonzero(row)[0]] = row
            if len(basis) == 6:
                break
    return len(basis), skipped


def measure(name, x):
    w = load(name)
    scaled = W(*(integers(a, D) for a in w))
    stats = [exact_rank(scaled, integers(a, C), candidates(w, a)) for a in x]
    ranks, skipped = np.asarray(stats).T
    print(name, "certified rank>=6", rate(ranks == 6), "rank hist 0..6", np.bincount(ranks, minlength=7),
          "candidate crossings skipped", skipped.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    n, seed = (12, 610519) if args.smoke else (1024, 610511)
    rng = np.random.default_rng(seed)
    x = np.empty((n, 24, 9))
    x[:, :, :6] = rng.normal(size=(n, 1, 6))
    x[:, :, 6:] = rng.normal(size=(n, 24, 3))
    print(f"EXPLORATORY seed {seed}: {n} iid Gaussian prefixes, 24 Gaussian suffix anchors each,"
          " z in (-2,2), pointwise 95% Wilson for success of finite search")
    for name in args.models or NAMES:
        measure(name, x)
