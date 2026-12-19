"""Exact checks on the stored dyadic weights. Exploratory witnesses, not prevalence estimates."""
from fractions import Fraction

import numpy as np

from az.model import W, load
from discover import minimum
from state import Head, same, small


def rational(w):
    return W(*(np.vectorize(Fraction, otypes=[object])(a) for a in w))


def evaluate(w, words):
    h = np.zeros(len(w.Wi), dtype=object)
    gates = []
    for x in words:
        z = w.Wh @ h + x * w.Wi
        assert all(z != 0)
        gates.append(z > 0)
        h = np.maximum(z, 0)
    return w.Wo @ h, np.stack(gates)


def gradient(w, gates, i, j):
    """Input coefficients of the class i minus class j logit on one fixed route."""
    row = w.Wo[i] - w.Wo[j]
    result = []
    for on in gates[::-1]:
        row = row * on
        result.append(row @ w.Wi)
        row = row @ w.Wh
    return np.array(result[::-1])


def witness(row, i, j):
    w, head = rational(load("example")), Head(rational(small()))
    x = np.array([row, row], dtype=object)
    x[1, 2] -= 1
    assert (x[0] != x[1]).sum() == 1 and len(set(x.ravel())) == 11
    assert np.array_equal(x[0].argsort(), x[1].argsort())
    a, b = head.roll(x[:1, :3]), head.roll(x[1:, :3])
    assert same(a, b)[0] and sorted(a.pos[0]) == [0, 1]
    label = x[0].argsort()[-2]
    assert label in (i, j) and (head.roll(x).pos[:, 1] == label).all()
    (l, g), (r, h) = (evaluate(w, v) for v in x)
    assert np.array_equal(g, h) and g.size == 160
    assert l.argsort()[-2:].tolist() == [j, i] and r.argsort()[-2:].tolist() == [i, j]
    m, n = l[i] - l[j], r[i] - r[j]
    d = gradient(w, g, i, j)
    assert m == d @ x[0] > 0 > n == d @ x[1] and d[2] == m - n
    crossing = x[0].copy()
    crossing[2] -= m / d[2]
    y, mask = evaluate(w, crossing)
    assert np.array_equal(mask, g) and y[i] == y[j] > max(np.delete(y, [i, j]))
    print("EXACT example Hamming=1 earliest t=3 (first two steps retain all inputs), 0-based slots")
    print("x", x.tolist(), "state", a.pos[0].tolist(), a.val[0].tolist(), "label & roll", label,
          "winners", i, j, "changed rank", 1 + (x[0] > x[0, 2]).sum())
    print("same strict gate masks (bit i: neuron i)", (g @ (1 << np.arange(16))).tolist())
    print(f"l{i}-l{j} {float(m):.12f} {float(n):.12f} slope wrt x[2] {float(d[2]):.12f}"
          f" crossing {float(crossing[2]):.12f}")


# Selected by exploratory search for many changes of the last-token winner.
PREFIXES = {
    "example": [7, 13, -28, -77, 12, -109, -115, -38, 11],
    "s0": [23, -35, 25, -110, 31, 26, -82, -61, 27],
    "s1": [2, -34, -36, -44, -5, -3, 3, -6, 1],
    "s2": [-78, 2, -116, 3, -51, -82, -107, 5, -91],
    "s3": [-143, 25, -77, 14, -50, -79, 13, -25, -121],
    "s4": [-109, 53, -21, 47, 56, -13, 54, 14, 57],
}


def independent(rows):
    basis = {}
    for i, row in enumerate(rows):
        for col, vec in basis.items():
            row = row - row[col] * vec
        nz = np.flatnonzero(row)
        if len(nz):
            p = nz[0]
            basis[p] = row / row[p]
            yield i


def regions(w, u):
    """Linear preactivation forms on the prefix route, including the next gates."""
    J = np.zeros((len(w.Wi), len(u)+1), dtype=object)
    for t in range(len(u)+1):
        form = w.Wh @ J
        form[:, t] = w.Wi
        yield form
        J = form * ((form[:, :-1] @ u) > 0)[:, None]


def crossings(w, u, bound):
    *pre, last = regions(w, u)
    offset = last[:, :-1] @ u
    knots = sorted({-bound, bound} | {z for z in -offset / w.Wi if abs(z) < bound})
    eye = np.eye(len(u)+1, dtype=object)
    a, b = np.triu_indices(len(eye), 1)
    fixed = np.vstack([*pre, last, eye, eye[a]-eye[b]])
    for lo, hi in zip(knots, knots[1:]):
        on = (offset + w.Wi * Fraction(lo+hi, 2)) > 0
        scores = w.Wo @ (last * on[:, None])
        intercept, slope = scores[:, :-1] @ u, scores[:, -1]
        for i, j in zip(*np.nonzero(slope[:,None] < slope)):
            z = (intercept[i]-intercept[j]) / (slope[j]-slope[i])
            if not lo < z < hi:
                continue
            other = [k for k in range(len(scores)) if k != i and k != j]
            y = intercept + z * slope
            if not all(y[i] > y[other]):
                continue
            assert y[i] == y[j] and z not in u
            diff = scores[i]-scores[j]
            root = -diff[:-1] / diff[-1]  # last-token switch z = root @ prefix
            assert root @ u == z and all(isinstance(v, Fraction) for v in root)
            # Keep gates, input ranks and the two leading classes strict in a box.
            forms = np.vstack((fixed, scores[i]-scores[other], scores[j]-scores[other]))
            margin = abs(forms[:, :-1] @ u + forms[:, -1] * z)
            change = abs(forms[:, :-1]).sum(1) + abs(forms[:, -1]) * (1 + sum(abs(root)))
            assert min(margin) > 0
            room = (bound - abs(z)) / (1 + sum(abs(root)))
            yield z, int(i), int(j), root, min(room, min(margin / change)) / 2


def certify(name, w, prefix, bound):
    switches = sorted(crossings(rational(w), np.array(prefix, dtype=object), bound))
    basis = list(independent([s[3] for s in switches]))
    assert len(basis) == len(prefix)
    radius = min(switches[i][4] for i in basis)
    power = int(np.floor(np.log2(float(radius))))
    assert Fraction(2)**power <= radius
    condition = np.linalg.cond(np.asarray([switches[i][3] for i in basis], dtype=float))
    print(name, "prefix", prefix, "last |z| <", bound, "strict switches", len(switches),
          "exact rank", len(basis), f"certified infinity radius=2^{power} cond~{condition:.3g}")
    print(" ", " ".join(f"{i}>{j}@{float(z):.8g}" for z, i, j, _, _ in (switches[p] for p in basis)))


if __name__ == "__main__":
    witness([2, 4, -5, -8, 1, -2, 5, 6, -3, 8], 6, 7)
    row = minimum()
    assert row == [4, -2, -4, 0, 2, -1, 1, 3, -3, 5]
    witness(row, 0, 7)
    print("EXPLORATORY rational independence certificates. i>j@z = i to j at last token z.")
    certify("M4,3 s0", small(), [2, 4], 8)
    for name, x in PREFIXES.items():
        assert 3 <= sum(v > 0 for v in x) <= 6 and 9*max(map(abs,x))**2 <= 4*sum(v*v for v in x)
        certify("M16,10 "+name, load(name), x, max(map(abs, x)))
