"""Independent raw-weight verification. All inequalities and linear algebra use integers or fractions."""

from fractions import Fraction as Q
from itertools import product

import numpy as np

# Only these nine-token inputs come from f4d9596. No masks, winners or roots imported.
ANCHORS = {
    "example": [7, 13, -28, -77, 12, -109, -115, -38, 11],
    "s0": [23, -35, 25, -110, 31, 26, -82, -61, 27],
    "s1": [2, -34, -36, -44, -5, -3, 3, -6, 1],
    "s2": [-78, 2, -116, 3, -51, -82, -107, 5, -91],
    "s3": [-143, 25, -77, 14, -50, -79, 13, -25, -121],
    "s4": [-109, 53, -21, 47, 56, -13, 54, 14, 57],
}
U = 1 << 48


def integers(arrays):
    scale = max(float(v).as_integer_ratio()[1] for a in arrays for v in a.flat)
    values = [np.frompyfunc(lambda x: int(x * scale), 1, 1)(a) for a in arrays]
    for a, b in zip(arrays, values):
        assert all(Q(v, scale) == float(w) for w, v in zip(a.flat, b.flat))
    wi, wh, wo = values
    return [wi * (scale**t) for t in range(10)], wh, wo


def prefix(w, X):
    # After t tokens, hidden integers are scaled by U * scale**t.
    ins, wh, _ = w
    h = np.zeros((len(X), 16), dtype=object)
    checks = []
    for v, x in zip(ins, X.T):
        a = h @ wh.T + x[:, None] * v
        checks.append(a * np.sign(a[0]))
        h = np.maximum(a, 0)
    return h @ wh.T, checks


def brackets(w, u):
    """Clip each class's winning interval by its nine affine half-space constraints."""
    ins, _, wo = w
    b = prefix(w, u[None])[0][0]
    v = ins[-1]
    limit = max(abs(u))
    cuts = set(u) | {0, -limit, limit}
    cuts.update(t for a, s in zip(b, v) if s and abs(t := Q(-a, s)) < limit)
    pieces = []
    for lo, hi in zip(sorted(cuts), sorted(cuts)[1:]):
        on = b + v * Q(lo + hi, 2) > 0
        intercept, slope = wo @ (b * on), wo @ (v * on)
        for i in range(10):
            left, right = lo, hi
            for j in range(10):
                if j == i:
                    continue
                a, s = intercept[i] - intercept[j], slope[i] - slope[j]
                if s > 0:
                    left = max(left, Q(-a, s))
                elif s < 0:
                    right = min(right, Q(-a, s))
                elif a <= 0:
                    break
            else:
                if left < right:
                    pieces.append((left, right, i))
    pieces.sort()
    assert pieces[0][0] == -limit and pieces[-1][1] == limit
    for (lo, z, i), (z2, hi, j) in zip(pieces, pieces[1:]):
        assert z == z2
        if i != j:
            assert z not in cuts
            a, b = int((lo + z) // 2), int((hi + z) // 2)
            assert lo < a < z < b < hi
            yield i, j, a, b, z


def verify(w, X, pairs):
    h, checks = prefix(w, X)
    ins, _, wo = w
    diffs = []
    for i, j, a, b, z in pairs:
        route = np.sign(h[0] + a * ins[-1])
        perm = np.append(X[0], a).argsort()
        margins, ends = [], []
        for x, winner in ((a, i), (b, j)):
            pre = h + ins[-1] * x
            scores = np.maximum(pre, 0) @ wo.T
            gaps = scores[:, [winner]] - np.delete(scores, winner, axis=1)
            ranks = np.column_stack([X, np.full(len(X), x, dtype=object)])[:, perm]
            checks.extend([route * pre, gaps, np.diff(ranks, axis=1)])
            margins.append(scores[:, i] - scores[:, j])
            ends.append(scores)
        left, right = margins
        assert (left - right == left[0] - right[0]).all()
        assert Q(left[0] * (b - a), left[0] - right[0]) + a == z
        # An outsider could overtake both endpoint winners between them.
        # Test all other classes at the actual moving tie on each vertex.
        tie = ends[1] * left[:, None] - ends[0] * right[:, None]
        assert (tie[:, i] == tie[:, j]).all()
        checks.append(tie[:, [i]] - np.delete(tie, [i, j], axis=1))
        diffs.append((left, right))
    assert all(v.min() > 0 for v in checks)
    return checks, diffs


def invert(rows):
    n = len(rows)
    eye = np.eye(n, dtype=object)
    a = np.column_stack([rows, eye])
    det = Q(1)
    for col in range(n):
        p = next(j for j in range(col, n) if a[j, col])
        if p != col:
            a[[col, p]] = a[[p, col]]
            det = -det
        pivot = a[col, col]
        det *= pivot
        a[col] *= Q(1) / pivot
        for r in range(n):
            if r != col:
                a[r] -= a[col] * a[r, col]
    inv = a[:, n:]
    assert det and (rows @ inv == eye).all()
    return det, inv


def certify(name, arrays):
    w = integers(arrays)
    u = np.array(ANCHORS[name], dtype=object) * U
    pairs = list(brackets(w, u))
    assert len(pairs) == 9
    # Estimate a useful cube from exact coordinate differences, then check every vertex directly.
    eps = 1 << 20
    nearby = np.vstack([u, u + np.eye(9, dtype=object) * eps])
    checks, diffs = verify(w, nearby, pairs)
    vals = np.column_stack(checks)
    slopes = abs(vals[1:] - vals[0]).sum(axis=0)
    safe = min((v * eps - 1) // s for v, s in zip(vals[0], slopes) if s)
    width = 1 << (safe.bit_length() - 1)
    assert width >= eps
    signs = np.array(list(product((-1, 1), repeat=9)), dtype=object)
    vertices = np.vstack([u, u + width * signs])
    _, vertices_diffs = verify(w, vertices, pairs)
    rows = []
    for (_, _, a, b, z), (left, right), ends in zip(pairs, diffs, vertices_diffs):
        for m, all_m in zip((left, right), ends):
            assert (all_m[1:] == m[0] + signs @ (m[1:] - m[0]) * (width // eps)).all()
        row = [Q((f - left[0]) * (b - a), (left[0] - right[0]) * eps) for f in left[1:]]
        assert row @ u == z
        rows.append(row)
    R = np.array(rows, dtype=object)
    det, inverse = invert(R)
    radius = Q(width, max(abs(u)))
    c = Q(1, 6) / abs(inverse).max()
    print(
        name,
        f"prefix={ANCHORS[name]} scale={max(abs(u)) // U} 512 corners PASS",
        f"rank=9 det={float(det):+.7g} radius={float(radius):.6g} c={float(c):.6g}",
        f"c*radius={float(c * radius):.6g} cuts=1..9",
    )
    print(" ", " ".join(f"{i}>{j}@{float(z / max(abs(u))):.9g}" for i, j, _, _, z in pairs))
    return R


if __name__ == "__main__":
    import sys

    with np.load("data/models.npz") as data:
        for name in sys.argv[1:] or ANCHORS:
            certify(name, [data[f"{name}.{k}"] for k in ("Wi", "Wh", "Wo")])
