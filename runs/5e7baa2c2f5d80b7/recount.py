"""Integer support from slopes and gate values, with no torch or training dependency."""
from pathlib import Path

import numpy as np


def side(w):
    # Scale by a common power of two. On x=s, use t=scale*y so gates are a*t+c.
    ratios = [float(v).as_integer_ratio() for v in w]
    scale = max(q for n, q in ratios)
    a, b, r, u, v, d, o, h, i, j = (n*(scale//q) for n, q in ratios)

    def margin(x, y):
        return (i-o)*max(x, 0)+(j-h)*max(y, 0)

    values = [margin(a, b), margin(-a, -b)]
    for s in (-1, 1):
        x, y = max(s*a, 0), max(s*b, 0)
        c, e = r*x+u*y, v*x+d*y
        values.append(margin(c, e))
        if a:
            values.append(margin(0, (a*e-b*c)*(1 if a > 0 else -1)))
        if b:
            values.append(margin((b*c-a*e)*(1 if b > 0 else -1), 0))
    return (min(values) < 0)-(max(values) > 0) if any(values) else 2


def sides(weights):
    return np.fromiter(map(side, weights.reshape(-1, 10)), np.int8).reshape(weights.shape[:-1])


def select(pred):
    """Closest interval to 1 containing a predicted change, then closest predicted flat."""
    changes = pred[:, 1:] != pred[:, :-1]
    mid = np.arange(1, pred.shape[1])/2
    rows = np.flatnonzero(changes.any(1) & (~changes).any(1))
    target = np.where(changes[rows], abs(mid-1), np.inf).argmin(1)
    sham = np.where(~changes[rows], abs(mid-mid[target, None]), np.inf).argmin(1)
    return rows, target, sham


def recount(path):
    with np.load(path) as z:
        y = sides(z["final"])
        pred = z["pred"][0, :, :8]
        np.testing.assert_array_equal(sides(z["state"][:, 0]), z["meta"][:, 3])
        if "sectors" in z:
            np.testing.assert_array_equal(y, z["sectors"][..., 0])
        print("N", len(y), "strict bilateral counts", (y == 0).sum(0))
        print("L,H, grid changes", (y[:, 0] != y[:, 3]).sum(), (y[:, :7] != y[:, 1:8]).sum(0))
        diff = pred[:, 0] != pred[:, 3]
        observed = y[:, 0] != y[:, 3]
        print("predicted L,H switches, observed there, exact, unflagged switches",
              diff.sum(), observed[diff].sum(), (pred[diff][:, [0, 3]] == y[diff][:, [0, 3]]).all(1).sum(),
              observed[~diff].sum())
        rows, t, s = select(pred)
        print("predicted adjacent target N, changed there, changed sham",
              len(rows), (y[rows, t] != y[rows, t+1]).sum(), (y[rows, s] != y[rows, s+1]).sum())
        print("radial signed grid hits", (pred == y[:, :8]).sum(), "/", pred.size)
        g = z["probe"]
        print("Q signs both, full sign flips, limit hits, Q-only hits",
              (np.sign(g[:, :, 0]) == np.sign(g[:, :, 3])).all(1).sum(),
              (g[:, 0, 4]*g[:, 1, 4] < 0).sum(), (g[:, :, 1]*g[:, :, 4] > 0).sum(),
              (g[:, :, 0]*g[:, :, 4] > 0).sum())


if __name__ == "__main__":
    recount(Path(__file__).with_name("evidence.npz"))
