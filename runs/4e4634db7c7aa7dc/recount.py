"""Fast exact support recount of the committed endpoints. Needs only NumPy."""
from pathlib import Path

import numpy as np


def label(w):
    ratios = [float(x).as_integer_ratio() for x in w]
    scale = max(q for _, q in ratios)
    a, b, r, s, u, v, c, d, e, f = (p*(scale//q) for p, q in ratios)
    p, q = e-c, f-d

    def margin(x, y):
        return p*max(0, x)+q*max(0, y)

    # On each half-plane use t=scale*y/|x|. The two gate lines are a*t+i, b*t+j.
    # Each piece is linear. Check knots and tail slopes. Flat tails inherit the knot.
    values = [margin(a, b), margin(-a, -b)]
    for sign in (-1, 1):
        h, k = max(0, sign*a), max(0, sign*b)
        i, j = r*h+s*k, u*h+v*k
        values.append(margin(i, j))
        if a:
            values.append(margin(0, (a*j-b*i)*(1 if a > 0 else -1)))
        if b:
            values.append(margin((b*i-a*j)*(1 if b > 0 else -1), 0))
    return (min(values) < 0)-(max(values) > 0) if any(values) else 2


def labels(weights):
    return np.fromiter(map(label, weights.reshape(-1, 10)), dtype=np.int8).reshape(weights.shape[:-1])


def recount():
    root = Path(__file__).resolve().parent
    seed, F, H = np.loadtxt(root/'forecasts.csv', usecols=(0, 1, 2), delimiter=',', skiprows=1, dtype=int).T
    G = F != H
    with np.load(root/'endpoints.npz') as z:
        np.testing.assert_array_equal(seed, z['seeds'])
        arms = labels(z['main'])
        U, D = arms[:, :2].T
        hit = (U == F) & (D == H)
        switch = U != D
        print('U correct, D correct, N', sum(U == F), sum(D == H), len(U))
        print('G matches, switches, n', sum(hit & G), sum(switch & G), G.sum())
        print('agreement switches, n', sum(switch & ~G), sum(~G))
        print('G exact hits U D P J+ J- M N L', np.sum((G & (U == F))[:, None] & (arms == H[:, None]), axis=0))
        print('D net bilateral', sum(D == 0)-sum(U == 0))
        idx = np.searchsorted(seed, z['subset'])
        alt = labels(z['extra']).reshape(len(idx), 3, 2)
        want = G[idx] & switch[idx]
        retained = np.all(alt == arms[idx, None, :2], axis=2)
        print('G switches retained swap reset alternate, of', retained[want].sum(0), want.sum())
        idx = np.searchsorted(seed, z['local_seeds'])
        target = labels(z['local'])
        print('local hits j k k+ k-', ((target == H[idx, None]) & (U[idx] == F[idx])[:, None]).sum(0))
        idx = np.searchsorted(seed, z['restore_seeds'])
        forks = labels(z['restore']).reshape(len(idx), 3, 2)
        print('clear m, m+Wi v, both fresh clock, matches', np.sum(
            (F[idx, None] == forks[:, :, 0]) & (H[idx, None] == forks[:, :, 1]), axis=0))
        idx = np.searchsorted(seed, z['extended_seeds'])
        final = labels(z['extended'])
        print('full U,D changes, of', (final != arms[idx, :2]).sum(0), len(idx))


if __name__ == '__main__':
    recount()
