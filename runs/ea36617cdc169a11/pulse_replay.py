"""Verify the pulse size and branch order without using the acquisition or editing code."""
from itertools import product

import numpy as np
from az import overlap, tiny
from records import load
from scores import strict


def amount(a, b):
    if min(a, b) == 0:
        return 0.
    lo, hi = 0., min(a, b)
    for _ in range(55):
        x = .5*(lo+hi)
        sep = .5*(np.log((b+x)/(b-x))+np.log((a+x)/(a-x)))
        if sep < .4:
            lo = x
        else:
            hi = x
    return .5*(lo+hi)


def interventions(root, age):
    if age != 8192:
        for i, j in product((1, -1), repeat=2):
            new = root.copy()
            for k, sign in [(0, i), (6, j), (8, j)]:
                v = new[2, k:k+2]
                v += amount(*v)*np.array([-sign, sign])
            yield new
    if age in (2048, 8192):
        for k in (2, 1, 0):
            new = root.copy()
            if k == 0:
                new[2, 2:6] = root[2, 2:6].reshape(2, 2)[::-1, ::-1].ravel()
            else:
                ix = [0, 1, 6, 7, 8, 9]
                new[k, ix] = (1 if k == 2 else -1)*root[k, [i ^ 1 for i in ix]]
            yield new


def one(s, d, row):
    rng = np.random.default_rng([int(s), 3])
    u = np.zeros((1, 3, 10))
    u[0, 0] = tiny.initial(int(s))
    t = 0
    indices = [0]
    err = []
    oriented_err = []
    count = []
    unsupported = []
    raw_diff = []
    y = np.concatenate([d["w"][row], d["swaps"][row]])
    stops = [16384, 18432, 24576, 32768]
    starts = {64: 1, 512: 5, 1024: 9, 2048: 13, 4096: 17, 8192: 24}
    for age in [*starts, *stops]:
        while t < age:
            n = min(400, age-t)
            data = rng.normal(size=(n, 2, 1024))
            overlap.advance(t, u, np.zeros(len(u), np.int32), data, np.zeros(n, np.int32))
            t += n
        if age in starts:
            z = list(interventions(u[0], t))
            u = np.concatenate([u, z])
            indices.extend(range(starts[t], starts[t]+min(len(z), 4)))
            if t == 2048:
                indices.extend([21, 22, 23])
        else:
            assert sorted(indices) == list(range(27))
            w = u[np.argsort(indices), 0]
            r = y[:, stops.index(t)]
            assert np.array_equal(overlap.oriented(w), overlap.oriented(r))
            def leader(w):
                x = np.abs((w[:, 6:8]-w[:, 8:])*w[:, :2])
                return x[:, 0] > x[:, 1]
            good = overlap.oriented(w)
            count.append(good.sum())
            oriented_err.append(np.max(abs(w-r)[good], initial=0.))
            unsupported.append(np.sum(strict(w)[0]!=strict(r)[0]))
            raw_diff.append(np.sum(leader(w)!=leader(r)))
            assert np.array_equal(leader(w)[good], leader(r)[good])
            err.append(np.max(abs(w-r)))
    print("P5 stock + numeric pulse", s, "all 27 arms, max W errors at four taps", *err,
          "global tolerance", "PASS" if max(err)<1.e-7 else "FAIL")
    print("oriented counts", count, "max oriented W errors", *oriented_err,
          "support mismatches", unsupported, "all raw product-order mismatches", raw_diff)
    assert max(oriented_err)<1.e-7 and not any(unsupported)


if __name__ == "__main__":
    d = load("pulse")
    for row, s in enumerate(d["seed"][:4]):
        one(s, d, row)
