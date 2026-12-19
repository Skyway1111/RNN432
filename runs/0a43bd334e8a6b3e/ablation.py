"""Conditional predictions, independent re-integration and matched orientation changes."""

from hashlib import sha256
import sys

import numpy as np
from scipy.special import ndtr, ndtri

import area, center, balance, rivals
from cohorts import save, read, weights

N = 8
CAP = 900000 * N
LARGE = 120000000


def old_rows():
    g = area.geometry(N)
    return g[g[:, 15] > 0]


def check_sheet(w, t, flag=4, name="wide"):
    z, d, _ = area.solve(w, t, LARGE, flag, True, name)
    assert np.all(z[..., 2] == len(t))
    return d[..., :3].sum(-1)


def predict(w):
    t, _ = center.layout(N)
    z, d, _ = center.compute(w, t, CAP, True)
    full, fin, _ = center.compute(w, t, LARGE, True)
    assert np.min(full[..., 2]) == len(t)
    local = d[..., :3].sum(-1)
    ok = np.isfinite(local)
    assert np.array_equal(ok.sum(-1), z[..., 2])
    allrows = fin[..., :3].sum(-1)
    np.testing.assert_array_equal(local[ok], allrows[ok])
    points = [
        rivals.point_rule(w, N, True, kind)[1].sum(-1) for kind in ("points", "two")
    ]
    fixed = check_sheet(w, t, 1, "sheet")
    old = np.stack([check_sheet(w, old_rows(), i, "sheet") for i in (0, 4, 3, 1)], -1)
    return np.stack([local, allrows, *points, fixed], -1), old


def transverse_id(m, h):
    t = old_rows()
    i, j, k = t[:, 10:13].astype(int).T
    rows = np.arange(len(t))
    A, B, U = ndtr(t[rows[:, None], np.c_[i, j, k]]).T
    Z = t[:, 16]
    center_d = (A - B) / Z
    half = (1 - center_d) * t[:, 15]
    z = (B - U) / (Z * (1 - center_d))
    u = (np.arange(m) + np.random.default_rng([2436600, h]).random((len(t), m))) / m
    d = 1 - np.sqrt(
        (1 - center_d + half)[:, None] ** 2 - 4 * ((1 - center_d) * half)[:, None] * u
    )
    assert np.all(abs(d - center_d[:, None]) <= half[:, None] + 1e-12)
    b = (1 - d) * z[:, None]
    grid = np.repeat(t, m, axis=0)
    r = np.arange(len(grid))
    for slot, values in [(i, b + d), (j, b)]:
        grid[r, np.repeat(slot, m)] = ndtri(U[:, None] + Z[:, None] * values).ravel()
    grid[:, 13:16] = 0
    return grid


def conditional(w, y, old, h):
    t, _ = center.layout(N)
    q = check_sheet(w, t)
    ok = np.isfinite(y[..., 0])
    diff = y - q[..., None]
    sse = (np.where(ok[..., None], diff, 0) ** 2).sum(-2)
    uncapped = np.sum(diff[..., 1:] ** 2, -2)
    maxgap = np.max(abs(diff[..., 1]), -1)
    # Keep exposures and positions fixed, reversing just the order of A and B.
    i, j = t[:, 10:12].astype(int).T
    r = np.arange(len(i))
    other = t.copy()
    other[r, i], other[r, j] = t[r, j], t[r, i]
    other[:, [10, 11]] = t[:, [11, 10]]
    flip = check_sheet(w, other)
    gap = balance.roles(t)[2][:, 1]
    stats = []
    for keep in (gap < 0.04, (gap >= 0.04) & (gap < 0.16), gap >= 0.16):
        one, two = q[..., keep], flip[..., keep]
        avg = (one + two) * 0.5
        joint = np.concatenate((one, two), -1)
        stats.append(
            np.stack(
                [
                    joint.var(-1),
                    avg.var(-1),
                    joint.mean(-1),
                    one.mean(-1),
                    two.mean(-1),
                ],
                -1,
            )
        )
    # Two independent stratified estimates cancel the numerical reference variance.
    strips = []
    for grid in h:
        value = check_sheet(w, grid)
        strips.append(value.reshape(*w.shape[:-1], old.shape[-2], -1).mean(-1))
    old_error = ((old - strips[0][..., None]) * (old - strips[1][..., None])).mean(-2)
    return dict(
        miss=sse,
        num=ok.sum(-1),
        allmiss=uncapped,
        maxgap=maxgap,
        flip=np.stack(stats, -2),
        strip=old_error,
        noise=np.mean((strips[0] - strips[1]) ** 2, -1) * 0.5,
    )


def run(stage):
    quick = stage == "quick"
    if quick:
        from explore import dev

        w = dev(2)[:1]
    else:
        w = weights(0)[:, :, :2]
    tab = [transverse_id(16, h) for h in (0, 1)]
    digests = [sha256(), sha256()]
    result = []
    for b in range(0, len(w), 12):
        part = np.ascontiguousarray(w[b : b + 12])
        y, old = predict(part)
        for a, sha in zip((y, old), digests):
            sha.update(a.tobytes())
        if stage != "lock":
            result.append(conditional(part, y, old, tab))
    hashes = np.array([d.hexdigest() for d in digests])
    print("conditional forecast digests", hashes, flush=True)
    if stage == "lock":
        save("local-lock", sha=hashes)
    elif quick:
        print("dev only", [(k, v.shape) for k, v in result[0].items()])
    else:
        np.testing.assert_array_equal(hashes, read("local-lock")["sha"])
        save("local", **{k: np.concatenate([a[k] for a in result]) for k in result[0]})


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        run(stage)
