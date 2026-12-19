"""All grids are precomputed. Zero perturbation or model information in control placement."""

import ctypes as c
from functools import cache

import numpy as np
from scipy.special import ndtr, ndtri

import area, balance, center, data, layout
from center import HERE, I, P, TMP, U

stagger = data.native(TMP / "stagger.so", "stagger", (P, I, P, I, P, P, P), U)
speed = data.native(TMP / "direct.so", "speed", (P, P, I, P, I, I), I)
audit = data.native(TMP / "direct.so", "audit", (P, P, I, P), I)
gaussian = data.native(TMP / "direct.so", "gaussian", (P, P, I))


@cache
def nodes(n, kind="points"):
    t, _ = center.layout(n)
    fields = np.zeros((len(t), 19))
    size = balance.roles(t)[2]
    fields[:, 1:4] = size
    i, j, k = t[:, 10:13].astype(int).T
    ids = np.arange(len(t))
    bounds = ndtr(np.c_[t[ids, k], t[ids, j], t[ids, i], t[:, 17]])
    np.testing.assert_allclose(
        np.diff(bounds, axis=1), size * t[:, 16, None], atol=1e-14
    )
    m = (1 + (k == 8) + 2 * (k == 9)) if kind == "points" else np.full(len(t), 2)
    fields[:, 0] = m
    u = np.random.default_rng([2436000, n]).random((len(t), 3, 1))
    q = (u + np.arange(5)) / m[:, None, None]
    q = np.where(q < 1, q, 0.5)
    x = ndtri(bounds[:, :3, None] + q * np.diff(bounds, axis=1)[:, :, None])
    fields[:, 4:] = x.reshape(len(t), 15)
    assert np.isfinite(fields).all()
    return fields


def point_rule(w, n, detail=False, kind="points"):
    t, _ = center.layout(n)
    pts = nodes(n, kind)
    out = np.empty((*w.shape[:-1], 3))
    d = np.empty((*w.shape[:-1], len(t), 3)) if detail else None
    assert w.flags.c_contiguous and w.dtype == float and w.shape[-1] == 432
    ns = stagger(
        w.ctypes.data,
        w.size // 432,
        t.ctypes.data,
        len(t),
        pts.ctypes.data,
        out.ctypes.data,
        d.ctypes.data if detail else None,
    )
    assert (out[..., 0] >= 0).all() and (out[..., 0] <= 1).all()
    assert (out[..., 1] <= 900000 * n).all()
    return out, d, ns


@cache
def unpaired(n):
    with np.load(HERE / "indices.npz") as z:
        ix = z[f"primary{n}"]
    rows = []
    for block, index in enumerate(ix):
        t = layout.options(block, scheme="boost")[index[:110], np.arange(110)]
        t[t[:, 12] == 9, 18:] *= 2
        rows.append(t)
    t = np.vstack(rows)
    return t[np.argsort(t[:, 12], kind="stable")]


@cache
def plain(n):
    return layout.build(np.zeros((n, 146), int), scheme="boost")


def profile():
    from explore import dev

    w = dev(3)
    for n in (1, 2, 4, 8):
        t, _ = center.layout(n)
        wide, d, _ = area.solve(w, t, 15000000, 4, True, "wide")
        z, h, _ = center.compute(w, t, 900000 * n, True)
        print(
            n,
            "center",
            z[..., 1].mean(),
            (z[..., 1] - z[..., 3]).mean(),
            "vs FP64",
            np.max(abs(wide[..., 0] - z[..., 0])),
        )
        for name in ("points", "two"):
            p, m, _ = point_rule(w, n, True, name)
            print(
                name,
                n,
                "dense active",
                p[..., 1:].mean((0, 1, 2)),
                p[..., 1].max(),
                "local",
                np.mean((m - d[..., :3]).sum(-1) ** 2),
            )
            np.testing.assert_allclose(
                (m * t[:, 18:21]).sum((-1, -2)) / t[:, -1].sum(), p[..., 0]
            )


if __name__ == "__main__":
    profile()
