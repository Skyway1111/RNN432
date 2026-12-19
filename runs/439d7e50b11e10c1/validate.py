"""Alternate evaluations on an excluded smoke seed."""

import numpy as np
from scipy.special import ndtr

from curves import load, NAMES, Model, KERNEL, redraw, task
from compact import brute
from spectra import gradients
from proof import ANCHORS


def explicit(w, b, owner):
    # All line intersections inside each gate slab. Omit tails with total mass < 3e-19.
    wi, wh, wo = (a.astype(np.longdouble) for a in w)
    limits = np.unique(np.clip(np.r_[-9, 9, -owner / wi], -9, 9))
    p, y = [], []
    for a, d in zip(limits, limits[1:]):
        on = owner + wi * ((a + d) / 2) > 0
        bias, slopes = wo @ (on * b), wo @ (on * wi)
        i, j = np.nonzero(slopes[:, None] > slopes)
        z = (bias[j] - bias[i]) / (slopes[i] - slopes[j])
        z = np.unique(np.r_[a, z[(z > a) & (z < d)], d])
        samples = (z[:-1] + z[1:]) / 2
        classes = (bias + samples[:, None] * slopes).argmax(axis=1)
        for cls, end in zip(classes, z[1:]):
            if not len(y) or cls != y[-1]:
                p.append(end)
                y.append(cls)
            p[-1] = end
    return ndtr(np.array(p, float)), np.array(y)


def disagreement(p, y, q, v):
    knots = np.unique(np.r_[0, p, q, 1])
    left = knots[:-1]
    return np.diff(knots)[
        y[np.searchsorted(p, left, side="right")] != v[np.searchsorted(q, left, side="right")]
    ].sum()


def partition_check(curve):
    # Brute-force all set partitions on eight objects, including the four-cell optimum.
    p, y, _ = curve
    z = np.unique(np.r_[0, p[:8].ravel(), 1])
    ids = np.stack([b[a.searchsorted(z[:-1], side="right")] for a, b in zip(p[:8], y[:8])])
    cache = {}

    def cost(cell):
        if cell not in cache:
            votes = np.eye(10)[ids[list(cell)]].sum(axis=0)
            cache[cell] = (len(cell) - votes.max(axis=1)) @ np.diff(z) / 8
        return cache[cell]

    def partitions(n):
        if n == 0:
            yield ()
        else:
            for cells in partitions(n - 1):
                yield cells + ((n - 1,),)
                for i, cell in enumerate(cells):
                    yield cells[:i] + (cell + (n - 1,),) + cells[i + 1 :]

    best = np.ones(9)
    for cells in partitions(8):
        best[len(cells)] = min(best[len(cells)], sum(map(cost, cells)))
    exact = np.minimum.accumulate(best)[[1, 2, 4]]
    np.testing.assert_allclose(exact, curve.partitions()[0, :3], atol=1e-13)
    np.testing.assert_allclose(exact[:2], curve.partitions(test=False)[0], atol=1e-13)


def coverage_check(c):
    p, y = c.p[:128], c.y[:128]
    z = np.unique(np.r_[0, p.ravel(), 1])
    ids = np.stack([b[a.searchsorted(z[:-1], side="right")] for a, b in zip(p, y)])
    dist = (ids[:, None, :] != ids[None, :64, :]) @ np.diff(z)
    peak = np.sort(np.eye(10)[ids].mean(axis=0), axis=1)[:, ::-1].cumsum(axis=1)
    bounds = np.diff(z) @ (1 - peak[:, [0, 1, 3, 7]])
    got = np.empty((1, 8))
    KERNEL.coverage(1, p.shape[1], p, y, got)
    np.testing.assert_allclose(got[0, :4], bounds, atol=1e-12)
    err = np.ones(128)
    for size in range(1, 9):
        offer = np.minimum(err[:, None], dist)
        err = offer[:, offer[:64].sum(axis=0).argmin()]
        if size in (1, 2, 4, 8):
            np.testing.assert_allclose(err[64:].mean(), got[0, 3 + size.bit_length()], atol=1e-12)


def geometry_check(w, x, rng):
    perm = rng.permutation(16)
    scale = 2.0 ** rng.integers(-4, 5, 16)
    alt = Model(
        w.wi[perm] * scale,
        w.wh[np.ix_(perm, perm)] * scale[:, None] / scale,
        (w.wo[:, perm] / scale).copy(order="C"),
    )
    gauge = w.responses(x).distance(alt.responses(x)).max()
    assert gauge < 1e-10
    v = rng.normal(size=x.shape)
    g = gradients(w, x, np.empty((len(x), 1, 0)))[0]
    pred = np.abs(np.einsum("ijk,ik->ij", g, v)).sum(axis=1)
    eps = 1e-7
    actual = w.responses(x - eps * v).distance(w.responses(x + eps * v)) / (2 * eps)
    err = np.max(abs(actual - pred) / (1 + pred))
    assert err < 1e-4, (err, np.argmax(abs(actual - pred) / (1 + pred)))
    return err, gauge


def validate(seed=732000, n=256):
    import torch
    from az.model import trace

    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 9))
    y = redraw(x, rng.random((n, 7)), 9, 2)
    assert task(x).distance(task(y)).max() == 0
    z = rng.normal(size=(n, 11))
    grid = np.column_stack([x.repeat(11, axis=0), z.ravel()])
    other = np.column_stack([y.repeat(11, axis=0), z.ravel()])
    maxerr = 0
    checks = []
    for name in NAMES:
        w = load(name)
        u = np.asarray(ANCHORS[name])
        c = w.curves(w.offset(u[None]), roots=True)
        assert (abs(c.z) < abs(u).max()).sum() == 9
        base, changed, frozen = w.offset(x), w.offset(y), w.offset(y, freeze=x)
        true, _, jac = trace(w, torch.tensor(grid), jacobian=True)
        linear = np.einsum("nij,nj->ni", jac.numpy(), other - grid) + true.numpy()
        for v, owner, logits in [
            (base, base, true.numpy()),
            (frozen, base, linear),
            (changed, base, None),
            (frozen, frozen, None),
            (changed, changed, trace(w, torch.tensor(other))[0].numpy()),
        ]:
            c = w.curves(v, owner)
            if logits is not None:
                idx = (ndtr(z[..., None]) > c.p[:, None, :]).sum(axis=-1)
                pred = np.take_along_axis(c.y, idx, axis=1).ravel()
                assert (pred == logits.argmax(axis=1)).all()
            for i in range(8):
                p, label = explicit(w, v[i], owner[i])
                maxerr = max(maxerr, disagreement(p, label, c.p[i], c.y[i]))
        assert w.responses(x).distance(w.responses(x)).max() == 0
        checks.append(geometry_check(w, x, rng))
        if name == "example":
            partition_check(c)
            coverage_check(c)
        for warp in (False, True):
            brute(c, task(y), warp)
    assert maxerr < 1e-10
    print(
        "Excluded smoke",
        seed,
        "all six. Replayed all 9 anchor switches within bounds.",
        n * 11 * len(NAMES) * 3,
        "Torch direct/linear argmax comparisons PASS.",
        f"240 long-double pair-intersection curves max disagreement={maxerr:.3g}.",
        "All set partitions and coverage checked. Replay and task PASS.",
    )
    err, gauge = np.max(checks, axis=0)
    print(
        f"Gauge/permutation max D={gauge:.3g}. Centered mass slope error/(1+pred) max={err:.3g}.",
        "16-bin exhaustive uniform/warped checks PASS.",
    )


if __name__ == "__main__":
    validate()
