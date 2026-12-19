"""Stage 1. All numerical predictions and conditional forecasts before Gaussian truth."""

import sys
from time import process_time

import flow
import gap
import numpy as np
import replay
from panels import (
    CAPS,
    HI,
    NALT,
    NC,
    NH,
    NH_DIAG,
    NLAYOUT,
    OUT,
    ROOTSEED,
    SMOKE,
    bases,
    cohort,
    digest,
    sample,
    unpack,
)
from scipy.special import ndtr, ndtri

P = flow.PRIMARY
S = flow.STREAM
UNCAP = 1_000_000_000
MODES = {
    "flow": P,
    "base": S,
    "no_last": P ^ flow.LAST,
    "no_follow": P ^ flow.NEXT,
    "no_watch": S | flow.SKIP_WATCH,
    "straight": S | flow.STRAIGHT | flow.EXP,
    "fixed": P | flow.FIXED,
    "exp": P | flow.EXP,
    "tail": P | flow.END,
    "rounds": P ^ S,
    "drop": (P ^ S) | flow.DROP,
}
CONTROLS = (
    "wide",
    "full",
    "unprojected",
    "old_knots",
    "old_roles",
    "unselected",
    "plain",
    "hinge",
    "lattice",
    "midpoint",
)
METHODS = tuple(MODES) + CONTROLS
CONDITIONAL = ("flow", "base", "no_last", "no_follow", "no_watch", "straight", "fixed", "exp", "tail")
WIDE = ("flow", "base", "no_last", "no_follow", "fixed", "exp", "tail", "full", "lattice")


def placements(k):
    m = 2 << k
    return flow.geometry(m)


def enforce(c, n, cap):
    used = c[..., 3] + c[..., 4]
    work = 2048 + 850 * n + 2766 * used + 464 * c[..., 5:8].sum(-1) + 288 * c[..., 8]
    np.testing.assert_array_equal(c[..., 0], work)
    assert np.all((work <= cap) & (used > 0) & (used <= n))
    assert np.all(c[..., 1] + c[..., 5] == 2 * used)
    assert np.all(c[..., 2] <= c[..., 1])


def oriented(f):
    p, q = replay.positions(f)
    return f[:, :10].repeat(2, axis=0).astype(float), p, q


def qmc(B):
    from az.estimators import lattice

    price = 2880 + 10 * lattice.NODE_FN
    n = B / price
    if n >= 720:
        X, q = lattice.inputs(*lattice.strata(B, price))
    else:
        X, q = lattice.latin_inputs(int(n // 90))
    assert X.device.type == "cpu" and X.dtype == lattice.th.float64
    return X.numpy(), q.numpy(), price * len(q)


def midpoint(f):
    x, p, q = oriented(f)
    i = np.arange(len(q))
    x[i, p] = -ndtri(ndtr(-x[i, p]) * 0.5 ** (2 / 3))
    x[i, q] = -ndtri(ndtr(-x[i, q]) * 0.5 ** (1 / 3))
    return x, q, 2048 + 850 * len(f) + 2512 * len(x)


def point_rule(w, grid):
    x, q, cost = grid
    n = int((len(q) + 7) // 8 * 8)
    inp = np.zeros((10, n))
    inp[:, : len(q)] = x.T
    np.testing.assert_array_equal(q, np.argsort(-x, axis=1, kind="stable")[:, 1])
    y = np.empty(w.shape[:-1])
    for i in np.ndindex(y.shape):
        _, labels, _ = sample(w[i], n, x=inp, trace=True)
        y[i] = np.mean(labels[: len(q), 0] == q)
    return y, cost


def parent(w, B, mode):
    f, r = gap.geometry(gap.multiplicity(B))
    y = np.empty(w.shape[:-1])
    ops = np.zeros_like(y, dtype=np.int32)
    for ix in np.ndindex(y.shape):
        y[ix], c, _ = gap.predict(gap.pack(unpack(w[ix])), f, r, B, mode)
        ops[ix] = c[0]
    return y, ops


def old_roles(k):
    # Parent K10 matching and moment placement. Preserve physical knots and cycle side order.
    m = 2 << k
    pos, u, side = gap.nodes(m, flow.SEED)
    order = np.column_stack((np.flatnonzero(side == 0).reshape(-1, 2), np.flatnonzero(side == 1))).ravel()
    r = flow.rules()
    f = replay.faces(r, u[order], pos[order])
    return f.astype(np.float32), r


def compare(w, k, B, name, grid):
    f, r = grid
    cap = int(B)
    if name in ("lattice", "midpoint"):
        rule = qmc(B) if name == "lattice" else midpoint(f)
        return (*point_rule(w, rule), None)
    if name in ("plain", "hinge"):
        return (*parent(w, B, gap.NO_SPLIT if name == "plain" else gap.PRIMARY), None)
    if name == "full":
        cap = UNCAP
    if name == "old_knots":
        f, r = flow.layout(2 << k, kt=((0.07, 0.24, 0.67), (0.04, 0.17, 0.65)))
    if name == "old_roles":
        f, r = old_roles(k)
    if name == "unprojected":
        f, r = flow.layout(2 << k, pro=0)
    if name == "unselected":
        f, r = flow.layout(2 << k, seed=2192000)
    mode = MODES.get(name, P)
    y, c, _ = flow.eval_set(w, f, r, cap, mode, wide=name == "wide")
    if mode & S:
        enforce(c, len(f), cap)
    return y, c[..., 0], c


def run(w, high=False):
    tic = process_time()
    methods = WIDE if high else METHODS
    caps = HI if high else CAPS
    shape = (*w.shape[:-1], len(caps))
    y = np.empty((*shape, len(methods)))
    ops = np.empty_like(y, dtype=np.int32)
    counts = np.empty((*shape, 10), np.int32)
    wider = np.empty_like(counts) if not high else None
    alt = np.empty((6, 2, NALT, len(CAPS), NLAYOUT))
    altops = np.empty_like(alt, np.int32)
    clean = np.empty((6, len(caps), 2))
    raw = {}
    subset = w[:, :, :NALT].copy()
    for j, B in enumerate(caps):
        k = j + 4 * high
        grid = placements(k)
        for h, name in enumerate(methods):
            value, cost, c = compare(w, k, B, name, grid)
            y[..., j, h] = value
            ops[..., j, h] = cost
            if name == "flow":
                counts[..., j, :] = c
            if name == "wide":
                wider[..., j, :] = c
        if not high:
            for h in range(NLAYOUT):
                g = flow.layout(2 << k, seed=ROOTSEED + 3000 + h)
                p, c, _ = flow.eval_set(subset, *g, B)
                alt[..., k, h] = p
                altops[..., k, h] = c[..., 0]
                enforce(c, len(g[0]), B)
        for b, base in enumerate(bases()):
            clean[b, j] = flow.estimate(unpack(base), B)
        print(
            "Forecast",
            B,
            "n",
            w.size // 432,
            "methods",
            len(methods),
            "mean work",
            np.round(counts[..., j, 0].mean((0, 2)), 1),
            "CPU seconds",
            round(process_time() - tic, 2),
            flush=True,
        )
    assert np.isfinite(y).all() and (ops > 0).all()
    if not high:
        raw = {"wide": wider, "alt": alt, "altops": altops}
    np.savez_compressed(
        OUT / ("high.npz" if high else "forecast.npz"),
        weights=digest(w),
        methods=methods,
        y=y,
        ops=ops,
        counters=counts,
        clean=clean,
        caps=caps,
        **raw,
    )


def conditional(w):
    # Equal faces, independent of any control's stopping rule.
    f, r = placements(3)
    pred = []
    for name in CONDITIONAL:
        val, _, y = flow.eval_set(w, f, r, UNCAP, MODES[name], True)
        np.testing.assert_allclose(y.mean(-1, dtype=float), val, atol=2e-9, rtol=0)
        assert y.min() > -1e-6 and y.max() < 1.000001
        pred.append(y)
    return np.stack(pred, axis=-2)


def targeted(w):
    f, r = placements(3)
    _, (flags, detail, forced, freeze) = replay.solve(unpack(w), f, r)
    return flags, detail, np.stack((forced, freeze))


def high_rays(w):
    f, r = placements(8)
    y, c, p = flow.eval_set(w, f, r, HI[-1], P, True)
    return y, c, p


def lock_conditional(w):
    tic = process_time()
    hashes = np.empty((6, 2, NC, 3, 32), np.uint8)
    extra = np.empty((6, 2, NC, 8))
    means = np.empty((6, 2, NC, len(CONDITIONAL)))
    for b in range(6):
        rays = conditional(w[b])
        means[b] = rays.mean(-1, dtype=float)
        for s, j in np.ndindex(2, NC):
            flags, diag, v = targeted(w[b, s, j])
            hashes[b, s, j] = digest(rays[s, j]), digest(flags), digest(v)
            extra[b, s, j] = diag
        print("Conditional vectors hashed", b, "CPU", round(process_time() - tic, 2), flush=True)
    widehash = np.empty((6, 2, NH_DIAG, 32), np.uint8)
    for b in range(6):
        _, _, p = high_rays(w[b, :, :NH_DIAG].copy())
        for s, j in np.ndindex(2, NH_DIAG):
            widehash[b, s, j] = digest(p[s, j])
    np.savez_compressed(
        OUT / "conditional.npz",
        hashes=hashes,
        detail=extra,
        means=means,
        widehash=widehash,
        methods=CONDITIONAL,
        weights=digest(w),
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    w = cohort()
    print("Development" if SMOKE else "Held", "weight bytes SHA256", bytes(digest(w)).hex())
    for sub in sys.argv[1:]:
        if sub == "main":
            run(w)
        elif sub == "high":
            run(w[:, :, :NH].copy(), True)
        elif sub == "conditional":
            lock_conditional(w[:, :, :NC].copy())
        else:
            raise ValueError(sub)
