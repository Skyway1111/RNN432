"""Estimate M16,10 accuracy without reading reference scores."""

from functools import lru_cache

import numpy as np

from az.estimators import hybrid as h
from az.estimators import rivals, strata
from experiments import conditional_integral as ci
from experiments import hybrid as comparison

from . import accelerated
from .baselines import active_curve, lattice_forecast, lattice_grid, sobol
from .clocked import clocked_lattice

CAPS = np.sort(np.r_[rivals.CAPS, comparison.CAPS]).astype(np.int64)
MAIN = (
    "H",
    "G",
    "P",
    "Gsplit",
    "H-dense",
    "P-flat",
    "H-flat",
    "P-late",
    "P-on-G",
    "live",
    "switch",
    "mass",
    "uniform",
    "lattice",
    "shift",
    "active",
    "sobol",
    "sobol-2",
)
FRESH = ("H-new", "G-new", "P-new", "Gsplit-new", "joint", "joint-8")
LATTICES = ("fast-lattice", "double-lattice")
TIMED = LATTICES + accelerated.ALL
METHODS = MAIN + TIMED + FRESH
COLUMNS = ("accuracy", "charged", "rows", "planned", "setup", "points", "work")
NATIVE = np.isin(CAPS, comparison.CAPS)
LIVE = np.isin(CAPS, rivals.CAPS)
SMALL = np.isin(CAPS, strata.CAPS)
MATCH = ("G", "P-on-G", "H", "P-late", "joint", "joint-8")


def support():
    active = np.ones((len(CAPS), len(METHODS)), dtype=bool)
    for levels, arms in [
        (NATIVE, ("P-flat", "H-flat", "P-late", "P-on-G", *FRESH, *accelerated.ALL)),
        (LIVE, ("live", *LATTICES)),
        (SMALL, ("switch", "mass", "uniform")),
    ]:
        active[:, [METHODS.index(arm) for arm in arms]] = levels[:, None]
    return active


SUPPORTED = support()


def validate(values):
    """An unsupported combination must be absent in every block, and only there."""
    expected = np.broadcast_to(SUPPORTED[..., None], values[..., :2].shape)
    np.testing.assert_array_equal(np.isfinite(values[..., :2]), expected)
    if np.isinf(values).any() or not np.isnan(values[..., ~SUPPORTED, :]).all():
        raise ValueError("invalid forecast or unexpected measurements outside declared caps")


@lru_cache(16)
def fixed(cap, key):
    return comparison.layout(key, cap)


@lru_cache(16)
def family(cap):
    return lattice_grid(cap)


def components(w, queries, indices):
    return {
        j: np.stack([q.run(t, charge_all=j in (5, 6)) for t in w])
        for j, q in enumerate(queries)
        if j in indices
    }


def mix(a, b):
    z = a + b
    z[:, 0] = h.EARLY * a[:, 0] + (1 - h.EARLY) * b[:, 0]
    return z


def joint(cap, seed):
    # Joint history and identical-history eight-point experiment. Paired methods, no padded lanes.
    n = cap // ci.BUDGET
    x, idx, q = ci.histories(int(n), "joint", np.random.default_rng([seed, int(cap), 0]))
    g = h.Grid(x, idx, q, np.ones(len(x)), np.ones(len(x)))
    s, t = h.trials(x, idx, q, np.random.default_rng([seed, int(cap), 1]))
    return h.Query(g, cap), h.Query(g, cap, s, t)


def full(q, x, w):
    """Diagnostic only. Finish the whole grid after a capped stop, logging the actual cost."""
    rows = x.copy()
    for j in np.flatnonzero(x[:, 2] < x[:, 3]):
        rows[j] = q.run(w[j], unlimited=True)
    np.testing.assert_array_equal(rows[:, 2], rows[:, 3])
    return rows


def compute(w, shared, fresh, unit, checks=False):
    """One starts-by-432 block. Weights share grids, sampled directions share scales."""
    v = np.full((len(w), len(CAPS), len(METHODS), len(COLUMNS)), np.nan)
    prices = []
    match = []
    for b, cap in enumerate(CAPS):

        def put(name, y, b=b, cap=cap):
            out = np.asarray(y)
            if not np.isfinite(out).all() or not ((out[:, 1] > 0) & (out[:, 1] <= cap)).all():
                raise ArithmeticError((name, cap, out))
            v[:, b, METHODS.index(name), : out.shape[1]] = out

        q = fixed(int(cap), shared)
        o = components(w, q, range(11) if NATIVE[b] else range(7))
        put("H", mix(o[0], o[1]))
        put("G", o[4])
        put("P", o[3])
        put("Gsplit", mix(o[2], o[1]))
        put("H-dense", mix(o[5], o[6]))
        if NATIVE[b]:
            put("P-flat", o[7])
            put("P-on-G", o[8])
            put("P-late", mix(o[0], o[9]))
            put("H-flat", mix(o[10], o[1]))
            alt = comparison.layout(fresh, cap)
            z = components(w, alt, range(5))
            put("H-new", mix(z[0], z[1]))
            put("G-new", z[4])
            put("P-new", z[3])
            put("Gsplit-new", mix(z[2], z[1]))
            pair = joint(cap, fresh + 1)
            result = components(w, pair, range(2))
            put("joint", result[0])
            put("joint-8", result[1])
            # Early point estimates are identical in H and P-late, even on stopped histories.
            a = {j: full(q[j], o[j], w) for j in (0, 1, 4, 8, 9)}
            row = [a[4], a[8], mix(a[0], a[1]), mix(a[0], a[9])]
            row.extend(full(pair[j], result[j], w) for j in (0, 1))
            match.append(np.stack(row, axis=1)[..., :3])
            for is_shared, seed in ((True, shared), (False, fresh)):
                j = int(np.flatnonzero(comparison.CAPS == cap)[0])
                results = accelerated.predict(w, j, seed, is_shared)
                for method, scores in zip(accelerated.ARMS, results, strict=True):
                    name = method if is_shared else method + "-new"
                    v[:, b, METHODS.index(name), :4] = scores
        if cap in rivals.CAPS:
            grid = rivals.geometry(int(np.flatnonzero(rivals.CAPS == cap)[0]))
            rows = []
            for t in w:
                counts = np.zeros(2, np.int32)
                value = rivals.engine()(t, grid, len(grid), int(cap), counts)
                paid, done = counts
                assert 0 < done <= len(grid) and 0 <= value <= 1
                rows.append([value, paid, done, len(grid)])
            put("live", rows)
            # These two are clock controls. Preserve their actual charge, including dummy lanes.
            for j, name in enumerate(LATTICES, 1):
                u = clocked_lattice(w, int(cap) * j)
                assert (u[:, 1] <= j * cap + 16 * 2368).all()
                v[:, b, METHODS.index(name), :4] = u
        if cap in strata.CAPS:
            for method in ("switch", "mass", "uniform"):
                put(method, [strata.estimate(t, int(cap), rule=method) for t in w])
        put("lattice", lattice_forecast(w, family(cap)))
        put(
            "shift",
            lattice_forecast(w, lattice_grid(cap, np.random.default_rng([fresh + 2, cap]).random(10))),
        )
        if checks:
            if cap in rivals.CAPS:
                np.testing.assert_allclose(
                    v[:, b, METHODS.index("live"), :2],
                    [rivals.estimate(t, cap) for t in w],
                    atol=1e-14,
                    rtol=0,
                )
            for i, t in enumerate(w):
                np.testing.assert_allclose(
                    v[i, b, 0, :2], h.estimate(t, int(cap), seed=shared), atol=1e-14, rtol=0
                )

    for j, t in enumerate(w):
        a = active_curve(t, [fresh + 3, unit], CAPS)
        prices.append(a[:, 3])
        v[j, :, METHODS.index("active"), :4] = np.column_stack([a[:, 0], CAPS, a[:, 1], a[:, 1]])
        v[j, :, METHODS.index("active"), 6] = a[:, 2]
    for name, scores in zip(("sobol", "sobol-2"), sobol(w, fresh + 4, CAPS), strict=True):
        v[:, :, METHODS.index(name), :4] = scores
    validate(v)
    match = np.stack(match, axis=1)
    np.testing.assert_array_equal(match[:, :, ::2, 2], match[:, :, 1::2, 2])
    return v, np.array(prices), match
