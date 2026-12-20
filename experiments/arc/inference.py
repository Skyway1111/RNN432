"""Joint inference by training start, or by direction within each fixed model."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from az import model

from . import accelerated
from .forecast import CAPS, LIVE, METHODS, NATIVE, SMALL, SUPPORTED, TIMED
from .sampling import counts, prices

REPS = 20000
DENSE = CAPS // model.SAMPLE_OPS
KEYS = {"ordinary": 0, "transfer": 1, **{s: i + 2 for i, s in enumerate(model.NAMES)}}


@dataclass
class Test:
    family: str
    label: str
    target: float
    numerator: np.ndarray
    denominator: np.ndarray

    def __post_init__(self):
        x, y = self.numerator, self.denominator
        if x.shape != y.shape or x.ndim != 2 or not np.isfinite(x).all() or not (y > 0).all():
            raise ValueError((self.label, x.shape, y.shape))


def weights(strata, reps=REPS):
    """Same bootstrap draws for every method and for overlapping panels."""
    for name, n in strata:
        rng = np.random.default_rng([5360000, KEYS[name]])
        yield rng.multinomial(n, np.full(n, 1 / n), size=reps).astype(np.int16)


def bootstrap(tests, strata, reps=REPS):
    size = sum(n for _, n in strata)
    if len({n for _, n in strata}) != 1:
        raise ValueError("expected equal-size strata")
    width = np.array([t.numerator.shape[1] for t in tests])
    offsets = np.cumsum(width) - width
    data = np.column_stack(
        [np.column_stack([getattr(t, k) for t in tests]) for k in ("numerator", "denominator")]
    )
    if len(data) != size:
        raise ValueError("stratum size mismatch")

    def score(rows):
        a, b = np.split(rows, 2, axis=-1)
        return np.add.reduceat(a / b, offsets, axis=-1) / width

    observed = score(data.sum(0))
    draws = np.empty((reps, len(tests)))
    w = np.concatenate(list(weights(strata, reps)), axis=1)
    for start in range(0, reps, 512):
        idx = slice(start, start + 512)
        draws[idx] = score(w[idx].astype(float) @ data)
    return observed, draws


def bands(groups, reps=REPS):
    """Two-sided max standardized deviation within each declared family."""
    rows = []
    peak = defaultdict(lambda: np.zeros(reps))
    for panel, tests, strata in groups:
        point, samples = bootstrap(tests, strata, reps)
        se = samples.std(0, ddof=1)
        if (se <= 0).any():
            raise ValueError("degenerate resampling distribution")
        residual = np.abs(samples - point) / se
        for j, t in enumerate(tests):
            key = t.family
            np.maximum(peak[key], residual[:, j], out=peak[key])
            rows.append((key, panel, t.label, t.target, point[j], se[j]))
    critical = {key: np.quantile(v, 0.95) for key, v in peak.items()}
    for key, panel, label, target, value, se in rows:
        radius = critical[key] * se
        yield key, panel, label, target, value, value - radius, value + radius, se, critical[key]


def registered(stats, changes):
    """Equal average of cell ratios. Negative differences favor the first method."""

    def combine(build, items=stats):
        return np.column_stack([build(s) for s in items])

    def ratio(arm, control, threshold, mask=NATIVE, items=stats, family="arithmetic"):
        def difference(s):
            a = s.risk[:, mask, METHODS.index(arm)]
            if control == "iid":
                return a
            b = s.oracle[:, mask] if control == "oracle" else s.risk[:, mask, METHODS.index(control)]
            return a - b

        name = arm if control == "iid" else arm + " minus " + control
        return Test(
            family,
            name,
            threshold,
            combine(difference, items),
            combine(lambda s: s.variance[:, None] / DENSE[mask], items),
        )

    yield ratio("H", "iid", 0.5, slice(None), family="range")
    for a, b, c in [
        ("H", "iid", 0.4),
        ("H-new", "iid", 0.4),
        ("H-dense", "iid", 0.5),
        ("H", "active", -0.1),
        ("H", "oracle", -0.1),
        ("H", "shift", -0.1),
        ("H", "lattice", -0.1),
        ("H", "sobol", -0.1),
        ("H", "P", -0.02),
        ("H-new", "P-new", -0.02),
        ("H", "G", 0.0),
        ("H", "Gsplit", 0.0),
        ("H", "P-late", 0.0),
        ("G", "P-on-G", 0.0),
        ("joint", "joint-8", 0.0),
    ]:
        yield ratio(a, b, c)
    if changes:
        for name in ("H", "H-new"):
            yield ratio(name, "iid", 0.8, items=changes, family="changes")
    comparison = [("switch", SMALL, 0.65), ("live", LIVE, 1.0)]
    comparison.extend((m, NATIVE, 1.0 if m.startswith("H") else 0.65) for m in accelerated.ALL)
    for name, mask, threshold in comparison:
        direct = ("fresh", "bank")
        available = direct if name in accelerated.ALL else (*direct, "reuse1", "reuse192")
        for price in available:
            n = np.array([prices()[name, int(cap)][price] for cap in CAPS[mask]])
            yield Test(
                "latency",
                name + " " + price,
                threshold if price in direct else 1.0,
                combine(lambda s, mask=mask, name=name: s.risk[:, mask, METHODS.index(name)]),
                combine(lambda s, n=n: s.variance[:, None] / n),
            )
            if price in direct:
                column = np.searchsorted(counts(), n)
                run = int(price == "bank")
                yield Test(
                    "trials",
                    name + " minus " + price,
                    0.0,
                    combine(
                        lambda s, mask=mask, name=name, run=run, column=column: (
                            s.risk[:, mask, METHODS.index(name)] - s.sampled[:, run].mean(1)[:, column]
                        )
                    ),
                    combine(lambda s, n=n: s.variance[:, None] / n),
                )
    for arm in ("H32", "P32"):
        for regime in ("build1", "build192"):
            n = np.array([accelerated.clocks()[0, int(c), arm, regime][1] for c in CAPS[NATIVE]])
            yield Test(
                "setup",
                arm + "-new " + regime,
                1.0,
                combine(lambda s, arm=arm: s.risk[:, NATIVE, METHODS.index(arm + "-new")]),
                combine(lambda s, n=n: s.variance[:, None] / n),
            )
    for suffix in ("", "-new"):
        for a, b in (("P32", "Q32"), ("Pwide", "H32")):
            # Compare time times MSE using the same development clock. Normalize to
            # the second method's time and its matched fresh sampling risk.
            costs = np.array(
                [
                    [accelerated.clocks()[0, int(c), k, "resident"][0] for k in (a, b)]
                    for c in CAPS[NATIVE]
                ]
            )
            factor = costs[:, 0] / costs[:, 1]
            n = np.array([prices()[b + suffix, int(c)]["fresh"] for c in CAPS[NATIVE]])
            for kind, scale in [("product", factor), ("risk", np.ones_like(factor))]:
                if kind == "risk" and a != "Pwide":
                    continue
                yield Test(
                    "efficiency",
                    f"{a}{suffix} minus {b}{suffix} {kind}",
                    0.0,
                    combine(
                        lambda s, aa=a + suffix, bb=b + suffix, scale=scale: (
                            scale * s.risk[:, NATIVE, METHODS.index(aa)]
                            - s.risk[:, NATIVE, METHODS.index(bb)]
                        )
                    ),
                    combine(lambda s, n=n: s.variance[:, None] / n),
                )
    yield ratio("switch", "mass", 0.0, SMALL, family="controls")
    yield ratio("switch", "uniform", 0.0, SMALL, family="controls")
    yield ratio("P", "P-flat", 0.0, family="controls")
    yield ratio("H", "H-flat", 0.0, family="controls")
    yield ratio("H", "H-new", 0.0, family="controls")
    yield ratio("live", "double-lattice", 0.0, LIVE, family="controls")
    # Full-grid contrasts compare the exact same outer histories. They are uncapped diagnostics.
    for j, a in enumerate(("G", "H", "joint")):

        def mm(s, j=j):
            return s.matched[:, :, j]

        norm = combine(lambda s: s.variance[:, None] / DENSE[NATIVE])
        for k, label in [(2, "jitter"), (3, "cross")]:
            yield Test(
                "complete", a + " " + label, 0.0, combine(lambda s, k=k, mm=mm: mm(s)[..., k]), norm
            )
        yield Test(
            "complete", a + " net", 0.0, combine(lambda s, mm=mm: mm(s)[..., 0] - mm(s)[..., 1]), norm
        )


def cells(stats, kind):
    for s, name in zip(stats, kind):
        for j, arm in enumerate(METHODS):
            for b, cap in enumerate(CAPS):
                if not SUPPORTED[b, j] or arm in TIMED:
                    continue
                yield Test(
                    "cells",
                    f"{name} {cap} {arm}",
                    1.0,
                    s.risk[:, b : b + 1, j],
                    s.variance[:, None] / DENSE[b],
                )
        for (arm, cap), quote in prices().items():
            b = int(np.flatnonzero(CAPS == cap)[0])
            for price in ("fresh", "bank"):
                yield Test(
                    "clock-cells",
                    f"{name} {cap} {arm} {price}",
                    1.0,
                    s.risk[:, b : b + 1, METHODS.index(arm)],
                    s.variance[:, None] / quote[price],
                )
