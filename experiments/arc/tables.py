"""Regenerate loss tables and simultaneous confidence intervals from the two sealed stages."""

import sys
from csv import writer
from pathlib import Path

import numpy as np
from scipy.stats import beta

from az import model

from . import accelerated
from .cohorts import GROUPS
from .forecast import CAPS, MATCH, METHODS, NATIVE, SUPPORTED, TIMED
from .inference import DENSE, bands, cells, registered
from .metrics import CONDITIONS, pool, read, summarize
from .price import quotes
from .run import check
from .sampling import counts, prices


def output(dest, key, header, rows):
    with (dest / (key + ".tsv")).open("w") as f:
        out = writer(f, delimiter="\t", lineterminator="\n")
        out.writerow(header.split())
        for row in rows:
            if len(row) != len(header.split()):
                raise ValueError((key, header, row))
            out.writerow([f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for v in row])


def drift(name, value):
    for fast, slow in (("H32", "H"), ("P32", "P")):
        for suffix in ("", "-new"):
            for b in np.flatnonzero(NATIVE):
                a, r = [value[:, :, b, METHODS.index(m + suffix)] for m in (fast, slow)]
                e = abs(a[..., 0] - r[..., 0])
                np.testing.assert_array_equal(a[..., 3], r[..., 3])
                yield (
                    name,
                    int(CAPS[b]),
                    fast + suffix,
                    e.size,
                    np.median(e),
                    np.sqrt((e**2).mean()),
                    e.max(),
                    np.count_nonzero(a[..., 2] != r[..., 2]),
                    np.max(abs(a[..., 1] - r[..., 1])),
                )


def prepare(root, precision):
    for stage in ("forecast", "reference"):
        check(root, stage)
    groups = {}
    for name, c in GROUPS.items():
        raw = read(root, name)
        precision.extend(drift(name, raw[0]))
        cond = (
            CONDITIONS
            if name in ("ordinary", "transfer")
            else CONDITIONS[:1]
            if name == "clean"
            else CONDITIONS[1:]
        )
        groups[name] = {k: summarize(raw, c.draws, k) for k in cond}
    groups["six"] = {k: pool(*(groups[m][k] for m in model.NAMES)) for k in CONDITIONS[1:]}
    warm = np.random.default_rng(5179999).permutation(np.repeat([8192, 32768], 24))
    for n in (8192, 32768):
        groups[f"warm{n}"] = {k: x.take(warm == n) for k, x in groups["transfer"].items()}
    return groups


def intervals(groups):
    for name, d in groups.items():
        if name.startswith("warm") or name == "clean":
            continue
        block = [(j, GROUPS[j].units) for j in (model.NAMES if name == "six" else [name])]
        if name == "ordinary":
            yield "ordinary-clean", list(registered([d["clean"]], [])), block
        tests = []
        if name in ("ordinary", "example", "six"):
            tests = list(registered([d[k] for k in CONDITIONS[1:3]], [d[k] for k in CONDITIONS[3:]]))
        tests.extend(cells(d.values(), d.keys()))
        yield name, tests, block


def rows(groups):
    for name, d in groups.items():
        if name == "clean":
            continue
        for condition, s in d.items():
            yield name, condition, s


def truth(groups):
    for name, condition, s in rows(groups):
        yield (
            name,
            condition,
            len(s.truth),
            s.truth.mean(),
            s.truth.min(),
            s.truth.max(),
            s.variance.mean(),
            s.changed.mean(),
        )


def absolute(groups):
    for name, condition, s in rows(groups):
        for b, c in enumerate(CAPS):
            norm = s.variance.mean() / DENSE[b]
            fused = s.variance.mean() / ((c - 272) // 2368)
            for j, method in enumerate(METHODS):
                a = s.risk[:, b, j]
                if not SUPPORTED[b, j]:
                    continue
                mean = a.mean()
                # Square the unit mean signed error after averaging directions.
                err = np.sort(s.bias[:, b, j] ** 2)
                tail = err[-int(np.ceil(0.1 * len(err))) :].sum() / err.sum() if err.sum() else np.nan
                yield (
                    name,
                    condition,
                    c,
                    method,
                    int(method not in TIMED),
                    s.bias[:, b, j].mean(),
                    mean,
                    np.sqrt(mean) if mean >= 0 else np.nan,
                    mean / norm,
                    s.cross[:, b, j].mean() / norm,
                    mean / fused,
                    mean / s.oracle[:, b].mean(),
                    mean / s.paid[:, b, j].mean(),
                    s.spent[:, b, j].mean(),
                    s.stopped[:, b, j].mean(),
                    s.completed[:, b, j].mean(),
                    s.realized[:, b].mean(),
                    tail,
                )


def full(groups):
    for name, condition, s in rows(groups):
        for b, c in enumerate(CAPS[NATIVE]):
            norm = s.variance.mean() / (c // model.SAMPLE_OPS)
            for j, (exact, point) in enumerate(zip(MATCH[::2], MATCH[1::2])):
                a, p, noise, cross, u, v, n = s.matched[:, b, j].mean(0)
                yield (
                    name,
                    condition,
                    c,
                    exact,
                    point,
                    n,
                    u,
                    v,
                    a / norm,
                    p / norm,
                    noise / norm,
                    cross / norm,
                    a * u / (p * v) if p > 0 else np.nan,
                )


def clocks(groups):
    for name, condition, s in rows(groups):
        for (key, cap), grant in prices().items():
            b = np.flatnonzero(CAPS == cap)[0]
            loss = s.risk[:, b, METHODS.index(key)].mean()
            for arm, n in grant.items():
                ideal = s.variance.mean() / n
                actual = s.sampled[:, :, :, np.searchsorted(counts(), n)].mean(0)
                yield (
                    name,
                    condition,
                    cap,
                    key,
                    arm,
                    n,
                    loss / ideal,
                    actual[0].mean() / ideal,
                    *(actual[1] / ideal),
                )


def public(groups, files):
    for f in files:
        for cpu, clock, key, cap, arm, time, lo, hi, n, relative in quotes(f):
            b = np.flatnonzero(CAPS == cap)[0]
            j = METHODS.index(key.split("-")[0])
            for name, condition, s in rows(groups):
                risk = s.risk[:, b, j].mean()
                yield (
                    name,
                    condition,
                    cpu,
                    clock,
                    cap,
                    key,
                    arm,
                    time,
                    lo,
                    hi,
                    n,
                    relative,
                    risk * n / s.variance.mean(),
                )


def native(groups):
    for (phase, cap, method, regime), (us, fresh, plain, ordered) in accelerated.clocks().items():
        b = np.flatnonzero(CAPS == cap)[0]
        for suffix in ("", "-new"):
            arm = method + suffix
            for name, condition, s in rows(groups):
                ratio = s.risk[:, b, METHODS.index(arm)].mean() / s.variance.mean()
                yield (
                    name,
                    condition,
                    phase,
                    cap,
                    arm,
                    regime,
                    us,
                    fresh,
                    plain,
                    ordered,
                    ratio * fresh,
                    ratio * plain,
                    ratio * ordered,
                )


def individual(groups):
    s = groups["clean"]["clean"]
    n = GROUPS["clean"].draws
    alpha = 0.05 / (2 * len(model.NAMES))
    for i, base in enumerate(model.NAMES):
        p = s.truth[i]
        k = round(p * n)
        lo = beta.ppf(alpha, k, n - k + 1) if k else 0.0
        hi = beta.isf(alpha, k + 1, n - k) if k < n else 1.0
        for j, method in enumerate(METHODS):
            for b, c in enumerate(CAPS):
                if SUPPORTED[b, j]:
                    a = s.bias[i, b, j] + p
                    yield base, p, lo, hi, c, method, a, a - p, a - hi, a - lo


def main(root, dest, files):
    dest.mkdir(parents=True, exist_ok=True)
    precision = []
    g = prepare(root, precision)
    output(
        dest,
        "precision",
        "panel cap method queries median_abs rms max_abs stop_changes max_charge_change",
        precision,
    )
    output(
        dest,
        "targets",
        "panel condition units truth min_unit max_unit variance decision_change",
        truth(g),
    )
    output(dest, "clean", "base truth lo hi cap method forecast error error_lo error_hi", individual(g))
    output(
        dest,
        "risk",
        "panel condition cap method arithmetic bias mse rmse dense cross fused oracle paid work stop done active_rows top_tenth_unit_mean_error2_share",
        absolute(g),
    )
    output(
        dest,
        "whole",
        "panel condition cap exact point histories exact_work point_work exact_risk point_risk jitter cross relative_product",
        full(g),
    )
    output(
        dest,
        "clock",
        "panel condition cap method rate n ratio fresh_trial fixed0 fixed1 fixed2 fixed3",
        clocks(g),
    )
    output(
        dest,
        "interfaces",
        "panel condition core clock cap method reference us p10 p90 n relative ratio",
        public(g, files),
    )
    output(
        dest,
        "native",
        "panel condition phase cap method regime us fresh plain ordered vs_fresh vs_plain vs_ordered",
        native(g),
    )
    output(
        dest, "bands", "family panel measure threshold value low high se critical", bands(intervals(g))
    )


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:3]), sys.argv[3:])
