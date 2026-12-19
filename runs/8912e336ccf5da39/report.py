"""Paired risk and uncertainty across noisy models and independent reference draws."""

import sys

import numpy as np
from experiment import BUDGETS, COND, METHODS, NA, NC, OUT, SAMPLE, STRATA, N
from gap import COUNTERS, ROOT
from reference import CLEAN_REF, NAMES, REF, SIGMAS

CAP = np.array(BUDGETS)
K = CAP // SAMPLE
GROUPS = (*NAMES, "other5", "all")
DEV = "smoke" in sys.argv
DST = ROOT / ".cache/smoke" if DEV else OUT
BOOT = 100 if DEV else 10000
RNG = np.random.default_rng(2072100 if DEV else 2062000)


def groups(x):
    return np.concatenate([x, x[:, 1:].mean(1, keepdims=True), x.mean(1, keepdims=True)], 1)


def resample(x):
    """Use the same model indices across all methods, budgets and both scales."""
    b, s, n, *tail = x.shape
    a = x.swapaxes(1, 2).reshape(b, n, -1)
    z = np.empty((BOOT + 1, b, a.shape[-1]))
    z[0] = a.mean(1)
    block = 100
    for i in range(1, BOOT + 1, block):
        j = RNG.integers(n, size=(block, b, n), dtype=np.int32)
        idx = j + np.arange(block * b).reshape(block, b, 1) * n
        cnt = np.bincount(idx.ravel(), minlength=block * b * n).reshape(block, b, n)
        z[i : i + block] = (cnt.transpose(1, 0, 2) @ a).transpose(1, 0, 2) / n
    return groups(z.reshape(BOOT + 1, b, s, *tail))


def band(z):
    return np.concatenate([z[:1], np.quantile(z[1:], [0.025, 0.975], axis=0)], 0)


def simultaneous(z):
    sd = z[1:].std(axis=0, ddof=1)
    delta = (z[1:] - z[0]) / np.where(sd > 0, sd, 1.0)
    q = np.quantile(np.max(abs(delta).reshape(BOOT, -1), 1), 0.95)
    print("95% maximum standardized deviation", round(q, 3), "over", z[0].size, "primary ratios")
    return np.stack([z[0] - q * sd, z[0] + q * sd])


def fmt(c):
    return "%.3f[%.3f,%.3f]" % tuple(c)


def tab(file, columns, rows):
    with (DST / file).open("w") as out:
        print(*columns, sep="\t", file=out)
        for row in rows:
            print(
                *(format(v, ".10g") if isinstance(v, (float, np.floating)) else str(v) for v in row),
                sep="\t",
                file=out,
            )


def load():
    with np.load(DST / "forecast.npz") as data:
        src = dict(data)
    assert list(src["methods"]) == list(METHODS) and list(src["cond"]) == list(COND)
    ref = []
    for b in range(6):
        with np.load(DST / f"truth{b}.npz") as data:
            ref.append(dict(data))
    return src, {k: np.stack([a[k] for a in ref]) for k in ref[0]}


def conditional(data):
    err = data["err"]
    ref = data["cond"] / STRATA
    half = 0.25 * (ref[..., 0, :] - ref[..., 1, :]) ** 2
    boot = resample(err)
    assert err.shape[2] == (2 if DEV else NC)
    print("Conditional mean squared error debiased by half panel products at 7.2M")
    print("Fixed cases per group", err.shape[2], "rays/model", ref.shape[-1], "strata/half", STRATA)
    print("sigma group reference variance then conditional MSE for", *COND, "then gap/straight CI")
    paired = band(boot[..., 0, 0] / boot[..., COND.index("straight"), 0])
    for s, sigma in enumerate(SIGMAS):
        for b, name in enumerate(GROUPS):
            v = groups(half.mean((2, 3))[None])[0, b, s]
            print(
                sigma,
                name,
                format(v, ".3g"),
                *(format(x, ".6f") for x in boot[0, b, s, :, 0]),
                fmt(paired[:, b, s]),
            )
        for i, name in enumerate(COND):
            print(
                sigma,
                name,
                "pooled bias, MSE upper, MSE lower",
                *np.round(boot[0, -1, s, i, 1:], 7),
                "gap/method",
                fmt(band(boot[:, -1, s, 0, 0] / boot[:, -1, s, i, 0])),
            )
    return paired[-1, -1, 0] < 0.90


def alt_checks(src, p, v):
    alt = src["alt"]
    num = alt.shape[2]
    assert num == (2 if DEV else NA)
    print(
        "Assignment sensitivity on first", num, "copies, full-cap risk, 12 fresh layouts. No re-selection"
    )
    print("sigma B chosen then minimum, median, mean, maximum, layouts losing parity")
    paired = np.concatenate([src["y"][:, :, :num, :, :1], alt], axis=-1)
    err = paired - p[:, :, :num, None, None]
    mse = (err**2 - v[:, :, :num, None, None] / REF).mean((0, 2))
    rat = mse * K[:, None] / v[:, :, :num].mean((0, 2))[:, None, None]
    for s, k in np.ndindex(2, 4):
        x = rat[s, k, 1:]
        print(
            SIGMAS[s],
            BUDGETS[k],
            *np.round([rat[s, k, 0], x.min(), np.median(x), x.mean(), x.max()], 4),
            int((x >= 1).sum()),
        )


def clean_checks(src, data):
    ref = data["clean"].sum(1) / CLEAN_REF
    print("Clean models, one observation each. name p reference_SE then four gap errors")
    for b, name in enumerate(NAMES):
        print(
            name,
            round(ref[b], 7),
            round(np.sqrt(ref[b] * (1 - ref[b]) / (CLEAN_REF - 1)), 7),
            *np.round(src["clean"][b, :, 0] - ref[b], 7),
        )


def main():
    src, data = load()
    y, ops, cuts, c = map(src.get, ("y", "ops", "cuts", "counters"))
    n = y.shape[2]
    assert n == (2 if DEV else N)
    p = data["truth"].sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    assert np.all(ops[..., 0] <= CAP)
    e = y - p[..., None, None]
    mse = e**2 - v[..., None, None] / REF
    actual = v[..., None, None] / (ops // SAMPLE)
    full = v[..., None] / K
    realized = data["iid"] / np.stack([ops[..., 0] // SAMPLE, np.broadcast_to(K, p.shape + (4,))], axis=-2)
    sample_mse = (realized - p[..., None, None]) ** 2 - v[..., None, None] / REF
    # One paired resample for all method comparisons, both scales and the iid check.
    features = np.concatenate([mse, actual, full[..., None], sample_mse.swapaxes(-1, -2)], axis=-1)
    m = len(METHODS)
    z = resample(features)
    ms = z[..., :m]
    base_actual = z[..., m : 2 * m]
    base_cap = z[..., 2 * m, None]
    ra = ms / base_actual
    rc = ms / base_cap
    realized_ratio = np.stack([z[..., -2] / base_actual[..., 0], z[..., -1] / base_cap[..., 0]], axis=-1)
    ci_a, ci_c = band(ra), band(rc)
    sm = simultaneous(np.stack([ra[..., 0], rc[..., 0]], -1))
    fir = band(realized_ratio)
    wall = np.loadtxt(DST / "wall.tsv")
    assert np.array_equal(wall[:, 0], CAP)
    print(
        "MSE ratios against analytical iid. Accuracy risk uses all independent split panels and subtracts estimated reference variance"
    )
    print(
        "Draws/base/scale",
        n,
        "bases",
        *NAMES,
        "reference per noisy model",
        REF,
        "copies, all scales",
        p.size,
    )
    print(
        "Bootstrap",
        BOOT,
        "paired within bases, pointwise 95 percent. Simultaneous intervals use all 128 primary ratios",
    )
    print("No exclusions. Primary wins when upper CI below 1. Full per-method results in metrics.tsv")
    print(
        "sigma B base bias mse iidActual iidCap meanOps minOps maxOps ratioActual[CI] ratioCap[CI] simultaneous_upper_A,C"
    )
    metrics = []
    for s, sigma in enumerate(SIGMAS):
        for k, B in enumerate(BUDGETS):
            for b, name in enumerate(GROUPS):
                sl = slice(b, b + 1) if b < 6 else slice(1, None) if b == 6 else slice(None)
                for i, method in enumerate(METHODS):
                    ix = (b, s, k, i)
                    values = ops[sl, s, :, k, i]
                    cut = cuts[sl, s, :, k, i]
                    avg = values.mean()
                    risk = ms[0][ix]
                    iid = base_actual[0][ix]
                    ib = base_cap[0, b, s, k, 0]
                    pm = p[sl, s]
                    vm = v[sl, s].mean()
                    et = e[sl, s, :, k, i]
                    bias = et.mean()
                    repo = (et * et).mean() * (avg // SAMPLE) / (pm * (1 - pm)).mean()
                    if i == 0:
                        print(
                            sigma,
                            B,
                            name,
                            "%+.6f %.7g %.7g %.7g %.0f %d %d"
                            % (bias, risk, iid, ib, avg, values.min(), values.max()),
                            fmt(ci_a[(slice(None), *ix)]),
                            fmt(ci_c[(slice(None), *ix)]),
                            *np.round(sm[-1, b, s, k], 3),
                        )
                    metrics.append(
                        [
                            sigma,
                            B,
                            name,
                            method,
                            pm.size,
                            pm.mean(),
                            bias,
                            risk,
                            iid,
                            ib,
                            avg,
                            values.min(),
                            values.max(),
                            int((values > B).sum()),
                            np.maximum(values - B, 0).sum(),
                            np.maximum(B - values, 0).sum(),
                            (cut.sum(-1) > 0).sum(),
                            *cut.sum((0, 1)),
                            *ci_a[(slice(None), *ix)],
                            *ci_c[(slice(None), *ix)],
                            risk * (avg // SAMPLE) / vm,
                            repo,
                            (et * et).mean() / ib,
                            vm / REF,
                            *(sm[:, b, s, k].T.ravel() if i == 0 else [""] * 4),
                        ]
                    )
    tab(
        "metrics.tsv",
        (
            "sigma budget group method n p bias mse iid_actual_mse iid_cap_mse mean_ops min_ops max_ops "
            "overrun_models excess_ops spare_ops cutoff_models cutoff_loss cutoff_watch "
            "actual actual_lo actual_hi cap cap_lo cap_hi corrected_mean_work raw_repo raw_cap ref_var "
            "sim_actual_lo sim_actual_hi sim_cap_lo sim_cap_hi"
        ).split(),
        metrics,
    )
    print(
        "Pooled paired comparisons. sigma method then actual ratios, full-cap ratios, gap/method ratio of average full-cap ratios and CI, overrun count"
    )
    for s, sigma in enumerate(SIGMAS):
        for i, name in enumerate(METHODS):
            r = rc[:, -1, s, :, 0].mean(-1) / rc[:, -1, s, :, i].mean(-1)
            print(
                sigma,
                name,
                *np.round(ra[0, -1, s, :, i], 3),
                *np.round(rc[0, -1, s, :, i], 3),
                fmt(band(r)),
                int((ops[:, s, :, :, i] > CAP).sum()),
            )
    print(
        "Pooled checks. sigma B realized/analytical iid risk A,C then mean primary ratio on reference halves, calibrated iid n, calibrated/gap wall, ratio vs calibrated iid"
    )
    for s, k in np.ndindex(2, 4):
        halves = data["truth"][:, s] / (REF // 2)
        err = y[:, s, :, k, 0, None] - halves
        risks = (
            (err * err - halves * (1 - halves) / (REF // 2 - 1)).mean((0, 1))
            * K[k]
            / (halves * (1 - halves) * REF / (REF - 2)).mean((0, 1))
        )
        print(
            SIGMAS[s],
            BUDGETS[k],
            fmt(fir[:, -1, s, k, 0]),
            fmt(fir[:, -1, s, k, 1]),
            *np.round(risks, 4),
            int(wall[k, 2]),
            round(wall[k, 3] / wall[k, 1], 3),
            round(rc[0, -1, s, k, 0] * wall[k, 2] / K[k], 3),
        )
    print("Pooled average primary work counters", *COUNTERS, "cutoff_models, mean unspent")
    for s, k in np.ndindex(2, 4):
        stats = c[:, s, :, k].reshape(-1, len(COUNTERS))
        print(
            SIGMAS[s],
            BUDGETS[k],
            *np.round(stats.mean(0), 2),
            (stats[:, 3:5].sum(1) > 0).sum(),
            round(BUDGETS[k] - stats[:, 0].mean(), 2),
        )
    print(
        "Reference diagnostics. sigma group target mean, reference SE per model expected and half difference, mean gap bias z relative to reference error at largest cap"
    )
    for s in range(2):
        for b, name in enumerate(GROUPS):
            sl = slice(b, b + 1) if b < 6 else slice(1, None) if b == 6 else slice(None)
            half = data["truth"][sl, s] / (REF // 2)
            se = np.sqrt(v[sl, s].mean() / REF)
            empirical = np.sqrt(np.mean(np.diff(half, axis=-1) ** 2)) / 2
            print(
                SIGMAS[s],
                name,
                "%.6f %.7f %.7f %.2f"
                % (p[sl, s].mean(), se, empirical, e[sl, s, :, -1, 0].mean() / se * np.sqrt(p[sl, s].size)),
            )
    p4conditional = conditional(data)
    alt_checks(src, p, v)
    clean_checks(src, data)
    wins = (np.maximum(ci_a[2, ..., 0], ci_c[2, ..., 0]) < 1).sum(-1)
    sec = METHODS.index("secant")
    fixed = METHODS.index("fixed")
    paired = band(rc[:, -1, :, :, 0].mean(-1) / rc[:, -1, :, :, sec].mean(-1))
    masks = ms[0, -1, 0, :, fixed] / ms[0, -1, 0, :, 0]
    print(
        "P1",
        bool(wins[-1, 0] >= 3 and wins[0, 0] >= 2),
        "no overrun, pooled/ex wins",
        wins[-1, 0],
        wins[0, 0],
    )
    print("P2", bool(wins[-1, 1] >= 2), "stress pooled/ex wins", wins[-1, 1], wins[0, 1])
    print(
        "P3",
        bool(paired[0, 0] < 0.90 and paired[2, 0] < 1.0),
        "gap/secant standard",
        fmt(paired[:, 0]),
        "stress",
        fmt(paired[:, 1]),
    )
    print(
        "P4",
        bool(p4conditional and (masks > 2).all()),
        "frozen/primary",
        *np.round(masks, 3),
        "conditional upper<.90",
        bool(p4conditional),
    )


if __name__ == "__main__":
    main()
