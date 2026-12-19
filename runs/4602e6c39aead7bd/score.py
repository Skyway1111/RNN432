"""Paired estimates and intervals. Resample directions independently inside each fixed base."""

import csv

import numpy as np
from panels import (
    CAPS,
    CLEAN_REF,
    HI,
    NALT,
    NAMES,
    NC,
    NH_DIAG,
    OUT,
    REF,
    ROOTSEED,
    SCALE,
    SMOKE,
    SPARSE_REPS,
    STRATA,
    N,
)

GROUPS = (*NAMES, "all")
REPS = 64 if SMOKE else 10000
PAIR = ROOTSEED + 2000
STRIDE = np.array([8, 16, 8, 16])


def archive(name):
    with np.load(OUT / (name + ".npz")) as z:
        return dict(z.items())


def truth(keys):
    rec = []
    for b in range(6):
        with np.load(OUT / f"truth{b}.npz") as z:
            rec.append([z[k] for k in keys])
    return tuple(np.stack(v) for v in zip(*rec))


def pool(a):
    # Arrays begin [bootstrap, base, sigma, ...].
    return np.concatenate((a, a.mean(1, keepdims=True)), axis=1)


def resample(a):
    b, s, n, *shape = a.shape
    assert (b, s) == (6, 2)
    rng = np.random.default_rng(PAIR)
    out = np.empty((REPS + 1, 6, 2, *shape))
    out[0] = a.mean(2)
    for k in range(6):
        x = a[k].swapaxes(0, 1).reshape(n, -1).astype(float)
        hist = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
        out[1:, k] = (hist @ x / n).reshape(REPS, 2, *shape)
    return out


def band(x):
    return np.concatenate([x[:1], np.percentile(x[1:], [2.5, 97.5], axis=0)], axis=0)


def fmt(row):
    return f"{row[0]:.3f}[{row[1]:.3f},{row[2]:.3f}]"


def table(name, header, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            assert len(header.split()) == len(row), (header, row)
            writer.writerow([(f"{v:.9g}" if isinstance(v, (float, np.floating)) else v) for v in row])


def pick(a, b, s):
    return a[b, s] if b < 6 else a[:, s].reshape(-1, *a.shape[3:])


def noise(raw):
    p = raw.sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    return p, v


def risk_panel(high=False):
    z = archive("high" if high else "forecast")
    methods = z["methods"].tolist()
    y = z["y"]
    ops = z["ops"]
    B = z["caps"]
    n = y.shape[2]
    p, v = noise(truth(["truth"])[0][:, :, :n])
    err = y - p[..., None, None]
    risk = err**2 - v[..., None, None] / REF
    actual = v[..., None, None] / (ops // 2880)
    cap = v[..., None] / (B // 2880)
    assert np.all(ops[..., 0] <= B)
    more = {}
    if not high:
        iid, matched, sparse = truth(["iid", "clock", "sparse"])
        t = archive("timing")
        paid = t["paid"]
        trial = np.stack(
            (
                ops[..., 0] // 2880,
                np.broadcast_to(B // 2880, cap.shape),
                np.broadcast_to((B - 2048) // 2512, cap.shape),
            ),
            axis=-2,
        )
        draws = (iid / trial - p[..., None, None]) ** 2 - v[..., None, None] / REF
        paid_err = (matched / paid[:, :, None, :, :2] - p[..., None, None]) ** 2 - v[..., None, None] / REF
        cost, ok, rows = np.moveaxis(sparse, 4, 0)
        fair = ((ok / rows - p[..., None, None, None]) ** 2 - v[..., None, None, None] / REF).mean(3)
        c = z["counters"]
        paid_faces = c[..., 3] + c[..., 4]
        # Pessimistic surcharge for layout, vector reductions and every extra multiply-only stripe.
        padded = (
            ops[..., 0]
            + 850 * 45 * (2 << np.arange(4))
            + 48 * (9 * paid_faces + c[..., 5:8].sum(-1) + c[..., 8])
        )
        more = {
            "padding": v[..., None] / (padded // 2880),
            "collapsed": v[..., None] / ((B - 2048) // 2512),
            "iid_actual": draws[..., 0, :],
            "iid_full": draws[..., 1, :],
            "iid_collapsed": draws[..., 2, :],
            "real64": paid_err[..., 0],
            "real32": paid_err[..., 1],
            "sparse_actual": fair[..., 0, :],
            "sparse": fair[..., 1, :],
            "sparse_proxy": (v[..., None, None] / rows[..., 1, :]).mean(3),
        }
        print(
            "Independent sparse iid reps",
            SPARSE_REPS,
            "mean draws full by sigma",
            rows[..., 1, :].mean((0, 2, 3)).round(1),
        )
        left = B - cost[..., 1, :]
        print("Sparse residual min,max", left.min(), left.max(), "hard maximum next 2512")
        assert left.min() >= 0 and left.max() < 2512
    features = np.concatenate((risk, actual, cap[..., None], *[a[..., None] for a in more.values()]), -1)
    bs = resample(features)
    h = len(methods)
    ms = pool(bs[..., :h])
    den = pool(bs[..., 2 * h])
    full = ms / den[..., None]
    spend = ms / pool(bs[..., h : 2 * h])
    fb = band(full)
    ab = band(spend)
    rows = []
    for b, name in enumerate(GROUPS):
        for s, sig in enumerate(SCALE):
            o = pick(ops, b, s)
            bias = pick(err, b, s).mean(0)
            raw = (pick(err, b, s) ** 2).mean(0)
            for k, cap0 in enumerate(B):
                for j, label in enumerate(methods):
                    work = o[:, k, j]
                    rows.append(
                        [
                            name,
                            sig,
                            cap0,
                            label,
                            n * (6 if b == 6 else 1),
                            work.mean(),
                            work.min(),
                            work.max(),
                            (work > cap0).sum(),
                            bias[k, j],
                            raw[k, j],
                            ms[0, b, s, k, j],
                            den[0, b, s, k],
                            *fb[:, b, s, k, j],
                            *ab[:, b, s, k, j],
                        ]
                    )
    table(
        "high.tsv" if high else "metrics.tsv",
        "base sigma cap method n mean_ops min_ops max_ops overruns bias mse_raw mse_corr iid_cap "
        "full lo hi actual actual_lo actual_hi",
        rows,
    )
    print("Upper costs" if high else "Primary", B, "N per base/sigma", n)
    print(
        "Method pooled ratios by cap, each at .002 then .004. Last pair uses actual work averaged across these caps."
    )
    for j, label in enumerate(methods):
        print(label, full[0, 6, :, :, j].ravel().round(4), spend[0, 6, :, :, j].mean(-1).round(4))
    if high:
        ht = archive("timing")
        rat = ht["high"][..., :1] / ht["high"][..., 1:]
        m = np.median(rat, axis=3) * ht["nhi"][None, None, :, None]
        hs = ms[..., 0, None] / pool(bs[..., 2 * h, None] * (B // 2880)[None, None, None, :, None] / m)
        rows = []
        for b, name in enumerate(GROUPS):
            for s, sig in enumerate(SCALE):
                print("High", name, sig, *map(fmt, fb[:, b, s, :, 0].T))
                for k, B0 in enumerate(B):
                    am = ht["high"][:, s, k] if b == 6 else ht["high"][b, s, k]
                    rows.append(
                        [name, sig, B0, ht["nhi"][k], *np.median(am.reshape(-1, 3), 0), *hs[0, b, s, k]]
                    )
        table(
            "high_time.tsv",
            "base sigma cap iid_rows flow_ns f64_ns f32_ns approx_f64_ratio approx_f32_ratio",
            rows,
        )
        return
    extra = {name: ms[..., 0] / pool(bs[..., 2 * h + 1 + j]) for j, name in enumerate(more)}
    print(
        "Work quantiles used in full and actual comparisons. Counts capped means a suffix of faces was left out."
    )
    c = z["counters"]
    used = c[..., 3] + c[..., 4]
    for s, sig in enumerate(SCALE):
        print(
            sig,
            "meancost",
            np.rint(ops[:, s, ..., 0].mean((0, 1))).astype(int),
            "capped",
            (used[:, s] < 45 * (2 << np.arange(4))).sum((0, 1)),
            "min faces",
            used[:, s].min((0, 1)),
            "mean faces",
            used[:, s].mean((0, 1)).round(2),
        )
    print("F32 versus wide maximum absolute change, 99.9th percentile, changed work, changed prefix length")
    diff = np.abs(y[..., methods.index("wide")] - y[..., 0])
    wc = z["wide"]
    print(
        diff.max(),
        np.percentile(diff, 99.9),
        np.sum(c[..., 0] != wc[..., 0]),
        np.sum(used != wc[..., 3] + wc[..., 4]),
    )
    print("Paired ratios flow / control, pooled at 7.2M, and mean full-cap risk ratio across budgets")
    for j, label in enumerate(methods[1:], 1):
        main = band(ms[:, 6, :, -1, 0] / ms[:, 6, :, -1, j])
        mean = band(full[:, 6, :, :, 0].mean(-1) / full[:, 6, :, :, j].mean(-1))
        print(label, *(fmt(v) for v in [*main.T, *mean.T]))
    timing = t["single"]
    print(
        "P3 median latency ratio and .002 ratio of MSE at 7.2M",
        np.median(timing[:, 0, -1, ..., 0]) / np.median(timing[:, 0, -1, ..., 6]),
        fmt(band(ms[:, 6, 0, -1, 0] / ms[:, 6, 0, -1, methods.index("plain")])),
    )
    time_scores(
        t,
        bs[..., 2 * h] * (B // 2880),
        ms[..., 0],
        ms[..., methods.index("wide")],
        full[..., 0],
        spend[..., 0],
        extra,
    )
    alt = z["alt"]
    ralt = ((alt - p[:, :, :NALT, None, None]) ** 2 - v[:, :, :NALT, None, None] / REF).mean((0, 2))
    rr = ralt / cap[:, :, :NALT].mean((0, 2))[..., None]
    print(
        "Unselected layout sensitivity, first",
        NALT,
        "copies/base, assignment indexed across rows .002 then .004",
    )
    for j in range(alt.shape[-1]):
        print(ROOTSEED + 3000 + j, rr[..., j].ravel().round(3))
    print(
        "Selected on same sensitivity cohort",
        (risk[:, :, :NALT, ..., 0].mean((0, 2)) / cap[:, :, :NALT].mean((0, 2))).round(3),
    )


def equal_time_counts(t):
    """Bootstrap whole timing repetitions, paired across timed competitors within each group."""
    ts = t["single"]
    rng = np.random.default_rng(PAIR + 1)
    n = t["counts"]
    result = np.empty((1 + REPS, *n.shape))
    result[0] = t["paid"]
    for b, s, j in np.ndindex(6, 2, 4):
        data = ts[b, s, j]
        R = data.shape[0]
        repeat = rng.integers(R, size=(REPS, R))
        for k, stride in enumerate(STRIDE):
            x = data[..., 0] / data[..., k + 1]
            ratio = np.median(x[repeat], axis=(1, 2))
            result[1:, b, s, j, k] = stride * np.ceil(n[b, s, j, k] * np.maximum(1.0, ratio) / stride)
    return result


def time_scores(t, bernoulli, flow, wide, full, actual, extra):
    timing = t["single"]
    counts = equal_time_counts(t)
    ratios = {"cap": full, "actual": actual}
    for k, name in enumerate(("warm64", "warm32", "pre64", "pre32")):
        ratios[name] = flow / pool(bernoulli / counts[..., k])
    for key, numer, denom in (
        ("cold64", 7, 1),
        ("cold32", 7, 2),
        ("batch64", 0, 1),
        ("batch32", 0, 2),
        ("wide64", 5, 1),
        ("verified64", 0, 1),
        ("verified32", 0, 2),
    ):
        block = (
            t["batched"] if key.startswith("batch") else t["verify"] if key.startswith("verified") else timing
        )
        samples = t["paid"] if key.startswith("verified") else t["counts"]
        m = np.median(block[..., numer] / block[..., denom], axis=(-1, -2)) * samples[..., denom - 1]
        ratios[key] = (wide if key == "wide64" else flow) / pool(bernoulli / m)
    ratios.update(extra)
    # Simultaneous maximum studentized absolute deviation on the two primary metrics.
    primary = np.stack((full, ratios["warm64"]), axis=-1)
    sd = primary[1:].std(0, ddof=1)
    dev = np.abs(primary[1:] - primary[0]) / np.maximum(sd, 1.0e-12)
    t95 = np.percentile(dev.reshape(REPS, -1).max(1), 95)
    joint = primary[0] + t95 * sd
    print("Joint standardized 95% cutoff", t95, "across", primary[0].size, "primary cells")
    rows = []
    for key, data in ratios.items():
        ci = band(data)
        print(
            key,
            "pooled",
            *map(fmt, ci[:, 6].reshape(3, -1).T),
            "max single-base point,upper",
            np.round([data[0, :6].max(), ci[2, :6].max()], 3),
        )
        for b, name in enumerate(GROUPS):
            for s, sig in enumerate(SCALE):
                if key in ("cap", "warm64", "warm32", "sparse"):
                    print(" ", key, name, sig, *map(fmt, ci[:, b, s].T))
                for j, cap0 in enumerate(CAPS):
                    ju = joint[b, s, j, int(key == "warm64")] if key in ("cap", "warm64") else "NA"
                    rows.append([name, sig, cap0, key, *ci[:, b, s, j], ju])
    table("matches.tsv", "base sigma cap comparator ratio lo hi simultaneous_upper", rows)
    tests = np.all(band(primary)[2] < 1, axis=-1)
    for s, sig in enumerate(SCALE):
        print(
            "P1/P2 dual upper <1",
            sig,
            "all-six common",
            tests[:6, s].all(0).astype(int),
            "ARC",
            tests[0, s].astype(int),
            "pooled",
            tests[6, s].astype(int),
            "joint all-six",
            (joint[:6, s] < 1).all((0, 2)).astype(int),
        )
    print("Point/interval coverage conditional on checkpoints, geometry selection and calibration pilots.")
    print("Time calibration counts are rounded up in sampling's favor on residual mismatch.")


def timing_panel():
    t = archive("timing")
    rows = []
    print("Native timing in microseconds. Methods", *t["order"], "on CPU", t["core"])
    print(
        "pilot0 rows start at 2880/draw rounded up to 16, pilot1 at first calibration, verify rechecks paid."
    )
    for key, nkey in (
        ("pilot0", "count0"),
        ("pilot1", "count1"),
        ("single", "counts"),
        ("verify", "paid"),
        ("batched", "counts"),
    ):
        x = t[key] / 1000.0
        if key == "batched":
            x /= t["single"].shape[-2]
        n = t[nkey]
        print(key, "repetitions", x.shape[3], "calls per cell/rep", x.shape[4])
        for j, B in enumerate(CAPS):
            xj = x[:, :, j]
            q = np.percentile(xj, [10, 50, 90], axis=(0, 1, 2, 3))
            print(
                B,
                "nsamples",
                np.median(n[:, :, j], (0, 1)).astype(int),
                "us p10 p50 p90",
                q.round(1).tolist(),
            )
            for b, s in np.ndindex(6, 2):
                a = xj[b, s]
                for h, name in enumerate(t["order"][: a.shape[-1]]):
                    y = a[..., h]
                    k = n[b, s, j, h - 1] if 0 < h < 5 else 0
                    rows.append(
                        [
                            key,
                            NAMES[b],
                            SCALE[s],
                            B,
                            name,
                            k,
                            *np.percentile(y, [10, 50, 90]),
                            y.mean(),
                            np.median(y / a[..., 0]),
                            y.size,
                        ]
                    )
    table(
        "timing.tsv",
        "stage base sigma cap method iid_rows us_p10 us_p50 us_p90 us_mean median_over_flow n",
        rows,
    )
    print("Calibration residuals, paired iid/flow call ratio. Median and worst absolute cell median error")
    for key in ["single", "verify"]:
        x = t[key]
        q = np.median(x[..., 1:5] / x[..., :1], axis=(3, 4))
        print(key, np.median(q, (0, 1, 2)).round(4), np.abs(q - 1).max((0, 1, 2)).round(4))
        print("count medians and ranges", np.percentile(t["paid"], [0, 50, 100], axis=(0, 1)).astype(int))
    print("P3 paired p10,50,90 flow / plain latency, per sigma and cap")
    for s in range(2):
        z = t["single"][:, s]
        print(SCALE[s], np.percentile(z[..., 0] / z[..., 6], [10, 50, 90], axis=(0, 2, 3)).round(4))


def conditional_scores():
    z = archive("conditional")
    methods = z["methods"].tolist()
    raw, cond, scores, risk, targets, hirisk = truth(["truth", "cond", "scores", "risk", "targets", "hirisk"])
    sub = pool(resample(scores))
    cm = sub[..., 0]
    print(
        "P4 conditional MSE over common paid contexts vs split truth, 2 x",
        STRATA,
        "strata",
        NC,
        "models/base/sigma",
    )
    print("Methods", methods)
    print(
        "Mean ray half-difference variance",
        np.mean(np.diff(cond.astype(float) / STRATA, axis=3) ** 2, axis=(0, 2, 3, 4)) / 4,
    )
    rows = []
    mb, ratio = band(cm), band(cm[..., :1] / cm)
    for b, name in enumerate(GROUPS):
        for s, sig in enumerate(SCALE):
            print(
                name,
                sig,
                cm[0, b, s].round(7),
                "flow/straight",
                fmt(ratio[:, b, s, methods.index("straight")]),
                "fixed/flow",
                fmt(band(cm[:, b, s, methods.index("fixed")] / cm[:, b, s, 0])),
            )
            for j, method in enumerate(methods):
                rows.append([name, sig, method, *mb[:, b, s, j], sub[0, b, s, j, 1], *ratio[:, b, s, j]])
    table("conditional.tsv", "base sigma method mse lo hi bias flow_over_method ratio_lo ratio_hi", rows)
    p, v = noise(raw)
    for count, rr, B in [(NC, risk, CAPS[-1]), (NH_DIAG, hirisk, HI[-1])]:
        block = pool(resample(np.concatenate([rr, v[:, :, :count, None] / (B // 2880)], axis=-1)))
        q = band(block[..., :5] / block[..., 7:])
        print(
            "Attribution at",
            B,
            count,
            "per cell. Gap, context, cross, total, single iid D per orientation at same nodes / full iid, then gap and context bias.",
        )
        for b, name in enumerate(GROUPS):
            for s, sig in enumerate(SCALE):
                print(name, sig, *map(fmt, q[:, b, s].T), *block[0, b, s, 5:7].round(7))
    print(
        "Targeted diagnostic. Uncapped all 720 faces. Policies both charge the same two shifts per selected ray."
    )
    print(
        "Policies last M, smallest lead/spread, smallest lead/threshold. True missed mass selected over all presumed safe mass, relative capture vs smallest leads. Cost before and after two checks."
    )
    details = z["detail"]
    base = details[..., :4]
    ms = (base - p[:, :, :NC, None]) ** 2 - v[:, :, :NC, None] / REF
    a = pool(resample(targets))
    risk = pool(resample(ms))

    def capture(num, den):
        with np.errstate(divide="ignore", invalid="ignore"):
            x = num / den
        return band(np.where(np.isfinite(x), x, np.nan))

    probs = capture(a[..., 1:, 1], a[..., 0:1, 1])
    gain = capture(a[..., 1:2, 1], a[..., 2:, 1])
    loss = band(risk[..., 1:] / risk[..., :1])
    rows = []
    for b, name in enumerate(GROUPS):
        for s, sig in enumerate(SCALE):
            k = a[0, b, s]
            d = pick(details, b, s).mean(0)
            print(
                name,
                sig,
                "share last",
                round(k[1, 0] / k[0, 0], 4),
                "miss share",
                *map(fmt, probs[:, b, s].T),
                "last/lead capture",
                *map(fmt, gain[:, b, s].T),
                "mean ops",
                int(d[4]),
                "+",
                int(d[5]),
                "paired MSE vs before",
                *map(fmt, loss[:, b, s].T),
            )
            for j, label in enumerate(("all_safe", "last", "lead", "scaled")):
                target = k[j]
                rows.append(
                    [
                        name,
                        sig,
                        label,
                        *target[:6],
                        *(target[6:] / max(target[0], 1)),
                        d[4],
                        d[5],
                        d[7],
                        risk[0, b, s, j],
                        *(band(risk[:, b, s, j] / risk[:, b, s, 0])),
                    ]
                )
    table(
        "targets.tsv",
        "base sigma target mean_selected mean_missed caught_either changed_choice last_mask_change last_mask_same "
        "mse_before mse_recheck mse_fixed_last base_ops add_ops last_lead_overlap model_mse over_base lo hi",
        rows,
    )
    print(
        "Last M, pooled. Fraction of missed mass visible by k2 or k3, changed endpoint winner when last gate frozen, some last gate changed, conditional MSE before, with recheck, only final gate frozen."
    )
    for s, sig in enumerate(SCALE):
        x = a[:, 6, s, 1]
        print(
            sig,
            (x[0, 2:5] / x[0, 1]).round(5),
            (x[0, 6:] / x[0, 0]).round(7),
            "fixed last / live",
            fmt(band(x[:, 8] / x[:, 7])),
        )


def reference_checks():
    truth_counts, clean = truth(["truth", "clean"])
    p, v = noise(truth_counts)
    std = (truth_counts[..., 0] - truth_counts[..., 1]) / np.sqrt(REF * v)
    print("Mean accuracy and split reference noise rms (unit expectation) for each base x sigma")
    for b, name in enumerate(NAMES):
        print(
            name,
            p[b].mean(-1).round(5),
            np.sqrt(np.mean(std[b] ** 2, axis=1)).round(4),
            "range",
            p[b].min(-1).round(4),
            p[b].max(-1).round(4),
        )
    cp = clean.sum(1) / CLEAN_REF
    z = archive("forecast")
    print("Clean weights, iid truth with SE, estimates and work")
    for b, name in enumerate(NAMES):
        print(
            name,
            round(cp[b], 7),
            round(np.sqrt(cp[b] * (1.0 - cp[b]) / CLEAN_REF), 7),
            *z["clean"][b, :, 0].round(6),
            *z["clean"][b, :, 1].astype(int),
        )


if __name__ == "__main__":
    print(
        "Bootstrap",
        REPS,
        "direction resamples within each base",
        PAIR,
        "timing resamples",
        PAIR + 1,
        "all methods, caps and scales paired by direction. No exclusions.",
    )
    print("Weights", NAMES, "noise", SCALE, "PCG64", ROOTSEED, "+b, n", N, "per base per sigma, ref", REF)
    reference_checks()
    timing_panel()
    risk_panel()
    conditional_scores()
    risk_panel(True)
