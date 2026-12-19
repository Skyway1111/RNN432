"""Score frozen forecasts and observed controls. See protocol.txt for primary tests."""

import area
import numpy as np
from conditional import GROUPS, LABELS
from replicate import METHODS
from resample import Table, interval, resample, simultaneous, stack
from study import CASES, HIGH, HIGH_CASES, LEVELS, NC, NH, NL, OUT, REF, read

import data

METHOD = Table(
    "metrics",
    "base sigma cap method mse full lo hi actual lo_a hi_a area_minus_method lo_d hi_d bias bias_lo bias_hi spend min_spend max_spend stopped over_cap",
)
BENCH = Table("bench", "base sigma cap denominator area_ratio lo hi")
WORK = Table(
    "work",
    "base sigma cap "
    + " ".join(area.FIELDS[1:])
    + " max_work min_work stops dense_over doubled_over",
)
TIMING = Table(
    "time",
    "base sigma cap draws64 draws32 us_area us64 us32 us_center us_gap ratio64 ratio32 verified64 verified32 us_geometry",
)
REFS = Table("targets", "base sigma R mean min max reference_rmse half_z2")
PREC = Table(
    "precision",
    "base sigma cap variant mean_abs max_abs over_1e5 over_1e4 changed_work changed_stop",
)
SIM = Table("simultaneous", "family base sigma cap target estimate lower upper multiplier")
COND = Table("conditional", "base sigma subset method mse lo hi area_minus_method lo_d hi_d")
PART = Table("parts", "base sigma metric value lo hi")
LAYOUT = Table("layouts", "base sigma cap layout full lo hi min_charge max_charge")
SPREAD = Table("variation", "base sigma cap method bias_term centered lo hi")
REPEAT = Table(
    "replication",
    "base sigma cap method full lo hi area_minus_method lo_d hi_d mean_spend max_spend",
)
MATCH = Table("pairs", "base sigma cap layout joint center diff lo hi joint_spend center_spend")
TRACE = []


def say(*args):
    v = " ".join(map(str, args))
    TRACE.append(v)
    print(v, flush=True)


def rows(b):
    return slice(None) if b == "pool" else slice(data.NAMES.index(b), data.NAMES.index(b) + 1)


def time_prices(large, levels):
    paid, ns = stack("large" if large else "time", "paid", "ns")
    mult = np.array([8, 16])
    factors = ns[..., 1:3] / ns[..., :1]
    n = paid * np.median(1 / factors, axis=(-3, -2))
    verified = np.maximum(paid, np.ceil(n / mult).astype(int) * mult)
    geo = (
        np.median(read("cold")["ns"], 1)[-len(levels) :]
        if large
        else np.median(read("cold")["ns"], 1)[: len(levels)]
    )
    overhead = geo[None, None, :, None] / np.median(ns[..., 1:3], axis=(-3, -2))
    cold = verified + np.ceil(overhead * paid / mult).astype(int) * mult
    for b in (*data.NAMES, "pool"):
        idx = rows(b)
        for s, sigma in enumerate(data.SIGMAS):
            for g, cap in enumerate(levels * area.LEVEL):
                TIME_CELL = (idx, s, g)
                med = np.median(ns[TIME_CELL], axis=(0, 1, 2))
                ratios = np.median(factors[TIME_CELL], axis=(0, 1, 2))
                TIMING.add(
                    b,
                    sigma,
                    cap,
                    *np.median(paid[TIME_CELL], 0),
                    *(med * 0.001),
                    *ratios,
                    *np.median(verified[TIME_CELL], 0),
                    geo[g] * 0.001,
                )
                if b == "pool":
                    say(
                        "time",
                        sigma,
                        cap,
                        "median_us area iid64 iid32 center gap",
                        np.round(med * 0.001, 2),
                        "median_paid",
                        np.median(paid[TIME_CELL], 0),
                        "iid/area",
                        np.round(ratios, 3),
                    )
    return paid, verified, cold


def reference(large):
    counts = stack("ref", "main")
    if large:
        counts = counts[:, :, :NH] + stack("ref", "extra")
    R = REF * (4 if large else 1)
    p = counts.sum(-1) / R
    v = p * (1 - p) * R / (R - 1)
    split = counts / (R // 2)
    assert np.all(v > 0)
    for b in (*data.NAMES, "pool"):
        for s, sigma in enumerate(data.SIGMAS):
            cell = rows(b), s
            t = p[cell]
            chi = ((split[cell][..., 1] - split[cell][..., 0]) ** 2 / (4 * v[cell] / R)).mean()
            REFS.add(b, sigma, R, t.mean(), t.min(), t.max(), np.sqrt(v[cell].mean() / R), chi)
    return p, v, split, R


def sampling(p, v, R, paid):
    q, sparse, hits, counts = stack("controls", "nominal", "sparse", "timed", "paid")
    np.testing.assert_array_equal(counts, paid)
    sparse_y = sparse[..., 1] / sparse[..., 2]
    y = np.concatenate(
        [
            (q / (data.CAPS // 2880))[..., None],
            hits / paid[:, :, None],
            sparse_y.mean(-1)[..., None],
        ],
        -1,
    )
    bias = y - p[..., None, None]
    loss = bias**2 - v[..., None, None] / R
    loss[..., -1] = ((sparse_y - p[..., None, None]) ** 2).mean(-1) - v[..., None] / R
    cost = np.empty_like(y)
    cost[..., 0] = (data.CAPS // 2880) * 2880
    cost[..., 1:3] = paid[:, :, None] * 2880
    cost[..., -1] = sparse[..., 0].mean(-1)
    return loss, bias, cost, sparse[..., 2]


def precision(y, c, d, levels):
    for b in (*data.NAMES, "pool"):
        for s, sigma in enumerate(data.SIGMAS):
            for g, B in enumerate(levels * area.LEVEL):
                k = rows(b), s, slice(None), g
                for label in ("direct", "wide"):
                    j = CASES.index(label)
                    z = abs(y[k][..., 0] - y[k][..., j])
                    PREC.add(
                        b,
                        sigma,
                        B,
                        label,
                        z.mean(),
                        z.max(),
                        (z > 1e-5).sum(),
                        (z > 1e-4).sum(),
                        (c[k][..., 0] != c[k][..., j]).sum(),
                        (d[k][..., 0] != d[k][..., j]).sum(),
                    )


def main(large=False):
    y, c, d, detail = stack("high" if large else "pred", "y", "c", "done", "detail")
    names = HIGH_CASES if large else CASES
    levels = np.array(HIGH if large else LEVELS)
    caps = levels * area.LEVEL
    assert np.all(c <= caps[:, None])
    p, v, split, R = reference(large)
    paid, verified, cold = time_prices(large, levels)
    err = y - p[..., None, None]
    loss = err**2 - v[..., None, None] / R
    direct = (y[..., 0] - split[..., 0, None]) * (y[..., 0] - split[..., 1, None])
    cost = c
    if not large:
        precision(y, c, d, levels)
        sl, sb, sc, sparse_n = sampling(p, v, R, paid)
        loss = np.concatenate([loss, sl], -1)
        err = np.concatenate([err, sb], -1)
        cost = np.concatenate([cost, sc], -1)
        names += ("iid_nominal", "iid_warm64", "iid_warm32", "sparse")
    full = v[..., None] / (caps // 2880)
    actual = v[..., None, None] / (cost // 2880)
    a = c[..., 0]
    geom = levels * 110 * area.GEOM
    dense = a + detail[..., -1]
    prices = {
        "full": full,
        "actual": actual[..., 0],
        "first_sign": v[..., None] / ((caps - 2048) // 2512),
        "dense": v[..., None] / (dense // 2880),
        "double_geo": v[..., None] / ((a + geom) // 2880),
        "dense_double": v[..., None] / ((dense + geom) // 2880),
    }
    for x, tag in ((paid, "warm"), (verified, "verify"), (cold, "cold")):
        for j, bits in enumerate((64, 32)):
            prices[f"{tag}{bits}"] = v[..., None] / x[:, :, None, :, j]
    if not large:
        prices["sparse_analytic"] = (v[..., None, None] / sparse_n).mean(-1)
    stat = dict(
        mse=loss,
        error=err,
        actual=actual,
        split=direct,
        **{"price_" + k: t for k, t in prices.items()},
    )
    together = []
    sum_bias2 = 0.0
    for b, m in resample(stat):
        f = m["price_full"]
        a = m["mse"][..., 0]
        ratios = m["mse"] / f[..., None]
        norm = interval(ratios)
        spent = interval(m["mse"] / m["actual"])
        delta = interval(ratios[..., :1] - ratios)
        bias = interval(m["error"])
        # Decompose the finite panel per base. The mean also contains reference noise.
        noise = f * (caps // 2880) / (R * p.shape[-1])
        if b != "pool":
            b2 = m["error"] ** 2 - noise[..., None]
            sum_bias2 += b2
        else:
            b2 = sum_bias2 / len(data.NAMES)
        centered = interval((m["mse"] - b2) / f[..., None])
        for s, sigma in enumerate(data.SIGMAS):
            for g, B in enumerate(caps):
                k = rows(b), s, slice(None), g
                work = detail[k].reshape(-1, detail.shape[-1])
                k2 = s, g
                WORK.add(
                    b,
                    sigma,
                    B,
                    *work.mean(0),
                    work[:, 0].max(),
                    work[:, 0].min(),
                    (work[:, 1] < levels[g] * 110).sum(),
                    (dense[k] > B).sum(),
                    (work[:, 0] + geom[g] > B).sum(),
                )
                for j, label in enumerate(names):
                    h = k2 + (j,)
                    charges = cost[k][..., j]
                    stop = -1
                    if j < d.shape[-1] and d[k][..., j].min() >= 0:
                        stop = (d[k][..., j] < levels[g] * 110).sum()
                    SPREAD.add(b, sigma, B, label, b2[0][h] / f[0, s, g], *centered[h])
                    METHOD.add(
                        b,
                        sigma,
                        B,
                        label,
                        m["mse"][0][h],
                        *norm[h],
                        *spent[h],
                        *delta[h],
                        *bias[h],
                        charges.mean(),
                        charges.min(),
                        charges.max(),
                        stop,
                        (charges > B).sum(),
                    )
        references = {k: m["price_" + k] for k in prices}
        references.update(
            {
                label: m["mse"][..., j]
                for j, label in enumerate(names)
                if j
                and label not in ("wide", "direct", "fixed", "stationary", "whole", "whole_center")
            }
        )
        for label, denom in references.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                val = interval(a / denom)
            for s, sigma in enumerate(data.SIGMAS):
                for g, B in enumerate(caps):
                    BENCH.add(b, sigma, B, label, *val[s, g])
        for s, sigma in enumerate(data.SIGMAS):
            for g, B in enumerate(caps):
                BENCH.add(b, sigma, B, "split_full", *interval(m["split"][:, s, g] / f[:, s, g]))
        pair = np.stack([ratios[..., 0], a / m["price_warm64"]], -1)
        together.append(pair)
        if b in ("pool", "example"):
            for s, sigma in enumerate(data.SIGMAS):
                for key, z in [
                    ("full", pair[..., 0]),
                    ("warm64", pair[..., 1]),
                    ("warm32", a / m["price_warm32"]),
                ]:
                    say(b, sigma, key, "ratio, lo, hi", interval(z[:, s]).round(5).tolist())
        if b == "pool":
            for j, name in enumerate(names):
                say(
                    "pooled",
                    name,
                    "ratio",
                    norm[:, :, j, 0].round(5).tolist(),
                    "bias",
                    bias[:, :, j, 0].round(7).tolist(),
                )
            if not large:
                diffs = ratios[..., :1] - ratios[..., [names.index("gap"), names.index("rank")]]
                bands, cut = simultaneous(diffs)
                for s, sigma in enumerate(data.SIGMAS):
                    for g, B in enumerate(caps):
                        for j, label in enumerate(("gap", "rank")):
                            SIM.add("P3", "pool", sigma, B, label, *bands[s, g, j], cut)
                say(
                    "P3 max-t", round(cut, 4), "area - gap/rank normalized", bands.round(5).tolist()
                )
                say("P3 both upper below zero", (bands[..., 2] < 0).all(-1).tolist())
    if not large:
        tests = np.stack(together, axis=1)
        wins = interval(tests)[..., 2] < 1
        say("P1 and P2 common caps", wins[-1].all(0).sum(0), "ARC .002", wins[0, 0].sum(0))
        bands, cut = simultaneous(tests)
        say("Joint 112 comparison multiplier", round(cut, 4))
        for i, b in enumerate((*data.NAMES, "pool")):
            for s, sigma in enumerate(data.SIGMAS):
                for g, B in enumerate(caps):
                    for j, label in enumerate(("full", "warm64")):
                        SIM.add("secondary", b, sigma, B, label, *bands[i, s, g, j], cut)


def layouts():
    y, c = stack("pred", "y", "c")
    alt, paid = stack("pred", "alt", "paid")
    names = ["area", "omit"] + [f"j{i}" for i in range(alt.shape[-1])]
    idx = [0, CASES.index("omit")]
    pred = np.concatenate([y[:, :, :NL, ..., idx], alt], -1)
    cost = np.concatenate([c[:, :, :NL, ..., idx], paid], -1)
    assert np.array_equal(pred[..., 2], y[:, :, :NL, :, CASES.index("neutral")])
    line, line_cost = stack("compare", "line", "cost")
    hit = stack("ref", "main")[:, :, :NL]
    p = hit.sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    score = (pred - p[..., None, None]) ** 2 - v[..., None, None] / REF
    full = v[..., None] / (data.CAPS // 2880)
    line_loss = ((line - p[..., None, None]) ** 2 - v[..., None, None] / REF).mean(-1)
    for b, m in resample({"score": score, "full": full, "line": line_loss}):
        intervals = interval(m["score"] / m["full"][..., None])
        y = m["score"][..., 2:].mean(-1) / m["full"]
        x = m["line"] / m["full"]
        delta = interval(y - x)
        for s, sigma in enumerate(data.SIGMAS):
            for g, B in enumerate(data.CAPS):
                cell = (rows(b), s, slice(None), g)
                MATCH.add(
                    b,
                    sigma,
                    B,
                    "unselected12",
                    y[0, s, g],
                    x[0, s, g],
                    *delta[s, g],
                    paid[cell].mean(),
                    line_cost[cell].mean(),
                )
        for s, sigma in enumerate(data.SIGMAS):
            for g, B in enumerate(data.CAPS):
                for j, name in enumerate(names):
                    k = (rows(b), s, slice(None), g, j)
                    LAYOUT.add(b, sigma, B, name, *intervals[s, g, j], cost[k].min(), cost[k].max())
        if b == "pool":
            a = intervals[..., 0]
            say(
                "alternate layout subset selected / omitted / 12 unselected mean",
                np.stack([a[..., 0], a[..., 1], a[..., 2:].mean(-1)], -1).round(4).tolist(),
            )


def matched():
    y, c = stack("compare", "y", "c")
    hit = stack("ref", "main")
    p = hit.sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    score = (y - p[..., None, None]) ** 2 - v[..., None, None] / REF
    full = v[..., None] / (data.CAPS // 2880)
    for b, m in resample({"score": score, "full": full}):
        r = m["score"] / m["full"][..., None]
        for j, label in enumerate(("whole_paid", "whole_all")):
            diff = interval(r[..., j] - r[..., j + 2])
            for s, sigma in enumerate(data.SIGMAS):
                for g, B in enumerate(data.CAPS):
                    k = (rows(b), s, slice(None), g)
                    MATCH.add(
                        b,
                        sigma,
                        B,
                        label,
                        r[0, s, g, j],
                        r[0, s, g, j + 2],
                        *diff[s, g],
                        c[k][..., j].mean(),
                        c[k][..., j + 2].mean(),
                    )
            if b == "pool":
                say(label, "joint-minus-center", diff.round(6).tolist())


def repeat():
    y, c = stack("repeat", "y", "c")
    hit = stack("pcg", "hit")
    p = hit.sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    score = (y - p[..., None, None]) ** 2 - v[..., None, None] / REF
    full = v[..., None] / (data.CAPS // 2880)
    assert np.all(c <= data.CAPS[:, None])
    for b, m in resample({"score": score, "full": full}):
        ratio = m["score"] / m["full"][..., None]
        diff = interval(ratio[..., :1] - ratio)
        r = interval(ratio)
        for s, sigma in enumerate(data.SIGMAS):
            for g, B in enumerate(data.CAPS):
                for j, method in enumerate(METHODS):
                    k = (rows(b), s, slice(None), g, j)
                    REPEAT.add(
                        b, sigma, B, method, *r[s, g, j], *diff[s, g, j], c[k].mean(), c[k].max()
                    )
        if b == "pool":
            bands, cut = simultaneous(ratio[..., :1] - ratio[..., 2:])
            for s, sigma in enumerate(data.SIGMAS):
                for g, B in enumerate(data.CAPS):
                    for j, label in enumerate(METHODS[2:]):
                        SIM.add("replication", "pool", sigma, B, label, *bands[s, g, j], cut)
            say("PCG replication", METHODS, ratio[0].round(5).tolist())
            say("PCG both upper below zero", (bands[..., 2] < 0).all(-1).tolist())


def diagnostics():
    local, parts, target, shot, drift, bias = stack(
        "cond", "local", "parts", "target", "shot", "drift", "bias"
    )
    y = stack("pred", "y")[:, :, :NC, -1, : len(LABELS)]
    ref = stack("ref", "main")[:, :, :NC]
    p = ref.sum(-1) / REF
    v = p * (1 - p) * REF / (REF - 1)
    half = ref / (REF // 2)
    # Cross-couple independent references. All four terms sum to the split full loss.
    a = y[..., None] - target[..., None, :]
    r = target - half
    cond = a[..., 0] * a[..., 1]
    outer = r[..., 0] * r[..., 1]
    cross = a[..., 0] * r[..., 1, None] + a[..., 1] * r[..., 0, None]
    total = (y - half[..., 0, None]) * (y - half[..., 1, None])
    np.testing.assert_allclose(cond + outer[..., None] + cross, total, atol=1e-15)
    np.testing.assert_allclose(parts.sum(-1), local[..., 1, 0], atol=1e-14)
    np.testing.assert_allclose(bias[..., 0, :], y - target.mean(-1, keepdims=True), atol=5e-14)
    stat = {
        "local": local,
        "part": parts,
        "cond": cond,
        "outer": outer,
        "cross": cross,
        "total": total,
        "full": v / (data.CAPS[-1] // 2880),
        "draw": shot + outer,
        "drift": drift,
        "bias": bias[..., 0, :],
    }
    for b, m in resample(stat):
        e = m["local"]
        q = interval(e)
        diff = interval(e[..., :1] - e)
        for s, sigma in enumerate(data.SIGMAS):
            for g, name in enumerate(GROUPS):
                for j, label in enumerate(LABELS):
                    COND.add(b, sigma, name, label, *q[s, g, j], *diff[s, g, j])
        f = m["full"]
        values = {"outer": m["outer"] / f, "one_draw": m["draw"] / f, "joint_bias": m["drift"]}
        for j, tag in enumerate(("gates", "physical", "interaction")):
            values[tag] = m["part"][..., j]
        for j, label in enumerate(LABELS):
            for k in ("cond", "cross", "total"):
                values[label + "_" + k] = m[k][..., j] / f
            values[label + "_bias"] = m["bias"][..., j]
        for k, z in values.items():
            for s, sigma in enumerate(data.SIGMAS):
                PART.add(b, sigma, k, *interval(z[:, s]))
        if b == "pool":
            for s, sigma in enumerate(data.SIGMAS):
                say(
                    "P4",
                    sigma,
                    "conditional",
                    LABELS,
                    "all",
                    q[s, 0, :, 0].tolist(),
                    "joint",
                    q[s, 1, :, 0].tolist(),
                )
                say("P4 difference area minus fixed,stagger", diff[s, 0, [2, 5]].tolist())
                say(
                    "split",
                    sigma,
                    "conditional outer cross total one_draw",
                    [
                        round(float(values[k][0, s]), 6)
                        for k in ("area_cond", "outer", "area_cross", "area_total", "one_draw")
                    ],
                )
                say("joint error", sigma, "gate geometry interaction", m["part"][0, s].tolist())


if __name__ == "__main__":
    main()
    main(True)
    layouts()
    matched()
    repeat()
    diagnostics()
    for t in (
        MATCH,
        REPEAT,
        METHOD,
        BENCH,
        WORK,
        TIMING,
        REFS,
        PREC,
        SIM,
        COND,
        PART,
        LAYOUT,
        SPREAD,
    ):
        t.write()
    (OUT / "raw.txt").write_text("\n".join(TRACE) + "\n")
