"""Report all frozen outcomes, including incomplete quadratures and failed predictions."""

import sys
import numpy as np

from cohorts import LEVELS, STARTS, read, OUT
from inference import B, N, Study, band, brief, interval, means, row, write
from cohorts import METHOD, METHODS, WIDTH


def common_pass(x, threshold=1):
    return int(np.sum((x[..., 2] < threshold).all(0)))


def endpoints(a):
    print("\nGROUP", a.label, a.ids, "models", a.p.size, "rows per copy", a.R)
    print(
        "means",
        brief(a.p.mean((0, 2))),
        "between learner sd",
        brief(a.p.mean(2).std(0)),
    )
    print("iid dense denominators", N, "mean mse", a.iid.mean(0))
    print(
        "reference variance",
        a.v.mean((0, 2)) / a.R,
        "vs half difference",
        ((a.parts[..., 0] - a.parts[..., 1]) ** 2).mean((0, 2)) / 4,
    )
    live, area, flow, refine = a.L[..., :4].transpose(3, 0, 1, 2)
    dl = a.counters("live_dense", live, a.iid, True)
    da = a.counters("area_dense", area, a.iid, True)
    for j in range(2, len(METHOD)):
        a.counters(METHOD[j] + "_dense", a.L[..., j], a.iid)
    x = a.L[..., :1] - a.L[..., 1:4]
    z = interval(a.g, x, a.iid[..., None])
    for s, scale in enumerate(a.ids):
        for k, n in enumerate(LEVELS):
            for m in range(3):
                p, l, h = z[s, k, m]
                row(
                    "rivals",
                    group=a.label,
                    arm=scale,
                    level=n,
                    rival=METHOD[m + 1],
                    delta=p,
                    lower=l,
                    upper=h,
                )
    passed = (z[..., 2] < 0).all((0, 2))
    print("paired live - area/flow/refine divided by dense iid", brief(z[..., 0]))
    print("joint upper limit over all", z[..., 0].size, brief(z[..., 2]))
    print("caps beating three at once", np.array(LEVELS)[passed])
    for key, method in [("live", 0), ("area", 1)]:
        price = a.budget(method)
        paid = (a.v[..., None] / (price // 2880)).mean(2)
        a.counters(key + "_at_paid", a.L[..., method], paid)
        a.counters(
            key + "_iid_fused", a.L[..., method], a.v.mean(2)[..., None] / (B // 2368)
        )
        a.counters(
            key + "_with_double_geometry",
            a.L[..., method],
            (
                a.v[..., None]
                / (
                    (price + (146 if method == 0 else 110) * 720 * np.array(LEVELS))
                    // 2880
                )
            ).mean(2),
        )
    for j in (4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15):
        a.counters("live_minus_" + METHOD[j], live - a.L[..., j], a.iid)
    a.counters("area_minus_center", area - a.L[..., 5], a.iid)
    a.counters("refine_minus_area", refine - area, a.iid)
    if a.g == 2:
        return
    gap = interval(a.g, (refine - area)[:, 0, 1], a.iid[:, 0, 1])
    print(
        "P1 area caps <.55",
        common_pass(da, 0.55),
        "refine - area at .002 1.8M",
        brief(gap),
        "upper <.060",
        gap[2] < 0.06,
    )
    outcomes = {}
    for m, anchor in enumerate(("live", "area")):
        for j, bits in enumerate((64, 32)):
            count = a.paid[m, :, :, j]
            print("warm samples", anchor, bits, brief(count))
            risk = a.v.mean(2)[..., None] / count
            z = a.counters(anchor + "_warm" + str(bits), a.L[..., m], risk, True)
            if m:
                original = a.sealed[m, :, :, j]
                old = a.counters(
                    "area_sealed_warm" + str(bits),
                    a.L[..., m],
                    a.v.mean(2)[..., None] / original,
                )
                print(
                    "area sealed minus corrected counts",
                    brief(original - count),
                    "sealed MSE ratio",
                    brief(old[..., 0]),
                )
            outcomes[(anchor, bits)] = z
    nloss = np.sum((outcomes["area", 32][..., 1] > 1).any(0))
    print("P1 caps area provably losing at least one scale vs warm32", nloss)
    print(
        "P2 counts dense warm64 warm32 three named rivals",
        common_pass(dl),
        common_pass(outcomes["live", 64]),
        common_pass(outcomes["live", 32]),
        int(passed.sum()),
    )
    print(
        "split cross-check max absolute pooled ratio movement",
        np.max(abs((a.split - a.L).mean(0) / a.iid.mean(0)[..., None])),
    )
    print(
        "max work excess",
        np.max(a.budget() - B),
        "stops",
        np.sum(a.work[..., 0, 3] > 0, axis=(0, 2)),
    )


def padding(a):
    fee = read(f"pad{a.g}")["fee"]
    strict = read(f"strict{a.g}")["z"]
    target = 146 * np.array(LEVELS)
    assert (strict[..., 1] <= B).all()
    strict_loss = ((strict[..., 0] - a.p[..., None]) ** 2 - a.v[..., None] / a.R).mean(
        2
    )
    a.counters("live_strict_cap", strict_loss, a.iid, a.g == 0)
    print("counterfactual strict stops", np.sum(strict[..., 2] < target, axis=(0, 2)))
    price = a.budget() + fee
    print(
        "padding and reduction sensitivity, over cap by cell",
        np.sum(price > B, axis=(0, 2)),
    )
    a.counters(
        "live_padded_spend", a.L[..., 0], (a.v[..., None] / (price // 2880)).mean(2)
    )
    a.counters(
        "live_padded_fused", a.L[..., 0], (a.v[..., None] / (price // 2368)).mean(2)
    )
    for s, arm in enumerate(a.ids):
        for k, n in enumerate(LEVELS):
            row(
                "padding",
                group=a.label,
                arm=arm,
                level=n,
                primary=a.budget()[:, s, :, k].mean(),
                extra=fee[:, s, :, k].mean(),
                charged=price[:, s, :, k].mean(),
                exceeds=np.sum(price[:, s, :, k] > B[k]),
                total=price[:, s, :, k].size,
            )


def profiles(a):
    # Decompose errors without discarding learner heterogeneity.
    a.work[..., 2, 3] = read(f"pad{a.g}")["flow_missing"]
    V = a.iid.mean(0)
    for s, label in enumerate(a.ids):
        for k, n in enumerate(LEVELS):
            base = a.iid[:, s, k]
            for j, name in enumerate(METHOD):
                mse = a.L[:, s, k, j]
                o = a.offset[:, s, k, j]
                c = a.within[:, s, k, j]
                e = a.e[:, s, :, k, j]
                losses = mse / base
                cost, dense, active, missing = a.work[:, s, :, k, j].transpose(2, 0, 1)
                d = V[s, k]
                scale = a.p.shape[-1]
                row(
                    "metrics",
                    group=a.label,
                    arm=label,
                    level=n,
                    method=name,
                    mse=mse.mean(),
                    dense_ratio=mse.mean() / d,
                    mean_error=e.mean(),
                    offset=o.mean() / d,
                    centered=c.mean() / d,
                    expected_offset=(mse.mean() - c.mean() * scale / (scale - 1)) / d
                    if scale > 1
                    else "-",
                    median=np.median(losses),
                    q90=np.quantile(losses, 0.9),
                    maximum=losses.max(),
                    worst_start=a.start(losses.argmax(), s),
                    below_iid=np.sum(losses < 1),
                    below_live=np.sum(mse < a.L[:, s, k, 0]),
                    split_ratio=a.split[:, s, k, j].mean() / d,
                )
                row(
                    "work",
                    group=a.label,
                    arm=label,
                    level=n,
                    method=name,
                    mean=cost.mean(),
                    minimum=cost.min(),
                    maximum=cost.max(),
                    dense=dense.mean(),
                    over_if_dense=int((dense > B[k]).sum()),
                    active=active.mean(),
                    stops=(missing > 0).sum() if missing.min() >= 0 else "-",
                    max_missing=missing.max(),
                    actual_ratio=mse.mean() / np.mean(a.v[:, s] / (cost // 2880)),
                )
            errs = a.e[:, s, :, k, 0]
            stop = a.work[:, s, :, k, 0, 3] > 0
            changes = a.y[:, s, :, k, 0] - a.y[:, s, :, k, 14]
            overall = a.L[:, s, k, 0].mean()
            x = a.extra[:, s, :, k]
            row(
                "stopping",
                group=a.label,
                arm=label,
                level=n,
                stops=stop.sum(),
                starts=np.sum(stop.any(1)),
                stop_rate=stop.mean(),
                stop_mse_share=(a.loss[:, s, :, k, 0] * stop).mean() / overall,
                full_fp64_mse=a.L[:, s, k, 14].mean() / d,
                max_abs_any=abs(changes).max(),
                max_abs_complete=np.max(abs(changes[~stop])),
                rms_complete=np.mean(changes[~stop] ** 2) ** 0.5,
                median_missing_if_stopped=np.median(a.work[:, s, :, k, 0, 3][stop])
                if stop.any()
                else 0,
                mean_hinges=x[..., 0].mean(),
                mean_final_pieces=x[..., 1].mean(),
                mean_partial=x[..., 3].mean(),
            )
            for b in range(len(base)):
                numer = a.L[b, s, k] / base[b]
                row(
                    "base",
                    group=a.label,
                    arm=label,
                    start=a.start(b, s),
                    level=n,
                    mean_p=a.p[b, s].mean(),
                    mean_error=errs[b].mean(),
                    offset=a.offset[b, s, k, 0] / base[b],
                    within=a.within[b, s, k, 0] / base[b],
                    stops=int(stop[b].sum()),
                    **dict(zip(METHOD, numer)),
                )
    if a.g == 2:
        return
    for j in (0, 1, 2, 3, 4, 5, 9, 11, 12, 13):
        overall = a.L[..., j].mean(0) / V
        component = a.offset[..., j].mean(0) / V
        print(
            METHOD[j],
            "total",
            brief(overall),
            "offset",
            brief(component),
            "centered",
            brief(overall - component),
        )
    for j in (0, 1):
        print(
            METHOD[j],
            "per start wins vs iid",
            np.sum(a.L[..., j] < a.iid, axis=0),
            "worst normalized",
            brief((a.L[..., j] / a.iid).max(0)),
        )
        for h in (1, 2, 3):
            if j == h:
                continue
            diff = a.L[..., h] - a.L[..., j]
            offset = a.offset[..., h] - a.offset[..., j]
            a.counters(METHOD[h] + "_minus_" + METHOD[j] + "_offset", offset, a.iid)
            a.counters(
                METHOD[h] + "_minus_" + METHOD[j] + "_centered", diff - offset, a.iid
            )


def sparse(a):
    # Empirical stopped iid, expected risk using the funded count and a more favorable mask-free model.
    for u, j in enumerate((1, 3, 4, 9, 2), 2):
        count, hits, spent = np.moveaxis(a.sparse[..., u, :], -1, 0)
        assert np.all(spent <= a.work[..., j, 0 if j == 2 else 2])
        ref = (a.v[..., None] / count).mean(2)
        emp = ((hits / count - a.p[..., None]) ** 2 - a.v[..., None] / a.R).mean(2)
        key = "_matched_paid" if j == 2 else "_matched_active"
        a.counters(METHOD[j] + key, a.L[..., j], ref)
        a.counters(METHOD[j] + key + "_observed", a.L[..., j], emp)
    for u, name in enumerate(("active", "cap")):
        count, hits, spent = np.moveaxis(a.sparse[..., u, :], -1, 0)
        limits = a.work[..., 0, 2] if u == 0 else B
        assert np.all(spent <= limits)
        v = a.v[..., None]
        ref = (v / count).mean(2)
        emp = ((hits / count - a.p[..., None]) ** 2 - v / a.R).mean(2)
        print("sparse", name, "iid rows", brief(count.mean((0, 2))))
        a.counters("live_sparse_" + name, a.L[..., 0], ref, a.g == 0)
        a.counters("live_empirical_sparse_" + name, a.L[..., 0], emp)
        a.counters("live_minus_empirical_sparse_" + name, a.L[..., 0] - emp, a.iid)
        # Remove all selector and sign costs, then give iid a full second-step lookup saving.
        rate = (spent - 2048) / count
        for credit in (144, 368):
            optimistic = (limits - 2048) // np.maximum(1, rate - credit)
            a.counters(
                "live_sparse_" + name + "_save" + str(credit),
                a.L[..., 0],
                (v / optimistic).mean(2),
            )
        for s, scale in enumerate(a.ids):
            for k, n in enumerate(LEVELS):
                row(
                    "sparse",
                    group=a.label,
                    arm=scale,
                    level=n,
                    limit=name,
                    rows=count[:, s, :, k].mean(),
                    estimated_risk=ref[:, s, k].mean(),
                    empirical_risk=emp[:, s, k].mean(),
                    mean_spent=spent[:, s, :, k].mean(),
                    ops_per_draw=rate[:, s, :, k].mean(),
                    bias=(hits[:, s, :, k] / count[:, s, :, k] - a.p[:, s]).mean(),
                )


def beyond(a):
    if not (OUT / f"beyond{a.g}.npz").is_file():
        return
    data = read(f"beyond{a.g}")
    ns = data["ns"]
    z = data["pred"]
    cost = data["paid"]
    per = ((z - a.p[..., None]) ** 2 - a.v[..., None] / a.R).mean(2)
    reference = a.iid[:, :, 3, None]
    intervals = interval(a.g, a.L[:, :, 3, 0, None] - per, reference)
    ratio = per.mean(0) / reference.mean(0)
    time = np.median(ns[..., 1:] / ns[..., :1], axis=(1, 2))
    print(
        "live8 vs flow12, flow16, line16. time/ours",
        brief(time),
        "their ratio to iid at 7.2M",
        brief(ratio),
    )
    for s, label in enumerate(a.ids):
        for j, name in enumerate(("flow12", "flow16", "line16")):
            p, l, h = intervals[s, j]
            row(
                "beyond",
                group=a.label,
                arm=label,
                rival=name,
                price=cost[:, s, :, j].mean(),
                time=time[s, j],
                ratio=ratio[s, j],
                difference=p,
                low=l,
                high=h,
            )


def clocks(a):
    t = a.ns
    if (read_time := OUT / f"checktime{a.g}.npz").is_file():
        second = read(read_time.stem)
        np.testing.assert_array_equal(a.sealed, second["size"].transpose(2, 1, 0, 3))
        rates = second["inferred"].transpose(2, 1, 0, 3)
        for j, name in enumerate(("live", "area")):
            for u, bits in enumerate((64, 32)):
                risk = a.v.mean(2)[..., None] / rates[j, :, :, u]
                a.counters(name + "_second_core_" + str(bits), a.L[..., j], risk)
    cold = read("cold")["ns"]
    for k, n in enumerate(LEVELS):
        for j, m in enumerate(("live", "area", "refine", "flow", "line", "lattice")):
            row(
                "cold",
                group=a.label,
                method=m,
                level=n,
                median_us=np.median(cold[k, :, j]) / 1e3,
            )
    print("median us")
    for j, m in enumerate(METHODS):
        if 2 <= j < 8:
            continue
        print(m, brief(np.median(t[..., j], axis=(2, 3)) / 1e3))
    for s, label in enumerate(a.ids):
        for k, n in enumerate(LEVELS):
            v = read(f"wall{a.g}_{n}")
            for anchor in (0, 1):
                samples = v[f"match{s}{anchor}"]
                ns = v[f"ns{s}{anchor}"]
                method = METHODS if anchor == 0 else ("area", *METHODS[2:8])
                for j, m in enumerate(method):
                    x = ns[..., j]
                    rel = x / ns[..., 0]
                    ii = int(m in METHODS[5:8]) if m in METHODS[2:8] else None
                    row(
                        "time",
                        group=a.label,
                        arm=label,
                        level=n,
                        target=METHODS[anchor],
                        method=m,
                        median_us=np.median(x) / 1e3,
                        p10_us=np.quantile(x, 0.1) / 1e3,
                        p90_us=np.quantile(x, 0.9) / 1e3,
                        median_ratio=np.median(rel),
                        count="-" if ii is None else samples[ii],
                        paid="-" if ii is None else a.paid[anchor, s, k, ii],
                        sealed="-" if ii is None else a.sealed[anchor, s, k, ii],
                    )
    # Offer the fastest fresh implementation separately to each model using measured times.
    h = t[..., 2:8].reshape(*t.shape[:-1], 2, 3)
    match = np.stack(
        [[read(f"wall{a.g}_{n}")[f"match{s}0"] for n in LEVELS] for s in range(2)]
    )
    ratio = np.median(t[..., 0, None, None] / h, axis=2).max(-1)
    local = np.ceil(ratio * match[:, :, None, :] / WIDTH) * WIDTH
    local = local.transpose(2, 0, 1, 3)
    for i in range(2):
        a.counters(
            "live_per_model_warm" + str(64 >> i),
            a.L[..., 0],
            a.v.mean(2)[..., None] / local[..., i],
        )
    for rival in (
        "area",
        "center",
        "flow",
        "refine",
        "line",
        "points",
        "two",
        "fixed",
        "lattice",
        "lattice4",
        "lattice8",
        "lattice8f",
    ):
        ri = METHODS.index(rival)
        pred = METHOD.index(rival)
        gap = np.empty_like(a.iid)
        for s, label in enumerate(a.ids):
            for k, n in enumerate(LEVELS):
                ratios = np.median(t[s, ..., ri] / t[s, k, ..., 0], axis=(1, 2))
                afford = np.flatnonzero(ratios <= 1)
                b = afford[-1] if len(afford) else 0
                time = t[s, b, ..., ri] / t[s, k, ..., 0]
                rel = a.L[:, s, b, pred].mean() / a.iid[:, s, k].mean()
                gap[:, s, k] = a.L[:, s, k, 0] - a.L[:, s, b, pred]
                row(
                    "affordable",
                    group=a.label,
                    arm=label,
                    live_level=n,
                    rival=rival,
                    rival_level=LEVELS[b],
                    affordable=int(bool(len(afford))),
                    time_ratio=np.median(time),
                    live_mse=a.L[:, s, k, 0].mean() / a.iid[:, s, k].mean(),
                    rival_mse=rel,
                )
        a.counters("live_minus_affordable_or_minimum_" + rival, gap, a.iid)


def paired(a):
    def contrasts(key, y, p, v, q):
        # One change per pair. Independent references for the two members.
        loss = ((y - p[..., None, None]) ** 2 - v[..., None, None] / a.R).mean(1)
        same = (q - p**2 + v / a.R).mean(1)[:, None] / N
        free = v.mean(1)[:, None] / N
        clear = abs(p) > 3 * np.sqrt(v / a.R)
        assert np.all(same > 0)
        for j, name in enumerate(METHOD):
            agreement = np.sign(y[..., j]) == np.sign(p[..., None])
            z = interval(a.g, loss[..., j], same)
            for k, n in enumerate(LEVELS):
                row(
                    "changes",
                    group=a.label,
                    comparison=key,
                    level=n,
                    method=name,
                    true_rms=np.sqrt((p**2 - v / a.R).mean()),
                    disagree_prob=q.mean(),
                    se=np.sqrt(v.mean() / a.R),
                    bias=np.mean(y[..., k, j] - p),
                    mse=loss[:, k, j].mean(),
                    relative=z[k, 0],
                    lo=z[k, 1],
                    hi=z[k, 2],
                    independent=loss[:, k, j].mean() / free[:, k].mean(),
                    total=p.size,
                    correct=agreement[..., k].sum(),
                    clear=clear.sum(),
                    clear_correct=agreement[..., k][clear].sum(),
                )
            if j < 4:
                print(
                    "paired",
                    key,
                    name,
                    "MSE/common",
                    brief(z[:, 0]),
                    "sign",
                    brief(agreement.mean((0, 1))),
                    "clear",
                    clear.sum(),
                    brief(agreement[clear].mean(0)),
                )

    if a.g == 2:
        contrasts(
            "D-C",
            a.y[:, 2] - a.y[:, 3],
            a.p[:, 2] - a.p[:, 3],
            a.v[:, 2] + a.v[:, 3],
            a.xor,
        )
    else:
        for s, label in enumerate(a.ids):
            contrasts(
                "j1-j0_" + label,
                a.y[:, s, 1::2] - a.y[:, s, ::2],
                a.p[:, s, 1::2] - a.p[:, s, ::2],
                a.v[:, s, 1::2] + a.v[:, s, ::2],
                a.xor[:, s],
            )
        flip = a.xor[:, 2:].transpose(0, 2, 1).reshape(STARTS, -1)
        contrasts(
            "004-002",
            a.y[:, 1] - a.y[:, 0],
            a.p[:, 1] - a.p[:, 0],
            a.v[:, 1] + a.v[:, 0],
            flip,
        )


def conditional(a):
    z = read("local")
    sse = z["miss"].sum(2)
    count = z["num"].sum(2)
    print("P3 common lines", count.sum(0), "planned per arm", 192 * 2 * 146 * 8)
    print("P3 local mse live,full,point,two,fixed", sse.sum(0) / count.sum(0)[:, None])
    print(
        "P3 local uncapped full,point,two,fixed",
        z["allmiss"].sum((0, 2)) / (192 * 2 * 146 * 8),
    )
    print("complete FP64 max by scale", z["maxgap"].max((0, 2)))
    num = np.stack(
        [sse[..., 0], sse[..., 0], a.L[:, :, 3, 0] - 0.85 * a.L[:, :, 3, 9]], -1
    )
    den = np.stack([sse[..., 2], sse[..., 4], a.iid[:, :, 3]], -1)
    ci = interval(0, num, den)
    print(
        "P3 joint six live/points, live/fixed, live-.85 points",
        ci,
        "clears",
        ci[:, :, 2] < np.array([0.5, 0.5, 0]),
    )
    for s, scale in enumerate(a.ids):
        for j, k in enumerate(("live/points", "live/fixed", "live-.85points")):
            p, l, h = ci[s, j]
            row("mechanism", arm=scale, endpoint=k, value=p, lower=l, upper=h)
    print(
        "2D 144 narrow panels error (area,center,stationary,fixed)",
        z["strip"].mean((0, 2)),
        "integration noise",
        z["noise"].mean((0, 2)),
    )
    print(
        "2D ratio area/center",
        interval(0, z["strip"][..., 0].mean(2), z["strip"][..., 1].mean(2)),
    )
    v = z["flip"].mean(2)
    print(
        "same rows swapping the order, matched work 2*var(paired)/var(single) for <.04, .04-.16, >=.16",
        interval(0, 2 * v[..., 1], v[..., 0]),
    )
    print("mean accuracy on symmetric pairs", brief(v[..., 2].mean(0)))


def effects():
    u = read("policy")["f"]
    raw = read("effects")["counts"].sum(2)
    n = int(raw[0, 0, :8].sum())
    assert n == 2**18 and np.all(raw[:, :, :8].sum(2) == n)
    hits = (np.arange(8)[:, None] >> np.arange(3)) & 1
    p = (raw[:, :, :8] @ hits) / n
    # Positive T, S mean loss. Positive T-S means target was more damaging.
    coef = np.array([[1, 1, 0], [-1, 0, -1], [0, -1, 1]])
    change = p @ coef
    paired_square = raw[:, :, :8] @ ((hits @ coef) ** 2) / n
    reference = (paired_square - change**2) / (n - 1)
    forecasts = u[..., :3] @ coef
    loss = (forecasts - change[:, :, None, :]) ** 2 - reference[:, :, None, :]
    total = change**2 - (1 - 1 / STARTS) * reference
    scatter = total.mean(0) - change.mean(0) ** 2
    bt = means(2, total) - means(2, change) ** 2
    ratio = band(loss.mean(0) / scatter[:, None, :], means(2, loss) / bt[:, :, None, :])
    near = interval(2, raw[..., 9], raw[..., 8])
    shift = interval(2, change, 1.0)
    print("intervention, nearest positive unit-pulse hinge")
    print(
        "crossing rates",
        brief(raw[..., 8].mean(0) / n),
        "near A fraction point low high",
        brief(near),
    )
    print("baseline, target and sham accuracies", brief(p.mean(0)))
    print("treatment losses T, S and T-S, point low high", brief(shift))
    print("T-S predicted mean", brief(forecasts[..., 2].mean(0)))
    print("T-S corrected risk / constant across learners", brief(ratio[..., 2, :]))
    print("T-S observed negative per arm", np.sum(change[..., 2] < 0, axis=0))
    for s, arm in enumerate(("ordinary", "paired_N", "paired_D", "paired_C")):
        for k, level in enumerate(LEVELS):
            for i, name in enumerate(
                ("baseline-target", "baseline-sham", "sham-target")
            ):
                truth = change[:, s, i]
                pred = forecasts[:, s, k, i]
                agree = np.sign(pred) == np.sign(truth)
                reliable = abs(truth) > 3 * np.sqrt(reference[:, s, i])
                row(
                    "intervention",
                    arm=arm,
                    level=level,
                    measure=name,
                    observed=truth.mean(),
                    predicted=pred.mean(),
                    reference_noise=reference[:, s, i].mean(),
                    mse=loss[:, s, k, i].mean(),
                    scatter=scatter[s, i],
                    relative=ratio[s, k, i, 0],
                    low=ratio[s, k, i, 1],
                    high=ratio[s, k, i, 2],
                    corr=np.corrcoef(pred, truth)[0, 1],
                    agreement=agree.sum(),
                    clear=reliable.sum(),
                    clear_agree=np.sum(agree & reliable),
                    opposite=(truth < 0).sum(),
                )
        for b in range(len(u)):
            row(
                "gates",
                arm=arm,
                start=(2160000 if s == 0 else 2322000) + b,
                target=int(u[b, s, -1, 5]),
                sham_rec=int(u[b, s, -1, 6]),
                sham_out=int(u[b, s, -1, 7]),
                scale_rec=u[b, s, -1, 8],
                scale_out=u[b, s, -1, 9],
                pulse_rmse=u[b, s, -1, 10],
                predictions=u[b, s, -1, 2] - u[b, s, -1, 1],
                observed=change[b, s, 2],
                target_loss=change[b, s, 0],
                sham_loss=change[b, s, 1],
                cross=raw[b, s, 8] / n,
                near=raw[b, s, 9] / max(raw[b, s, 8], 1),
            )
    print(
        "T-S signs incl all",
        np.sum(np.sign(change[..., 2]) == np.sign(forecasts[:, :, -1, 2]), 0),
    )
    print(
        "pulse RMS quantiles",
        brief(np.quantile(u[:, :, 0, 10], [0, 0.5, 0.9, 1], axis=0)),
    )


def doses():
    z = read("doseplans")
    y = z["forecasts"]
    m = z["mass"]
    raw = read("dosecounts")["counts"].sum(2)
    bits = (np.arange(128)[:, None] >> np.arange(7)) & 1
    # Where O[last,q] is least, a positive pulse can only decrease the last slot's winning margin.
    col = read("columns")["cols"]
    order = (col[:, :, :9] > col[:, :, 9:]).sum(2)
    guaranteed = order == 9
    print("last readout row least, target/sham by cohort", guaranteed.sum(0))
    for j, label in enumerate(("target", "sham")):
        steps = bits[:, [0, 1 + j, 3 + j, 5 + j]]
        improving = (np.diff(steps, axis=1) > 0).any(1)
        middle = raw[:, :, 1, 1]
        valid = guaranteed[..., j]
        n = (valid * middle.sum(-1)).sum(0)
        violations = valid * (middle @ improving)
        print(
            label,
            "certified last runner-up rows",
            n,
            "violations",
            violations.sum(0),
            "outside",
            ((~valid) * (middle @ improving)).sum(0),
        )
        assert violations.sum() == 0
    responses = np.zeros((7, 3))
    responses[1::2] = -np.eye(3)
    responses[2::2] = np.eye(3)
    scores = bits @ responses
    pop = raw.sum(-1)
    assert (pop.sum((2, 3)) == 2**17).all()
    cells = [
        ("all", np.ones((2, 3), bool)),
        ("X<B", np.array([[1, 0, 0]] * 2, bool)),
        ("B<X<A", np.array([[0, 1, 0]] * 2, bool)),
        ("X>A", np.array([[0, 0, 1]] * 2, bool)),
        ("X<A", np.array([[1, 1, 0]] * 2, bool)),
        ("last", np.array([[0] * 3, [1] * 3], bool)),
        ("earlier", np.array([[1] * 3, [0] * 3], bool)),
    ]
    truths = []
    projects = []
    for key, mask in cells:
        h = raw[:, :, mask].sum(2)
        n = h.sum(-1)[..., None]
        p = (h @ scores) / n
        v = ((h @ (scores**2)) / n - p * p) / (n - 1)
        fitted = (y[:, :, mask].sum(2) @ responses) / m[mask].sum()
        truths.append(p)
        projects.append(fitted)
        for s, label in enumerate(("ordinary", "paired_N")):
            rate = h @ bits / n
            for j, d in enumerate((0.0625, 0.25, 1.0)):
                truth = p[:, s, j]
                yp = fitted[:, s, j]
                noise = v[:, s, j]
                err = yp - truth
                row(
                    "dose",
                    arm=label,
                    subset=key,
                    fraction=d,
                    truth=truth.mean(),
                    forecast=yp.mean(),
                    baseline=rate[:, s, 0].mean(),
                    target_delta=(rate[:, s, 1 + 2 * j] - rate[:, s, 0]).mean(),
                    sham_delta=(rate[:, s, 2 + 2 * j] - rate[:, s, 0]).mean(),
                    corrected_mse=np.mean(err**2 - noise),
                    sign_agree=np.sum(np.sign(yp) == np.sign(truth)),
                    observed_negative=np.sum(truth < 0),
                    correlation=np.corrcoef(yp, truth)[0, 1],
                )
    contrasts = np.concatenate([*truths, truths[3] - truths[4]], -1)
    ci = interval(2, contrasts, 1.0)
    print("smaller doses, sham minus target accuracy. dose 1/16,1/4,1")
    for i, key in enumerate([k for k, _ in cells] + ["above-minus-below"]):
        a = ci[:, 3 * i : 3 * i + 3]
        print(
            key,
            "true",
            brief(a[..., 0]),
            "forecast",
            brief(
                (projects[i] if i < len(cells) else projects[3] - projects[4]).mean(0)
            ),
        )
        if i == 0 or i == len(cells):
            print("joint lower", brief(a[..., 1]), "upper", brief(a[..., 2]))
        for s, label in enumerate(("ordinary", "paired_N")):
            for j, v in enumerate((0.0625, 0.25, 1.0)):
                p, l, h = a[s, j]
                row(
                    "dose_bands",
                    arm=label,
                    subset=key,
                    fraction=v,
                    estimate=p,
                    low=l,
                    high=h,
                )


def main(groups):
    for g in groups:
        a = Study(g)
        endpoints(a)
        profiles(a)
        padding(a)
        if g < 2:
            clocks(a)
            beyond(a)
        if g == 0:
            conditional(a)
        a.audit()
        sparse(a)
        paired(a)
        if g == 2:
            effects()
            doses()
    write()


if __name__ == "__main__":
    main([int(i) for i in sys.argv[1:]] or range(3))
