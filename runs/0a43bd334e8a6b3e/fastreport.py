"""Separate exploratory endpoints on new perturbations, held learners and fresh clocks."""

import numpy as np
from cohorts import LEVELS, read, METHOD
from inference import N, interval, brief, row, write

RULES = ("switch", "mass", "uniform", "first_switch", "first_mass", "first_uniform")
ALGORITHMS = (*RULES, *METHOD[:5], "lattice32")
CLOCKS = (
    "switch",
    "gcc64K4",
    "gcc64K8",
    "gcc64K16",
    "clang64",
    "gcc32K4",
    "gcc32K8",
    "gcc32K16",
    "clang32",
    "cache32K4",
    "cache32K8",
    "cache32K16",
    "live",
    "lattice32K4",
    "lattice32K8",
    "lattice32K16",
    "mass",
    "uniform",
    "area",
    "flow",
    "refine",
    "line",
)
GROUPS = ("terminal", "terminal_N", "early_N")
ARMS = ("002", "004")


def clocks(g):
    allpaid = []
    times = []
    best = []
    for k, n in enumerate(LEVELS):
        paid = []
        ratio = []
        nsmed = []
        for core in (0, 1):
            d = read(f"clock{g}_{n}_{core}")
            paid.append([[d[f"paid{s}{a}"] for a in range(2)] for s in range(2)])
            rel = []
            cur = []
            for s, arm in enumerate(ARMS):
                z = d[f"ns{s}0"]
                rel.append(np.median(z / z[..., :1], (0, 1)))
                cur.append(np.median(z, (0, 1)))
                for a, anchor in enumerate(("switch", "release")):
                    ns = d[f"ns{s}{a}"]
                    size = d[f"match{s}{a}"]
                    use = d[f"paid{s}{a}"]
                    for h in range(ns.shape[-1]):
                        j = 0 if h <= 4 else 1 if h <= 8 else 2
                        x = ns[..., h]
                        row(
                            "new_clocks",
                            group=GROUPS[g],
                            level=n,
                            core=(6, 2)[core],
                            arm=arm,
                            target=anchor,
                            method=CLOCKS[h] if h else anchor,
                            median_us=np.median(x) / 1e3,
                            p10_us=np.quantile(x, 0.1) / 1e3,
                            p90_us=np.quantile(x, 0.9) / 1e3,
                            ratio=np.median(x / ns[..., 0]),
                            measured=int(size[j]) if 0 < h < 12 else "-",
                            paid=int(use[j]) if 0 < h < 12 else "-",
                        )
            ratio.append(rel)
            nsmed.append(cur)
        times.append(np.array(nsmed) / 1e3)
        best.append(np.array(ratio))
        allpaid.append(np.array(paid))
    return (
        np.array(allpaid).max(1).transpose(1, 0, 2, 3),
        np.array(times).transpose(1, 2, 0, 3),
        np.array(best).transpose(1, 2, 0, 3),
    )


def report(g):
    name = GROUPS[g]
    items = [read(f"new{g}_{n}") for n in LEVELS]
    z = read(f"newtruth{g}")
    parts = z["halves"] / int(z["half"])
    R = 2 * int(z["half"])
    p = parts.mean(-1)
    v = p * (1 - p) * R / (R - 1)
    f = np.stack([d["y"] for d in items], 3)
    e = f - p[..., None, None]
    all_loss = e**2 - v[..., None, None] / R
    L = all_loss.mean(2)
    per = v.mean(2)[..., None]
    iid = per / N
    J = p.shape[2]
    offset = e.mean(2) ** 2 - per[..., None] / (J * R)
    cost = np.array([int(d["spent"]) for d in items])
    active = np.stack([d["active"] for d in items], 3)
    charges = np.stack([d["previous"] for d in items], 3)
    paid, times, rel = clocks(g)
    base = (2160000, 2322000, 2322192)[g]
    print(
        "\nEXPLORATORY",
        name,
        "starts",
        len(p),
        "directions",
        J,
        "new models",
        p.size,
        "rows each",
        R,
    )
    print(
        "model mean", brief(p.mean((0, 2))), "between-start sd", brief(p.mean(2).std(0))
    )
    print(
        "spent",
        cost,
        "active",
        active[..., 0].mean((0, 2)).astype(int),
        "warm us",
        brief(times[..., 0]),
    )
    print("fresh32 counts", paid[:, :, 0, 1], "cached32", paid[:, :, 0, 2])
    pools = read("pools")
    alt = pools[f"group{g}"]
    assert alt.shape == (6, len(p), 2, 2, 6) and (alt[..., 1] <= 900000).all()
    residuals = alt[..., [0, 3, 4, 5]] - p[None, :, :, :2, None]
    v2 = v[:, :, :2]
    ratio = (residuals**2 - v2[None, ..., None] / R).mean((1, 3)) / (
        v2.mean((0, 2))[:, None] / N[0]
    )
    print(
        "six extra outer pools, min/max live switch mass uniform",
        brief(np.stack((ratio.min(0), ratio.max(0)))),
    )
    print(
        "switch point wins vs mass and uniform",
        (ratio[..., 1:2] < ratio[..., 2:]).sum(0),
    )
    for i, (seed, score, init, peak, paid_grid) in enumerate(pools["metadata"]):
        for s, arm in enumerate(ARMS):
            row(
                "pools",
                group=name,
                arm=arm,
                seed=int(seed),
                objective=score,
                init=int(init),
                dev_peak=int(peak),
                outside=int(peak > 896000),
                live_stops=(alt[i, :, s, :, 2] > 0).sum(),
                switch_cost=int(paid_grid),
                live=ratio[i, s, 0],
                switch=ratio[i, s, 1],
                mass=ratio[i, s, 2],
                uniform=ratio[i, s, 3],
            )

    def add(key, z):
        assert z.shape == (2, 4, 3)
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):
                r, l, h = z[s, k]
                row(
                    "new_bands",
                    group=name,
                    family=key,
                    arm=arm,
                    level=n,
                    estimate=r,
                    low=l,
                    high=h,
                )

    def test(key, num, den, show=False, threshold=1):
        z = interval(100 + g, num, den)
        add(key, z)
        if show:
            print(
                key,
                brief(z[..., 0]),
                "upper",
                brief(z[..., 2]),
                "common",
                np.sum((z[..., 2] < threshold).all(0)),
            )
        return z

    ref = read(f"newactive{g}")["stops"]
    if g == 0:
        bench = read("public")
        lap = bench["ns"]
        size = bench["count"]
        np.testing.assert_array_equal(size, paid[:, :, 0, 1])
        speed = np.median(lap[..., :1] / lap[..., 6:], axis=(2, 3)).max(-1)
        fit = 16 * np.ceil(speed * size / 16)
        print(
            "Python first switch median us",
            brief(np.median(bench["cold"], axis=1) / 1e3),
        )
        print(
            "Python warm switch median us",
            brief(np.median(lap[..., 0], axis=(2, 3)) / 1e3),
        )
        test("public_switch_fresh32", L[..., 0], per / fit, True)
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):
                for h, title in enumerate(("switch", *METHOD[:5], *CLOCKS[5:9])):
                    x = lap[s, k, ..., h]
                    row(
                        "public",
                        arm=arm,
                        level=n,
                        method=title,
                        median_us=np.median(x) / 1e3,
                        ratio=np.median(x / lap[s, k, ..., 0]),
                        measured=size[s, k] if h >= 6 else "-",
                        implied=fit[s, k] if h >= 6 else "-",
                    )
    assert ref.shape == (*p.shape, 4, 3, 3) and ref[..., 0].min() > 0
    assert (ref[..., 0, 2] <= active[..., 0]).all()
    assert (ref[..., 2, 2] <= charges[..., 0, 2]).all()
    for h, key in enumerate(ALGORITHMS):
        method = L[..., h]
        test(
            key + "_dense",
            method,
            iid,
            key in ("switch", "live", "mass", "uniform", "lattice32"),
        )
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):
                rate = method[:, s, k] / iid[:, s, k]
                den = iid[:, s, k].mean()
                lim = (
                    cost[k]
                    if h < 6
                    else charges[:, s, :, k, h - 6, 0].mean()
                    if h < 11
                    else int(items[k]["qmc"]) * 3000
                )
                off = offset[:, s, k, h].mean() / den
                ratio = method[:, s, k].mean() / den
                row(
                    "new_metrics",
                    group=name,
                    arm=arm,
                    level=n,
                    method=key,
                    dense=ratio,
                    mse=method[:, s, k].mean(),
                    mean_error=e[:, s, :, k, h].mean(),
                    offset=off,
                    within=ratio - off,
                    population_offset=off - (ratio - off) / (J - 1),
                    below_iid=np.sum(rate < 1),
                    q90=np.quantile(rate, 0.9),
                    maximum=rate.max(),
                    worst_start=base + rate.argmax(),
                    spent=lim,
                    active=active[:, s, :, k, h].mean() if h < 6 else "-",
                    stops=np.sum(charges[:, s, :, k, h - 6, 3] > 0)
                    if 6 <= h < 11
                    else 0,
                )
        if h in (0, 6):
            j = 0 if h == 0 else 2
            count = ref[..., j, 0]
            hits = ref[..., j, 1]
            test(key + "_active", method, (v[..., None] / count).mean(2), h == 0)
            test(key + "_sparse_full", method, (v[..., None] / ref[..., 1, 0]).mean(2))
            test(
                key + "_stopped_empirical",
                method,
                ((hits / count - p[..., None]) ** 2 - v[..., None] / R).mean(2),
            )
            for ix, bits in enumerate(("fresh64", "fresh32", "cached32")):
                ident = key if h == 0 else "release"
                z = test(
                    ident + "_" + bits,
                    method,
                    per / paid[:, :, int(h == 6), ix],
                    ix != 0 or not h,
                )
            for i in range(len(p)):
                for s, arm in enumerate(ARMS):
                    for k, n in enumerate(LEVELS):
                        row(
                            "new_bases",
                            group=name,
                            arm=arm,
                            start=base + i,
                            method=key,
                            level=n,
                            truth=p[i, s].mean(),
                            forecast=f[i, s, :, k, h].mean(),
                            ratio=method[i, s, k] / iid[i, s, k],
                            offset=offset[i, s, k, h] / iid[i, s, k],
                            within=(method[i, s, k] - offset[i, s, k, h])
                            / iid[i, s, k],
                        )
    plus = test("switch_minus_live", L[..., 0] - L[..., 6], iid)
    print(
        "switch minus live / dense",
        brief(plus[..., 0]),
        "common separated losses",
        sum((plus[..., 1] > 0).all(0)),
    )
    gaps = interval(100 + g, L[..., :1] - L[..., 1:3], iid[..., None])
    for j, key in enumerate(("mass", "uniform")):
        add("switch_minus_" + key, gaps[..., j, :])
        print(
            "switch minus",
            key,
            "normalized",
            brief(gaps[..., j, 0]),
            "common separated wins",
            np.sum((gaps[..., j, 2] < 0).all(0)),
        )
    exact = interval(100 + g, L[..., :1] - L[..., 7:10], iid[..., None])
    for j, key in enumerate(("area", "flow", "refine")):
        add("switch_minus_" + key, exact[..., j, :])
    print("matched cap vs three", np.sum((exact[..., 2] < 0).all((0, 2))))
    local = np.stack([r["local"] for r in items], 3).mean(2)
    for h, title in enumerate(("selected", "first")):
        m = local[..., 3 * h : 3 * h + 3, 0]
        z = interval(100 + g, m[..., :1], m[..., 1:])
        for j, op in enumerate(("mass", "uniform")):
            add(title + "_local_ratio_" + op, z[..., j, :])
            print(
                title,
                "conditional /",
                op,
                brief(z[..., j, 0]),
                "upper",
                brief(z[..., j, 2]),
            )
    integrated = np.stack([read(f"variance{g}_{n}")["v"] for n in LEVELS], 3).mean(2)
    for u, key in enumerate(("line", "weighted")):
        risk = integrated[..., u]
        z = interval(100 + g, risk[..., :1], risk[..., 1:])
        for j, op in enumerate(("mass", "uniform")):
            add("random_" + key + "_ratio_" + op, z[..., j, :])
            print(
                "expected variance",
                key,
                "switch /",
                op,
                brief(z[..., j, 0]),
                "upper",
                brief(z[..., j, 2]),
            )
    # Use exactly the two directions on which the random-node integral was measured.
    sweep = read(f"outer{g}")["pred"]
    residual = sweep - p[:, :, :2, None]
    noise = v[:, :, :2, None]
    scale = noise.mean(2) / N
    outer = (residual**2 - noise / R).mean(2)
    inner = f[:, :, :2, :, :6] - sweep[..., None]
    fixed = (inner**2).mean(2)
    cross = 2 * (inner * residual[..., None]).mean(2)
    observed = all_loss[:, :, :2, :, :6].mean(2)
    np.testing.assert_allclose(observed, outer[..., None] + fixed + cross, atol=1e-15)
    randomized = outer[..., None] + integrated[..., 1]
    gain = interval(100 + g, randomized[..., :1], randomized[..., 1:])
    for j, key in enumerate(("mass", "uniform")):
        add("random_total_ratio_" + key, gain[..., j, :])
        print(
            "expected total switch /",
            key,
            brief(gain[..., j, 0]),
            "upper",
            brief(gain[..., j, 2]),
        )
    for j, key in enumerate(RULES):
        a = j % 3
        if j < 3:
            test("random_extra_" + key, integrated[..., a, 1], scale)
            test(
                "selected_minus_random_" + key,
                observed[..., j] - randomized[..., a],
                scale,
            )
            test("selected_minus_first_" + key, L[..., j] - L[..., j + 3], iid)
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):

                def ratio(x):
                    return x[:, s, k].mean() / scale[:, s, k].mean()

                row(
                    "components",
                    group=name,
                    arm=arm,
                    level=n,
                    method=key,
                    outer=ratio(outer),
                    random_inner=ratio(integrated[..., a, 1]),
                    random_total=ratio(randomized[..., a]),
                    fixed_inner=ratio(fixed[..., j]),
                    cross=ratio(cross[..., j]),
                    fixed_total=ratio(observed[..., j]),
                )
    print(
        "relative time live",
        brief(rel[..., 12]),
        "lattice K4/8/16 best",
        brief(rel[..., 13:16].min(-1)),
    )
    for h, key in enumerate(RULES):
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):
                unweighted, weighted, total = local[:, s, k, h, :].mean(0)
                row(
                    "new_local",
                    group=name,
                    arm=arm,
                    level=n,
                    method=key,
                    local=unweighted,
                    weighted=weighted,
                    aggregate=total,
                )
    # Give the lattice its next grid even when the measured clock runs over.
    extra = read(f"larger{g}")
    risk = ((extra["pred"] - p[..., None]) ** 2 - v[..., None] / R).mean(2)
    test("larger_lattice_dense", risk, iid, True)
    test("switch_minus_larger_lattice", L[..., 0] - risk, iid, True, threshold=0)
    ns = extra["time"]
    relative = np.median(ns[..., 1:] / ns[..., :1], (2, 3)).min(-1).T
    print("larger lattice relative time", brief(relative))
    for s, arm in enumerate(ARMS):
        for k, n in enumerate(LEVELS):
            row(
                "larger",
                group=name,
                arm=arm,
                level=n,
                samples=extra["count"][k],
                relative_us=relative[s, k],
                switch_mse=L[:, s, k, 0].mean() / iid[:, s, k].mean(),
                lattice_mse=risk[:, s, k].mean() / iid[:, s, k].mean(),
            )
    # Each grid can be used at any slower clock. Equal-kernel controls use matched sizes.
    for alg in (
        "lattice32",
        "flow",
        "area",
        "refine",
        "line",
        "live",
    ):
        target = ALGORITHMS.index(alg)
        h = CLOCKS.index(alg) if alg != "lattice32" else 13
        med = times[..., h : h + 3].min(-1) if h == 13 else times[..., h]
        gap = np.empty_like(iid)
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):
                ratios = (med[:, s, :] / times[:, s, k, 0, None]).max(0)
                eligible = np.flatnonzero(ratios <= 1)
                u = eligible[-1] if len(eligible) else 0
                gap[:, s, k] = L[:, s, k, 0] - L[:, s, u, target]
                row(
                    "new_affordable",
                    group=name,
                    arm=arm,
                    level=n,
                    method=alg,
                    chosen=LEVELS[u],
                    affordable=int(bool(len(eligible))),
                    relative_us=ratios[u],
                    switch_mse=L[:, s, k, 0].mean() / iid[:, s, k].mean(),
                    rival_mse=L[:, s, u, target].mean() / iid[:, s, k].mean(),
                )
        test("switch_minus_affordable_or_minimum_" + alg, gap, iid)
    # How much more of the same conditional distribution can be covered in live's time?
    best = np.empty_like(iid)
    for s, arm in enumerate(ARMS):
        for k, n in enumerate(LEVELS):
            relative = (times[:, s, :, 0] / times[:, s, k, 12, None]).max(0)
            target = np.flatnonzero(relative <= 1)[-1]
            best[:, s, k] = L[:, s, target, 0]
            row(
                "more_contexts",
                group=name,
                arm=arm,
                level=n,
                chosen=LEVELS[target],
                relative_us=relative[target],
                ratio=best[:, s, k].mean() / L[:, s, k, 6].mean(),
            )
    test("more_contexts_vs_live", best, L[..., 6], True)
    # Adjacent perturbations within a learner remove shared offset.
    for h, key in enumerate(ALGORITHMS):
        yp = f[:, :, 1::2, :, h] - f[:, :, ::2, :, h]
        dy = p[:, :, 1::2] - p[:, :, ::2]
        noise = (v[:, :, 1::2] + v[:, :, ::2]) / R
        loss = ((yp - dy[..., None]) ** 2 - noise[..., None]).mean(2)
        z = test(key + "_pair_independent", loss, (noise.mean(2) * R)[..., None] / N)
        for s, arm in enumerate(ARMS):
            for k, n in enumerate(LEVELS):
                same = np.sign(yp[:, s, :, k]) == np.sign(dy[:, s])
                row(
                    "new_changes",
                    group=name,
                    arm=arm,
                    level=n,
                    method=key,
                    relative=z[s, k, 0],
                    low=z[s, k, 1],
                    high=z[s, k, 2],
                    signs=same.sum(),
                    total=same.size,
                )


if __name__ == "__main__":
    for g in range(3):
        report(g)
    write()
