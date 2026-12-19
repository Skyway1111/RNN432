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

    def test(key, num, den, show=False):
        z = interval(100 + g, num, den)
        add(key, z)
        if show:
            print(
                key,
                brief(z[..., 0]),
                "upper",
                brief(z[..., 2]),
                "common",
                np.sum((z[..., 2] < 1).all(0)),
            )
        return z

    ref = read(f"newactive{g}")["stops"]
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
    # Same-clock comparison with cached FP32 lattice at the four actual tested sizes.
    for alg in (
        "lattice32",
        "mass",
        "uniform",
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


if __name__ == "__main__":
    for g in range(3):
        report(g)
    write()
