"""Compare signed predictions to a common-input iid difference at identical cost."""

import numpy as np
from change import BIT, CHANGES, LEFT, METHODS, RIGHT
from resample import Table, interval, resample, simultaneous, stack
from study import REF

import data


def grouped(a):
    # Average two radial losses within a pair before resampling.
    return np.stack([a[:, :, 0], a[:, :, 1], a[:, :, 2:].mean(2)], axis=1)


def score():
    y, c, m, ns = stack("change", "y", "c", "m", "ns")
    ref = stack("changes_ref", "hist")
    assert np.all(ref.sum(-1) == REF // 2)
    delta = BIT[:, RIGHT] - BIT[:, LEFT]
    z = (ref @ delta) / (REF // 2)
    p = z.mean(-2)
    v = (ref.sum(-2) @ (delta**2) - REF * p**2) / (REF - 1)
    assert np.all(v > 0)
    estimate = y[:, :, RIGHT] - y[:, :, LEFT]
    cost = c[:, :, RIGHT] + c[:, :, LEFT]
    variance = v[..., None, None]
    loss = (estimate - p[..., None, None]) ** 2 - variance / REF
    product = np.prod(estimate[..., None] - z.swapaxes(-1, -2)[..., None, None, :], axis=-1)
    draws = m.swapaxes(1, 2)[..., -1, :]
    warm = grouped(v)[..., None, None] / draws[:, :, None]
    stats = {
        "risk": grouped(loss),
        "split": grouped(product),
        "warm": warm,
        "iid": grouped(v)[..., None] / (data.CAPS // 2880),
        "actual": grouped(variance / (cost // 5760)),
        "cost": grouped(cost),
        "signal": grouped(p**2 - v / REF),
    }
    table = Table(
        "change", "base change cap method ratio lo hi actual mean_work split_ratio signal_ratio"
    )
    wall = Table(
        "change_time",
        "base change cap us_pair us64 us32 tested64 tested32 draws64 draws32 warm64 lo64 hi64 warm32 lo32 hi32",
    )
    sim = Table("change_sim", "change cap target area_minus lower upper multiplier")
    for b, q in resample(stats):
        iid = q["iid"][..., None]
        ratio = q["risk"] / iid
        r = interval(ratio)
        actual = q["risk"][0] / q["actual"][0]
        split = q["split"][0] / iid[0]
        t = interval(q["risk"][..., :1] / q["warm"])
        h = slice(None) if b == "pool" else [data.NAMES.index(b)]
        times = np.median(ns[h, :, :, -1], axis=(0, 3, 4)).swapaxes(0, 1) * 0.001
        counts = np.median(m[h, :, :, -2:], axis=0).swapaxes(0, 1)
        for g, rule in enumerate(CHANGES):
            for k, cap in enumerate(data.CAPS):
                for i, method in enumerate(METHODS):
                    row = (g, k, i)
                    table.add(
                        b,
                        rule,
                        cap,
                        method,
                        *r[row],
                        actual[row],
                        q["cost"][0][row],
                        split[row],
                        q["risk"][0][row] / q["signal"][0, g],
                    )
                wall.add(b, rule, cap, *times[g, k], *counts[g, k].ravel(), *t[g, k].ravel())
        if b == "pool":
            targets = ("iid", "gap", "rank", "center")
            diffs = np.stack(
                [ratio[..., 0] - 1]
                + [ratio[..., 0] - ratio[..., METHODS.index(name)] for name in targets[1:]],
                axis=-1,
            )
            d, cut = simultaneous(diffs)
            for g, rule in enumerate(CHANGES):
                for k, cap in enumerate(data.CAPS):
                    for i, name in enumerate(targets):
                        sim.add(rule, cap, name, *d[g, k, i], cut)
            print("change order", CHANGES, "normalized risk", METHODS, ratio[0].round(5).tolist())
            print("change area / coupled warm64 and warm32", t[..., 0].round(5).tolist())
            print("change 48-way upper", targets, "multiplier", cut, d[..., 2].round(6).tolist())
            print("change max |split - main|", np.max(np.abs(ratio[0] - split)))
    for x in (table, wall, sim):
        x.write()


if __name__ == "__main__":
    score()
