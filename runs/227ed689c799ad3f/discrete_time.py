"""Exploratory time comparison on the seven measured caps using locked predictions."""

import area
import numpy as np
from resample import Table, interval, resample, stack
from study import CASES, HIGH, HIGH_CASES, LEVELS, NH, REF

import data


def main():
    small = stack("pred", "y")[:, :, :NH]
    large = stack("high", "y")
    levels = np.array(LEVELS + HIGH)
    cap = levels * area.LEVEL
    y = np.concatenate([small[..., 0], large[..., 0]], -1)
    gap = np.concatenate([small[..., CASES.index("gap")], large[..., HIGH_CASES.index("gap")]], -1)
    ns = np.concatenate([np.median(stack(z, "ns"), axis=(3, 4)) for z in ("time", "large")], 2)
    faster = ns[..., 4][:, :, None, :] <= ns[..., 0][..., None]
    best = np.where(faster, np.arange(len(levels)), -1).max(-1)
    assert (best >= 0).all()
    rival = np.take_along_axis(gap, best[:, :, None, :], -1)
    cost = np.take_along_axis(ns[..., 4], best, -1)
    assert (cost <= ns[..., 0]).all()
    hit = stack("ref", "main")[:, :, :NH] + stack("ref", "extra")
    p = hit.sum(-1) / (4 * REF)
    v = p * (1 - p) / (4 * REF - 1)
    a = (y - p[..., None]) ** 2 - v[..., None]
    g = (rival - p[..., None]) ** 2 - v[..., None]
    T = Table("gap_time", "base sigma cap gap_min_cap gap_max_cap area_us gap_us mse_ratio lo hi")
    for b, u in resample({"area": a, "gap": g}):
        r = interval(u["area"] / u["gap"])
        mask = slice(None) if b == "pool" else [data.NAMES.index(b)]
        for s, sigma in enumerate(data.SIGMAS):
            for j, B in enumerate(cap):
                m = mask, s, j
                used = cap[best[m]]
                T.add(
                    b,
                    sigma,
                    B,
                    used.min(),
                    used.max(),
                    ns[..., 0][m].mean() * 0.001,
                    cost[m].mean() * 0.001,
                    *r[s, j],
                )
        if b == "pool":
            print("area / largest affordable tested gap cap MSE", r.round(4).tolist())
    T.write()


if __name__ == "__main__":
    main()
