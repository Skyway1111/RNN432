"""usage: blockscore.py DIR   Does forbidding one release remove the gain that follows it?"""
import sys
from pathlib import Path

import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=200)


def ci(x, g, n=4000):
    """Mean and 95% interval, resampling whole starts."""
    x, u = np.asarray(x, float), np.unique(g)
    S, C = np.array([x[g == i].sum(0) for i in u]), np.array([(g == i).sum() for i in u])
    k = np.random.default_rng(5829000).integers(0, len(u), (n, len(u)))
    return x.mean(0), *np.quantile(S[k].sum(1) / C[k].sum(1), [0.025, 0.975], axis=0)


if __name__ == "__main__":
    Z = [np.load(p) for p in sorted(Path(sys.argv[1]).glob("block-*.npz"))]
    g, t = np.array([z["event"][0] for z in Z]), np.array([z["event"][1] for z in Z])
    # Frames start 256 updates after the split, which is 512 before the release.
    gain = np.array([z["acc"][:, [1, 5, 9, 13]] if z["acc"].shape[1] > 13 else np.full((4, 4), np.nan) for z in Z])
    F = np.array([z["acc"][:, -17:].mean(1) for z in Z])
    print(len(Z), "releases in", len(np.unique(g)), "lives. Accuracy against the intact replay, 95% over lives")
    for j, k in enumerate(("intact", "this release forbidden", "another unit forbidden", "release delayed by 2,048")):
        if j:
            r = [ci(gain[:, j, q] - gain[:, 0, q], g) for q in range(4)]
            f = ci(F[:, j] - F[:, 0], g)
            print(f"  {k:26s} at release {r[0][0]:+.4f}, +1,024 {r[1][0]:+.4f}, +2,048 {r[2][0]:+.4f} [{r[2][1]:+.4f}, {r[2][2]:+.4f}], +3,072 {r[3][0]:+.4f}   mean over 12,288-16,384 {f[0]:+.4f} [{f[1]:+.4f}, {f[2]:+.4f}]")
    d = gain[:, 1, 2] - gain[:, 2, 2]
    print("forbidden minus sham at +2,048", np.round(ci(d, g), 4), " later", np.round(ci(F[:, 1] - F[:, 2], g), 4), " share of cases where it hurts more than the sham", (d < 0).mean().round(2))
    print("intact gain from release to +2,048", (gain[:, 0, 2] - gain[:, 0, 0]).mean().round(4), " forbidden", (gain[:, 1, 2] - gain[:, 1, 0]).mean().round(4), " sham", (gain[:, 2, 2] - gain[:, 2, 0]).mean().round(4))
