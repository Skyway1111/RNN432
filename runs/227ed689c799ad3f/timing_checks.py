"""Secondary timing sensitivity. Keep the two pilot workloads fixed and resample whole rounds."""

from functools import cache

import numpy as np
from resample import Table, interval, resample, stack
from study import BOOT, OFFSET, REF
from timing import SIMD

import data


@cache
def patterns(r):
    # One row per possible histogram of r resampled rounds.
    if r == 1:
        return np.array([[1]]), np.array([1.0])
    import itertools
    import math

    bars = np.array(list(itertools.combinations(range(2 * r - 1), r - 1)))
    count = (
        np.diff(
            np.column_stack([np.full(len(bars), -1), bars, np.full(len(bars), 2 * r - 1)]), axis=1
        )
        - 1
    )
    assert np.all(count.sum(1) == r)
    fact = np.array([math.factorial(i) for i in range(r + 1)], float)
    p = fact[r] / (r**r) / fact[count].prod(1)
    return count, p


def paid(ns, m, rng):
    r, h = ns.shape[:2]
    count, p = patterns(r)
    j = rng.choice(len(count), size=BOOT, p=p)
    hist = np.vstack([np.ones((1, r), int), count])
    ratio = (ns[..., :1] / ns[..., 1:3]).reshape(-1, 2)
    median = []
    for z in ratio.T:
        rank = np.argsort(z)
        w = hist[:, rank // h].cumsum(1)
        left = z[rank[(w >= (r * h + 1) // 2).argmax(1)]]
        right = z[rank[(w > r * h // 2).argmax(1)]]
        median.append(0.5 * (left + right))
    tab = np.ceil(np.stack(median, 1) * m / SIMD) * SIMD
    return tab[np.r_[0, j + 1]]


def main():
    y = stack("pred", "y")[..., 0]
    q = stack("ref", "main").sum(-1) / REF
    v = q * (1 - q) * REF / (REF - 1)
    loss = (y - q[..., None]) ** 2 - v[..., None] / REF
    args = ("initial", "second", "paid", "first_ns", "second_ns", "ns")
    a, t, lock, u, f, r = stack("time", *args)
    out = Table("timing_sensitivity", "base sigma cap policy bits ratio lo hi")
    total = np.zeros((BOOT + 1, 2, 4, 2, 2))
    for b, (name, m) in enumerate(resample({"v": v, "loss": loss})):
        if name == "pool":
            den = total / len(data.NAMES)
        else:
            den = np.empty_like(total)
            for s, g in np.ndindex(2, 4):
                idx = (b, s, g)
                rng = np.random.default_rng([OFFSET + 5100, b, s, g])
                initial = paid(u[idx], a[idx], rng)
                second = paid(f[idx], t[idx], rng)
                matched = np.maximum(initial, second)
                np.testing.assert_array_equal(matched[0], lock[idx])
                checked = np.maximum(matched, paid(r[idx], lock[idx], rng))
                den[:, s, g] = m["v"][:, s, None, None] / np.stack([matched, checked], 1)
            total += den
        val = interval(m["loss"][..., None, None] / den)
        for s, g, h, j in np.ndindex(2, 4, 2, 2):
            out.add(
                name,
                data.SIGMAS[s],
                data.CAPS[g],
                ("paid", "verified")[h],
                (64, 32)[j],
                *val[s, g, h, j],
            )
        if name == "pool":
            print("warm64 pooled including round variability", val[:, :, 0, 0].round(5).tolist())
            print("verified warm64 including round variability", val[:, :, 1, 0].round(5).tolist())
    out.write()


if __name__ == "__main__":
    main()
