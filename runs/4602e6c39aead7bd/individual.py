"""Secondary timing check. Match each held model, measure again and favor the larger iid count."""

import sys
from time import process_time

import flow
import numpy as np
import timing
from panels import CAPS, NAMES, OUT, REF, ROOTSEED, SCALE, SMOKE, cohort
from score import archive, band, fmt, noise, pool, resample, table, truth
from timing import STRIDE, affinity, native_solver, sample_args


def up(counts, ns):
    factors = np.median(ns[..., :1] / ns[..., 1:], axis=-2)
    step = STRIDE[:2]
    return (step * np.ceil(counts * factors / step)).astype("i4")


def timings():
    rng = np.random.default_rng(ROOTSEED + 1001)
    timing.RNG = np.random.default_rng(ROOTSEED + 1002)
    w = cohort()
    z = archive("forecast")
    expected = z["y"][..., 0]
    original = archive("timing")["paid"]
    core = affinity(w[:, :, :3], original)
    sizes = np.broadcast_to(original[:, :, None, :, :2], (*expected.shape, 2))
    y, c = np.empty(1), np.zeros(10, "i4")
    grids = [flow.geometry(2 << k) for k in range(4)]
    start = process_time()

    def measure(counts, reps):
        times = np.empty((*expected.shape, reps, 3), dtype="u8")
        for rep in range(reps):
            for idx in rng.permutation(expected.size):
                b, s, j, k = h = np.unravel_index(idx, expected.shape)
                unit = w[b, s, j : j + 1]
                a = native_solver(unit, *grids[k], CAPS[k], flow.PRIMARY, c, y)
                calls = [a]
                for rows, bits in zip(counts[h], (64, 32)):
                    fn, args = sample_args(unit, rows, bits, False, None, c)
                    calls.append((fn, args))
                for i in rng.permutation(3):
                    fn, args = calls[i]
                    times[h][rep, i] = fn(*args)
                assert y[0] == expected[h]
            print("Timing pass", rep + 1, "of", reps, "CPU", round(process_time() - start, 2), flush=True)
        assert times.min() > 0
        return times

    first = measure(sizes, 3 if SMOKE else 7)
    matched = up(sizes, first)
    print("Individually matched count ranges", np.percentile(matched, [0, 50, 100], axis=(0, 1, 2)))
    second = measure(matched, 3)
    np.savez_compressed(OUT / "individual.npz", first=first, second=second, core=core)


def report():
    z = archive("individual")
    p, v = noise(truth(["truth"])[0])
    risk = (archive("forecast")["y"][..., 0] - p[..., None]) ** 2 - v[..., None] / REF
    fixed = archive("timing")["paid"][:, :, None, :, :2]
    matched = up(fixed, z["first"])
    larger = np.maximum(np.maximum(matched, fixed), up(matched, z["second"]))
    print("Additional randomized single-model check on CPU", z["core"], "order", ROOTSEED + 1001)
    print("Verification paired iid/flow ratio, across models p10/50/90, min and max of group medians")
    test = np.median(z["second"][..., 1:] / z["second"][..., :1], axis=-2)
    groups = np.median(test, axis=2)
    print(np.percentile(test, [10, 50, 90], axis=(0, 1, 2)).round(4))
    print(np.percentile(groups, [0, 100], axis=(0, 1)).round(4))
    n = np.concatenate((matched, larger), axis=-1)
    score = pool(resample(np.concatenate((risk[..., None], v[..., None, None] / n), axis=-1)))
    ratios = band(score[..., :1] / score[..., 1:])
    rows = []
    print(
        "Direction bootstrap conditional on measured counts. Larger uses max of original, matched and rechecked."
    )
    for key, method in enumerate(("match64", "match32", "larger64", "larger32")):
        for b, name in enumerate((*NAMES, "all")):
            for s, sigma in enumerate(SCALE):
                if b == 6:
                    print(method, name, sigma, *map(fmt, ratios[:, b, s, :, key].T))
                for k, cap in enumerate(CAPS):
                    c = n[:, s, :, k, key] if b == 6 else n[b, s, :, k, key]
                    rows.append(
                        [name, sigma, cap, method, *np.percentile(c, [10, 50, 90]), *ratios[:, b, s, k, key]]
                    )
    table("individual.tsv", "base sigma cap method draws_p10 draws_p50 draws_p90 ratio lo hi", rows)


if __name__ == "__main__":
    if "measure" in sys.argv:
        timings()
    report()
