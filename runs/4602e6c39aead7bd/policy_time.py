"""Separate the influence of compile-time policy specialization from arithmetic and routing."""

import sys

import flow
import numpy as np
from panels import CAPS, OUT, ROOTSEED, SMOKE, cohort
from predict import MODES
from score import archive
from timing import affinity, native_solver

ORDER = ("flow", "exp", "base", "no_last", "no_follow", "no_watch", "fixed", "original_flow", "original_exp")


def measure():
    count, first, reps = (3, 0, 2) if SMOKE else (32, 44, 9)
    w = cohort(count + first)[:, :, first:]
    source = archive("forecast")
    paid = archive("timing")["paid"]
    names = source["methods"].tolist()
    which = [key.removeprefix("original_") for key in ORDER]
    modes = [MODES[name] for name in which]
    forecast = source["y"][:, :, first : first + count, :, [names.index(k) for k in which]]
    fns = flow.native("policies").specialized
    rng = np.random.default_rng(ROOTSEED + 1003)
    core = affinity(w[:, :, :3], paid)
    y = np.empty(len(ORDER))
    c = np.empty(10, "i4")
    times = np.empty((6, 2, 4, reps, count, len(ORDER)), "u8")
    diff = np.zeros(len(ORDER))
    for idx in rng.permutation(48):
        b, s, k = np.unravel_index(idx, (6, 2, 4))
        f, r = flow.geometry(2 << k)
        for i in range(reps):
            for j in rng.permutation(count):
                a = w[b, s, j : j + 1]
                for h in rng.permutation(len(ORDER)):
                    fn, args = native_solver(a, f, r, CAPS[k], modes[h], c, y[h : h + 1])
                    if not ORDER[h].startswith("original"):
                        args = (fns, *args[1:])
                    times[b, s, k, i, j, h] = fn(*args)
                diff = np.maximum(diff, np.abs(y - forecast[b, s, j, k]))
    print("Max probability changes vs locked original", diff)
    assert (diff < 1.0e-6).all()
    np.savez_compressed(OUT / "policies.npz", order=ORDER, core=core, times=times, maxdiff=diff)


def report():
    z = archive("policies")
    print("Secondary kernel timings, specialized first, original dispatch last. CPU", z["core"])
    print(*z["order"])
    for k, B in enumerate(CAPS):
        t = z["times"][:, :, k].reshape(-1, len(ORDER))
        print(B, "us medians", np.median(t, 0).round() / 1000)
        print("paired median / specialized flow", np.median(t / t[:, :1], 0).round(4))
        print(
            "exp/flow p10,50,90 with equal and unequal specialization",
            np.percentile(np.stack((t[:, 1] / t[:, 0], t[:, -1] / t[:, -2])), [10, 50, 90], axis=1).T.round(
                4
            ),
        )


if __name__ == "__main__":
    if "measure" in sys.argv:
        measure()
    report()
