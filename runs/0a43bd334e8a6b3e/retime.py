"""Replay the sealed workload on another core and direction with no further resizing."""

import os, sys
import numpy as np

import wall
from cohorts import LEVELS, weights, save, read


def replay(g, quick):
    w = weights(g)[:, :, 1]
    if quick:
        w = w[:2]
    size = []
    ns = []
    estimates = []
    for n in LEVELS:
        old = read(f"wall{g}_{n}")
        rows = []
        state = []
        fitted = []
        for s in range(2):
            rng = np.random.default_rng([2431700, g, s, n])
            tmp = []
            sizes = []
            now = []
            for target in range(2):
                paid = old[f"paid{s}{target}"]
                wall.timing(w[:1, s], n, paid, rng, 1, False, target)
                clocks = wall.timing(
                    w[:, s], n, paid, rng, 1 if quick else 3, False, target
                )
                tmp.append(clocks)
                sizes.append(paid)
                now.append(wall.resize(paid, clocks))
            rows.append(tmp)
            state.append(sizes)
            fitted.append(now)
        ns.append(rows)
        size.append(state)
        estimates.append(fitted)
        print(
            "second core",
            g,
            n,
            "sealed and implied workloads",
            np.array(state).reshape(-1, 2),
            np.array(fitted).reshape(-1, 2),
            flush=True,
        )
    if not quick:
        save(
            f"checktime{g}",
            ns=np.array(ns),
            size=np.array(size),
            inferred=np.array(estimates),
        )


if __name__ == "__main__":
    ids = sorted(os.sched_getaffinity(0))
    cid = ids[min(2, len(ids) - 1)]
    os.sched_setaffinity(0, {cid})
    print("confirm affinity", cid, "load", os.getloadavg(), flush=True)
    for a in sys.argv[1:]:
        replay(int(a) if a != "quick" else 0, a == "quick")
