"""Pick one layout for all budgets by agreement on unscored development weights."""

from time import perf_counter, process_time

import flow
import numpy as np
from panels import CAPS, DEV, models


def select(count=256, n=32):
    tic = process_time(), perf_counter()
    w = np.stack([models(b, n, DEV) for b in range(6)])
    seeds = np.arange(2192000, 2192000 + count)
    y = np.empty((count, 6, 2, n, 4))
    for i, seed in enumerate(seeds):
        for j, B in enumerate(CAPS):
            f, r = flow.layout(2 << j, int(seed), flow.STANDARD)
            y[i, ..., j] = flow.eval_set(w, f, r, B, flow.PRIMARY)[0]
        if i % 64 == 63:
            print("layouts", i + 1, "CPU", round(process_time() - tic[0], 2), flush=True)
    avg = y.mean(0)
    ref = (avg * (1.0 - avg)).mean(2) / (CAPS // 2880)
    d = ((y - avg) ** 2).mean(3) / ref
    loss = d.mean((1, 2, 3)) + 0.25 * d.max((1, 2, 3)) + 0.25 * d.mean((1, 2)).max(1)
    i = loss.argmin()
    print(
        "Layout index",
        i,
        "seed",
        seeds[i],
        "disagreement score min, median, max",
        np.percentile(loss, [0, 50, 100]),
        "next",
        seeds[np.argsort(loss)[1]],
    )
    print("Per-base/sigma/budget disagreement", d[i].round(4))
    print("CPU", round(process_time() - tic[0], 3), "wall", round(perf_counter() - tic[1], 3))
    return seeds[i]


if __name__ == "__main__":
    select()
