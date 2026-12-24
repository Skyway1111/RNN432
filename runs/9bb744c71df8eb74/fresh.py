"""Repeat the fork test on one new initialization with its own prefix and futures."""
import sys
from pathlib import Path
from time import process_time

import numpy as np

from az.learner import advance, initial
from az.panel import choices

AGES = (0, 512, 2048)
END, STEP, CHUNK, CAP = 24576, 512, 128, 24064


def futures(states, j, s):
    """Every age sees the same batch at the same step."""
    g, e = np.random.default_rng([5725000 + j, s]), np.random.default_rng([5726000 + j, s])
    live, clock = {}, [CAP] * len(AGES)
    streak = [0] * len(AGES)
    for t in range(0, END, CHUNK):
        if t in AGES:
            a = AGES.index(t)
            live[a] = states[a].copy()
        x = g.standard_normal((CHUNK, 10, 1024), dtype="f")
        for u in live.values():
            advance(u, t, x)
        if (t + CHUNK) % STEP == 0 and live:
            pred, y = choices(np.stack([u[0] for u in live.values()]).astype(float), e.standard_normal((32768, 10)))
            for a, v in zip(list(live), (pred == y).mean(1), strict=True):
                streak[a] = streak[a] + 1 if v >= 0.75 else 0
                if streak[a] == 3:
                    clock[a] = t + CHUNK - 2 * STEP
                    del live[a]
        if not live and t >= max(AGES):
            break
    return clock


def main(j, out):
    begin = process_time()
    u = initial(5724000 + j)
    g = np.random.default_rng([5725000 + j, 9])
    states = [u.copy()]
    for t in range(0, max(AGES), CHUNK):
        advance(u, t, g.standard_normal((CHUNK, 10, 1024), dtype="f"))
        if t + CHUNK in AGES:
            states.append(u.copy())
    q = np.random.default_rng([5726000 + j, 9]).standard_normal((32768, 10))
    pred, y = choices(np.stack(states)[:, 0].astype(float), q)
    clock = np.transpose([futures(states, j, s) for s in range(2)])
    np.savez(out / f"fresh-{j}.npz", ages=AGES, states=states, acc=(pred == y).mean(1), clock=clock, cpu=process_time() - begin)


if __name__ == "__main__":
    for j in sys.argv[2:]:
        main(int(j), Path(sys.argv[1]))
