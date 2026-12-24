"""Move one part of a learner into another and time both to sustained 75%."""
import sys
from pathlib import Path
from time import process_time

import numpy as np

from az.learner import advance, initial
from az.panel import choices

END, STEP, CHUNK, CAP, FORK = 24576, 512, 128, 24064, 2048
PARTS = {"in": slice(0, 16), "rec": slice(16, 272), "out": slice(272, 432)}


def race(states, age, train, test):
    """All states see the same batches and panels, indexed by absolute step."""
    g, e = np.random.default_rng(train), np.random.default_rng(test)
    live = {k: v.copy() for k, v in enumerate(states)}
    clock, streak = np.full(len(states), CAP), np.zeros(len(states), int)
    for t in range(0, END, CHUNK):
        x = g.standard_normal((CHUNK, 10, 1024), dtype="f")
        if t >= age:
            for u in live.values():
                advance(u, t, x)
        if (t + CHUNK) % STEP:
            continue
        q = e.standard_normal((32768, 10))
        if t < age:
            continue
        pred, y = choices(np.stack([u[0] for u in live.values()]).astype(float), q)
        for k, v in zip(list(live), (pred == y).mean(1), strict=True):
            streak[k] = streak[k] + 1 if v >= 0.75 else 0
            if streak[k] == 3:
                clock[k] = t + CHUNK - 2 * STEP
                del live[k]
        if not live:
            break
    return clock


def swap(host, donor, part):
    u = host.copy()
    if part == "adam":
        u[1:] = donor[1:]
    else:
        u[:, PARTS[part]] = donor[:, PARTS[part]]
    return u


def twins(j, saved, out):
    """Same initialization, two early streams. X and its two futures are the published fresh cohort."""
    begin = process_time()
    x = np.load(saved / f"fresh-{j}.npz")
    X, Y = x["states"][2], initial(5724000 + j)
    g = np.random.default_rng([5725000 + j, 8])
    for t in range(0, FORK, CHUNK):
        advance(Y, t, g.standard_normal((CHUNK, 10, 1024), dtype="f"))
    arms = ("adam", *PARTS)
    states = [Y, *(swap(X, Y, p) for p in arms), *(swap(Y, X, p) for p in arms)]
    if j % 16 == 0:
        states.append(X)
    a = race(states, FORK, [5725000 + j, 0], [5726000 + j, 0])
    if j % 16 == 0:
        assert a[-1] == x["clock"][2, 0], "published future changed"
    b = race([Y], FORK, [5725000 + j, 1], [5726000 + j, 1])
    gap = [np.linalg.norm(X[0, s] - Y[0, s]) / np.linalg.norm(X[0, s]) for s in PARTS.values()]
    np.savez(out / f"twin-{j}.npz", arms=arms, X=x["clock"][2], Y=[a[0], b[0]], into_X=a[1:5], into_Y=a[5:9], gap=gap, cpu=process_time() - begin)


def seeds(n, out):
    """Share one initial matrix, or replace one, against an already timed initialization."""
    begin = process_time()
    seed = 5724000 + n if n < 128 else 5620032 + (n - 128) % 32 + 200 * ((n - 128) // 32)
    base = initial(seed)
    states = []
    for k, part in enumerate(PARTS):
        states.append(swap(initial(5732000 + 10 * n + k), base, part))
    for k, part in enumerate(PARTS):
        states.append(swap(base, initial(5732000 + 10 * n + 3 + k), part))
    c = race(states, 0, [5730000 + n], [5731000 + n])
    np.savez(out / f"seed-{n}.npz", seed=seed, share=c[:3], replace=c[3:], cpu=process_time() - begin)


if __name__ == "__main__":
    kind, n, saved, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    twins(n, saved, out) if kind == "twin" else seeds(n, out)
