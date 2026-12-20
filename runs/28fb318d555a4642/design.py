"""Complete grids and charged prefixes. Axis 1 is the tilted leader gap."""
from pathlib import Path
import sys
from time import process_time
from hashlib import sha256

import numpy as np
from scipy.special import ndtri

from az import field, panel
from az.estimators import hybrid as h, refine

HERE = Path(__file__).resolve().parent
TMP = HERE / "_ext"
DONORS = list(range(8))
TEST = list(range(32, 48))
CAPS = (2_160_000, 8_640_000)
R = len(h.ROLES)
N = 2048
LAYOUTS = 1024
POWERS = (1., h.POWER)
METHODS = ("random", "iid", "coarse", "global", "gap", "nested", "flat", "flat-iid")
SCHEDULES = (np.ones(8, int), np.full(8, 8), *(h.schedule(c, h.GC) for c in CAPS))


def learner(i):
    w = panel.terminals()[i] + .004 * np.random.default_rng(5520100 + i).normal(size=432)
    return field.unpack(w, 16, 10)


def make_grid(u, idx, power, weight=None):
    x = u.reshape(-1, 10)
    f = refine.fourth(x[:, 0])
    d = 1 - np.sqrt(1 - x[:, 1] ** power)
    b = x[:, 2] * (1 - d)
    p = refine.fill_ranks(idx, x, f, d, b)
    tilt = power * x[:, 1] ** (power - 1)
    if weight is None:
        weight = np.ones(len(idx))
    return h.Grid(ndtri(h.TOP * p), idx, np.column_stack([b, d, 1 - b - d]), weight, tilt)


def solve(w, grid):
    z = refine.sweep(w, grid.x, grid.idx, h.HIGH)
    assert np.all(z[:, 3] > 0)
    err = grid.widths - z[:, :3]
    assert err.min() > -1e-9 and z[:, :3].min() > -1e-9
    return err * grid.tilt[:, None], z[:, 3]


def histories(i, n=N, seed=5521000):
    return np.random.default_rng(seed + i).random((R, 2, n, 10))


def acquire(i, n=N, seed=5521000):
    t0 = process_time()
    u = histories(i, n, seed)
    idx = np.repeat(h.ROLES, 2 * n, axis=0)
    w = learner(i)
    for power in POWERS:
        grid = make_grid(u, idx, power)
        err, price = solve(w, grid)
        np.savez(TMP / f"rows-{i}-{power}.npz",
                 f=err.sum(1).reshape(R, 2, n), e=3 * err.reshape(R, 2, n, 3).mean(2),
                 price=price.reshape(R, 2, n).mean((1, 2)))
    print("rows", i, 4 * R * n, sha256(field.pack(w).tobytes()).hexdigest(),
          round(process_time() - t0, 3), flush=True)


def equal(rng, m, count, mode):
    """Generate independent complete grids together. Their row order is immaterial."""
    n = R * m
    shape = count, R, m, 10
    p = 1. if mode.startswith("flat") else h.POWER
    if mode == "random":
        idx = h.ROLES[rng.integers(R, size=n * count)]
    else:
        idx = np.tile(np.repeat(h.ROLES, m, axis=0), (count, 1))
    u = rng.random(shape)
    if mode == "global":
        a = u.reshape(count, n, 10)
        a += rng.permuted(np.broadcast_to(np.arange(n)[None, :, None], a.shape), axis=1)
        a /= n
    elif mode in ("nested", "flat", "coarse", "gap"):
        a = u[..., 1:2] if mode == "gap" else u
        bins = np.broadcast_to(np.arange(m)[None, None, :, None], a.shape)
        if mode != "coarse":
            roles = np.broadcast_to(np.arange(R)[None, :, None, None], a.shape)
            a += rng.permuted(roles, axis=1)
            a /= R
        a += bins
        a[:] = rng.permuted(a, axis=2)
        a /= m
    else:
        assert mode in ("random", "iid", "flat-iid")
    return make_grid(u, idx, p)


def prefix(w, grid, count, cap):
    """Reconstruct each actual stop from all potential per-history charges."""
    err, price = solve(w, grid)
    err = err.sum(1).reshape(count, -1)
    price = price.reshape(err.shape)
    mass = grid.weight.reshape(err.shape)
    sums = (err * mass).cumsum(1)
    norms = mass.cumsum(1)
    charge = price.cumsum(1) + h.SETUP + h.LINE * price.shape[1]
    done = np.sum(charge <= cap, axis=1)
    assert done.min() > 0
    last = np.arange(count), done - 1
    stopped = done < price.shape[1]
    paid = np.where(stopped, cap, charge[:, -1])
    return np.stack([sums[:, -1] / norms[:, -1], sums[last] / norms[last], paid,
                     done / price.shape[1], charge[:, -1], norms[last] / R], axis=1)


def batch_lines(rng, reps, count, power=h.POWER):
    return h.Grid(*(np.concatenate(fields) for fields in
                    zip(*(h.lines(reps, rng, power) for _ in range(count)))))


def schedule_control(cap):
    return np.full(8, max(1, int(.94 * (cap - h.SETUP) / (h.MULT @ h.GC))))


def trial(i, count=LAYOUTS, seed=5522000, modes=METHODS, caps=CAPS):
    t0 = process_time()
    result = {}
    w = learner(i)
    for m in (1, 8):
        for mode in modes:
            if m == 1 and mode in ("coarse", "global"):
                continue  # identical laws to iid and nested, respectively
            rng = np.random.default_rng([seed + i, m, METHODS.index(mode)])
            groups = []
            for start in range(0, count, 32):
                n = min(count - start, 32)
                g = equal(rng, m, n, mode)
                f, cost = solve(w, g)
                groups.append(np.c_[f.sum(1).reshape(n, -1).mean(1),
                                    cost.reshape(n, -1).sum(1) + h.SETUP + h.LINE * R * m])
            result[f"m{m}-{mode}"] = np.concatenate(groups)
    for cap in caps:
        for j, schedule in enumerate((h.schedule(cap, h.GC), schedule_control(cap))):
            rng = np.random.default_rng([seed + i, cap, j])
            rows = []
            for start in range(0, count, 32):
                n = min(count - start, 32)
                g = batch_lines(rng, schedule, n)
                rows.append(prefix(w, g, n, cap))
            result[f"b{cap}-{j}"] = np.concatenate(rows)
    print("test", i, count, sum(len(v) for v in result.values()),
          round(process_time() - t0, 3), flush=True)
    return result


if __name__ == "__main__":
    command, *indices = sys.argv[1:]
    for i in map(int, indices):
        if command == "rows":
            acquire(i)
        elif command == "test":
            np.savez(TMP / f"trial-{i}.npz", **trial(i))
        elif command == "pilot":
            acquire(i, N, 5520000)
            trial(i, 8, 5520020)
        else:
            raise ValueError(command)
