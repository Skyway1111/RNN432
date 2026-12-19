"""Randomized interleaving, timing only. No reference frequencies retained."""

import ctypes as c
import os, sys
from time import perf_counter_ns, process_time

import numpy as np

from cohorts import LEVELS, save, weights
from center import I, P, TMP, U
import area, center, data, flow, line, refine, rivals, study

TIMER = TMP / "clocks.so"
tspeed = data.native(TIMER, "t_speed", (P, P, P, I, P, I, I, P), U)
tline = data.native(TIMER, "t_line", (P, P, P, I, P, I, P), U)
trank = data.native(
    TIMER, "t_refine", (P, P, I, c.c_double, P, P, P, P, c.c_long, P, P), U
)
sweep = data.native(
    data.TMP / "rank/libsweep.so", "sweep", (I, c.c_double, P, P, P, P, P, c.c_long, P)
)
tflow = data.native(
    data.LIB / "timer.so", "t_flow", (P, P, I, P, I, P, P, I, I, I, P, P), U
)

FRESH = ("gcc64K4", "gcc64K8", "clang64", "gcc32K4", "gcc32K8", "clang32")
METHODS = (
    "live",
    "area",
    *FRESH,
    "center",
    "flow",
    "refine",
    "line",
    "points",
    "two",
    "fixed",
    "lattice",
    "lattice4",
    "lattice8",
    "lattice8f",
)
WIDTH = np.array([8, 16])


def setup(n):
    cap = 900000 * n
    k = LEVELS.index(n)
    t, b = center.layout(n)
    ca = center.engine()
    old = area.geometry(n)
    parent = area.native()
    x, idx, _, sz, f, high = refine.grid(n)
    x, idx, sz, f = map(np.ascontiguousarray, (x, idx, sz, f))
    buffer = np.empty((len(x), 8))
    g, r = flow.geometry(flow.multiplicity(cap))
    lg, lrule = line.geometry(k), line.schedule(k)
    counts = np.empty(16, np.int32)
    val = np.empty(16)
    hits = np.empty(1, np.int32)
    p = val.ctypes.data
    ih = hits.ctypes.data
    grid = [study.qmc_points(l * n)[0] for l in (1, 4, 8)]
    grid.append(grid[-1].astype("f"))
    pts = [rivals.nodes(n, q) for q in ("points", "two")]

    def time_one(i, w, size, state):
        if i == 0:
            return ca(w, 1, t.ctypes.data, len(t), cap, b.ctypes.data, p, None)
        if i == 1 or i == 8:
            return parent(
                w, 1, old.ctypes.data, len(old), 0 if i == 1 else 4, cap, p, None
            )
        if i < 8:
            fl = int(i >= 5)
            count = int(size[fl])
            j = (i - 2) % 3
            if j < 2:
                return tspeed(
                    rivals.speed, w, None, count, state.ctypes.data, fl, 4 + 4 * j, ih
                )
            return data.timer(
                data.iid, w, 1, count, None, int(state[0]), 64 >> fl, 1, ih
            )
        if i == 9:
            return tflow(
                flow.engine(),
                None,
                0,
                w,
                1,
                g.ctypes.data,
                r.ctypes.data,
                len(g),
                cap,
                flow.PRIMARY,
                counts.ctypes.data,
                p,
            )
        if i == 10:
            return trank(
                sweep,
                w,
                len(x),
                high,
                x.ctypes.data,
                idx.ctypes.data,
                f.ctypes.data,
                sz.ctypes.data,
                cap - 24000 - 650 * len(x),
                buffer.ctypes.data,
                p,
            )
        if i == 11:
            return tline(
                line.engine(), w, lg.ctypes.data, len(lg), lrule.ctypes.data, cap, p
            )
        if i in (12, 13):
            return rivals.stagger(
                w, 1, t.ctypes.data, len(t), pts[i - 12].ctypes.data, p, None
            )
        if i == 14:
            return parent(w, 1, t.ctypes.data, len(t), 1, cap, p, None)
        grid0 = grid[i - 15]
        return tspeed(
            rivals.speed, w, grid0.ctypes.data, grid0.shape[1], None, i == 18, 8, ih
        )

    return time_one, val


def timing(ws, n, size, rng, rounds, include, anchor):
    fn, val = setup(n)
    ix = np.arange(len(METHODS)) if include else np.r_[anchor, 2:8]
    clocks = np.empty((rounds, len(ws), len(ix)), np.int64)
    for j in range(rounds):
        for h in rng.permutation(len(ws)):
            for i in rng.permutation(len(ix)):
                state = rng.bit_generator.random_raw(32)
                clocks[j, h, i] = fn(int(ix[i]), ws[h].ctypes.data, size, state)
    assert (clocks > 0).all()
    return clocks


def resize(size, clocks, methods, anchor):
    ratio = np.median(
        clocks[..., anchor, None] / clocks[..., methods], axis=(0, 1)
    ).reshape(2, 3)
    return (np.ceil(size * ratio.max(1) / WIDTH) * WIDTH).astype(int)


def benchmark(group, n, quick=False):
    ws = weights(group, end=(4 if quick else 192))[:, :, 0]
    R = (1, 1, 2) if quick else (3, 5, 5)
    items = {}
    for s in range(2):
        rng = np.random.default_rng([2431000, group, n, s])
        w = np.ascontiguousarray(ws[:, s])
        for anchor in (0, 1):
            size = n * np.array([536, 1072]) * (anchor + 1)
            timing(w[:1], n, size, rng, 1, True, anchor)
            raw = timing(w[:24], n, size, rng, R[0], False, anchor)
            second = resize(size, raw, slice(1, 7), 0)
            mid = timing(w, n, second, rng, R[1], False, anchor)
            match = resize(second, mid, slice(1, 7), 0)
            full = anchor == 0
            ns = timing(w, n, match, rng, R[2], full, anchor)
            update = resize(match, ns, slice(2, 8) if full else slice(1, 7), anchor)
            paid = np.maximum(match, update)
            for key, a in zip(
                ("start", "raw", "second", "mid", "match", "ns", "paid"),
                (size, raw, second, mid, match, ns, paid),
            ):
                items[f"{key}{s}{anchor}"] = a
            print(
                "timed",
                group,
                n,
                s,
                METHODS[anchor],
                second,
                match,
                "paid",
                paid,
                "final us",
                np.round(np.median(ns, axis=(0, 1)) / 1000, 2),
                flush=True,
            )
    if not quick:
        save(f"wall{group}_{n}", **items)


def cold():
    from az.estimators import lattice

    elapsed = np.empty((4, 9, 6))
    for i, n in enumerate(LEVELS):
        for r in range(9):
            for f in (
                center.layout,
                area.geometry,
                refine.grid,
                flow.geometry,
                line.geometry,
                study.qmc_points,
                lattice.inputs,
                lattice.latin_inputs,
            ):
                f.cache_clear()
            start = perf_counter_ns()
            for j, fn in enumerate(
                [
                    center.layout,
                    area.geometry,
                    refine.grid,
                    lambda n: flow.geometry(2 * n),
                    lambda n: line.geometry(LEVELS.index(n)),
                    study.qmc_points,
                ]
            ):
                fn(n)
                then = perf_counter_ns()
                elapsed[i, r, j] = then - start
                start = then
    print("geometry us", np.median(elapsed, 1) / 1000)
    save("cold", ns=elapsed)


def check():
    from explore import dev

    data.setup_rank()
    for n in LEVELS:
        w = dev(1)[1, 0, 0]
        f, out = setup(n)
        for i, comp in [(10, refine), (11, line), (9, flow), (0, center), (1, area)]:
            f(i, w.ctypes.data, [500, 1000], None)
            np.testing.assert_allclose(
                comp.estimate(data.as_tuple(w), n * 900000)[0], out[0], atol=1e-13
            )
        benchmark(0, n, True)


if __name__ == "__main__":
    affinity = sorted(os.sched_getaffinity(0))
    chosen = affinity[min(6, len(affinity) - 1)]
    os.sched_setaffinity(0, {chosen})
    print("one core", chosen, os.getloadavg(), flush=True)
    for a in sys.argv[1:]:
        start = process_time()
        if a == "quick":
            check()
        elif a == "cold":
            cold()
        else:
            for n in LEVELS:
                benchmark(int(a), n)
        print("cpu", a, process_time() - start, os.getloadavg(), flush=True)
