"""Warm native timings. Use elapsed nanoseconds only, without reading hit counts."""

import os
import sys
from time import perf_counter_ns, process_time

import area
import flow
import numpy as np
from study import DEV, HIGH, LEVELS, NT, NT_HIGH, OFFSET, save, weights

import data
from data import I, P, U

FLOW = data.native(data.LIB / "timer.so", "t_flow", (P, P, I, P, I, P, P, I, I, I, P, P), U)
SIMD = np.array([8, 16])
START = np.array([736, 1552])


def trial(ws, n, sizes, rng, seed, r, verify):
    out = np.empty(area.NSTAT)
    hits = np.empty(1, np.int32)
    counters = np.empty(10, np.int32)
    t = area.geometry(n)
    B = n * area.LEVEL
    grid, rules = flow.geometry(flow.multiplicity(B))
    net = flow.engine()
    engine = area.native()
    elapsed = np.empty((r, len(ws), 5 if verify else 3), np.int64)
    # All calls process exactly one model. Include packing and iid RNG.
    for i in range(r):
        for h in rng.permutation(len(ws)):
            w = ws[h].ctypes.data
            for k in rng.permutation(elapsed.shape[-1]):
                if k in (1, 2):
                    ns = data.timer(
                        data.iid,
                        w,
                        1,
                        int(sizes[k - 1]),
                        None,
                        seed + i,
                        64 if k == 1 else 32,
                        1,
                        hits.ctypes.data,
                    )
                elif k == 4:
                    ns = FLOW(
                        net,
                        None,
                        0,
                        w,
                        1,
                        grid.ctypes.data,
                        rules.ctypes.data,
                        len(grid),
                        B,
                        flow.PRIMARY,
                        counters.ctypes.data,
                        out.ctypes.data,
                    )
                else:
                    ns = engine(
                        w, 1, t.ctypes.data, len(t), 0 if k == 0 else 4, B, out.ctypes.data, None
                    )
                elapsed[i, h, k] = ns
    assert (elapsed > 0).all()
    return elapsed


def resize(sizes, t):
    ratio = np.median(t[..., :1] / t[..., 1:3], axis=(0, 1))
    return (np.ceil(sizes * ratio / SIMD) * SIMD).astype(int)


def calibrate(ws, b, s, n):
    high = n > 8
    cnt = NT_HIGH if high else NT
    reps = (2, 2, 2) if DEV else (3, 3, 3) if high else (5, 7, 5)
    rng = np.random.default_rng([OFFSET + 500, b, s, n])
    seed = OFFSET + 700 + 20 * (b * 2 + s)
    first = START * n
    trial(ws[:1], n, first, rng, seed + 19, 1, True)
    a = trial(ws[:cnt], n, first, rng, seed, reps[0], False)
    second = resize(first, a)
    t = trial(ws[:cnt], n, second, rng, seed + 5, reps[1], False)
    paid = np.maximum(second, resize(second, t))
    v = trial(ws[:cnt], n, paid, rng, seed + 12, reps[2], True)
    print(
        "calibrate",
        b,
        s,
        n,
        "draws",
        paid,
        "median us",
        np.round(np.median(v, axis=(0, 1)) * 0.001, 2),
        "iid/area",
        np.median(v[..., 1:3] / v[..., :1], (0, 1)).round(3),
        flush=True,
    )
    return (first, second, paid, a, t, v)


def benchmark(b):
    ws = weights(b)
    for group, levels in [("time", LEVELS), ("large", HIGH)]:
        arr = []
        for s, x in enumerate(ws):
            for n in levels:
                arr.append(calibrate(x, b, s, n))
        items = {
            k: np.stack(z).reshape(2, len(levels), *z[0].shape)
            for k, z in zip(["initial", "second", "paid", "first_ns", "second_ns", "ns"], zip(*arr))
        }
        save(group + str(b), **items)


def construction():
    solve = area.native()
    w = data.bases()[0]
    out = np.empty(area.NSTAT)
    t = []
    for n in LEVELS + HIGH:
        r = []
        for _ in range(3 if DEV else 9):
            area.geometry.cache_clear()
            start = perf_counter_ns()
            tab = area.geometry(n)
            delta = perf_counter_ns() - start
            solve(
                w.ctypes.data,
                1,
                tab.ctypes.data,
                len(tab),
                0,
                n * area.LEVEL,
                out.ctypes.data,
                None,
            )
            r.append(delta)
        t.append(r)
    save("cold", ns=np.array(t))
    print("median geometry us", np.median(t, 1) * 0.001, flush=True)


if __name__ == "__main__":
    cpu = sorted(os.sched_getaffinity(0))
    chosen = cpu[min(3, len(cpu) - 1)]
    os.sched_setaffinity(0, {chosen})
    print("cpu affinity", chosen, flush=True)
    for arg in sys.argv[1:]:
        start = process_time()
        if arg == "cold":
            construction()
        else:
            benchmark(int(arg))
        print("time phase", arg, round(process_time() - start, 2), flush=True)
