"""Accuracy changes on independent pairs and radial edits with common Gaussian inputs."""

import os
import sys
from time import process_time

import area
import numpy as np
from select_rule import OMITTED
from study import DEV, LEVELS, NH, OFFSET, REF, points, read, save
from timing import resize

import data
from data import I, P, U

METHODS = ("area", "center", "neutral", "omit", "stagger", "gap", "rank")
CHANGES = ("pair002", "pair004", "double")
# Within a quartet, flattened order is 002a 002b 004a 004b.
LEFT = [0, 2, 0, 1]
RIGHT = [1, 3, 2, 3]
COUPLE = data.native(data.TMP / "couple.so", "couple", (P, I, U, I, P), U)


def copies(b):
    g = np.random.default_rng(OFFSET + 9000 + b).standard_normal((NH, 2, 432))
    return (data.bases()[b] + data.SIGMAS[None, :, None, None] * g[:, None]).reshape(NH, 4, 432)


def check_sampler():
    ws = data.bases()[:2]
    d = np.empty(1, np.int32)
    for bits in (32, 64):
        for j in range(8):
            seed = OFFSET + 9200 + j
            COUPLE(ws.ctypes.data, 8192, seed, bits, d.ctypes.data)
            a, b = [int(data.draws(w, 8192, seed, bits)) for w in ws]
            assert d[0] == b - a
    print("coupled iid agrees with same-seed separate calls at both precisions")


def calibrate(ws, b, g, n):
    tab = area.geometry(n)
    kernel = area.native()
    results = np.empty((2, area.NSTAT))
    d = np.empty(1, np.int32)
    rng = np.random.default_rng([OFFSET + 9300, b, g, n])
    trials = 2 if DEV else 3
    elapsed = np.empty((3, trials, len(ws), 3), np.int64)
    m = np.empty((4, 2), np.int64)
    m[0] = np.array([832, 1744]) * n
    for stage, block in enumerate(elapsed):
        for r, times in enumerate(block):
            seed = OFFSET + 9400 + b * 40 + g * 10 + stage * 3 + r
            for j in rng.permutation(len(ws)):
                ptr = ws[j].ctypes.data
                for k in rng.permutation(3):
                    if k:
                        times[j, k] = COUPLE(
                            ptr, int(m[stage, k - 1]), seed, 64 // k, d.ctypes.data
                        )
                    else:
                        times[j, k] = kernel(
                            ptr,
                            2,
                            tab.ctypes.data,
                            len(tab),
                            0,
                            n * area.LEVEL,
                            results.ctypes.data,
                            None,
                        )
        sizes = resize(m[stage], block)
        m[stage + 1] = sizes if not stage else np.maximum(m[stage], sizes)
    return elapsed, m


def predict(b):
    w = copies(b)
    assert w.flags.c_contiguous
    y, clocks, sizes = [], [], []
    for n in LEVELS:
        cap = n * area.LEVEL
        tab = area.geometry(n)
        estimates = [
            area.solve(w, t, cap, mode)[0][..., :2]
            for t, mode in (
                (tab, 0),
                (tab, 4),
                (area.geometry(n, (0,) * 4), 0),
                (area.geometry(n, OMITTED[b]), 0),
            )
        ]
        estimates.append(points(w, n)[0][..., :2])
        probs, cost = data.controls(w, cap)
        estimates.extend(np.stack([probs[..., i], cost[..., i]], -1) for i in range(2))
        y.append(np.stack(estimates, axis=-2))
        times, m = zip(
            *[
                calibrate(np.ascontiguousarray(w[:20, [i, j]]), b, g, n)
                for g, (i, j) in enumerate(zip(LEFT[:3], RIGHT[:3]))
            ]
        )
        clocks.append(times)
        sizes.append(m)
    p = np.stack(y, 2)
    assert np.all((p[..., 0] >= 0) & (p[..., 0] <= 1))
    assert np.all((p[..., 1] > 0) & (p[..., 1] <= data.CAPS[:, None]))
    save(
        f"change{b}",
        y=p[..., 0],
        c=p[..., 1].astype(np.int32),
        ns=np.array(clocks),
        m=np.array(sizes),
        weights=np.array([data.digest(w)]),
    )


def observations(ws, b, j):
    step = min(32768, REF // 2)
    x = np.empty((10, step))
    trace = np.empty((1, step, 2), np.int32)
    rng = np.random.default_rng([OFFSET + 9100, b, j])
    hist = np.zeros((2, 16), np.int32)
    hits = np.zeros(4, np.int64)
    for half in hist:
        for _ in range(0, REF // 2, step):
            rng.standard_normal(out=x)
            code = np.zeros(step, np.int32)
            for k, w in enumerate(ws):
                hits[k] += data.draws(w, step, 0, x=x, trace=trace)
                chosen, target = trace[0].T
                code += (chosen == target).astype(np.int32) << k
            half += np.bincount(code, minlength=16)
    assert np.all(hist.sum(1) == REF // 2)
    assert np.array_equal(hits, hist.sum(0) @ BIT)
    return hist


BIT = (np.arange(16)[:, None] >> np.arange(4)) & 1


def observe(b):
    ws = copies(b)
    assert read(f"change{b}")["weights"][0] == data.digest(ws)
    save(f"changes_ref{b}", hist=np.array([observations(w, b, j) for j, w in enumerate(ws)]))


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        cpu = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu[min(7, len(cpu) - 1)]})
        check_sampler()
    for base in map(int, sys.argv[2:]):
        start = process_time()
        {"predict": predict, "observe": observe}[sys.argv[1]](base)
        print(
            "change", sys.argv[1], base, "cpu seconds", round(process_time() - start, 2), flush=True
        )
