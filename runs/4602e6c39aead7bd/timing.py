"""Interleave native single-call timings and recheck the elapsed-time calibration."""

import ctypes as ct
import os
from time import process_time

import flow
import gap
import numpy as np
from panels import CAPS, HI, OUT, ROOT, ROOTSEED, SMOKE, I, backend, cohort, ptr, unpack

ORDER = ("flow", "f64", "f32", "ready64", "ready32", "wide", "plain", "cold", "exp", "base")
STRIDE = np.array([8, 16, 8, 16])
RNG = np.random.default_rng(ROOTSEED + 1000)
N_CAL = 1 if SMOKE else 12
N_MAIN = 2 if SMOKE else 32
PILOT = 2 if SMOKE else 7
REPEAT = 3 if SMOKE else 15


def bind():
    lib = ct.CDLL(str(ROOT / ".cache/timer.so"))
    timer = lib.t_flow, lib.t_iid, lib.t_parent
    timer[0].argtypes = [ptr, ptr, ct.c_uint, ptr, I, ptr, ptr, I, I, I, ptr, ptr]
    timer[1].argtypes = [ptr, ptr, I, I, ptr, ct.c_uint64, I, I, ptr]
    timer[2].argtypes = [ptr, ptr, I, ptr, I, ptr, I, ptr, ptr]
    for t in timer:
        t.restype = ct.c_uint64
    return timer


T = bind()


def native_solver(w, f, r, B, mode, c, y, wide=False, cold=False):
    make = flow.constructor() if cold else None
    return (
        T[0],
        (
            flow.engine(wide),
            make,
            flow.SEED,
            w.ctypes.data,
            len(w),
            f.ctypes.data,
            r.ctypes.data,
            len(f),
            int(B),
            mode,
            c.ctypes.data,
            y.ctypes.data,
        ),
    )


def sample_args(w, n, bits, ready, x, c):
    return (
        T[1],
        (
            backend(),
            w.ctypes.data,
            len(w),
            int(n),
            x.ctypes.data if ready else None,
            int(RNG.integers(1, 2**63)),
            bits,
            int(not ready),
            c.ctypes.data,
        ),
    )


def group(w, k, counts, reps, batched=False, n_methods=10):
    # Explicit pre-generated control has its own contiguous fresh block per model.
    B = int(CAPS[k])
    f, r = flow.geometry(2 << k)
    g, old = gap.geometry(gap.multiplicity(B))
    prev = np.stack([gap.pack(unpack(a)) for a in w])
    cold = np.empty_like(f)
    ready = [
        RNG.standard_normal((len(w), 10, int(n)), dtype=t)
        for n, t in zip(counts[2:], (np.float64, np.float32))
    ]
    C = np.empty((len(w), 20), np.int32)
    Y = np.empty(len(w))
    num = 1 if batched else len(w)
    unit = len(w) // num
    duration = np.empty((reps, num, n_methods), np.uint64)
    for b in range(reps):
        for h in RNG.permutation(num):
            idx = slice(unit * h, unit * (h + 1))
            x = w[idx]
            v = prev[idx]
            calls = [native_solver(x, f, r, B, flow.PRIMARY, C, Y)]
            for m in range(4):
                calls.append(
                    sample_args(x, counts[m], 64 if m % 2 == 0 else 32, m >= 2, ready[m - 2][idx], C)
                )
            if n_methods > 5:
                calls.extend(
                    [
                        native_solver(x, f, r, B, flow.PRIMARY, C, Y, wide=True),
                        (
                            T[2],
                            (
                                gap.lib(),
                                v.ctypes.data,
                                unit,
                                g.ctypes.data,
                                len(g),
                                old.ctypes.data,
                                B,
                                C.ctypes.data,
                                Y.ctypes.data,
                            ),
                        ),
                        native_solver(x, cold, r, B, flow.PRIMARY, C, Y, cold=True),
                        native_solver(x, f, r, B, flow.PRIMARY | flow.EXP, C, Y),
                        native_solver(x, f, r, B, flow.STREAM, C, Y),
                    ]
                )
            for j in RNG.permutation(n_methods):
                fn, args = calls[j]
                duration[b, h, j] = fn(*args)
    if n_methods > 7:
        np.testing.assert_array_equal(cold, f)
    return duration


def block(w, counts, reps, n_methods=5, batched=False):
    size = 1 if batched else w.shape[2]
    times = np.empty((6, 2, 4, reps, size, n_methods), np.uint64)
    for i in RNG.permutation(48):
        b, s, k = np.unravel_index(i, (6, 2, 4))
        times[b, s, k] = group(w[b, s], k, counts[b, s, k], reps, batched, n_methods)
    return times


def calibrate(t, counts):
    ratio = t[..., :1] / t[..., 1:5]
    return (np.maximum(1, np.rint(counts * np.median(ratio, axis=(-2, -3)) / STRIDE)) * STRIDE).astype(
        np.int32
    )


def paid(t, counts):
    # Favor sampling on a residual mismatch. Only adjust its sample count upward.
    ratio = t[..., :1] / t[..., 1:5]
    adjust = np.maximum(1.0, np.median(ratio, axis=(-2, -3)))
    return (STRIDE * np.ceil(counts * adjust / STRIDE)).astype(np.int32)


def ticks():
    with open("/proc/stat") as f:
        rows = [row for row in f if row.startswith("cpu")][1:]
    return np.array([list(map(int, row.split()[1:9])) for row in rows])


def affinity(w, counts):
    before = ticks()
    for k in [0, 3]:
        group(w[0, 0], k, counts[0, 0, k], 2, False, 10)
    delta = ticks() - before
    load = 1 - delta[:, 3] / np.maximum(1, delta.sum(1))
    allowed = sorted(os.sched_getaffinity(0))

    def score(k):
        with open(f"/sys/devices/system/cpu/cpu{k}/topology/thread_siblings_list") as f:
            siblings = list(map(int, f.read().strip().split(",")))
        return load[siblings].sum() + 0.02 * load[k]

    core = min(allowed, key=score)
    os.sched_setaffinity(0, {core})
    print("Affinity", core, "per-logical-CPU load", load.round(2), "system", os.getloadavg(), flush=True)
    return core


def high(w):
    n = np.ceil((HI // 2880) / 16).astype(int) * 16
    w = w[:, :, :1]
    t = np.empty((6, 2, len(HI), 2 if SMOKE else 7, 3), np.uint64)
    C = np.zeros(20, np.int32)
    Y = np.empty(1)
    for h in RNG.permutation(t[..., 0].size):
        b, s, k, j = np.unravel_index(h, t.shape[:-1])
        a = w[b, s]
        f, r = flow.geometry(32 << k)
        calls = [native_solver(a, f, r, HI[k], flow.PRIMARY, C, Y)]
        calls.extend(sample_args(a, n[k], bits, False, None, C) for bits in (64, 32))
        for g in RNG.permutation(len(calls)):
            fn, args = calls[g]
            t[b, s, k, j, g] = fn(*args)
    return n, t


def timed():
    tic = process_time()
    w = cohort(n=N_MAIN + N_CAL)
    n0 = np.broadcast_to(np.ceil((CAPS // 2880)[:, None] / 16) * 16, (6, 2, 4, 4)).astype(np.int32)
    cal = w[:, :, :N_CAL]
    main = w[:, :, N_CAL:]
    core = affinity(cal, n0)
    group(cal[0, 0], 0, n0[0, 0, 0], 1)
    recording = {}
    n = n0
    for a in range(2):
        t = block(cal, n, PILOT)
        recording[f"pilot{a}"] = t
        recording[f"count{a}"] = n
        n = calibrate(t, n)
        print(
            "Calibration",
            a,
            "median counts",
            np.median(n, axis=(0, 1)).astype(int),
            "CPU",
            round(process_time() - tic, 2),
            flush=True,
        )
    t = block(main, n, REPEAT, len(ORDER))
    bat = block(main, n, 3 if SMOKE else 9, 8, True)
    npay = paid(t, n)
    print(
        "Median paid n",
        np.median(npay, (0, 1)).astype(int),
        "CPU",
        round(process_time() - tic, 2),
        flush=True,
    )
    print("Check median iid / estimator", np.median(t[..., 1:5] / t[..., :1], (0, 1, 3, 4)).round(3))
    # Predefined independent recheck, also at the rounded-up counts.
    verify = block(cal, npay, PILOT)
    nh, th = high(main)
    np.savez_compressed(
        OUT / "timing.npz",
        **recording,
        counts=n,
        single=t,
        batched=bat,
        paid=npay,
        verify=verify,
        nhi=nh,
        high=th,
        order=ORDER,
        core=core,
    )
    print("ns per call, 10/50/90 by budget. Order", ORDER)
    print(np.percentile(t, [10, 50, 90], axis=(0, 1, 3, 4)).astype(int))
    print("CPU", process_time() - tic, "load", os.getloadavg(), flush=True)


if __name__ == "__main__":
    timed()
