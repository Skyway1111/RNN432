"""Clock the exploratory quadrature and bit-identical live variant with stronger cached rivals."""

import os, sys
from time import process_time, perf_counter_ns
import numpy as np

import center, data, wall, partition, rivals
from cohorts import save, LEVELS
from follow import models, qmc, classify
from center import TMP, P, I, U

known = data.native(TMP / "bank.so", "known", (P, P, I, I, P), U)
WIDTH = np.array([8, 16, 16])
UNROLL = (4, 8, 16)


def bank(x, count=None):
    labels = np.argsort(x, axis=0)[-2]
    if count is not None:
        labels[count:] = -1
    return np.ascontiguousarray(np.vstack((x, labels)), dtype="f")


def setup(n):
    switch, counts, _ = partition.layout(n)
    t, p = center.layout(n)
    release = center.engine("release")
    f, vals = wall.setup(n)
    out = vals.ctypes.data
    hits = np.zeros(1, "i")
    iq = hits.ctypes.data
    lattice = bank(*qmc(n))
    alt = [partition.layout(n, k)[0] for k in ("mass", "uniform")]

    def run(index, w, size, state, inputs, anchor):
        if index == 0:
            if anchor == 1:
                return release(
                    w, 1, t.ctypes.data, len(t), n * 900000, p.ctypes.data, out, None
                )
            return partition.engine(
                w, 1, switch.ctypes.data, len(counts), out, None, 0, None
            )
        if index <= 8:
            fl, j = divmod(index - 1, 4)
            if j == 3:
                return f(4 + 3 * fl, w, size, state)
            return wall.tspeed(
                rivals.speed,
                w,
                None,
                int(size[fl]),
                state.ctypes.data,
                fl,
                UNROLL[j],
                iq,
            )
        if index <= 11:
            return known(w, inputs.ctypes.data, int(size[2]), UNROLL[index - 9], iq)
        if index == 12:
            return f(0, w, size, state)
        if index <= 15:
            return known(
                w, lattice.ctypes.data, lattice.shape[1], UNROLL[index - 13], iq
            )
        if index <= 17:
            return partition.engine(
                w, 1, alt[index - 16].ctypes.data, len(counts), out, None, 0, None
            )
        return f((1, 9, 10, 11)[index - 18], w, size, state)

    return run, vals, hits


def resize(size, ns):
    speed = np.median(ns[..., :1] / ns[..., 1:12], axis=(0, 1))
    best = np.array([speed[:4].max(), speed[4:8].max(), speed[8:].max()])
    return (np.ceil(size * best / WIDTH) * WIDTH).astype(int)


def stage(fn, w, size, anchor, reps, rng, full):
    inputs = bank(rng.standard_normal((10, int(size[2]))).astype("f"))
    cols = (13 if anchor else 22) if full else 12
    ns = np.zeros((reps, len(w), cols), "i8")
    for j in range(reps):
        for b in rng.permutation(len(w)):
            ptr = w[b].ctypes.data
            for h in rng.permutation(cols):
                state = rng.bit_generator.random_raw(32)
                ns[j, b, h] = fn(int(h), ptr, size, state, inputs, anchor)
    assert ns.min() > 0
    return ns


def series(g, n, core, quick):
    from explore import dev

    w = dev(2) if quick else models(g)
    fn, out, hits = setup(n)
    records = {}
    for s in range(2):
        rng = np.random.default_rng([2431800, g, n, core, s])
        index = rng.choice(len(w), 3 if quick else 64, replace=False)
        records[f"ids{s}"] = index
        ws = w[index, s, core].copy()
        for anchor in range(2):
            size = n * np.array([120, 240, 400]) * (5 if anchor else 1)
            stage(fn, ws[:1], size, anchor, 1, rng, True)
            if quick:
                v = ws[0]
                for ix in (13, 14, 15):
                    fn(ix, v.ctypes.data, None, None, None, anchor)
                    assert hits[0] == round(classify(v, n) * qmc(n)[1])
                fn(0, v.ctypes.data, None, None, None, anchor)
                alg = center if anchor else partition
                np.testing.assert_allclose(
                    out[0], alg.estimate(data.as_tuple(v), n * 900000)[0], atol=1e-12
                )
            raw = stage(fn, ws[:12], size, anchor, 1 if quick else 3, rng, False)
            second = resize(size, raw)
            mid = stage(fn, ws, second, anchor, 1 if quick else 3, rng, False)
            match = resize(second, mid)
            ns = stage(fn, ws, match, anchor, 1 if quick else 5, rng, True)
            paid = np.maximum(match, resize(match, ns))
            for key, x in (
                ("size", size),
                ("raw", raw),
                ("second", second),
                ("mid", mid),
                ("match", match),
                ("ns", ns),
                ("paid", paid),
            ):
                records[f"{key}{s}{anchor}"] = x
            print(
                "new clock",
                g,
                n,
                core,
                s,
                anchor,
                "us",
                round(np.median(ns[..., 0]) / 1e3, 2),
                "matched",
                match,
                "paid",
                paid,
                flush=True,
            )
    if not quick:
        save(f"clock{g}_{n}_{core}", **records)


def precomputed():
    partition.expand()
    elapsed = []
    for n in LEVELS:
        t, _, _ = partition.layout(n, "switch", False)
        f = TMP / ("switch" + str(n) + ".bin")
        ms = []
        for j in range(192):
            begin = perf_counter_ns()
            x = np.fromfile(f, "f")
            ms.append(perf_counter_ns() - begin)
            np.testing.assert_array_equal(x, t)
        print(
            "stored plan", n, t.nbytes, "inflation us", np.median(ms) / 1000, flush=True
        )
        elapsed.append(ms)
    save("expandednodes", ns=np.array(elapsed))


if __name__ == "__main__":
    pool = sorted(os.sched_getaffinity(0))
    for arg in sys.argv[1:]:
        if arg == "cold":
            precomputed()
            continue
        core = 0 if arg == "quick" else int(arg)
        cid = pool[min((6, 2)[core], len(pool) - 1)]
        os.sched_setaffinity(0, {cid})
        print("core", cid, os.getloadavg(), flush=True)
        for g in [0] if arg == "quick" else range(3):
            start = process_time()
            for n in LEVELS:
                series(g, n, core, arg == "quick")
            print(
                "new clock CPU", core, g, round(process_time() - start, 2), flush=True
            )
