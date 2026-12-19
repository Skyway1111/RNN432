"""Give cached family sampling the next published grid, even if too slow."""

from functools import cache
import os, sys
import numpy as np
from az.estimators import lattice
from cohorts import LEVELS, save
from fastwall import bank, known, UNROLL
from follow import models
import partition


@cache
def larger(n):
    # Next after 270,540,720,1440 in the Latin or family sequence.
    x, y = (
        lattice.latin_inputs(4 if n == 1 else 7)
        if n < 4
        else lattice.inputs(*((1, 2) if n == 4 else (2, 2)))
    )
    z = x.numpy().astype("f")
    np.testing.assert_array_equal(np.argsort(z, axis=1)[:, -2], y.numpy())
    count = len(z)
    t = bank(np.pad(z.T, ((0, 0), (0, (-count) % 16))), count)
    return t, count


def check(g, quick=False):
    from explore import dev

    w = dev(2)[:2] if quick else models(g)
    times = []
    values = []
    sizes = []
    y = np.zeros(1, float)
    h = np.zeros(1, "i")
    for n in LEVELS:
        b, c = larger(n)
        t, k, _ = partition.layout(n)
        rng = np.random.default_rng([2431890, n, g])
        r = np.zeros((2, 3, min(64, len(w)), 4), "i8")
        v = np.empty(w.shape[:-1])
        for ix in np.ndindex(v.shape):
            known(w[ix].ctypes.data, b.ctypes.data, b.shape[1], 8, h.ctypes.data)
            v[ix] = h[0] / c
        for s in range(2):
            idx = rng.choice(len(w), r.shape[2], replace=False)
            for j in range(3):
                for i in rng.permutation(len(idx)):
                    ptr = w[idx[i], s, 1].ctypes.data
                    for a in rng.permutation(4):
                        if a == 0:
                            ns = partition.engine(
                                ptr,
                                1,
                                t.ctypes.data,
                                len(k),
                                y.ctypes.data,
                                None,
                                0,
                                None,
                            )
                        else:
                            ns = known(
                                ptr,
                                b.ctypes.data,
                                b.shape[1],
                                UNROLL[a - 1],
                                h.ctypes.data,
                            )
                            assert h[0] == round(v[idx[i], s, 1] * c)
                        r[s, j, i, a] = ns
        times.append(r)
        sizes.append(c)
        values.append(v)
        print(
            "extra lattice",
            g,
            n,
            "rows",
            c,
            "relative clock",
            np.median(r[..., 1:] / r[..., :1], (1, 2)).min(-1),
            flush=True,
        )
    if not quick:
        save(
            f"larger{g}",
            time=np.array(times),
            pred=np.stack(values, -1),
            count=np.array(sizes),
        )


if __name__ == "__main__":
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cores[min(6, len(cores) - 1)]})
    for arg in sys.argv[1:]:
        check(0 if arg == "quick" else int(arg), arg == "quick")
